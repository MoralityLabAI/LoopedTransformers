"""LRES09 protocol runner. Fit and selection use separate fixed-prompt maps."""
import argparse,json,time,copy
from pathlib import Path
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
from fixed_prompt import data,sub,Model,train,summary,N,D,T,M,K,FAMILIES

@torch.no_grad()
def anchors(m,d):
    z=m(d,T); out=[]
    for f in range(2):
        k=d[4]==f;aa=d[2][k,:T+1].T;ss=d[3][k,:T+1].T;v=z[:,k]
        out.append([torch.stack([v[...,:N][aa==j].mean(0) for j in range(N)]),torch.stack([v[...,N:][ss==j].mean(0) if (ss==j).any() else torch.zeros(K) for j in range(K)])])
    return torch.stack([x[0] for x in out]),torch.stack([x[1] for x in out])
@torch.no_grad()
def pca(m,d):
    h=m.init(d);p=m.prep(d);g=[]
    for _ in range(T):
        a,h=m.core(h,p);g.append(a)
    x=torch.cat(g).reshape(-1,D);mu=x.mean(0);v=torch.linalg.eigh((x-mu).T@(x-mu))[1][:,-4:];return mu,v

def compressed(x,ctx):
    mu,v=ctx;return (x-mu)@v

def expanded(x,ctx):
    mu,v=ctx;return x@v.T+mu

def dictionary(h,g,q,pg,kind,basis):
    if kind=='random':return torch.cat([(q-h)[...,None],basis.reshape(1,2,D,3).expand(len(h),-1,-1,-1)],-1)
    if kind=='scalar':return (q-h)[...,None]
    return torch.stack([q-h,g-h,pg-h,h],-1)

def route(h,g,q,pg,a,kind,ctx,phase):
    if kind=='plain':return q
    if kind=='stop':return h
    if kind=='scalar':return h+a[0]*(q-h)
    if kind in ('native','compact','signed'):
        b=1-a[0]-a[1]-a[2]+a[3];return b*h+a[0]*q+a[1]*g+a[2]*pg
    if kind=='random':return h+(dictionary(h,g,q,pg,kind,ctx)*a).sum(-1)
    sources=torch.stack([q,g,pg,h],1)
    if kind=='structural':w=a[phase].softmax(-1)[None,:,None,None]
    elif kind=='content':
        # static phase preference plus shared content score on each source
        w=(a[0][phase][None]+(F.normalize(sources.flatten(2),dim=-1)*a[1]).sum(-1)).softmax(-1)[:,:,None,None]
    else:raise ValueError(kind)
    return (sources*w).sum(1)

def rollout(m,d,kind='plain',a=None,ctx=None,depth=M,start=T,collect=False,endpoint_only=False):
    h=m.init(d);p=m.prep(d);pg=compressed(h,ctx) if kind=='compact' else h;zs=[] if endpoint_only else [m.logits(h)];rows=[]
    for j in range(1,depth+1):
        g,q=m.core(h,p);n=q
        if j>start:
            old=expanded(pg,ctx) if kind=='compact' else pg
            if collect:
                u=dictionary(h,g,q,old,kind,ctx);la=torch.einsum('sd,bdr->bsr',m.read_a.weight,u[:,0]);ls=torch.einsum('sd,bdr->bsr',m.read_z.weight,u[:,1]);rows.append((torch.cat([la,ls],1),m.logits(h),d[2][:,j],d[3][:,j],d[4],u))
            if a is not None or kind=='stop':n=route(h,g,q,old,a,kind,ctx,(j-T-1)%4)
        pg=compressed(g,ctx) if kind=='compact' else g;h=n
        if not endpoint_only:zs.append(m.logits(h))
    return (m.logits(h) if endpoint_only else torch.stack(zs)),rows

@torch.no_grad()
def met(m,d,arm,early=False):
    kind,a,ctx=arm;st=time.process_time();z,_=rollout(m,d,kind,a,ctx,start=0 if early else T);elapsed=time.process_time()-st;r=summary(z,d)
    for f,name in enumerate(FAMILIES):
        q=(z[...,:N].argmax(-1)==d[2].T)&((d[4]==0)[None]|(z[...,N:].argmax(-1)==d[3].T));o=q[:,d[4]==f];r[name].update(d15=float(o[15].float().mean()),late15=float(o[5:16].float().mean()),survival15=float(o[5:16].all(0).float().mean()))
    return dict(families=r,cpu_s=elapsed)
def score(r):return sum(sum(r['families'][f][k] for k in ('d15','late15','survival15')) for f in FAMILIES)/6

def serial(a):return None if a is None else [x.detach().tolist() for x in a] if isinstance(a,tuple) else a.detach().tolist()
@torch.no_grad()
def ridge(m,d,anchor,kind,ctx,lam,shuf,seed):
    _,rows=rollout(m,d,kind,ctx=ctx,depth=8,collect=True);x,b,aa,ss,f,u=(torch.cat([r[i] for r in rows]) for i in range(6));gen=torch.Generator().manual_seed(seed)
    if shuf:
        for k in (0,1):
            i=torch.where(f==k)[0];p=i[torch.randperm(len(i),generator=gen)];aa[i]=aa[p].clone();ss[i]=ss[p].clone()
    target=torch.cat([anchor[0][f,aa],anchor[1][f,ss]],1)-b
    # stack output irrelevant on pointer episodes; equal weight on the two heads for stack
    w=torch.cat([torch.ones(len(f),N)/N,(f[:,None]==1).float().expand(-1,K)/K],1).sqrt();x=(x*w[...,None]).flatten(0,1).double();y=(target*w).flatten().double();I=torch.eye(x.shape[-1],dtype=x.dtype);a0=I[:,0];a=torch.linalg.solve(x.T@x/len(x)+lam*I,x.T@y/len(x)+lam*a0).float().clamp(-3,3)
    return a

def lossfn(z,d,begin=5):
    aa=d[2][:,begin:9].T;ss=d[3][:,begin:9].T;k=d[4]==1
    return F.cross_entropy(z[begin:,...,:N].flatten(0,1),aa.flatten())+F.cross_entropy(z[begin:,k,N:].flatten(0,1),ss[:,k].flatten())

def posttrain(m,ca,va,kind,seed,steps=128):
    start=time.process_time();core=copy.deepcopy(m) if kind=='extra' else m
    if kind=='extra':
        for p in core.parameters():p.requires_grad_(True)
        a=None;params=list(core.parameters());lr=.001;actual='plain'
    elif kind=='signed':a=nn.Parameter(torch.tensor([1.,0.,0.,0.]));params=[a];lr=.015;actual=kind
    elif kind=='structural':a=nn.Parameter(torch.tensor([[3.,-3.,-3.,-3.]]*4));params=[a];lr=.06;actual=kind
    elif kind=='content':a=(nn.Parameter(torch.tensor([[3.,-3.,-3.,-3.]]*4)),nn.Parameter(torch.zeros(2*D)));params=list(a);lr=.06;actual=kind
    else:raise ValueError(kind)
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=0.);gen=torch.Generator().manual_seed(seed);base=met(m,va,('plain',None,None));best=score(base);best_step=0;best_a=None;best_core=None;hist=[{'step':0,'score':best,'met':base}]
    for j in range(steps):
        # Balanced batches, paired across all posttraining arms.
        ix=torch.cat([torch.where(ca[4]==f)[0][torch.randint(int((ca[4]==f).sum()),(24,),generator=gen)] for f in (0,1)]);d=sub(ca,ix)
        z,_=rollout(core,d,actual,a,depth=8);loss=lossfn(z,d,1 if kind=='extra' else 5);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,1.);opt.step()
        if kind=='signed':
            with torch.no_grad():a.clamp_(-3,3)
        if (j+1)%32==0 or j+1==steps:
            v=met(core,va,(actual,a,None));s=score(v);hist.append({'step':j+1,'score':s,'met':v})
            # Extra core has to preserve trained-depth competence within one pp.
            qualified=all(v['families'][f]['depth'][4]>=base['families'][f]['depth'][4]-.01 for f in FAMILIES)
            if s>best and qualified:
                best=s;best_step=j+1;best_a=None if a is None else tuple(x.detach().clone() for x in a) if isinstance(a,tuple) else a.detach().clone();best_core=copy.deepcopy(core) if kind=='extra' else None
    chosen_core=best_core if best_core is not None else m;arm=(actual,best_a,None) if best_step else ('plain',None,None)
    return chosen_core,arm,dict(step=best_step,score=best,hist=hist,coeff=serial(best_a),fit_cpu_s=time.process_time()-start)

@torch.no_grad()
def timed(m,d,arm,budget=.05):
    st=time.process_time();n=correct=i=0;bs=64
    while time.process_time()-st<budget:
        idx=(torch.arange(bs)+i*bs)%len(d[0]);x=sub(d,idx);z,_=rollout(m,x,*arm,depth=15,endpoint_only=True);c=int(((z[:,:N].argmax(-1)==x[2][:,15])&((x[4]==0)|(z[:,N:].argmax(-1)==x[3][:,15]))).sum())
        if time.process_time()-st>budget:break
        n+=bs;correct+=c;i+=1
    return dict(maps=n,correct=correct,budget=budget)

def run(roots,steps,poststeps,out,base,start):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);records=json.loads(out.read_text())['records'] if start else [];assert len(records)==start
    for root in range(start,roots):
        seed=base+10000*root;tr,ca,va,te=data(seed);m,ts=train(seed+1,tr,steps)
        for p in m.parameters():p.requires_grad_(False)
        st=time.process_time();anc=anchors(m,tr);ctx=pca(m,tr);g=torch.Generator().manual_seed(seed+3);basis=torch.linalg.qr(torch.randn(2*D,3,generator=g)).Q;basev=met(m,va,('plain',None,None));arms={'plain':(m,('plain',None,None)),'stop':(m,('stop',None,None))};fits={}
        for name,kind,c,sh in [('native','native',None,False),('random','random',basis,False),('scalar','scalar',None,False),('shuffled','native',None,True),('compact','compact',ctx,False)]:
            cs=[(l,ridge(m,ca,anc,kind,c,l,sh,seed+4)) for l in (.001,.03,.3,3.)];vs=[met(m,va,(kind,a,c)) for l,a in cs];i=max(range(4),key=lambda i:score(vs[i]));use=score(vs[i])>score(basev);arms[name]=(m,(kind,cs[i][1],c) if use else ('plain',None,None));fits[name]={'chosen':i if use else None,'candidates':[{'lambda':l,'a':a.tolist(),'validation':v} for (l,a),v in zip(cs,vs)]}
        grid=(0.,.5,.75,1.,1.25,1.5,2.);vs=[met(m,va,('scalar',torch.tensor([a]),None)) for a in grid];i=max(range(len(grid)),key=lambda i:(score(vs[i]),-abs(grid[i]-1)));arms['fixed']=(m,('scalar',torch.tensor([grid[i]]),None) if grid[i]!=1 else ('plain',None,None));fits['fixed']={'chosen':grid[i],'grid':vs}
        # Empirical rank of native per-example displacement dictionary on baseline trajectory.
        _,rr=rollout(m,ca,'native',depth=8,collect=True);u=torch.cat([r[-1] for r in rr]).reshape(-1,2*D,4);sv=torch.linalg.svdvals(u);rank=(sv>sv[:,0,None]*1e-5).sum(-1);rank_hist=torch.bincount(rank,minlength=5).tolist()
        ridge_s=time.process_time()-st;post={}
        for kind in ('signed','structural','content','extra'):
            c,arm,r=posttrain(m,ca,va,kind,seed+6,poststeps);arms[kind]=(c,arm);post[kind]=r
        result={k:met(c,te,a) for k,(c,a) in arms.items()};early={k:met(c,te,a,True) for k,(c,a) in arms.items() if k in ('plain','native','compact','signed','structural','content','extra')};rng=np.random.default_rng(seed+7);names=('plain','native','compact','fixed','signed','structural','content','extra');times=[]
        for _ in range(3):
            order=rng.permutation(names).tolist();times.append({'order':order,'arms':{k:timed(arms[k][0],te,arms[k][1]) for k in order}})
        rec=dict(root=root,seed=seed,train_cpu_s=ts,ridge_cpu_s=ridge_s,qualification=basev,fits=fits,post=post,rank_hist=rank_hist,result=result,early=early,timed=times);records.append(rec);payload=dict(protocol='lres09-v1',roots=len(records),steps=steps,poststeps=poststeps,torch=str(torch.__version__),records=records);tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n');tmp.replace(out)
        print(root,round(ts,2),[(f,round(basev['families'][f]['depth'][4],3)) for f in FAMILIES],[(k,*[round(v['families'][f]['d15'],3) for f in FAMILIES]) for k,v in result.items()],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--roots',type=int,default=8);p.add_argument('--steps',type=int,default=1600);p.add_argument('--poststeps',type=int,default=128);p.add_argument('--base',type=int,default=3200000);p.add_argument('--start',type=int,default=0);p.add_argument('--out',type=Path,default=Path('fixed_receipts.json'));a=p.parse_args();run(a.roots,a.steps,a.poststeps,a.out,a.base,a.start)
