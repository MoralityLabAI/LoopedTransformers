"""LRES-06: group-robust trajectory calibration on graph-state proxies."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from trajectory import make_splits,train,weights,sub,teacher,fit,feats,design,damaged,project,push,onehot,N,T,MAX,GRID
GROUPS=('random','range_shift','corner')
TEST=(*GROUPS,'nominal','phase_shift','persistent_corner')
R=8

def mixture(data,group,seed):
    if group not in ('corner','persistent_corner'):return weights(data,group,seed)
    g=torch.Generator().manual_seed(seed);n=len(data[0]);shape=(MAX-T,n) if group=='corner' else (1,n)
    k=torch.randint(3,shape,generator=g).expand(MAX-T,n)
    a=.02+.12*torch.rand(MAX-T,n,3,generator=g)
    a=a.scatter(-1,k[...,None],.70+.30*torch.rand(MAX-T,n,1,generator=g))
    return (a/a.sum(-1,keepdim=True))[...,1:]

def step(model,h,e,p,w,t,kind,a,mix):
    if kind=='symbolic':return push(h,e)
    q=damaged(model,h,e,p,w,t)
    if t<=T or kind=='damaged':return q
    if kind=='fixed':return project(h+a*(q-h),h)
    if kind=='stop':return h
    if kind=='novel_top':return onehot(q.masked_fill(h.argmax(-1,keepdim=True)==torch.arange(N),-1).argmax(-1))
    d=design(h,q,e,kind,mix,None)
    v=d@a if a.ndim==1 else (d*(feats(h,q)@a).clamp(-4,4)[:,None,:]).sum(-1)
    return project(h+v,h)

def rollout(model,data,w,kind,a,mix=None,inject=None):
    e,y,_=data;p=h=onehot(y[:,0]);out=[h]
    for t in range(1,MAX+1):
        h=step(model,h,e,p,w,t,kind,a,mix)
        if inject is not None and t==8:h=inject
        out.append(h)
    return torch.stack(out)

@torch.no_grad()
def metrics(model,data,w,kind,a,mix=None):
    st=time.process_time();h=rollout(model,data,w,kind,a,mix);elapsed=time.process_time()-st
    y=data[1].T;target=onehot(y);ok=h.argmax(-1)==y;brier=(h-target).square().sum(-1)
    u=h[T+1:]-h[T:-1];d=target[T+1:]-h[T:-1]
    cos=(u*d).sum(-1)/(u.norm(dim=-1)*d.norm(dim=-1)).clamp_min(1e-10)
    return dict(late=float(ok[T+1:].float().mean()),endpoint=float(ok[-1].float().mean()),survival=float(ok[T+1:].all(0).float().mean()),brier=float(brier[T+1:].mean()),endpoint_brier=float(brier[-1].mean()),alignment=float(cos.mean()),cpu_s=elapsed,depth=[float(z.float().mean()) for z in ok])

def group_key(ms):
    scores=[.4*m['late']+.4*m['endpoint']+.2*m['survival'] for m in ms.values()]
    return (min(scores),sum(scores)/len(scores),-sum(m['brier']+m['endpoint_brier'] for m in ms.values()))

def val(model,data,ws,kind,a,mix=None):return {s:metrics(model,data,w,kind,a,mix) for s,w in ws.items()}

def optimize(model,ca,ws,va,vws,kind,adaptive,obj,mix,seed,steps,init=None):
    a=torch.zeros(4,R) if adaptive else torch.zeros(R)
    if adaptive:a[0,0]=1.
    else:a[0]=1.
    if init is not None:
        if adaptive:a[0]=init
        else:a=init.clone()
    a=torch.nn.Parameter(a);opt=torch.optim.Adam([a],lr=.035);g=torch.Generator().manual_seed(seed)
    best=a.detach().clone();bv=val(model,va,vws,kind,best,mix);hist=[]
    for j in range(steps):
        losses=[]
        for s,w in ws.items():
            ids=torch.randint(len(ca[0]),(24,),generator=g);d=sub(ca,ids);h=rollout(model,d,w[:,ids],kind,a,mix)
            b=(h[T+1:]-onehot(d[1].T[T+1:])).square().sum(-1)
            losses.append(.35*b.mean(0)+.45*b[-1]+.20*b.max(0).values)
        losses=torch.stack(losses)
        if obj=='uniform':loss=losses.mean()
        elif obj=='worst':loss=losses.mean(1).max()
        elif obj=='cvar':loss=losses.flatten().topk(losses.numel()//4).values.mean()
        else:raise ValueError(obj)
        loss=loss+.002*a.square().sum()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_([a],1.);opt.step()
        with torch.no_grad():a.clamp_(-4,4)
        if (j+1)%6==0 or j+1==steps:
            v=val(model,va,vws,kind,a.detach(),mix);hist.append(dict(step=j+1,validation=v))
            if group_key(v)>group_key(bv):best=a.detach().clone();bv=v
    return best,bv,hist

def amplification(model,data,w,kind,a,mix,seed):
    data=sub(data,torch.arange(24));w=w[:,:24];e,y,_=data;p=onehot(y[:,0])
    with torch.no_grad():h=rollout(model,data,w,kind,a,mix)
    g=torch.Generator().manual_seed(seed);vals=[];sec=[]
    for t in (5,8,12,16):
        old=h[t-1].detach();v=onehot(torch.randint(N,(len(e),),generator=g))-old;norm=v.norm(dim=-1).clamp_min(1e-8)
        f=lambda x:step(model,x,e,p,w,t,kind,a,mix)
        _,j=torch.autograd.functional.jvp(f,old,v)
        with torch.no_grad():s=(f(old+.001*v)-f(old))/.001
        valid=v.norm(dim=-1)>1e-6
        vals.extend((j.norm(dim=-1)/norm)[valid].tolist());sec.extend((s.norm(dim=-1)/norm)[valid].tolist())
    return dict(n=len(vals),jvp_median=float(np.median(vals)),jvp_p95=float(np.quantile(vals,.95)),secant_median=float(np.median(sec)),secant_p95=float(np.quantile(sec,.95)))

@torch.no_grad()
def recovery(model,data,w,kind,a,mix,seed):
    y=data[1].T;g=torch.Generator().manual_seed(seed);wrong=(y[8]+torch.randint(1,N,(len(y[8]),),generator=g))%N
    h=rollout(model,data,w,kind,a,mix,onehot(wrong));ok=h.argmax(-1)==y;after=ok[9:];hit=after.any(0);first=torch.where(hit,after.int().argmax(0)+1,9)
    return dict(hit=float(hit.float().mean()),censored_mean_passes=float(first.float().mean()),endpoint=float(ok[-1].float().mean()),survival_after_injection=float(after.all(0).float().mean()))

@torch.no_grad()
def timed(model,data,w,kind,a,mix,budget=.04):
    # Cyclic 64-map batches measure throughput, not independent accuracy.
    bs=64;n=len(data[0]);count=correct=0;start=time.process_time();i=0
    while time.process_time()-start<budget:
        ids=(torch.arange(bs)+i*bs)%n;d=sub(data,ids);h=rollout(model,d,w[:,ids],kind,a,mix)
        c=int((h[-1].argmax(-1)==d[1][:,-1]).sum())
        if time.process_time()-start>budget:break
        count+=bs;correct+=c;i+=1
    return dict(budget_cpu_s=budget,completed_maps=count,correct_endpoints=correct,elapsed_cpu_s=time.process_time()-start)

def run(roots,steps,opt_steps,out,start_root=0):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);records=json.loads(out.read_text())['records'] if start_root else []
    assert len(records)==start_root
    for root in range(start_root,roots):
        seed=1100000+10000*root;tr,ca,te=make_splits(seed);model,ts=train(seed+1,tr,steps)
        for p in model.parameters():p.requires_grad_(False)
        g=torch.Generator().manual_seed(seed+2);mix=torch.linalg.qr(torch.randn(15,15,generator=g)).Q
        i=torch.randperm(len(ca[0]),generator=g);ca,va=sub(ca,i[:256]),sub(ca,i[256:]);ws={s:mixture(ca,s,seed+3+z) for z,s in enumerate(GROUPS)};vws={s:mixture(va,s,seed+30+z) for z,s in enumerate(GROUPS)}
        start=time.process_time();grid={a:val(model,va,vws,'fixed',a) for a in GRID};fixed=max(grid,key=lambda a:group_key(grid[a]));arms={a:(a,None,None) for a in ('damaged','stop','novel_top','symbolic')};arms['fixed']=('fixed',fixed,None)
        x,y=zip(*(teacher(model,ca,w,'transport') for w in ws.values()));a=fit(torch.cat(x),torch.cat(y));arms['teacher']=('transport',a,None)
        hist={};vs={}
        for name,kind,adaptive,obj,m in [('uniform','transport',True,'uniform',None),('worst','transport',True,'worst',None),('cvar','transport',True,'cvar',None),('static_worst','transport',False,'worst',None),('random_worst','random_transport',True,'worst',mix)]:
            a,v,h=optimize(model,ca,ws,va,vws,kind,adaptive,obj,m,seed+4,opt_steps);arms[name]=(kind,a,m);hist[name]=h;vs[name]=v
        chosen=max(('uniform','worst','cvar','static_worst'),key=lambda a:group_key(vs[a]));arms['selected']=arms[chosen];fc=time.process_time()-start
        result={};probes={};rec={};timings={}
        for z,s in enumerate(TEST):
            w=mixture(te,s,seed+70+z);result[s]={a:metrics(model,te,w,*v) for a,v in arms.items()}
            if s in ('random','range_shift','persistent_corner'):
                keys=('damaged','fixed','teacher','uniform','worst','cvar','static_worst','random_worst','selected','symbolic')
                probes[s]={a:amplification(model,te,w,*arms[a],seed+200) for a in keys}
                rec[s]={a:recovery(model,te,w,*arms[a],seed+201) for a in keys}
                timings[s]={a:timed(model,te,w,*arms[a]) for a in ('damaged','fixed','selected','symbolic')}
        records.append(dict(root=root,seed=seed,train_cpu_s=ts,fit_cpu_s=fc,fixed=fixed,chosen=chosen,coeff={a:v[1].tolist() if isinstance(v[1],torch.Tensor) else v[1] for a,v in arms.items()},validation=vs,history=hist,test=result,probes=probes,recovery=rec,timed=timings))
        payload=dict(protocol='lres06-v1',roots=len(records),steps=steps,opt_steps=opt_steps,torch=str(torch.__version__),records=records)
        tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n');tmp.replace(out)
        print(root,chosen,[(s,round(result[s]['selected']['late'],3),round(result[s]['selected']['endpoint'],3),round(result[s]['selected']['survival'],3)) for s in TEST],flush=True)
    return payload

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--roots',type=int,default=8);p.add_argument('--steps',type=int,default=160);p.add_argument('--opt-steps',type=int,default=12);p.add_argument('--start-root',type=int,default=0);p.add_argument('--out',type=Path,default=Path('robust_control_receipts.json'));a=p.parse_args();run(a.roots,a.steps,a.opt_steps,a.out,a.start_root)
