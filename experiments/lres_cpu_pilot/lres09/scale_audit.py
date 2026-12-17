"""LRES09B independent roots: isolate scale, current block and history directions.
Configuration frozen before running new roots; post-hoc hypothesis relative to LRES09.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from campaign import data,train,anchors,rollout,met,score,dictionary,sub,N,K,D,T,M,FAMILIES

@torch.no_grad()
def fit_subset(m,d,anc,cols,lam,shuf,seed):
    _,rr=rollout(m,d,'native',depth=8,collect=True);x,b,aa,ss,f,u=(torch.cat([r[i] for r in rr]) for i in range(6));gen=torch.Generator().manual_seed(seed)
    if shuf:
        for k in (0,1):
            i=torch.where(f==k)[0];p=i[torch.randperm(len(i),generator=gen)];aa[i]=aa[p].clone();ss[i]=ss[p].clone()
    target=torch.cat([anc[0][f,aa],anc[1][f,ss]],1)-b
    w=torch.cat([torch.ones(len(f),N)/N,(f[:,None]==1).float().expand(-1,K)/K],1).sqrt();x=(x[...,cols]*w[...,None]).flatten(0,1).double();y=(target*w).flatten().double();I=torch.eye(len(cols),dtype=x.dtype);a0=I[:,0];a=torch.linalg.solve(x.T@x/len(x)+lam*I,x.T@y/len(x)+lam*a0).float().clamp(-3,3);full=torch.zeros(4);full[cols]=a;return full

@torch.no_grad()
def probe(m,d,a):
    h=m.init(d);p=m.prep(d);pg=h;norms=[];attn=[];ranks=[];correct=[]
    for j in range(1,M+1):
        key,v,fam=p;q0=m.q(m.n1(h[:,0]));logits=(q0[:,None]*key).sum(-1)/(D**.5);prob=logits.softmax(-1);addr=d[2][:,j-1];val=prob.gather(1,addr[:,None]).squeeze(1);norms.append(h.norm(dim=-1).mean(1));attn.append(val);ranks.append(prob.argmax(-1)==addr);g,q=m.core(h,p);new=q
        if j>T and a is not None:new=(1-a[0]-a[1]-a[2]+a[3])*h+a[0]*q+a[1]*g+a[2]*pg
        pg,h=g,new;correct.append((m.read_a(h[:,0]).argmax(-1)==d[2][:,j])&((d[4]==0)|(m.read_z(h[:,1]).argmax(-1)==d[3][:,j])))
    result={}
    for f,name in enumerate(FAMILIES):
        k=d[4]==f;result[name]={'norm':torch.stack(norms)[:,k].mean(1).tolist(),'oracle_address_attention':torch.stack(attn)[:,k].mean(1).tolist(),'top_key_accuracy':torch.stack(ranks)[:,k].float().mean(1).tolist(),'accuracy':torch.stack(correct)[:,k].float().mean(1).tolist()}
    return result

def run(roots,steps,out,start):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);records=json.loads(out.read_text())['records'] if start else [];assert len(records)==start
    for root in range(start,roots):
        seed=3400000+root*10000;tr,ca,va,te=data(seed);m,ts=train(seed+1,tr,steps);base=met(m,va,('plain',None,None));anc=anchors(m,tr);st=time.process_time();arms={'plain':None};fits={}
        # q rescale only: a=[beta,0,0,beta-1] implies beta*q.
        betas=(.25,.35,.45,.55,.65,.75,.85,.95,1.,1.1,1.25);cand=[torch.tensor([b,0.,0.,b-1]) for b in betas];vs=[met(m,va,('native',a,None)) for a in cand];i=max(range(len(vs)),key=lambda j:(score(vs[j]),-abs(betas[j]-1)));arms['rescale']=cand[i] if score(vs[i])>score(base) else None;fits['rescale']={'beta':betas[i],'validation':vs}
        for name,cols,shuffle in [('scale_update',[0,3],False),('current',[0,1,3],False),('native',[0,1,2,3],False),('shuffled',[0,1,2,3],True)]:
            cs=[fit_subset(m,ca,anc,cols,l,shuffle,seed+4) for l in (.001,.03,.3,3.)];v=[met(m,va,('native',a,None)) for a in cs];i=max(range(4),key=lambda j:score(v[j]));arms[name]=cs[i] if score(v[i])>score(base) else None;fits[name]={'chosen':i if arms[name] is not None else None,'validation':v,'coeff':[a.tolist() for a in cs]}
        fc=time.process_time()-st;res={k:met(m,te,('native',a,None) if a is not None else ('plain',None,None)) for k,a in arms.items()};probes={k:probe(m,te,a) for k,a in arms.items()};rec=dict(root=root,seed=seed,train_cpu_s=ts,fit_cpu_s=fc,qualification=base,fits=fits,result=res,probe=probes,coeff={k:a.tolist() if a is not None else None for k,a in arms.items()});records.append(rec);p=dict(protocol='lres09b-scale-audit-v1',roots=len(records),steps=steps,records=records);tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(p,indent=2,allow_nan=False)+'\n');tmp.replace(out);print(root,[(k,*[round(v['families'][f]['d15'],3) for f in FAMILIES]) for k,v in res.items()],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--roots',type=int,default=4);p.add_argument('--steps',type=int,default=1600);p.add_argument('--start',type=int,default=0);p.add_argument('--out',type=Path,default=Path('scale_receipts.json'));a=p.parse_args();run(a.roots,a.steps,a.out,a.start)
