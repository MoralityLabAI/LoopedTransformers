"""LRES-10: direct scaling, delta damping and norm caps on LRES09 proxy."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from fixed_prompt import data,train,sub,FAMILIES,N,T,M
GRIDS={'scale':(.55,.65,.75,.85,.95,1.,1.1),'damp':(.25,.5,.75,1.,1.25,1.5,2.),'norm_cap':(.75,1.,1.25,1.5,2.,3.,4.)}
@torch.no_grad()
def rollout(m,d,kind='plain',v=1.,cap=None,start=T,depth=M,endpoint_only=False):
    h=m.init(d);p=m.prep(d);hist=[] if endpoint_only else [m.logits(h)]
    for j in range(1,depth+1):
        _,q=m.core(h,p)
        if j>start:
            if kind=='scale':q=q*v
            elif kind=='damp':q=h+v*(q-h)
            elif kind=='norm_cap':q=q*torch.clamp(v*cap/q.norm(dim=-1,keepdim=True).clamp_min(1e-9),max=1.)
        h=q
        if not endpoint_only:hist.append(m.logits(h))
    return m.logits(h) if endpoint_only else torch.stack(hist)
@torch.no_grad()
def metrics(m,d,kind='plain',v=1.,cap=None,start=T):
    z=rollout(m,d,kind,v,cap,start);ok=(z[...,:N].argmax(-1)==d[2].T)&((d[4]==0)[None]|(z[...,N:].argmax(-1)==d[3].T));out={}
    for f,name in enumerate(FAMILIES):
        o=ok[:,d[4]==f];out[name]=dict(d4=float(o[4].float().mean()),d15=float(o[15].float().mean()),late=float(o[5:16].float().mean()),survival=float(o[5:16].all(0).float().mean()),d16=float(o[16].float().mean()))
    return out

def score(m):return sum(m[f][x] for f in FAMILIES for x in ('d15','late','survival'))/6
@torch.no_grad()
def train_cap(m,d):
    h=m.init(d);p=m.prep(d)
    for _ in range(T):_,h=m.core(h,p)
    return h.norm(dim=-1,keepdim=True).median(dim=0,keepdim=True).values
@torch.no_grad()
def timed(m,d,kind,v,cap,budget=.05):
    st=time.process_time();n=correct=i=0;bs=64
    while time.process_time()-st<budget:
        ids=(torch.arange(bs)+i*bs)%len(d[0]);x=sub(d,ids);z=rollout(m,x,kind,v,cap,depth=15,endpoint_only=True);c=int(((z[:,:N].argmax(-1)==x[2][:,15])&((x[4]==0)|(z[:,N:].argmax(-1)==x[3][:,15]))).sum())
        if time.process_time()-st>budget:break
        n+=bs;correct+=c;i+=1
    return dict(n=n,correct=correct,budget=budget)

def run(out,roots,steps,start):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);records=json.loads(out.read_text())['records'] if start else [];assert len(records)==start
    for root in range(start,roots):
        seed=3600000+10000*root;tr,ca,va,te=data(seed);m,ts=train(seed+1,tr,steps);cap=train_cap(m,tr);base=metrics(m,va);grid={};arms={'plain':1.};st=time.process_time()
        for k,values in GRIDS.items():
            vals=[metrics(m,va,k,v,cap) for v in values];i=max(range(len(vals)),key=lambda i:(score(vals[i]),-abs(values[i]-1)))
            arms[k]=values[i] if score(vals[i])>score(base) else None;grid[k]=dict(values=values,metrics=vals)
        fit_s=time.process_time()-st;get=lambda k:(k,arms[k],cap) if arms[k] is not None else ('plain',1.,cap)
        res={k:metrics(m,te,*get(k)) for k in arms};early={k:metrics(m,te,*get(k),start=0) for k in arms};rng=np.random.default_rng(seed+3);times=[]
        for _ in range(3):
            order=rng.permutation(list(arms)).tolist();times.append(dict(order=order,arms={k:timed(m,te,*get(k)) for k in order}))
        records.append(dict(root=root,seed=seed,train_cpu_s=ts,fit_cpu_s=fit_s,cap=cap.tolist(),qualification=base,selected=arms,grid=grid,test=res,early=early,timed=times));tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(dict(protocol='lres10-proxy-v1',roots=len(records),steps=steps,records=records),indent=2,allow_nan=False)+'\n');tmp.replace(out);print(root,arms,[(k,round(res[k]['pointer']['d15'],3),round(res[k]['stack']['d15'],3),round(early[k]['stack']['d4'],3)) for k in arms],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--roots',type=int,default=4);p.add_argument('--steps',type=int,default=1600);p.add_argument('--start',type=int,default=0);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.out,a.roots,a.steps,a.start)
