"""LRES-04: low-dimensional displacement fitting on frozen graph-state proxies.
Primary dictionary reads only the damaged proposal, current state and graph.
No clean proposal or target is provided to the repair at inference.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from progress import make_splits, train, onehot, N, T, MAX, FAMILIES
from overrelax import GRID, FAULTS

RANKS = (1, 2, 4, 8, 16)
DEPTHS = (4, 5, 8, 12, 16)
PROFILE = torch.tensor(FAULTS['mixed_direction'], dtype=torch.float32)

def push(x, edges):
    return torch.zeros_like(x).scatter_add(1, edges, x)

def pull(x, edges):
    # Divide shared destination mass across incoming edges (adjoint with
    # indegree normalization). Zero-indegree mass is discarded then normalized.
    deg = push(torch.ones_like(x), edges)
    z = (x / deg.clamp_min(1)).gather(1, edges)
    s = z.sum(-1, keepdim=True)
    return torch.where(s > 1e-12, z/s.clamp_min(1e-12), x)

def project(z, fallback):
    z = z.clamp_min(0)
    s = z.sum(-1, keepdim=True)
    return torch.where(s > 1e-12, z/s.clamp_min(1e-12), fallback)

def profiles(data, scenario, seed):
    n=len(data[0]); nominal=PROFILE.repeat(3,1)[:,None,:].expand(-1,n,-1).clone()
    if scenario=='nominal': return nominal
    if scenario=='phase_shift': return PROFILE.roll(1,0).repeat(3,1)[:,None,:].expand(-1,n,-1).clone()
    if scenario=='unseen_mixture':
        g=torch.Generator().manual_seed(seed)
        # Independently varying three-way weights; no phase signal or label dependence.
        w=.15+.55*torch.rand(MAX-T,n,3,generator=g)
        w=w/w.sum(-1,keepdim=True)
        return w[...,1:]
    raise ValueError(scenario)

def damaged(model,h,edges,p,weights,t):
    q=model(h,edges,p)
    if t<=T: return q
    a,b=weights[t-T-1].T
    return (1-a-b)[:,None]*q+a[:,None]*h+b[:,None]*push(q,edges)

def dictionary(h,q,edges,kind,rank,mix):
    first=q-h
    if rank==1:return first[...,None]
    if kind=='ranked':
        # Graph-free confidence-order features, excluding the current argmax.
        order=q.masked_fill(h.argmax(-1,keepdim=True)==torch.arange(N),-1).argsort(dim=-1,descending=True,stable=True)
        return torch.cat((first[...,None],onehot(order[:,:rank-1]).transpose(1,2)-h[...,None]),-1)
    if kind=='random_global':
        return torch.cat((first[...,None],mix[:,:rank-1].expand(len(h),-1,-1)),-1)
    if kind not in ('transport','random_transport'):raise ValueError(kind)
    # Ordered graph-transport dictionary. No direct push(h) in this dictionary.
    cols=[first]; f=b=q
    for i in range(1,16):
        if i%2: b=pull(b,edges);cols.append(b-h)
        else: f=push(f,edges);cols.append(f-h)
        if kind=='transport' and len(cols)==rank:break
    x=torch.stack(cols,-1)
    if kind=='random_transport':return torch.cat((x[...,:1],x[...,1:]@mix[:,:rank-1]),-1)
    return x

def fit(design,target,ridge=1e-3):
    x=design.double().flatten(0,1); y=target.double().flatten()
    g=x.T@x/len(design); b=x.T@y/len(design)
    return torch.linalg.solve(g+ridge*torch.eye(g.shape[0],dtype=g.dtype),b).float()

@torch.no_grad()
def calibrate(model,data,weights,seed,mixes):
    edges,y,family=data;p=onehot(y[:,0]); rng=np.random.default_rng(seed); coeff={}
    for t in range(T+1,2*T+1):
        h=onehot(y[:,t-1]);q=damaged(model,h,edges,p,weights,t); target=onehot(y[:,t]); shuf=target.clone()
        for f in range(len(FAMILIES)):
            ix=np.flatnonzero(family.numpy()==f);shuf[ix]=target[rng.permutation(ix)]
        for kind in ('transport','ranked','random_global','random_transport'):
            for r in RANKS:
                if r==1 and kind!='transport':continue
                d=dictionary(h,q,edges,kind,r,mixes.get(kind))
                for suffix,tar in (('',target),('_shuffled',shuf)) if kind=='transport' else (('',target),):
                    key=f'{kind}{r}{suffix}';coeff.setdefault(key,[]).append(fit(d,tar-h))
    return {k:torch.stack(v) for k,v in coeff.items()}

@torch.no_grad()
def evaluate(model,data,weights,arm,coeff,mixes):
    edges,y,family=data; p=h=onehot(y[:,0]); history=[h]; start=time.process_time()
    for t in range(1,MAX+1):
        q=damaged(model,h,edges,p,weights,t)
        if t<=T or arm=='damaged':h=q
        elif arm=='oracle': h=push(h,edges) # separately labelled privileged symbolic control
        elif arm=='novel_top':h=onehot(q.masked_fill(h.argmax(-1,keepdim=True)==torch.arange(N),-1).argmax(-1))
        elif arm=='stop4':pass
        elif arm=='fixed':h=project(h+float(coeff)*(q-h),h)
        else:
            kind,r=arm.removesuffix('_shuffled').rstrip('0123456789'),int(arm.removesuffix('_shuffled').lstrip('abcdefghijklmnopqrstuvwxyz_'))
            d=dictionary(h,q,edges,kind,r,mixes.get(kind)); a=coeff[(t-T-1)%T]
            h=project(h+d@a,h)
        history.append(h)
    elapsed=time.process_time()-start;h=torch.stack(history);ok=h.argmax(-1)==y.T;brier=(h-onehot(y.T)).square().sum(-1)
    return {'late_acc':float(ok[T+1:].float().mean()),'late_brier':float(brier[T+1:].mean()),'depth':{str(d):{'acc':float(ok[d].float().mean()),'brier':float(brier[d].mean())} for d in DEPTHS},'family_late_acc':{f:float(ok[T+1:,family==i].float().mean()) for i,f in enumerate(FAMILIES)},'cpu_s':elapsed,'core_calls':MAX}

def run(roots,steps):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);records=[]
    for root in range(roots):
        seed=410000+10000*root; tr,ca,te=make_splits(seed);model,ts=train(seed+1,tr,steps)
        g=torch.Generator().manual_seed(seed+2)
        z=torch.randn(N,15,generator=g);z-=z.mean(0);global_basis=torch.linalg.qr(z).Q
        transport_mix=torch.linalg.qr(torch.randn(15,15,generator=g)).Q
        mixes={'random_global':global_basis,'random_transport':transport_mix}
        cw=profiles(ca,'nominal',seed+3);coeff=calibrate(model,ca,cw,seed+4,mixes)
        # Choose scalar solely from calibration rollout, tie-break by Brier.
        grid={a:evaluate(model,ca,cw,'fixed',a,mixes) for a in GRID}; best=max(grid,key=lambda a:(grid[a]['late_acc'],-grid[a]['late_brier']))
        base={'damaged':None,'stop4':None,'novel_top':None,'oracle':None,'fixed':best}
        result={}
        for scenario in ('nominal','phase_shift','unseen_mixture'):
            w=profiles(te,scenario,seed+5)
            result[scenario]={arm:evaluate(model,te,w,arm,c,mixes) for arm,c in {**base,**coeff}.items()}
        records.append({'root':root,'seed':seed,'train_cpu_s':ts,'best_fixed_alpha':best,'fixed_grid':grid,'coeff':{k:v.tolist() for k,v in coeff.items()},'test':result})
        print(root,'nominal',*[round(result['nominal'][f'transport{r}']['late_acc'],4) for r in RANKS],'shift',*[round(result['phase_shift'][f'transport{r}']['late_acc'],4) for r in RANKS],flush=True)
    return {'protocol':'lres04-v1','torch':str(torch.__version__),'roots':roots,'steps':steps,'records':records}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--roots',type=int,default=8);p.add_argument('--steps',type=int,default=160);p.add_argument('--out',type=Path,default=Path('directional_receipts.json'));a=p.parse_args()
    a.out.write_text(json.dumps(run(a.roots,a.steps),indent=2,allow_nan=False)+'\n')
