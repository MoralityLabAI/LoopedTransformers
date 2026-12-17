"""Nested evaluation-root budget study at matched static checkpoint trajectories."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call

from discover import FAMILIES,H,LR,EPS,Q,NAMES,audit_roots,gen,selectors,tensors
from horizon import rollout
from pointer import N,Pointer,losses,make

BUDGETS=(12,24,48)
MAX=max(BUDGETS)


def root_values(model,p,groups):
    result={}
    for depth,items in groups.items():
        g,s,y=tuple(torch.cat([v[i] for _,v in items]) for i in range(3))
        logits=functional_call(model,p,(g,s,depth))[:,-1]
        true=logits.gather(1,y[:,None]).squeeze(1)
        other=logits.masked_fill(torch.nn.functional.one_hot(y,N).bool(),-torch.inf)
        margins=true-other.logsumexp(1);offset=0
        for key,v in items:
            n=len(v[0]);m=margins[offset:offset+n].reshape(3,-1);offset+=n
            result[key]=(-torch.nn.functional.softplus(-m[0]),-.25*torch.logsumexp(-m[:2]/.25,dim=0))
        assert offset==len(g)
    return result


def derivatives(model,p,batch,base,future):
    u=torch.full((4,),.25,dtype=torch.double);cols=[]
    for v in torch.tensor(Q).T:
        states=[rollout(model,p,batch,u+sign*EPS*v,LR,False) for sign in (-1,1)]
        values=[]
        with torch.no_grad():
            for st in states:
                b=root_values(model,st[0],base);f=root_values(model,st[-1],future)
                values.append([[*b[s],*[f[(s,i)][1] for i in range(13)]] for s in range(3)])
        cols.append([[((values[1][s][i]-values[0][s][i])/(2*EPS)).numpy() for i in range(15)] for s in range(3)])
    return [[np.stack([c[s][i] for c in cols],axis=1) for i in range(15)] for s in range(3)]


def stats(rows,budget):
    # A/B nested prefixes, C held at full size for every comparison.
    a=np.array([[x[:(2*budget if i<2 else 3*budget if i==14 else budget)].mean(0) if s<2 else x.mean(0) for i,x in enumerate(split)] for s,split in enumerate(rows)])
    pred,metrics,ranking=selectors(a,0)
    c=a[2,14]
    for k,m in metrics.items():
        m['squared_error']=float(np.sum((pred[k]-c)**2))
    noise=[]
    for s in (0,1,2):
        target=rows[s][14][:(3*budget if s<2 else 3*MAX)]
        se=float(np.sqrt(target.var(axis=0,ddof=1).sum()/len(target)))
        norm=float(np.linalg.norm(target.mean(0)))
        noise.append(dict(norm=norm,root_mean_se=se,snr=norm/max(se,1e-12)))
    # Use every random candidate once, averaged exactly, not one lucky draw.
    random_errors=[]
    for j in range(12):
        p,m,_=selectors(a,j)
        random_errors.append(float(np.sum((p['random']-c)**2)))
    return dict(metrics=metrics,ranking=ranking,target_norm=float(np.linalg.norm(c)),target_noise=noise,
                random_mean_squared_error=float(np.mean(random_errors)),rows=a.tolist())


def run(seed,blocks):
    torch.set_num_threads(1);torch.manual_seed(seed);rng=torch.Generator().manual_seed(seed+1);prng=random.Random(seed+1700);seen=set();base={4:[]};future={};allrows=[]
    for s in range(3):
        br=gen(rng,prng,2*MAX,seen,0,4);base[4].append((s,tensors(br)));allrows.extend(br)
        for i,(k,d) in enumerate(FAMILIES+[(0,12)]):
            rows=gen(rng,prng,MAX if i<12 else 3*MAX,seen,k,d,long=i==12)
            future.setdefault(d,[]).append(((s,i),tensors(rows)));allrows.extend(rows)
    verified=audit_roots(allrows)
    model=Pointer();opt=torch.optim.Adam(model.parameters(),lr=.012)
    for i in range(50):
        data=make(rng,32,i%4,seen,4);opt.zero_grad(set_to_none=True);losses(model,data).mean().backward();opt.step()
    model=model.double();p={k:v.detach().clone().requires_grad_() for k,v in model.named_parameters()};u=torch.full((4,),.25,dtype=torch.double)
    history=[]
    for t in range(blocks):
        batch=[[make(rng,8,j,seen,4) for j in range(4)] for _ in range(H)]
        rows=derivatives(model,p,batch,base,future)
        history.append(dict(block=t,budgets={str(b):stats(rows,b) for b in BUDGETS},per_root_response=[[x.tolist() for x in split] for split in rows]))
        p=rollout(model,p,batch,u,LR,False)[-1]
    return dict(seed=seed,blocks=blocks,history=history,verified_eval_graphs=verified,manifest=allrows,evidence='PUBLIC_DEVELOPMENT_ONLY',unit='seed; nested checkpoints and nested root budgets')


def summarize(runs):
    out={}
    for b in BUDGETS:
        h=[x['budgets'][str(b)] for r in runs for x in r['history']];den=sum(x['target_norm']**2 for x in h)
        out[str(b)]={'checkpoints':len(h),'pooled_relative_rmse':{k:float(np.sqrt(sum(x['metrics'][k]['squared_error'] for x in h)/den)) for k in h[0]['metrics'] if k!='random'},'mean_cosine':{k:float(np.mean([x['metrics'][k]['cosine'] for x in h])) for k in h[0]['metrics']},'mean_target_snr':[float(np.mean([x['target_noise'][s]['snr'] for x in h])) for s in range(3)]}
        out[str(b)]['pooled_relative_rmse']['random']=float(np.sqrt(sum(x['random_mean_squared_error'] for x in h)/den))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=[101,102,103,104]);p.add_argument('--blocks',type=int,default=5);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(set(a.seeds))==len(a.seeds)<=8 or not 1<=a.blocks<=10:p.error('bounded distinct seeds, fresh path')
    t=time.monotonic();runs=[]
    for seed in a.seeds:
        r=run(seed,a.blocks);runs.append(r);print(json.dumps(summarize([r])),flush=True)
    with a.out.open('x') as f:json.dump(dict(runs=runs,summary=summarize(runs),elapsed_seconds=time.monotonic()-t,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),f,allow_nan=False)
