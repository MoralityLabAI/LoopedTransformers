"""SLT-09: frozen decision-regret policy and matched CPU curriculum development."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from amortized import DOSE, EPS, H, Q, U, Pointer, audit, evaluate, make, read, response, rollout, strata, tensors
from symmetry import AGES, BUDGET, K, M, SIZES, choose, flat, orbits

FIT = tuple(range(152, 160))
TEST = tuple(range(160, 168))
BLOCKS, REPS = 4, 256
METHODS = ('mean', 'clip2', 'clip4', 'mom')
ARMS = ('static', 'fresh', 'orbit10', 'robust_fresh', 'frozen', 'gated', 'sham')


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-15)


def estimate(x, method):
    # Shape (..., strata=3, independently drawn underlying roots, tangent=3).
    # Each root already averages its m correlated label responses.
    if method == 'mean':
        return x.mean(axis=(-3,-2))
    if method.startswith('clip'):
        norm=np.linalg.norm(x,axis=-1,keepdims=True)
        cap=float(method[4:])*np.median(norm,axis=-2,keepdims=True)
        return (x*np.minimum(1.,cap/np.maximum(norm,1e-15))).mean(axis=(-3,-2))
    # Coordinate-free geometric median of three stratified group means.
    # Approximate Weiszfeld iterations, with a small denominator floor.
    groups=np.stack([v.mean(axis=(-3,-2)) for v in np.split(x,3,axis=-2)],axis=-2)
    z=groups.mean(-2)
    for _ in range(16):
        d=np.linalg.norm(groups-z[...,None,:],axis=-1,keepdims=True)
        w=1/np.maximum(d,1e-12)
        z=(w*groups).sum(-2)/w.sum(-2)
    return z


def decide(x, method, gate=False):
    if not gate:
        return unit(estimate(x,method))
    # Split underlying roots, never label variants of a root. One third checks
    # a direction estimated from the other two thirds. Mean is the fixed gate
    # estimator (allows all orbit sizes); this is a heuristic, not a confidence bound.
    n=x.shape[-2]; cut=2*n//3
    direction=unit(estimate(x[...,:cut,:],'mean'))
    val=estimate(x[...,cut:,:],'mean')
    return direction*(np.sum(direction*val,axis=-1,keepdims=True)>0)


def score(z,c):
    cosine=np.clip(z@unit(c),-1.,1.)
    active=np.linalg.norm(z,axis=-1)>1e-12
    regret=1-cosine
    return dict(regret=float(regret.mean()),wrong=float(np.mean(active & (cosine<=0))),
                active=float(active.mean()),active_wrong=float(np.sum(active & (cosine<=0))/max(1,np.sum(active))),
                mse_direction=float(np.mean(np.sum((z-unit(c))**2,axis=-1))))


def sample(pool, seed, reps=REPS):
    rng=np.random.default_rng(seed)
    # Shared random permutations/cosets across all candidates; no replacement
    # of root indices inside a decision. Test truth is full finite-pool mean.
    order=rng.random((reps,3,K)).argsort(-1)
    shifts=rng.integers(M,size=(reps,3,K))
    c=pool.mean((0,1,2)); out={}
    for m in SIZES:
        n=BUDGET//m
        ids=order[:,:,:n]; s=np.take_along_axis(shifts,ids,axis=-1)
        labels=(s[...,None]+np.arange(m)*(M//m))%M
        x=pool[np.arange(3)[None,:,None,None],ids[...,None],labels].mean(-2)
        for method in METHODS:
            out[f'{m}:{method}']=score(decide(x,method),c)
        out[f'{m}:gate']=score(decide(x,'mean',True),c)
    return dict(target=c.tolist(), metrics=out)


def mean_metrics(rows):
    return {k:{f:float(np.mean([r['metrics'][k][f] for r in rows])) for f in rows[0]['metrics'][k]} for k in rows[0]['metrics']}


def fit(path):
    raw=path.read_bytes(); receipt=json.loads(raw)
    assert tuple(r['seed'] for r in receipt['runs'])==FIT
    rows=[sample(np.asarray(h['root_responses']),r['seed']*100+h['block']) for r in receipt['runs'] for h in r['atlas']]
    means=mean_metrics(rows)
    active=[k for k in means if not k.endswith(':gate')]
    frozen=min(active,key=lambda k:(means[k]['regret'],k))
    robust=min([k for k in active if k.startswith('1:') and not k.endswith(':mean')],key=lambda k:(means[k]['regret'],k))
    gate=min([k for k in means if k.endswith(':gate')],key=lambda k:(means[k]['regret'],k))
    return dict(schema='slt09.frozen.v1',fit_seeds=list(FIT),test_seeds=list(TEST),source_sha256=hashlib.sha256(raw).hexdigest(),
                primary='frozen vs 1:mean equal-checkpoint normalized directional regret on static finite pools',
                candidates=means,frozen=frozen,robust_fresh=robust,gated=gate,fit_checkpoints=len(rows),
                fit_labeled_roots=len(rows)*3*K*M,fit_resamples=len(rows)*REPS,scope='public development; conditional finite-pool regret, no certified gate')


def selected_policy(arm,policy):
    key={'static':'1:mean','fresh':'1:mean','orbit10':'10:mean','sham':'1:mean',
         'robust_fresh':policy['robust_fresh'],'frozen':policy['frozen'],'gated':policy['gated']}[arm]
    m,method=key.split(':');return int(m),method


def response_eps(model,p,block,groups,eps):
    data=tensors(groups); cols=[]
    for v in torch.tensor(Q).T:
        states=[rollout(model,p,block,U+sign*eps*v) for sign in (-1,1)]
        with torch.no_grad(): lo,hi=[read(model,q,data)[0] for q in states]
        cols.append(((hi-lo)/(2*eps)).numpy())
    return np.stack(cols,1).reshape(3,-1,3)


def run(seed,policy):
    torch.set_num_threads(1);torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(seed+1);prng=random.Random(seed+700);nrng=np.random.default_rng(seed+900);seen=set()
    worlds=[orbits(rng,prng,seen)[0] for _ in range(BLOCKS)]
    readout=strata(rng,prng,seen,48);audit([readout]);age=AGES[(seed-160)%len(AGES)]
    model=Pointer();opt=torch.optim.Adam(model.parameters(),lr=.012)
    for t in range(age):
        g,s,y=make(rng,32,t%4,seen,4);opt.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(model(g,s,4).transpose(1,2),y).backward();opt.step()
    model=model.double();initial={k:v.detach().clone().requires_grad_() for k,v in model.named_parameters()}
    params={a:{k:v.detach().clone().requires_grad_() for k,v in initial.items()} for a in ARMS};history={a:[] for a in ARMS};atlas=[]
    for t,world in enumerate(worlds):
        block=[[make(rng,8,j,seen,4) for j in range(4)] for _ in range(H)]
        orders=[nrng.permutation(K) for _ in range(3)];shifts=[nrng.integers(M,size=K) for _ in range(3)]
        sham=unit(nrng.normal(size=3))
        pool=response(model,params['static'],block,flat(world)).reshape(3,K,M,3)
        # Audit the largest-norm labeled response in each stratum with a smaller step.
        idx=np.linalg.norm(pool,axis=-1).reshape(3,-1).argmax(1); groups=[[flat(world)[i][j]] for i,j in enumerate(idx)]
        ref=np.stack([pool[i].reshape(-1,3)[j] for i,j in enumerate(idx)])
        small=response_eps(model,params['static'],block,groups,EPS/10).reshape(3,3)
        rel=np.linalg.norm(ref-small,axis=1)/np.maximum(np.linalg.norm(small,axis=1),1e-15)
        atlas.append(dict(block=t,root_responses=pool.tolist(),fd_audit=dict(indices=idx.tolist(),coarse=ref.tolist(),fine=small.tolist(),relative_error=rel.tolist()),**sample(pool,seed*100+t)))
        for arm,p in params.items():
            m,method=selected_policy(arm,policy);groups,ids=choose(world,orders,shifts,m)
            x=response(model,p,block,groups).reshape(3,BUDGET//m,m,3).mean(2)
            z=np.zeros(3) if arm=='static' else sham if arm=='sham' else decide(x,method,method=='gate')
            w=U+torch.tensor(DOSE*Q@z);assert w.min()>=0 and abs(float(w.sum())-1)<1e-12
            params[arm]=rollout(model,p,block,w)
            history[arm].append(dict(block=t,m=m,method=method,indices=ids,weights=w.tolist(),direction=z.tolist(),root_responses=x.tolist()))
    return dict(seed=seed,age=age,baseline=evaluate(model,initial,readout),arms={a:dict(evaluate(model,p,readout),history=history[a]) for a,p in params.items()},atlas=atlas,worlds=worlds,readout=readout)


def summarize(rows,policy):
    hist=[h for r in rows for h in r['atlas']];means=mean_metrics(hist)
    key=policy['frozen'];base=means['1:mean']['regret'];err=[v for h in hist for v in h['fd_audit']['relative_error']]
    return dict(seeds=len(rows),checkpoints=len(hist),test_resamples=len(hist)*REPS,metrics=means,primary=dict(key=key,relative_regret=means[key]['regret']/base,by_seed=[mean_metrics(r['atlas'])[key]['regret']-mean_metrics(r['atlas'])['1:mean']['regret'] for r in rows]),
                fd=dict(n=len(err),max_relative_error=max(err),median_relative_error=float(np.median(err))),
                arms={a:dict(paired=float(np.mean([r['arms'][a]['paired'] for r in rows])),margin=float(np.mean([r['arms'][a]['margin'] for r in rows])),delta_vs_fresh_by_seed=[r['arms'][a]['paired']-r['arms']['fresh']['paired'] for r in rows],active=int(sum(np.linalg.norm(h['direction'])>1e-12 for r in rows for h in r['arms'][a]['history']))) for a in ARMS},evidence='PUBLIC_DEVELOPMENT_ONLY; normalized conditional regret and descriptive training outcomes')


def write(path,value):
    with path.open('x') as f:json.dump(value,f,allow_nan=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True)
    f=s.add_parser('fit');f.add_argument('receipt',type=Path);f.add_argument('--out',type=Path,required=True)
    e=s.add_parser('evaluate');e.add_argument('policy',type=Path);e.add_argument('--out',type=Path,required=True)
    a=p.parse_args();t=time.monotonic()
    if a.out.exists():p.error('fresh output required')
    if a.cmd=='fit':
        v=fit(a.receipt);write(a.out,v);print(json.dumps({k:v[k] for k in ('frozen','robust_fresh','gated','fit_checkpoints')},indent=2))
    else:
        raw=a.policy.read_bytes();policy=json.loads(raw);assert policy['schema']=='slt09.frozen.v1' and policy['fit_seeds']==list(FIT) and policy['test_seeds']==list(TEST)
        rows=[]
        for seed in TEST:
            r=run(seed,policy);rows.append(r);print(json.dumps({'seed':seed,'primary':summarize([r],policy)['primary'],'arms':{a:r['arms'][a]['paired'] for a in ARMS}}),flush=True)
        summary=summarize(rows,policy);write(a.out,dict(summary=summary,runs=rows,policy=policy,policy_sha256=hashlib.sha256(raw).hexdigest(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),elapsed_seconds=time.monotonic()-t));print(json.dumps(summary,indent=2))
