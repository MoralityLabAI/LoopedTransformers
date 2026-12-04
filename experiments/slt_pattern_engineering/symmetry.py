"""SLT-08 public development: cyclic orbit response risk and curriculum."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from amortized import N, H, DOSE, Q, U, Pointer, make, strata, walk, response, rollout, evaluate, audit

SEEDS = tuple(range(152, 160))
AGES = (44, 48, 52, 56)
BLOCKS, K, M, BUDGET, REPS = 4, 30, 10, 30, 512
SIZES = (1, 2, 5, 10)
ARMS = ('static', 'fresh', 'cyclic2', 'cyclic5', 'cyclic10', 'sham')


def relabel(root, perm):
    out = dict(s=perm[root['s']], y=perm[root['y']], yc=perm[root['yc']])
    for k in ('g','c','h'):
        g=[0]*N
        for i,v in enumerate(root[k]): g[perm[i]]=perm[v]
        out[k]=g
    return out


def verify(root, variant, perm, stratum):
    assert sorted(perm)==list(range(N)) and variant==relabel(root,perm)
    for key in ('g','c','h'):
        assert walk(variant[key],variant['s'])==[perm[i] for i in walk(root[key],root['s'])]
    path=walk(variant['g'],variant['s']); on=set(path[:-1])
    assert len(on)>=5 and min(2,len(on)-5)==stratum
    assert path[-1]==variant['y']==walk(variant['h'],variant['s'])[-1]
    assert walk(variant['c'],variant['s'])[-1]==variant['yc']!=variant['y']
    assert sum(a!=b for a,b in zip(variant['g'],variant['c']))==1
    assert sum(a!=b for a,b in zip(variant['g'],variant['h']))==1


def orbits(rng, prng, seen):
    groups=strata(rng,prng,seen,K); atlas=[]; collisions=0; occupied=set()
    for si,group in enumerate(groups):
        roots=[]
        for r in group:
            p=prng.sample(range(N),N); variants=[]
            for shift in range(M):
                perm=[(x+shift)%M for x in p]; v=relabel(r,perm);verify(r,v,perm,si)
                for key in ('g','c','h'):
                    g=tuple(v[key]); collisions+=int(g in occupied); occupied.add(g);seen.add(g)
                variants.append(v)
            roots.append(dict(root=r,perm=p,variants=variants))
        atlas.append(roots)
    return atlas,collisions


def flat(atlas):
    return [[v for r in s for v in r['variants']] for s in atlas]


def tracevar(a, axis):
    return a.var(axis=axis).sum(-1)


def risk(pool, seed):
    # Finite-pool conditional law: sample roots with replacement and random
    # subgroup cosets independently; actual training uses fresh distinct roots.
    rng=np.random.default_rng(seed); total={}; strata_stats=[]
    for a in pool:
        mu=a.mean((0,1)); b=float(tracevar(a.mean(1),0)); w=float(tracevar(a,1).mean())
        rec={'B':b,'W':w,'risk':{},'mc':{}}
        for m in SIZES:
            roots=BUDGET//m
            subset=(m*b+(M-m)/(M-1)*w)/BUDGET
            iid=(m*b+w)/BUDGET
            cosets=a[:,(np.arange(M)[:,None]+np.arange(m)[None,:]*(M//m))%M].mean(2)
            within=float(tracevar(cosets,1).mean())
            cyclic=m*(b+within)/BUDGET
            rr=rng.integers(K,size=(REPS,roots)); ss=rng.integers(M,size=(REPS,roots)); est=cosets[rr,ss].mean(1)
            err=float(((est-mu)**2).sum(1).mean())
            rec['risk'][str(m)]={'iid':iid,'random_subset':subset,'cyclic':cyclic}
            rec['mc'][str(m)]=err
            assert abs(float(cosets.mean((0,1)).dot(np.ones(3))-mu.dot(np.ones(3))))<1e-8
        strata_stats.append(rec)
    for m in SIZES:
        total[str(m)]={k:sum(r['risk'][str(m)][k] for r in strata_stats)/9 for k in ('iid','random_subset','cyclic')}
    return dict(strata=strata_stats, risk=total, favorable_full_orbit=sum(r['W']>(M-1)*r['B'] for r in strata_stats))


def choose(atlas, orders, shifts, m):
    groups=[]; ids=[]
    for s,o,z in zip(atlas,orders,shifts):
        rows=[]; ix=[]
        for j in o[:BUDGET//m]:
            for k in range(m):
                u=(int(z[j])+k*(M//m))%M
                rows.append(s[j]['variants'][u]); ix.append([int(j),u])
        assert len(rows)==BUDGET
        groups.append(rows);ids.append(ix)
    return groups,ids


def run(seed, blocks):
    torch.set_num_threads(1);torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(seed+1);prng=random.Random(seed+700);nrng=np.random.default_rng(seed+900);seen=set()
    worlds=[];collisions=0
    for t in range(blocks):
        a,c=orbits(rng,prng,seen);worlds.append(a);collisions+=c
    # Readout and training cannot include any reserved labeled orbit graph.
    readout=strata(rng,prng,seen,48);audit([readout]);age=AGES[(seed-151)%len(AGES)]
    model=Pointer();opt=torch.optim.Adam(model.parameters(),lr=.012)
    for t in range(age):
        g,s,y=make(rng,32,t%4,seen,4);opt.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(model(g,s,4).transpose(1,2),y).backward();opt.step()
    model=model.double();initial={k:v.detach().clone().requires_grad_() for k,v in model.named_parameters()}
    params={a:{k:v.detach().clone().requires_grad_() for k,v in initial.items()} for a in ARMS}
    history={a:[] for a in ARMS}; atlas_rows=[]
    for t,a in enumerate(worlds):
        batch=[[make(rng,8,j,seen,4) for j in range(4)] for _ in range(H)]
        orders=[nrng.permutation(K) for _ in range(3)];shifts=[nrng.integers(M,size=K) for _ in range(3)]
        sham=nrng.normal(size=3);sham/=np.linalg.norm(sham)
        # Separate audit overhead: full orbit atlas on the static trajectory.
        full=response(model,params['static'],batch,flat(a)).reshape(3,K,M,3)
        atlas_rows.append(dict(block=t,root_responses=full.tolist(),**risk(full,seed*100+t)))
        for arm,p in params.items():
            m={'cyclic2':2,'cyclic5':5,'cyclic10':10}.get(arm,1)
            groups,ids=choose(a,orders,shifts,m)
            x=response(model,p,batch,groups);c=x.mean((0,1));assert np.isfinite(c).all()
            z=np.zeros(3) if arm=='static' else sham if arm=='sham' else c/max(np.linalg.norm(c),1e-15)
            w=U+torch.tensor(DOSE*Q@z);assert w.min()>=0 and abs(float(w.sum())-1)<1e-12
            params[arm]=rollout(model,p,batch,w)
            history[arm].append(dict(block=t,m=m,indices=ids,weights=w.tolist(),response=c.tolist(),root_responses=x.tolist()))
    return dict(seed=seed,age=age,blocks=blocks,baseline=evaluate(model,initial,readout),arms={a:dict(evaluate(model,p,readout),history=history[a]) for a,p in params.items()},atlas=atlas_rows,worlds=worlds,readout=readout,within_block_graph_tuple_collisions=collisions,reserved_graphs=len(seen))


def summarize(runs):
    rows=[r for run in runs for r in run['atlas']];means={str(m):{k:float(np.mean([r['risk'][str(m)][k] for r in rows])) for k in ('iid','random_subset','cyclic')} for m in SIZES}
    base=means['1']['cyclic']; strata_stats=[x for r in rows for x in r['strata']]
    return dict(seeds=len(runs),checkpoints=len(rows),stratum_checkpoints=len(strata_stats),orbit_base_roots=len(rows)*3*K,orbit_labeled_roots=len(rows)*3*K*M,decision_labeled_roots=3*BUDGET,full_orbit_favorable=sum(r['favorable_full_orbit'] for r in rows),mean_B=float(np.mean([s['B'] for s in strata_stats])),mean_W=float(np.mean([s['W'] for s in strata_stats])),risk=means,relative_risk={m:{k:v/base for k,v in z.items()} for m,z in means.items()},cyclic_ratio_by_seed={str(r['seed']):{str(m):sum(x['risk'][str(m)]['cyclic'] for x in r['atlas'])/sum(x['risk']['1']['cyclic'] for x in r['atlas']) for m in SIZES} for r in runs},arms={a:dict(paired=float(np.mean([r['arms'][a]['paired'] for r in runs])),margin=float(np.mean([r['arms'][a]['margin'] for r in runs])),delta_vs_fresh_by_seed=[r['arms'][a]['paired']-r['arms']['fresh']['paired'] for r in runs]) for a in ARMS},collisions=sum(r['within_block_graph_tuple_collisions'] for r in runs),evidence='PUBLIC_DEVELOPMENT_ONLY; conditional finite-pool response risk, training-seed clustered learning outcomes')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS));p.add_argument('--blocks',type=int,default=BLOCKS);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(set(a.seeds))==len(a.seeds)<=8 or not 1<=a.blocks<=4:p.error('fresh output and bounded distinct seeds')
    t=time.monotonic();runs=[]
    for seed in a.seeds:
        r=run(seed,a.blocks);runs.append(r);print(json.dumps(summarize([r])),flush=True)
    summary=summarize(runs)
    with a.out.open('x') as f:json.dump(dict(summary=summary,runs=runs,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),elapsed_seconds=time.monotonic()-t),f,allow_nan=False)
    print(json.dumps(summary,indent=2),flush=True)
