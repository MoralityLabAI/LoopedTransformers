"""SLT-15B exploratory forced-radius stress on new public development seeds.
Readout graphs are never used to choose training updates. Stress steps are never adopted.
"""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from radius import permutation_roots, predict, metrics, local_boundary
from stability import N, DEPTH, Pointer, walk, make, roots, data, gradient, move

SEEDS = tuple(range(234,242))
AGES = (52,60,68,76)
GRID = (0.,.05,.1,.2,.3,.4,.6,.8,1.,1.5,2.)
STEPS = 24
PROBE_STEPS = tuple(range(0,STEPS+1,4))
FAMILIES = ('random_mapping','permutation')
DIRECTIONS = ('descent','random')


def run(seed):
    torch.set_num_threads(1);torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(seed+1);prng=random.Random(seed+700);seen=set()
    nrng=np.random.default_rng(seed+900)
    sets=dict(random_mapping=roots(rng,prng,seen,[24]*3),permutation=permutation_roots(rng,prng,seen,[24]*3))
    ev={k:data(rows,('g','c'),12) for k,rows in sets.items()}
    joined=tuple(torch.cat([ev[k][i] for k in FAMILIES]) for i in range(3))
    model=Pointer();opt=torch.optim.Adam(model.parameters(),lr=.012);age=AGES[(seed-SEEDS[0])%4];initial_graphs=[]
    for t in range(age):
        g,s,y=make(rng,32,t%4,seen,4);initial_graphs.extend(g.tolist());opt.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(model(g,s,4).transpose(1,2),y).backward();opt.step()
    model=model.double();p={k:v.detach().clone().requires_grad_() for k,v in model.named_parameters()};batches=[];probes=[]
    for t in range(STEPS+1):
        rows=roots(rng,prng,seen,[5+int(i==t%3) for i in range(3)],train=True);batches.append(rows)
        g,loss=gradient(model,p,data(rows,('g','c'),DEPTH));norm=float(g.norm());d=-g/max(norm,1e-30)
        if t in PROBE_STEPS:
            v=torch.tensor(nrng.normal(size=d.shape),dtype=d.dtype);v/=v.norm()
            dirs={'descent':d,'random':v};rec={}
            for name,u in dirs.items():
                scores=[]
                for radius in GRID:
                    z=predict(model,move(p,radius*u),joined);off=0;res={}
                    for k in FAMILIES:
                        n=2*len(sets[k]);w=z[off:off+n];off+=n;res[k]=dict(pred=w,**metrics(w,ev[k],len(sets[k])))
                    assert off==len(z);scores.append(res)
                rec[name]=scores
            assert rec['descent'][0]==rec['random'][0]
            probes.append(dict(step=t,age=age+t,train_loss=loss,raw_step_norm=.5*norm,scores=rec))
        if t<STEPS:p=move(p,d*min(.4,.5*norm))
    return dict(seed=seed,age=age,sets=sets,initial_graphs=initial_graphs,batches=batches,probes=probes)


def summarize(runs):
    result={}
    for fam in FAMILIES:
        for direction in DIRECTIONS:
            rows=[]
            for r in runs:
                for p in r['probes']:
                    sc=[z[fam]['pair'] for z in p['scores'][direction]]
                    if sc[0]<.75:continue
                    rows.append(dict(seed=r['seed'],step=p['step'],age=p['age'],raw_step_norm=p['raw_step_norm'],baseline=sc[0],scores=sc,**local_boundary(sc,GRID)))
            unsafe=[x for x in rows if x['first_unsafe'] is not None];censored=len(rows)-len(unsafe)
            result[fam+':'+direction]=dict(competent_states=len(rows),seeds=len(set(r['seed'] for r in rows)),unsafe=len(unsafe),right_censored=censored,first_unsafe_median_uncensored=float(np.median([r['first_unsafe'] for r in unsafe])) if unsafe else None,reentry=sum(r['reentry'] for r in rows),unsafe_by_radius={str(v):sum(r['scores'][i]<r['baseline']-.05-1e-12 for r in rows) for i,v in enumerate(GRID)},rows=rows)
    return dict(seeds=len(runs),checkpoints=sum(len(r['probes']) for r in runs),grid=GRID,results=result,evidence='PUBLIC_DEVELOPMENT_ONLY; forced displacements not adopted; sampled ray-specific boundaries, not global certified radii')


def audit_receipt(r):
    assert json.loads(json.dumps(summarize(r['runs'])))==r['summary'];counts=dict(graph_variants=0,training_graphs=0,predictions=0,probe_states=0)
    for run in r['runs']:
        seen=set();ev={}
        for fam,rows in run['sets'].items():
            for x in rows:
                g,c,h,s=[x[k] for k in ('g','c','h','s')];p=walk(g,s);on=set(p[:-1]);ce=[i for i in range(N) if g[i]!=c[i]];he=[i for i in range(N) if g[i]!=h[i]]
                assert len(on)>=5 and x['stratum']==min(2,len(on)-5) and len(ce)==len(he)==1 and ce[0] in on and he[0] not in on
                assert walk(c,s)[-1]!=p[-1] and walk(h,s)[-1]==p[-1]
                if fam=='permutation':assert sorted(g)==list(range(N))
                for v in (g,c,h):assert tuple(v) not in seen;seen.add(tuple(v));counts['graph_variants']+=1
            ev[fam]=data(rows,('g','c'),12)
        for g in run['initial_graphs']:assert tuple(g) not in seen;seen.add(tuple(g));counts['training_graphs']+=1
        assert len(run['batches'])==STEPS+1
        for b in run['batches']:
            assert len(b)==16
            for x in b:
                g,c,s=x['g'],x['c'],x['s'];p=walk(g,s);q=walk(c,s);dif=[i for i in range(N) if g[i]!=c[i]]
                assert len(dif)==1 and dif[0] in p[:DEPTH] and p[8]!=q[8] and p[-1]!=q[-1]
                for v in (g,c):assert tuple(v) not in seen;seen.add(tuple(v));counts['training_graphs']+=1
        assert tuple(p['step'] for p in run['probes'])==PROBE_STEPS
        for p in run['probes']:
            assert p['scores']['descent'][0]==p['scores']['random'][0]
            for name in DIRECTIONS:
                assert len(p['scores'][name])==len(GRID)
                for row in p['scores'][name]:
                    for fam,v in row.items():
                        assert len(v['pred'])==2*len(run['sets'][fam]);assert metrics(v['pred'],ev[fam],len(run['sets'][fam]))=={k:v[k] for k in ('pair','original','edited')};counts['predictions']+=len(v['pred'])
                    counts['probe_states']+=1
    return counts


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS));p.add_argument('--audit',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(set(a.seeds))==len(a.seeds)<=8:p.error('fresh output, bounded distinct seeds')
    t=time.monotonic()
    if a.audit:r=audit_receipt(json.loads(a.audit.read_bytes()))
    else:
        runs=[]
        for s in a.seeds:
            x=run(s);runs.append(x);print('completed seed',s,flush=True)
        r=dict(runs=runs,summary=summarize(runs),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),elapsed_seconds=time.monotonic()-t)
    with a.out.open('x') as f:json.dump(r,f,allow_nan=False)
    print(json.dumps(r if a.audit else {k:{a:b for a,b in v.items() if a!='rows'} for k,v in r['summary']['results'].items()}),flush=True)
