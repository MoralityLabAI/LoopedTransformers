"""SLT-11: sustained training-mixture schedules and exact boundary diagnostics."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.func import functional_call

from amortized import EPS, N, Q, U, Pointer, audit, make, strata, tensors, update
from finite_dose import flatten, unit

SEEDS = tuple(range(181, 189))
AGES = (44, 48, 52, 56)
H, BLOCKS, ROOTS, DOSE, TAU = 8, 3, 24, .25, .5
SPLITS = ('proposal', 'select', 'guard', 'audit')
ARMS = ('static', 'impulse', 'spread', 'persistent', 'sham', 'boundary_guard', 'exact_guard')
PRIMARY = 'persistent vs sustained sham final R12 paired accuracy; public development'


def schedule(direction, duration, dose):
    return np.stack([dose*direction if i < duration else np.zeros(3) for i in range(H)])


def rollout(model, p, batch, actions):
    for shards, z in zip(batch, actions):
        w = U + torch.tensor(Q@z)
        assert min(w) >= -1e-12 and abs(float(w.sum())-1) < 1e-12
        p = update(model, p, shards, w)
    return p


def observe(model, p, data, groups):
    with torch.no_grad():
        g,s,y = data
        logits = functional_call(model,p,(g,s,12))[:,-1]
        true = logits.gather(1,y[:,None]).squeeze(1)
        rival = logits.masked_fill(nn.functional.one_hot(y,N).bool(),-torch.inf).amax(1)
        margin = (true-rival).reshape(3,-1)[:2].amin(0)
        pred = logits.argmax(1).reshape(3,-1)
        hits = pred == y.reshape(3,-1)
        boundary = torch.sigmoid(margin/TAU)
    out={}; start=0
    for name,group in groups.items():
        stop=start+len(group); sl=slice(start,stop)
        out[name]=dict(paired=float((hits[0,sl]&hits[1,sl]).double().mean()),
                       accuracy=float(hits[0,sl].double().mean()),
                       sham_correct=float((hits[0,sl]&hits[2,sl]).double().mean()),
                       boundary=float(boundary[sl].mean()),margin=margin[sl].tolist(),pred=pred[:,sl].tolist())
        start=stop
    assert start==len(margin)
    return out


def response(model,p,batch,data,group,duration,eps=EPS):
    out=[]
    for v in np.eye(3):
        vals=[observe(model,rollout(model,p,batch,schedule(v,duration,sign*eps)),data,{'p':group})['p']['boundary'] for sign in (-1,1)]
        out.append((vals[1]-vals[0])/(2*eps))
    return np.array(out)


def actions(c1,c8,sham):
    u=unit(c8); a={'zero':schedule(u,0,0.),'impulse':schedule(unit(c1),1,DOSE),'sham8':schedule(sham,8,DOSE)}
    for d in (1,2,4,8):
        for sign in (-1,1): a[f'hold{d}:{sign}']=schedule(u,d,sign*DOSE)
        if d>1: a[f'spread{d}']=schedule(u,d,DOSE/d)
    return a


def choose(arm,curves,acts):
    assert all(set(v)=={'proposal','select','guard'} for v in curves.values())
    direct={'static':'zero','impulse':'impulse','spread':'spread8','persistent':'hold8:1','sham':'sham8'}
    if arm in direct: return direct[arm]
    base=curves['zero']; field='paired' if arm=='exact_guard' else 'boundary'
    # Include every non-sham candidate, tie-break toward lower total displacement.
    key=max((k for k in acts if k!='sham8'),key=lambda k:(curves[k]['select'][field],curves[k]['select']['boundary'],-float(np.linalg.norm(acts[k],axis=1).sum())))
    return key if all(curves[key][s][field]>base[s][field] for s in ('select','guard')) else 'zero'


def run(seed,blocks):
    torch.set_num_threads(1);torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(seed+1);prng=random.Random(seed+700);nrng=np.random.default_rng(seed+900);seen=set()
    worlds=[{s:strata(rng,prng,seen,ROOTS) for s in SPLITS} for _ in range(blocks)]
    readout=strata(rng,prng,seen,48); count=audit([readout,*[g for w in worlds for g in w.values()]])
    model=Pointer();opt=torch.optim.Adam(model.parameters(),lr=.012);age=AGES[(seed-SEEDS[0])%len(AGES)];train=[]
    for _ in range(age):
        g,s,y=make(rng,32,_%4,seen,4);train.extend(g.tolist());opt.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(model(g,s,4).transpose(1,2),y).backward();opt.step()
    model=model.double();initial={k:v.detach().clone().requires_grad_() for k,v in model.named_parameters()}
    params={a:{k:v.detach().clone().requires_grad_() for k,v in initial.items()} for a in ARMS};hist={a:[] for a in ARMS}
    for t,world in enumerate(worlds):
        batch=[[make(rng,8,j,seen,4) for j in range(4)] for _ in range(H)]
        train.extend(g.tolist() for b in batch for sh in b for g in sh[0]);groups={s:flatten(v) for s,v in world.items()}
        pre={s:g for s,g in groups.items() if s!='audit'};data=tensors(list(pre.values()));ad=tensors(world['audit']);pd=tensors(world['proposal']);sham=unit(nrng.normal(size=3))
        for arm,p in params.items():
            c1=response(model,p,batch,pd,groups['proposal'],1);c8=response(model,p,batch,pd,groups['proposal'],8)
            act=actions(c1,c8,sham);states={};curves={}
            for k,z in act.items():
                q=rollout(model,p,batch,z);states[k]=q;curves[k]=observe(model,q,data,pre)
            key=choose(arm,curves,act);params[arm]=states[key]
            for k,q in states.items():curves[k].update(observe(model,q,ad,{'audit':groups['audit']}))
            fd=None
            if arm=='static':
                fine=response(model,p,batch,pd,groups['proposal'],8,EPS/10);fd=float(np.linalg.norm(fine-c8)/max(np.linalg.norm(fine),1e-12))
            hist[arm].append(dict(block=t,c1=c1.tolist(),c8=c8.tolist(),sham=sham.tolist(),choice=key,curves=curves,fd=fd))
    rd={'readout':flatten(readout)};data=tensors(readout)
    baseline=observe(model,initial,data,rd)['readout'];res={a:dict(observe(model,p,data,rd)['readout'],history=hist[a]) for a,p in params.items()}
    return dict(seed=seed,age=age,blocks=blocks,worlds=worlds,readout=readout,training_graphs=train,verified_graph_variants=count,baseline=baseline,arms=res)


def summarize(runs):
    static=[h for r in runs for h in r['arms']['static']['history']];base='zero';out={}
    for k in static[0]['curves']:
        rows=[h['curves'][k]['audit']['paired']-h['curves'][base]['audit']['paired'] for h in static]
        out[k]=dict(pair_gain=float(np.mean(rows)),positive=int(sum(x>0 for x in rows)),at_least_5pp=int(sum(x>=.05 for x in rows)),boundary_gain=float(np.mean([h['curves'][k]['audit']['boundary']-h['curves'][base]['audit']['boundary'] for h in static])))
    families={'impulse':['zero','impulse','hold1:1','hold1:-1'],'equal_integrated':['zero','impulse','hold1:1','spread2','spread4','spread8'],'expanded':list(out)}
    ceilings={}
    for f,keys in families.items():
        gains=[max(h['curves'][k]['audit']['paired']-h['curves'][base]['audit']['paired'] for k in keys) for h in static]
        ceilings[f]=dict(mean=float(np.mean(gains)),positive=int(sum(x>0 for x in gains)),at_least_5pp=int(sum(x>=.05 for x in gains)))
    arms={}
    for a in ARMS:
        hs=[h for r in runs for h in r['arms'][a]['history']]
        arms[a]=dict(paired=float(np.mean([r['arms'][a]['paired'] for r in runs])),active=sum(h['choice']!='zero' for h in hs),delta_vs_sham_by_seed=[r['arms'][a]['paired']-r['arms']['sham']['paired'] for r in runs],choices={k:sum(h['choice']==k for h in hs) for k in out})
    return dict(seeds=len(runs),checkpoints=len(static),primary=PRIMARY,baseline_pair=float(np.mean([r['baseline']['paired'] for r in runs])),candidates=out,ceilings=ceilings,arms=arms,max_fd=max(h['fd'] for h in static),evidence='PUBLIC_DEVELOPMENT_ONLY; finite action envelope and eight training seeds; known future batches')


def audit_receipt(r):
    assert r['summary']==summarize(r['runs']);counts=dict(graph_variants=0,training_graphs=0,predictions=0,decisions=0,candidates=0)
    for run in r['runs']:
        worlds=[run['readout'],*[g for w in run['worlds'] for g in w.values()]];counts['graph_variants']+=audit(worlds)
        seen={tuple(x[k]) for gs in worlds for g in gs for x in g for k in ('g','c','h')};train={tuple(g) for g in run['training_graphs']}
        assert not seen&train and len(train)==len(run['training_graphs'])==32*(run['age']+H*run['blocks']);counts['training_graphs']+=len(train)
        def check(x,group):
            y=np.array([[r[k] for r in group] for k in ('y','yc','y')]);p=np.array(x['pred']);h=p==y;assert p.shape==y.shape
            m=np.array(x['margin']);assert np.isfinite(m).all() and len(m)==len(group)
            pair=h[0]&h[1];assert np.all(pair[m>0]) and not np.any(pair[m<0])
            assert np.isclose(x['boundary'],np.mean(1/(1+np.exp(np.clip(-m/TAU,-700,700)))))
            assert x['paired']==pair.mean() and x['accuracy']==h[0].mean() and x['sham_correct']==(h[0]&h[2]).mean();counts['predictions']+=p.size
        check(run['baseline'],flatten(run['readout']))
        for arm,a in run['arms'].items():
            check(a,flatten(run['readout']))
            for t,h in enumerate(a['history']):
                assert h['block']==t;acts=actions(np.array(h['c1']),np.array(h['c8']),np.array(h['sham']));assert set(acts)==set(h['curves'])
                for k,z in acts.items():
                    w=.25+z@Q.T;assert np.min(w)>=-1e-12 and np.allclose(w.sum(1),1)
                    for s,v in h['curves'][k].items():check(v,flatten(run['worlds'][t][s]))
                    counts['candidates']+=1
                pre={k:{s:v for s,v in x.items() if s!='audit'} for k,x in h['curves'].items()};assert h['choice']==choose(arm,pre,acts);counts['decisions']+=1
    return counts


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS));p.add_argument('--blocks',type=int,default=BLOCKS);p.add_argument('--audit',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(set(a.seeds))==len(a.seeds)<=8 or not 1<=a.blocks<=3:p.error('fresh output, bounded distinct seeds')
    t=time.monotonic()
    if a.audit: result=audit_receipt(json.loads(a.audit.read_bytes()))
    else:
        runs=[]
        for s in a.seeds:
            runs.append(run(s,a.blocks));print(json.dumps(summarize([runs[-1]])),flush=True)
        result=dict(runs=runs,summary=summarize(runs),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),elapsed_seconds=time.monotonic()-t)
    with a.out.open('x') as f:json.dump(result,f,allow_nan=False)
    print(json.dumps(result.get('summary',result),indent=2))
