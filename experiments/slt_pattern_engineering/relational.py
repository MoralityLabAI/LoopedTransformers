"""SLT-13: public development, identical batches and pair-coupled losses."""
import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.func import functional_call

from amortized import N, Pointer, audit, make, strata, walk
from constructive import POOL, EDITS, train_pool

SEEDS=tuple(range(201,209))
AGES=(48,52,56,60)
ARMS=('ce','independent','paired','shuffled')
DEPTH=8
STEPS=24
LR=.5
TAU=.5
AUX_RATIO=.5
PRIMARY='paired minus shuffled final R12 exact counterfactual pair accuracy'


def batch(rng,prng,nrng,seen,t):
    pool=train_pool(rng,prng,seen); rows=[]; shuffle=[]
    for j,g in enumerate(pool):
        n=5+int(j==t%3); idx=nrng.permutation(POOL)[:n]; offset=len(rows)
        for i in idx:
            r=g[int(i)]; e=int(nrng.integers(EDITS)); rows.append(dict(g=r['g'],c=r['edits'][e],s=r['s'],stratum=j))
        # Random nonidentity cyclic rotation within stratum: derangement.
        order=nrng.permutation(n); rot=int(nrng.integers(1,n)); p=np.empty(n,dtype=int);p[order]=np.roll(order,rot)
        shuffle.extend((offset+p).tolist())
    assert len(rows)==16 and sorted(shuffle)==list(range(16)) and all(i!=j for i,j in enumerate(shuffle))
    return dict(rows=rows,shuffle=shuffle)


def tensors(batch):
    rows=batch['rows'];g=torch.tensor([r[k] for k in ('g','c') for r in rows]);s=torch.tensor([r['s'] for r in rows]).repeat(2)
    y=torch.tensor([walk(x.tolist(),int(z),DEPTH)[1:] for x,z in zip(g,s)])
    return g,s,y,torch.tensor(batch['shuffle'])


def objectives(logits,y,shuffle):
    ce=nn.functional.cross_entropy(logits.transpose(1,2),y)
    terminal=logits[:,-1]; target=y[:,-1]
    correct=terminal.gather(1,target[:,None]).squeeze(1)
    rival=terminal.masked_fill(nn.functional.one_hot(target,N).bool(),-torch.inf).logsumexp(1)
    m=(correct-rival).reshape(2,-1)
    def coupled(v):
        softmin=-TAU*(torch.logsumexp(-v/TAU,dim=0)-math.log(2))
        return nn.functional.softplus(-softmin).mean()
    return dict(ce=ce,independent=nn.functional.softplus(-m).mean(),paired=coupled(m),shuffled=coupled(torch.stack((m[0],m[1,shuffle]))))


def step(model,p,data,arm):
    g,s,y,shuffle=data; z=functional_call(model,p,(g,s,DEPTH));o=objectives(z,y,shuffle)
    # Two backward calls per arm, including baseline. Stop-gradient rescale matches auxiliary norm.
    params=tuple(p.values()); base=torch.autograd.grad(o['ce'],params,retain_graph=True)
    aux=torch.autograd.grad(o['independent' if arm=='ce' else arm],params)
    norm=lambda gs:torch.sqrt(sum(x.square().sum() for x in gs))
    bn,an=norm(base),norm(aux);scale=AUX_RATIO*bn/an.clamp_min(1e-15) if arm!='ce' else bn.new_zeros(())
    q={k:(v-LR*(a+scale*b)).detach().requires_grad_() for (k,v),a,b in zip(p.items(),base,aux)}
    vals={k:float(v.detach()) for k,v in o.items()}
    vals.update(base_norm=float(bn),aux_norm=float(an),aux_scale=float(scale),cosine=float(sum((a*b).sum() for a,b in zip(base,aux))/(bn*an).clamp_min(1e-15)))
    assert all(math.isfinite(v) for v in vals.values())
    return q,vals


def score(model,p,groups):
    rows=[r for g in groups for r in g];g=torch.tensor([r[k] for k in ('g','c','h') for r in rows]);s=torch.tensor([r['s'] for r in rows]).repeat(3)
    with torch.no_grad():
        l=functional_call(model,p,(g,s,16)); result={}
        for d in (8,12,16):
            y=torch.tensor([walk(r[k],r['s'],d)[-1] for k in ('g','c','h') for r in rows]).reshape(3,-1)
            pred=l[:,d-1].argmax(-1).reshape(3,-1);hit=pred==y
            # Off-path sham may affect horizons beyond 12, so score against its own oracle.
            result[str(d)]=dict(paired=float((hit[0]&hit[1]).double().mean()),original=float(hit[0].double().mean()),edited=float(hit[1].double().mean()),sham=float((hit[0]&hit[2]).double().mean()),pred=pred.tolist())
    return result


def run(seed,steps):
    torch.set_num_threads(1);torch.manual_seed(seed);rng=torch.Generator().manual_seed(seed+1);prng=random.Random(seed+700);nrng=np.random.default_rng(seed+900);seen=set()
    readout=strata(rng,prng,seen,48);model=Pointer();opt=torch.optim.Adam(model.parameters(),lr=.012);age=AGES[(seed-SEEDS[0])%len(AGES)];initial_graphs=[]
    for t in range(age):
        g,s,y=make(rng,32,t%4,seen,4);initial_graphs.extend(g.tolist());opt.zero_grad(set_to_none=True);nn.functional.cross_entropy(model(g,s,4).transpose(1,2),y).backward();opt.step()
    model=model.double();initial={k:v.detach().clone().requires_grad_() for k,v in model.named_parameters()}
    ps={a:{k:v.detach().clone().requires_grad_() for k,v in initial.items()} for a in ARMS}; histories={a:[] for a in ARMS}; batches=[]; snapshots={a:[] for a in ARMS}
    for t in range(steps):
        b=batch(rng,prng,nrng,seen,t);batches.append(b);data=tensors(b)
        for arm,p in ps.items():
            ps[arm],v=step(model,p,data,arm);histories[arm].append(v)
            if (t+1)%8==0 or t+1==steps:snapshots[arm].append((t+1,ps[arm]))
    # Score all checkpoints only after every training arm finishes.
    arms={a:dict(final=score(model,p,readout),history=histories[a],checkpoints=[dict(step=t,score=score(model,q,readout)) for t,q in snapshots[a]]) for a,p in ps.items()}
    return dict(seed=seed,age=age,steps=steps,readout=readout,initial_graphs=initial_graphs,batches=batches,baseline=score(model,initial,readout),arms=arms)


def summarize(runs):
    out={}
    for a in ARMS:
        out[a]={str(d):{k:float(np.mean([r['arms'][a]['final'][str(d)][k] for r in runs])) for k in ('paired','original','edited','sham')} for d in (8,12,16)}
        out[a]['delta_vs_ce']=[r['arms'][a]['final']['12']['paired']-r['arms']['ce']['final']['12']['paired'] for r in runs]
        out[a]['mean_gradient_cosine']=float(np.mean([h['cosine'] for r in runs for h in r['arms'][a]['history']]))
    delta=[r['arms']['paired']['final']['12']['paired']-r['arms']['shuffled']['final']['12']['paired'] for r in runs]
    return dict(primary=PRIMARY,n_seeds=len(runs),n_readout_roots=sum(sum(map(len,r['readout'])) for r in runs),primary_delta=float(np.mean(delta)),primary_by_seed=delta,arms=out,evidence='PUBLIC_DEVELOPMENT_ONLY; no sealed confirmation; training seeds are experimental units')


def audit_receipt(receipt):
    assert summarize(receipt['runs'])==receipt['summary'];counts=dict(graph_variants=0,training_graphs=0,predictions=0,updates=0)
    for r in receipt['runs']:
        counts['graph_variants']+=audit([r['readout']]);rows=[x for g in r['readout'] for x in g];seen={tuple(x[k]) for x in rows for k in ('g','c','h')}
        for g in r['initial_graphs']:
            assert tuple(g) not in seen;seen.add(tuple(g));counts['training_graphs']+=1
        for t,b in enumerate(r['batches']):
            assert len(b['rows'])==16 and sorted(b['shuffle'])==list(range(16))
            for i,x in enumerate(b['rows']):
                assert b['shuffle'][i]!=i and x['stratum']==b['rows'][b['shuffle'][i]]['stratum']
                path=walk(x['g'],x['s']);changed=walk(x['c'],x['s']);edit=[j for j,(a,b) in enumerate(zip(x['g'],x['c'])) if a!=b]
                assert len(edit)==1 and edit[0] in path[:DEPTH] and path[8]!=changed[8] and path[-1]!=changed[-1]
                assert min(2,len(set(path[:-1]))-5)==x['stratum'] and len(set(path[:-1]))>=5
                for k in ('g','c'):
                    assert tuple(x[k]) not in seen;seen.add(tuple(x[k]));counts['training_graphs']+=1
        def check(obs):
            for d in (8,12,16):
                y=np.array([[walk(x[k],x['s'],d)[-1] for x in rows] for k in ('g','c','h')]);v=obs[str(d)];p=np.array(v['pred']);assert p.shape==y.shape;hit=p==y
                assert v['paired']==(hit[0]&hit[1]).mean() and v['original']==hit[0].mean() and v['edited']==hit[1].mean() and v['sham']==(hit[0]&hit[2]).mean();counts['predictions']+=p.size
        check(r['baseline'])
        for arm,a in r['arms'].items():
            check(a['final']);assert a['final']==a['checkpoints'][-1]['score']
            for c in a['checkpoints']:check(c['score'])
            for h in a['history']:
                assert np.isfinite(list(h.values())).all()
                assert np.isclose(h['aux_scale']*h['aux_norm'],0 if arm=='ce' else AUX_RATIO*h['base_norm'],atol=1e-10)
                counts['updates']+=1
    return counts


def algebra_check():
    torch.manual_seed(1);z=torch.randn(32,8,N,dtype=torch.double,requires_grad=True);y=torch.randint(N,(32,8));p=torch.randperm(16);q=p.roll(1)
    a=objectives(z,y,p);b=objectives(z,y,q)
    g=lambda x:torch.autograd.grad(x,z,retain_graph=True)[0]
    result=dict(ce_gradient_max_difference=float((g(a['ce'])-g(b['ce'])).abs().max()),independent_gradient_max_difference=float((g(a['independent'])-g(b['independent'])).abs().max()),shuffled_gradient_max_difference=float((g(a['shuffled'])-g(b['shuffled'])).abs().max()))
    assert result['ce_gradient_max_difference']==result['independent_gradient_max_difference']==0 and result['shuffled_gradient_max_difference']>1e-6
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS));p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--audit',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(set(a.seeds))==len(a.seeds)<=8 or not 1<=a.steps<=48:p.error('bounded distinct seeds and fresh output')
    start=time.monotonic()
    if a.audit:r=audit_receipt(json.loads(a.audit.read_bytes()))
    else:
        rows=[]
        for s in a.seeds:
            rows.append(run(s,a.steps));print(json.dumps(summarize([rows[-1]])),flush=True)
        r=dict(runs=rows,summary=summarize(rows),algebra=algebra_check(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),elapsed_seconds=time.monotonic()-start)
    with a.out.open('x') as f:json.dump(r,f,allow_nan=False)
    print(json.dumps(r.get('summary',r),indent=2))
