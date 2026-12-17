"""SLT-10: finite-dose learning control, public development only.
All arms compute identical candidate sets and instrumentation; adopt one path.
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

from amortized import EPS, N, Q, U, Pointer, audit, make, read, strata, tensors, update, walk

SEEDS = tuple(range(171, 179))
AGES = (38, 42, 46, 50)
BLOCKS, H, ROOTS = 3, 8, 24
DOSES = (-.25, -.2, -.1, -.05, 0., .05, .1, .2, .25)
ARMS = ('static', 'fixed4', 'fixed8', 'quadratic', 'smooth_guard', 'exact_guard', 'sham')
CURVE = tuple(f'dose:{d:g}' for d in DOSES)
CANDIDATES = (*CURVE, 'fixed4', 'sham')
SPLITS = ('proposal', 'select', 'guard', 'audit')
BASE = 'dose:0'
PRIMARY = 'exact_guard vs fixed8 final R12 paired accuracy, descriptive public development'


def unit(x):
    norm = np.linalg.norm(x)
    return x / norm if norm > 1e-14 else np.zeros_like(x)


def rollout(model, p, block, w):
    states = []
    for i, shards in enumerate(block):
        p = update(model, p, shards, w if i == 0 else U)
        states.append(p)
    return states


def response(model, p, block, data):
    cols = [[], []]
    for v in torch.tensor(Q).T:
        states = [rollout(model, p, block, U + sign * EPS * v) for sign in (-1, 1)]
        with torch.no_grad():
            for j, t in enumerate((3, 7)):
                lo, hi = [read(model, q[t], data)[0] for q in states]
                cols[j].append(float((hi - lo).mean() / (2 * EPS)))
    return np.array(cols)


def metrics(row, group):
    labels = np.asarray([[x[k] for x in group] for k in ('y', 'yc', 'y')])
    hits = np.asarray(row['pred']) == labels
    return dict(margin=float(np.mean(row['root_margin'])), paired=float((hits[0] & hits[1]).mean()),
                accuracy=float(hits[0].mean()), sham_correct=float((hits[0] & hits[2]).mean()))


def observe(model, p, data, groups):
    # Batch all splits in one forward; the split labels are kept separate.
    with torch.no_grad():
        m, pred = read(model, p, data)
    rows = {}
    offset = 0
    for name, group in groups.items():
        count = len(group)
        row = dict(root_margin=m[offset:offset+count].tolist(), pred=pred[:, offset:offset+count].tolist())
        row.update(metrics(row, group))
        rows[name] = row
        offset += count
    assert offset == len(m)
    return rows


def decision(arm, curves, norm):
    # The audit split is not accepted by the controller. Only proposal/select/guard.
    assert set(curves) == set(CANDIDATES)
    assert all(set(x) == {'proposal', 'select', 'guard'} for x in curves.values())
    base = curves[BASE]
    h = .05
    k = (curves['dose:0.05']['proposal']['margin'] + curves['dose:-0.05']['proposal']['margin']
         - 2*base['proposal']['margin']) / h**2
    pred = {f'dose:{d:g}': norm*d + .5*k*d*d for d in DOSES}
    # Tie-break toward less intervention. Zero is an admissible action.
    quad = max(CURVE, key=lambda a: (pred[a], -abs(float(a.split(':')[1]))))
    sm = max(CURVE, key=lambda a: (curves[a]['select']['margin'], -abs(float(a.split(':')[1]))))
    ex = max(CURVE, key=lambda a: (curves[a]['select']['paired'], curves[a]['select']['margin'], -abs(float(a.split(':')[1]))))
    # Independent guard. Exact policy must strictly improve exact pairs on both splits.
    if curves[sm]['select']['margin'] <= base['select']['margin'] or curves[sm]['guard']['margin'] <= base['guard']['margin']:
        sm = BASE
    if curves[ex]['select']['paired'] <= base['select']['paired'] or curves[ex]['guard']['paired'] <= base['guard']['paired']:
        ex = BASE
    choice = dict(static=BASE, fixed4='fixed4', fixed8='dose:0.2', quadratic=quad,
                  smooth_guard=sm, exact_guard=ex, sham='sham')[arm]
    return choice, float(k), pred


def flatten(groups):
    return [r for g in groups for r in g]


def run(seed, blocks):
    torch.set_num_threads(1); torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed+1); prng = random.Random(seed+700)
    nrng = np.random.default_rng(seed+900); seen = set()
    worlds = [{s:strata(rng,prng,seen,ROOTS) for s in SPLITS} for _ in range(blocks)]
    readout = strata(rng,prng,seen,48)
    count = audit([readout, *[g for w in worlds for g in w.values()]])
    model = Pointer(); opt = torch.optim.Adam(model.parameters(),lr=.012)
    age = AGES[(seed-SEEDS[0])%len(AGES)]; train_graphs = []
    for i in range(age):
        g,s,y = make(rng,32,i%4,seen,4); train_graphs.extend(g.tolist())
        opt.zero_grad(set_to_none=True); nn.functional.cross_entropy(model(g,s,4).transpose(1,2),y).backward(); opt.step()
    model = model.double()
    initial = {k:v.detach().clone().requires_grad_() for k,v in model.named_parameters()}
    params = {a:{k:v.detach().clone().requires_grad_() for k,v in initial.items()} for a in ARMS}
    history = {a:[] for a in ARMS}
    for t, world in enumerate(worlds):
        batch = [[make(rng,8,j,seen,4) for j in range(4)] for _ in range(H)]
        train_graphs.extend(g.tolist() for b in batch for shard in b for g in shard[0])
        groups = {s:flatten(g) for s,g in world.items()}
        proposal = tensors(world['proposal'])
        pre_groups={s:g for s,g in groups.items() if s!='audit'}
        pre_data=tensors(list(pre_groups.values())); audit_data=tensors(world['audit'])
        sham = unit(nrng.normal(size=3))
        for arm,p in params.items():
            c4,c8 = response(model,p,batch,proposal)
            z4,z8 = unit(c4),unit(c8)
            actions = {k:float(k.split(':')[1])*z8 for k in CURVE}
            actions.update(fixed4=.2*z4,sham=.2*sham)
            states, curves, weights = {},{},{}
            for k,v in actions.items():
                w=U+torch.tensor(Q@v); assert w.min() >= 0 and abs(float(w.sum())-1)<1e-12
                q=rollout(model,p,batch,w)[-1]; states[k]=q; weights[k]=w.tolist()
                # Selection and guard are measured before the action; audit is only used after selection.
                curves[k]=observe(model,q,pre_data,pre_groups)
            choice,curvature,pred=decision(arm,curves,float(np.linalg.norm(c8)))
            fd_check=None
            if arm=='static':
                # Separate audit overhead, not used by the policies.
                qs=[rollout(model,p,batch,U+sign*(EPS/10)*torch.tensor(Q@z8))[-1] for sign in (-1,1)]
                with torch.no_grad():
                    a,b=[read(model,q,proposal)[0].mean().item() for q in qs]
                fd_check=dict(fine=(b-a)/(2*EPS/10),coarse=float(np.linalg.norm(c8)))
            for k,q in states.items():
                curves[k].update(observe(model,q,audit_data,{'audit':groups['audit']}))
            params[arm]=states[choice]
            history[arm].append(dict(block=t,c4=c4.tolist(),c8=c8.tolist(),sham=sham.tolist(),curvature=curvature,
                                     quadratic_prediction=pred,choice=choice,weights=weights,curves=curves,fd_check=fd_check))
    # Score final held-aside development readout once, after all decisions.
    rd={'readout':flatten(readout)}; data=tensors(readout)
    baseline=observe(model,initial,data,rd)['readout']
    result={a:dict(observe(model,p,data,rd)['readout'],history=history[a]) for a,p in params.items()}
    assert len(train_graphs)==len({tuple(g) for g in train_graphs})==32*(age+blocks*H)
    return dict(seed=seed,age=age,blocks=blocks,worlds=worlds,readout=readout,training_graphs=train_graphs,
                verified_graph_variants=count,baseline=baseline,arms=result)


def summarize(runs):
    static=[h for r in runs for h in r['arms']['static']['history']]
    curves={}
    for d,key in zip(DOSES,CURVE):
        rows=[]
        for h in static:
            a=h['curves'][key];b=h['curves'][BASE];norm=float(np.linalg.norm(h['c8']))
            rows.append((norm*d,h['quadratic_prediction'][key],a['proposal']['margin']-b['proposal']['margin'],a['audit']['margin']-b['audit']['margin'],a['audit']['paired']-b['audit']['paired']))
        x=np.array(rows); curves[key]=dict(linear=float(x[:,0].mean()),quadratic=float(x[:,1].mean()),proposal=float(x[:,2].mean()),audit=float(x[:,3].mean()),audit_pair=float(x[:,4].mean()),audit_positive=int(sum(x[:,3]>0)),audit_pair_positive=int(sum(x[:,4]>0)),audit_pair_negative=int(sum(x[:,4]<0)),linear_mae_proposal=float(np.abs(x[:,0]-x[:,2]).mean()),quadratic_mae_proposal=float(np.abs(x[:,1]-x[:,2]).mean()),linear_mae_audit=float(np.abs(x[:,0]-x[:,3]).mean()),quadratic_mae_audit=float(np.abs(x[:,1]-x[:,3]).mean()))
    out={}
    for a in ARMS:
        hs=[h for r in runs for h in r['arms'][a]['history']]
        deltas=[]; shifts=[]; choices={}
        for h in hs:
            k=h['choice'];choices[k]=choices.get(k,0)+1
            deltas.append([h['curves'][k]['audit'][f]-h['curves'][BASE]['audit'][f] for f in ('margin','paired')]); shifts.append(float(np.linalg.norm(np.array(h['weights'][k])-.25)))
        out[a]=dict(paired=float(np.mean([r['arms'][a]['paired'] for r in runs])),margin=float(np.mean([r['arms'][a]['margin'] for r in runs])),delta_vs_fixed8_by_seed=[r['arms'][a]['paired']-r['arms']['fixed8']['paired'] for r in runs],audit_local_gain=np.mean(deltas,0).tolist(),active=int(sum(d>1e-12 for d in shifts)),mean_dose=float(np.mean(shifts)),choices=choices)
    return dict(seeds=len(runs),checkpoints=len(static),primary=PRIMARY,curves=curves,arms=out,baseline_pair=float(np.mean([r['baseline']['paired'] for r in runs])),verified_graph_variants=sum(r['verified_graph_variants'] for r in runs),evidence='PUBLIC_DEVELOPMENT_ONLY; known future train batches; no sealed confirmation')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,nargs='+',default=list(SEEDS));p.add_argument('--blocks',type=int,default=BLOCKS);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(set(a.seeds))==len(a.seeds)<=8 or not 1<=a.blocks<=3:p.error('fresh output, bounded distinct public seeds')
    t=time.monotonic();runs=[]
    for seed in a.seeds:
        r=run(seed,a.blocks);runs.append(r);print(json.dumps(summarize([r]),allow_nan=False),flush=True)
    summary=summarize(runs)
    with a.out.open('x') as f:json.dump(dict(summary=summary,runs=runs,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),elapsed_seconds=time.monotonic()-t),f,allow_nan=False)
    print(json.dumps(summary,indent=2),flush=True)
