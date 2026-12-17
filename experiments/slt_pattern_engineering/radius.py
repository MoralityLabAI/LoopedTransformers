"""SLT-15 public development: finite radius sweep and two-anchor adaptive cap.
Depends on pinned SLT-14 stability.py. No external calls, weights or confirmation.
"""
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

from stability import N, DEPTH, Pointer, walk, make, roots, data, gradient, move, outcome

SEEDS = tuple(range(221, 233))
AGES = (44, 52, 60, 68)
STEPS = 24
LR = .5
CAPS = (0., .05, .1, .2, .3, .4, .6)
ARMS = ('cap05','cap10','cap20','cap30','cap40','cap60','sgd','adaptive')
FIXED = dict(zip(ARMS[:6], CAPS[1:]))
THRESHOLD, TOL = .75, .05
PRIMARY = 'adaptive minus fixed cap .20 final random-mapping R12 paired accuracy'


def permutation_roots(rng, prng, seen, counts):
    groups=[[],[],[]]
    for _ in range(40000):
        if all(len(g)==n for g,n in zip(groups,counts)):
            return [r for group in groups for r in group]
        g,s,_=make(rng,1,1,seen,12);g,s=g[0].tolist(),int(s[0])
        path=walk(g,s);on=set(path[:-1]);j=min(2,len(on)-5)
        if len(on)<5 or len(on)==N or len(groups[j])==counts[j]:continue
        changes=[];shams=[]
        for u in range(N):
            for v in range(N):
                if v==g[u]:continue
                e=g.copy();e[u]=v
                if tuple(e) in seen:continue
                y=walk(e,s)[-1]
                if u in on and y!=path[-1]:changes.append(e)
                elif u not in on and y==path[-1]:shams.append(e)
        if not changes or not shams:continue
        c=prng.choice(changes);h=prng.choice(shams);seen.update((tuple(c),tuple(h)))
        groups[j].append(dict(g=g,c=c,h=h,s=s,stratum=j))
    raise RuntimeError('permutation generation cap')


@torch.no_grad()
def predict(model,p,ev,depth=12):
    g,s,y=ev
    pred=functional_call(model,p,(g,s,depth))[:,-1].argmax(1)
    return ''.join(str(int(x)) for x in pred.tolist())


def metrics(pred, ev, n):
    y=ev[2][:,-1].numpy().reshape(-1,n)
    p=np.fromiter((int(x) for x in pred),dtype=int).reshape(-1,n)
    hit=p==y
    return dict(pair=float((hit[0]&hit[1]).mean()),original=float(hit[0].mean()),edited=float(hit[1].mean()))


def choose(arm, peak, scores, actual):
    if arm=='sgd': return len(CAPS)  # uncapped ray endpoint
    if arm in FIXED:return CAPS.index(FIXED[arm])
    # Before both anchors show competence, use the .40 cap.
    if min(peak)<THRESHOLD:return CAPS.index(.4)
    # Once competent, use the largest safe contiguous grid prefix, max .6.
    slack=np.min(np.asarray(scores[:len(CAPS)])-np.asarray(peak)[None,:]+TOL,axis=1)
    if slack[0]<-1e-12:
        # Already below peak floor: prefer maximal worst-anchor slack; tie smaller step.
        return int(np.argmax(slack))
    bad=np.flatnonzero(slack<-1e-12)
    return int(bad[0]-1) if len(bad) else len(CAPS)-1


def local_boundary(scores, actual):
    """First tested radius with >5pp loss from the current state; no monotonicity assumption."""
    s=np.asarray(scores);r=np.asarray(actual);bad=np.flatnonzero(s<s[0]-TOL-1e-12)
    first=int(bad[0]) if len(bad) else None
    # Uncapped endpoint may lie between cap grid points; only sorted distinct grid matters.
    return dict(first_unsafe=None if first is None else float(r[first]),last_safe_prefix=float(r[first-1] if first is not None else r[-1]),reentry=bool(first is not None and np.any(s[first+1:]>=s[0]-TOL-1e-12)))


def run(seed,steps):
    torch.set_num_threads(1);torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(seed+1);prng=random.Random(seed+700);seen=set()
    # Independent root draws within generator, with disjoint labeled graph tuples.
    sets={'select':roots(rng,prng,seen,[16]*3),'guard':roots(rng,prng,seen,[16]*3),
          'audit_random':roots(rng,prng,seen,[16]*3),'audit_permutation':permutation_roots(rng,prng,seen,[16]*3),
          'readout':roots(rng,prng,seen,[48]*3),'transfer':permutation_roots(rng,prng,seen,[24]*3)}
    anchor_names=('select','guard');audit_names=('audit_random','audit_permutation')
    small_names=anchor_names+audit_names
    e={k:data(sets[k],('g','c'),12) for k in small_names}
    # One forward per candidate across both anchor sets; audit is separate.
    anchor=tuple(torch.cat([e[k][i] for k in anchor_names]) for i in range(3))
    ad=tuple(torch.cat([e[k][i] for k in audit_names]) for i in range(3))
    rd={k:data(sets[k],('g','c'),12) for k in ('readout','transfer')}
    def split_preds(p, names, ev):
        z=predict(model,p,ev);off=0;out={}
        for k in names:
            n=2*len(sets[k]);v=z[off:off+n];off+=n
            out[k]=dict(pred=v,**metrics(v,e[k],len(sets[k])))
        assert off==len(z);return out
    def final_readout(p):
        ans={}
        for k,v in rd.items():
            z=predict(model,p,v);ans[k]=dict(pred=z,**metrics(z,v,len(sets[k])))
        return ans
    model=Pointer();opt=torch.optim.Adam(model.parameters(),lr=.012);age=AGES[(seed-SEEDS[0])%4];initial_graphs=[]
    for t in range(age):
        g,s,y=make(rng,32,t%4,seen,4);initial_graphs.extend(g.tolist());opt.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(model(g,s,4).transpose(1,2),y).backward();opt.step()
    model=model.double();initial={k:v.detach().clone().requires_grad_() for k,v in model.named_parameters()}
    params={a:{k:v.detach().clone().requires_grad_() for k,v in initial.items()} for a in ARMS};base=split_preds(initial,anchor_names,anchor)
    peak={a:[base[k]['pair'] for k in anchor_names] for a in ARMS};hist={a:[] for a in ARMS};snaps={a:[] for a in ARMS};batches=[]
    for t in range(steps):
        rows=roots(rng,prng,seen,[5+int(i==t%3) for i in range(3)],train=True);batches.append(rows);train=data(rows,('g','c'),DEPTH)
        for a,p in params.items():
            g,loss=gradient(model,p,train);raw=-LR*g;raw_norm=float(raw.norm());actual=[min(r,raw_norm) for r in CAPS]+[raw_norm]
            qs=[move(p,raw*(r/max(raw_norm,1e-30))) for r in actual]
            anchors=[split_preds(q,anchor_names,anchor) for q in qs]
            scores=[[x[k]['pair'] for k in anchor_names] for x in anchors]
            peak[a]=[max(x,y) for x,y in zip(peak[a],scores[0])]
            old=peak[a].copy();j=choose(a,old,scores,actual);params[a]=qs[j];snaps[a].append(qs[j]);peak[a]=[max(x,y) for x,y in zip(old,scores[j])]
            # Audit candidates after policy selection; never feed the results to choose().
            audits=[split_preds(q,audit_names,ad) for q in qs] if a in ('cap20','adaptive') else None
            hist[a].append(dict(step=t+1,loss=loss,raw_norm=raw_norm,radii=actual,peak=old,choice=j,anchors=anchors,audit=audits,active=min(old)>=THRESHOLD,update_norm=actual[j]))
    return dict(seed=seed,age=age,steps=steps,sets=sets,initial_graphs=initial_graphs,batches=batches,baseline=final_readout(initial),arms={a:dict(history=hist[a],trajectory=[final_readout(q) for q in snaps[a]]) for a in ARMS})


def summarize(runs):
    arms={}
    for a in ARMS:
        obs={k:[outcome([r['baseline'][k]['pair']]+[s[k]['pair'] for s in r['arms'][a]['trajectory']]) for r in runs] for k in ('readout','transfer')}
        hist=[h for r in runs for h in r['arms'][a]['history']]
        arms[a]={k:dict(final=float(np.mean([v['final'] for v in vs])),area=float(np.mean([v['area'] for v in vs])),drawdown=float(np.mean([v['max_drawdown'] for v in vs])),entered=sum(v['entry'] is not None for v in vs),collapsed=sum(v['collapse'] for v in vs),recovered=sum(v['recovery'] for v in vs),entry_mean_censored=float(np.mean([v['entry'] if v['entry'] is not None else len(v['sequence']) for v in vs])),by_seed=vs) for k,vs in obs.items()}
        arms[a].update(mean_update_norm=float(np.mean([h['update_norm'] for h in hist])),active=sum(h['active'] for h in hist),constrained=sum(h['active'] and h['update_norm']+1e-12<h['radii'][len(CAPS)-1] for h in hist),rejected=sum(h['choice']==0 for h in hist),chosen_caps={str(j):sum(h['choice']==j for h in hist) for j in range(len(CAPS)+1)})
    boundary={}
    for a in ('cap20','adaptive'):
        rows=[h for r in runs for h in r['arms'][a]['history']]
        for k in ('audit_random','audit_permutation'):
            vals=[]
            for h in rows:
                # Only the sorted capped grid, exclude uncapped endpoint.
                scores=[x[k]['pair'] for x in h['audit'][:len(CAPS)]]
                if scores[0]<THRESHOLD:continue
                b=local_boundary(scores,h['radii'][:len(CAPS)])
                vals.append(dict(**b,raw_norm=h['raw_norm'],chosen=h['choice'],active=h['active'],scores=scores))
            boundary[a+':'+k]=dict(competent_states=len(vals),any_unsafe=sum(v['first_unsafe'] is not None for v in vals),reentry=sum(v['reentry'] for v in vals),unsafe_by_cap={str(c):sum(v['scores'][i]<v['scores'][0]-TOL-1e-12 for v in vals) for i,c in enumerate(CAPS)},mean_last_safe_prefix=float(np.mean([v['last_safe_prefix'] for v in vals])) if vals else None,rows=vals)
    d=[x['final']-y['final'] for x,y in zip(arms['adaptive']['readout']['by_seed'],arms['cap20']['readout']['by_seed'])]
    return dict(primary=PRIMARY,n_seeds=len(runs),baseline=float(np.mean([r['baseline']['readout']['pair'] for r in runs])),arms=arms,boundary=boundary,primary_delta=float(np.mean(d)),primary_by_seed=d,evidence='PUBLIC_DEVELOPMENT_ONLY; no sealed confirmation; training seed is unit')


def audit_receipt(receipt):
    assert summarize(receipt['runs'])==receipt['summary'];counts=dict(graph_variants=0,training_graphs=0,predictions=0,updates=0,candidate_states=0)
    for r in receipt['runs']:
        seen=set();ev={}
        for k,rows in r['sets'].items():
            for x in rows:
                g,c,h,s=[x[j] for j in ('g','c','h','s')];p=walk(g,s);on=set(p[:-1]);assert len(on)>=5 and min(2,len(on)-5)==x['stratum']
                ce=[i for i in range(N) if g[i]!=c[i]];he=[i for i in range(N) if g[i]!=h[i]]
                assert len(ce)==len(he)==1 and ce[0] in on and he[0] not in on
                assert walk(c,s)[-1]!=p[-1] and walk(h,s)[-1]==p[-1]
                if k in ('audit_permutation','transfer'):assert sorted(g)==list(range(N))
                for v in (g,c,h):assert tuple(v) not in seen;seen.add(tuple(v));counts['graph_variants']+=1
            ev[k]=data(rows,('g','c'),12)
        for g in r['initial_graphs']:assert tuple(g) not in seen;seen.add(tuple(g));counts['training_graphs']+=1
        for b in r['batches']:
            assert len(b)==16
            for x in b:
                g,c,s=x['g'],x['c'],x['s'];p=walk(g,s);q=walk(c,s);dif=[i for i in range(N) if g[i]!=c[i]]
                assert len(dif)==1 and dif[0] in p[:DEPTH] and p[8]!=q[8] and p[-1]!=q[-1]
                for v in (g,c):assert tuple(v) not in seen;seen.add(tuple(v));counts['training_graphs']+=1
        def check(k,x):
            assert len(x['pred'])==2*len(r['sets'][k]);assert metrics(x['pred'],ev[k],len(r['sets'][k]))=={j:x[j] for j in ('pair','original','edited')};counts['predictions']+=len(x['pred'])
        for k,x in r['baseline'].items():check(k,x)
        for a,v in r['arms'].items():
            old=[0.,0.]
            for t,h in enumerate(v['history']):
                assert h['step']==t+1 and np.allclose(h['radii'],[min(c,h['raw_norm']) for c in CAPS]+[h['raw_norm']]);assert len(h['anchors'])==len(CAPS)+1
                for x in h['anchors']:
                    for k,z in x.items():check(k,z)
                sc=[[x[k]['pair'] for k in ('select','guard')] for x in h['anchors']];old=[max(x,y) for x,y in zip(old,sc[0])]
                assert old==h['peak'] and h['active']==(min(old)>=THRESHOLD)
                j=choose(a,old,sc,h['radii']);assert j==h['choice'] and h['update_norm']==h['radii'][j];old=[max(x,y) for x,y in zip(old,sc[j])]
                if a in ('cap20','adaptive'):
                    assert len(h['audit'])==len(CAPS)+1
                    for x in h['audit']:
                        for k,z in x.items():check(k,z)
                else:assert h['audit'] is None
                counts['updates']+=1;counts['candidate_states']+=len(CAPS)+1
            for x in v['trajectory']:
                for k,z in x.items():check(k,z)
    return counts


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS));p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--audit',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(set(a.seeds))==len(a.seeds)<=12 or not 1<=a.steps<=48:p.error('bounded distinct seeds and fresh output')
    t=time.monotonic()
    if a.audit:r=audit_receipt(json.loads(a.audit.read_bytes()))
    else:
        runs=[]
        for s in a.seeds:
            row=run(s,a.steps);runs.append(row);print(json.dumps(dict(seed=s,initial=row['baseline']['readout']['pair'],final={k:v['trajectory'][-1]['readout']['pair'] for k,v in row['arms'].items()})),flush=True)
        r=dict(runs=runs,summary=summarize(runs),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),elapsed_seconds=time.monotonic()-t)
    with a.out.open('x') as f:json.dump(r,f,allow_nan=False)
    if a.audit:print(json.dumps(r),flush=True)
    else:print(json.dumps({k:v['readout']['final'] for k,v in r['summary']['arms'].items()}),flush=True)
