"""SLT-12 public development: oracle-generated counterfactual curricula.
All branches use the same train-only candidate pools and matched graph/update budgets.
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
from torch.func import functional_call

from amortized import N, LR, Pointer, make, strata, walk, audit, tensors
from sustained import observe
from finite_dose import flatten

SEEDS = tuple(range(191, 199))
AGES = (40, 44, 48, 52)
H, DEPTH, BLOCKS, POOL, EDITS = 8, 8, 3, 16, 3
SPLITS = ('select', 'guard', 'audit')
CANDIDATES = ('random', 'unpaired', 'hard', 'repair', 'difficulty', 'same_root')
ARMS = (*CANDIDATES, 'guarded', 'yoked')
PRIMARY = 'repair minus difficulty-matched final R12 pair accuracy'


def train_pool(rng, prng, seen):
    groups = [[], [], []]
    for _ in range(40000):
        if all(len(g) == POOL for g in groups):
            return groups
        g, s, _ = make(rng, 1, 0, seen, 12)
        g, s = g[0].tolist(), int(s[0]); path = walk(g, s, 12)
        on = set(path[:-1]); early = set(path[:DEPTH])
        if len(on) < 5 or len(on) == N:
            continue
        j = min(2, len(on)-5)
        if len(groups[j]) == POOL:
            continue
        edits = []
        for u in sorted(early):
            for v in range(N):
                if v == g[u]:
                    continue
                e = g.copy(); e[u] = v
                if tuple(e) in seen:
                    continue
                p = walk(e, s, 12)
                if p[DEPTH] != path[DEPTH] and p[-1] != path[-1]:
                    edits.append(e)
        if len(edits) < EDITS:
            continue
        variants = prng.sample(edits, EDITS)
        seen.update(tuple(x) for x in variants)
        groups[j].append(dict(g=g, s=s, edits=variants))
    raise RuntimeError('training pool cap')


def pack(groups):
    rows = [(g, r['s']) for group in groups for r in group for g in [r['g'], *r['edits']]]
    return (torch.tensor([g for g,s in rows]), torch.tensor([s for g,s in rows]),
            torch.tensor([walk(g,s,DEPTH)[1:] for g,s in rows]))


def score_pool(model,p,data):
    g,s,y = data
    with torch.no_grad():
        z = functional_call(model,p,(g,s,DEPTH))
        ce = nn.functional.cross_entropy(z.transpose(1,2),y,reduction='none').mean(1)
        l = z[:,-1]; true = l.gather(1,y[:,-1,None]).squeeze(1)
        rival = l.masked_fill(nn.functional.one_hot(y[:,-1],N).bool(),-torch.inf).amax(1)
        margin = true-rival; hit = l.argmax(1)==y[:,-1]
    shape = (3,POOL,EDITS+1)
    return dict(ce=ce.reshape(shape).tolist(),margin=margin.reshape(shape).tolist(),hit=hit.reshape(shape).tolist())


def choices(score, order, rand_edit, step):
    """Select 16 roots per batch (6/5/5 rotate). Every selected item is 2 graphs.
    Difficulty matching is greedy nearest pair trajectory CE in the same stratum;
    distinct root from repair set, not guaranteed exact equality.
    """
    ce=np.asarray(score['ce']); m=np.asarray(score['margin']); hit=np.asarray(score['hit']); out={a:[] for a in CANDIDATES}
    for j in range(3):
        n=5+int(j==step%3); perm=order[j]; rand=rand_edit[j]
        random_pairs=[(int(i),int(rand[i])) for i in perm[:n]]
        other=[(int(i),int(rand[i])) for i in perm[n:2*n]]
        hard=[]; repair=[]
        for i in range(POOL):
            e=max(range(1,EDITS+1), key=lambda e:(ce[j,i,e],-e))
            hard.append((i,e))
            e=max(range(1,EDITS+1),key=lambda e:(int(hit[j,i,0] and not hit[j,i,e]),m[j,i,0]-m[j,i,e],-e))
            repair.append((i,e))
        hard.sort(key=lambda x:-(ce[j,x[0],0]+ce[j,x[0],x[1]]))
        repair.sort(key=lambda x:(-int(hit[j,x[0],0] and not hit[j,x[0],x[1]]),-(m[j,x[0],0]-m[j,x[0],x[1]])))
        hard,repair=hard[:n],repair[:n]
        avail=[int(i) for i in perm if i not in {x[0] for x in repair}]; matched=[]
        for i,e in repair:
            target=(ce[j,i,0]+ce[j,i,e])/2
            a,b=min(((a,b) for a in avail for b in range(1,EDITS+1)),key=lambda x:abs((ce[j,x[0],0]+ce[j,x[0],x[1]])/2-target))
            matched.append((a,b));avail.remove(a)
        same=[(i,int(rand[i])) for i,e in repair]
        for a,pairs in [('random',random_pairs),('hard',hard),('repair',repair),('difficulty',matched),('same_root',same)]:
            out[a].extend([[j,i,0,i,e] for i,e in pairs])
        out['unpaired'].extend([[j,i,0,k,e] for (i,_),(k,e) in zip(random_pairs,other)])
    assert all(len(x)==16 for x in out.values())
    return out


def indices(rows):
    return torch.tensor([((j*POOL+i)*(EDITS+1)+k) for j,i,k,a,b in rows for i,k in [(i,k),(a,b)]])


def rollout(model,p,data,ids):
    for d,rows in zip(data,ids):
        idx=indices(rows);g,s,y=(x[idx] for x in d)
        z=functional_call(model,p,(g,s,DEPTH)); loss=nn.functional.cross_entropy(z.transpose(1,2),y)
        grad=torch.autograd.grad(loss,tuple(p.values()))
        p={k:(v-LR*d).detach().requires_grad_() for (k,v),d in zip(p.items(),grad)}
    return p


def guard_choice(curves):
    return 'repair' if all(curves['repair'][s]['paired']>curves['random'][s]['paired'] for s in ('select','guard')) else 'random'


def run(seed,blocks):
    torch.set_num_threads(1);torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(seed+1);prng=random.Random(seed+700);nrng=np.random.default_rng(seed+900);seen=set()
    worlds=[{s:strata(rng,prng,seen,24) for s in SPLITS} for _ in range(blocks)];readout=strata(rng,prng,seen,48)
    verified=audit([readout,*[v for w in worlds for v in w.values()]])
    model=Pointer();opt=torch.optim.Adam(model.parameters(),lr=.012);age=AGES[(seed-SEEDS[0])%len(AGES)];initial_graphs=[]
    for t in range(age):
        g,s,y=make(rng,32,t%4,seen,4);initial_graphs.extend(g.tolist());opt.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(model(g,s,4).transpose(1,2),y).backward();opt.step()
    model=model.double();initial={k:v.detach().clone().requires_grad_() for k,v in model.named_parameters()}
    params={a:{k:v.detach().clone().requires_grad_() for k,v in initial.items()} for a in ARMS};hist={a:[] for a in ARMS};pools=[]
    for t,w in enumerate(worlds):
        pool=[train_pool(rng,prng,seen) for _ in range(H)];pools.append(pool);data=[pack(g) for g in pool]
        orders=[[nrng.permutation(POOL).tolist() for _ in range(3)] for _ in range(H)]
        rande=[nrng.integers(1,EDITS+1,size=(3,POOL)).tolist() for _ in range(H)]
        groups={s:flatten(v) for s,v in w.items()};pre={s:g for s,g in groups.items() if s!='audit'};pd=tensors([w[s][i] for s in pre for i in range(3)]);ad=tensors(w['audit']); guarded_choice=None
        for arm,p in params.items():
            scores=[score_pool(model,p,d) for d in data];plans=[choices(s,o,e,i) for i,(s,o,e) in enumerate(zip(scores,orders,rande))]
            states={};curves={}
            for a in CANDIDATES:
                q=rollout(model,p,data,[x[a] for x in plans]);states[a]=q;curves[a]=observe(model,q,pd,pre)
            if arm=='guarded':
                key=guard_choice(curves);guarded_choice=key
            elif arm=='yoked':
                assert guarded_choice is not None
                key='difficulty' if guarded_choice=='repair' else 'random'
            else:key=arm
            params[arm]=states[key]
            for a,q in states.items():curves[a].update(observe(model,q,ad,{'audit':groups['audit']}))
            hist[arm].append(dict(block=t,choice=key,scores=scores,plans=plans,curves=curves))
        # Include the shared candidate-generation randomness, independent of arms.
        for a in ARMS:hist[a][-1].update(orders=orders,random_edits=rande)
    rd={'readout':flatten(readout)};data=tensors(readout)
    return dict(seed=seed,age=age,blocks=blocks,worlds=worlds,readout=readout,pools=pools,initial_graphs=initial_graphs,verified_eval_variants=verified,baseline=observe(model,initial,data,rd)['readout'],arms={a:dict(observe(model,p,data,rd)['readout'],history=hist[a]) for a,p in params.items()})


def summarize(runs):
    arms={}
    for a in ARMS:
        arms[a]=dict(paired=float(np.mean([r['arms'][a]['paired'] for r in runs])),delta_vs_random=[r['arms'][a]['paired']-r['arms']['random']['paired'] for r in runs],delta_vs_difficulty=[r['arms'][a]['paired']-r['arms']['difficulty']['paired'] for r in runs],selected={c:sum(h['choice']==c for r in runs for h in r['arms'][a]['history']) for c in CANDIDATES})
    hs=[h for r in runs for h in r['arms']['random']['history']];local={}
    for a in CANDIDATES:
        delta=[h['curves'][a]['audit']['paired']-h['curves']['random']['audit']['paired'] for h in hs]
        local[a]=dict(mean=float(np.mean(delta)),positive=sum(x>0 for x in delta),negative=sum(x<0 for x in delta))
    oracle=[max(h['curves'][a]['audit']['paired']-h['curves']['random']['audit']['paired'] for a in CANDIDATES) for h in hs]
    gaps=[];flips={a:[] for a in ('random','repair','difficulty','same_root','hard')}
    for h in hs:
        for s,p in zip(h['scores'],h['plans']):
            ce=np.asarray(s['ce']);hit=np.asarray(s['hit']);avg=lambda a:np.mean([(ce[j,i,k]+ce[j,b,e])/2 for j,i,k,b,e in p[a]])
            gaps.append(float(avg('difficulty')-avg('repair')))
            for a in flips:flips[a].append(float(np.mean([hit[j,i,k] and not hit[j,b,e] for j,i,k,b,e in p[a]])))
    return dict(seeds=len(runs),checkpoints=len(hs),primary=PRIMARY,baseline=float(np.mean([r['baseline']['paired'] for r in runs])),arms=arms,local_audit=local,oracle_ceiling=dict(mean=float(np.mean(oracle)),positive=sum(x>0 for x in oracle),at_least_5pp=sum(x>=.05 for x in oracle)),difficulty_minus_repair_mean_train_ce=float(np.mean(gaps)),repairable_flip_fraction={a:float(np.mean(x)) for a,x in flips.items()},evidence='PUBLIC_DEVELOPMENT_ONLY; finite action envelope; nested graph roots and training seeds')


def audit_receipt(receipt):
    assert summarize(receipt['runs'])==receipt['summary']; counts=dict(eval_variants=0,train_candidate_variants=0,initial_graphs=0,predictions=0,decisions=0,candidate_rollouts=0,selected_training_graph_presentations=0)
    for r in receipt['runs']:
        worlds=[r['readout'],*[v for w in r['worlds'] for v in w.values()]];counts['eval_variants']+=audit(worlds)
        seen={tuple(x[k]) for gs in worlds for g in gs for x in g for k in ('g','c','h')}
        for g in r['initial_graphs']:
            assert tuple(g) not in seen;seen.add(tuple(g));counts['initial_graphs']+=1
        for pool in r['pools']:
            for groups in pool:
                for j,group in enumerate(groups):
                    assert len(group)==POOL
                    for x in group:
                        path=walk(x['g'],x['s'],12);assert len(set(path[:-1]))>=5 and min(2,len(set(path[:-1]))-5)==j
                        assert len(x['edits'])==EDITS
                        for g in x['edits']:
                            edit=[i for i,(a,b) in enumerate(zip(x['g'],g)) if a!=b];assert len(edit)==1 and edit[0] in path[:DEPTH]
                            trail=walk(g,x['s'],12);assert trail[DEPTH]!=path[DEPTH] and trail[-1]!=path[-1]
                        for g in [x['g'],*x['edits']]:
                            assert tuple(g) not in seen;seen.add(tuple(g));counts['train_candidate_variants']+=1
        def check(x,group):
            labels=np.asarray([[r[k] for r in group] for k in ('y','yc','y')]);pred=np.asarray(x['pred']);assert pred.shape==labels.shape;hit=pred==labels
            pair=hit[0]&hit[1];m=np.asarray(x['margin']);assert np.all(pair[m>0]) and not np.any(pair[m<0]);assert x['paired']==pair.mean() and x['accuracy']==hit[0].mean() and x['sham_correct']==(hit[0]&hit[2]).mean();assert np.isclose(x['boundary'],np.mean(1/(1+np.exp(np.clip(-m/.5,-700,700)))));counts['predictions']+=pred.size
        check(r['baseline'],flatten(r['readout']))
        for arm in ARMS:
            a=r['arms'][arm];check(a,flatten(r['readout']))
            for t,h in enumerate(a['history']):
                assert h['block']==t and len(h['plans'])==H
                for i,(s,o,e,p) in enumerate(zip(h['scores'],h['orders'],h['random_edits'],h['plans'])):
                    assert all(sorted(x)==list(range(POOL)) for x in o);assert np.isfinite(np.asarray(s['ce'])).all() and np.isfinite(np.asarray(s['margin'])).all()
                    assert p==choices(s,o,e,i)
                    for name,rows in p.items():
                        assert len(rows)==16;idx=indices(rows).tolist();assert len(idx)==len(set(idx))==32
                expected=guard_choice(h['curves']) if arm=='guarded' else ('difficulty' if r['arms']['guarded']['history'][t]['choice']=='repair' else 'random') if arm=='yoked' else arm
                assert h['choice']==expected
                for a,v in h['curves'].items():
                    for split,q in v.items():check(q,flatten(r['worlds'][t][split]))
                    counts['candidate_rollouts']+=1
                counts['decisions']+=1;counts['selected_training_graph_presentations']+=H*32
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
