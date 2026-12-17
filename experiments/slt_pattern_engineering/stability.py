"""SLT-14: CPU-only developmental stability with matched batches.
Public development seeds; no confirmation or promotion. Standalone reference.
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
from torch.nn.utils import parameters_to_vector as pack

N, DEPTH, STEPS = 10, 8, 24
SEEDS = tuple(range(211, 219))
AGES = (44, 52, 60, 68)
ARMS = ('sgd', 'small_lr', 'clipped', 'projected', 'guarded', 'yoked')
LR, CAP, THRESHOLD, TOL, TAU = .5, .20, .75, .05, .5
FACTORS = (1., .5, .25, .125, 0.)
PRIMARY = 'projected minus clipped final R12 pair accuracy'


class Pointer(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(N, 12)
        self.query = nn.Linear(12, 12)
        self.cell = nn.GRUCell(12, 12)
        self.head = nn.Linear(12, N)

    def forward(self, graph, start, depth):
        h = self.emb(start)
        values = self.emb(graph)
        rows = []
        for _ in range(depth):
            a = (self.query(h) @ self.emb.weight.T / math.sqrt(12)).softmax(-1)
            h = self.cell(torch.bmm(a[:, None, :], values).squeeze(1), h)
            rows.append(self.head(h))
        return torch.stack(rows, 1)


def walk(g, s, depth=12):
    out = [s]
    for _ in range(depth):
        out.append(g[out[-1]])
    return out


def make(rng, n, kind, seen, depth):
    graphs, starts = [], []
    for _ in range(100000):
        if len(graphs) == n:
            break
        if kind == 0:
            g = torch.randint(N, (N,), generator=rng)
        elif kind == 1:
            g = torch.randperm(N, generator=rng)
        elif kind == 2:
            order = torch.randperm(N, generator=rng)
            g = torch.empty(N, dtype=torch.long)
            g[order] = order.roll(-1)
        else:
            pool = torch.randperm(N, generator=rng)[:4]
            g = pool[torch.randint(4, (N,), generator=rng)]
        key = tuple(g.tolist())
        if key in seen:
            continue
        seen.add(key)
        graphs.append(g)
        starts.append(torch.randint(N, (), generator=rng))
    assert len(graphs) == n
    graph, start = torch.stack(graphs), torch.stack(starts)
    y = torch.tensor([walk(g.tolist(), int(s), depth)[1:] for g, s in zip(graph, start)])
    return graph, start, y


def roots(rng, prng, seen, counts, train=False):
    groups = [[], [], []]
    for _ in range(40000):
        if all(len(g) == k for g, k in zip(groups, counts)):
            return [x for g in groups for x in g]
        g, s, _ = make(rng, 1, 0, seen, 12)
        g, s = g[0].tolist(), int(s[0])
        path = walk(g, s)
        on = set(path[:-1])
        if len(on) < 5 or len(on) == N:
            continue
        j = min(2, len(on)-5)
        if len(groups[j]) == counts[j]:
            continue
        edits, shams = [], []
        for u in range(N):
            for v in range(N):
                if v == g[u]:
                    continue
                e = g.copy(); e[u] = v
                if tuple(e) in seen:
                    continue
                p = walk(e, s)
                if u in on and p[-1] != path[-1] and (not train or (u in path[:DEPTH] and p[DEPTH] != path[DEPTH])):
                    edits.append(e)
                elif u not in on and p[-1] == path[-1]:
                    shams.append(e)
        if not edits or (not train and not shams):
            continue
        c = prng.choice(edits)
        seen.add(tuple(c))
        row = dict(g=g, c=c, s=s, stratum=j)
        if not train:
            h = prng.choice(shams); seen.add(tuple(h)); row['h'] = h
        groups[j].append(row)
    raise RuntimeError('generation cap')


def data(rows, keys, depth):
    g = torch.tensor([r[k] for k in keys for r in rows])
    s = torch.tensor([r['s'] for r in rows]).repeat(len(keys))
    y = torch.tensor([walk(x.tolist(), int(z), depth)[1:] for x, z in zip(g,s)])
    return g, s, y


def pack_state(p):
    return pack(list(p.values())).detach()


def move(p, d):
    q = {}; at = 0
    for k, v in p.items():
        n = v.numel(); q[k] = (v + d[at:at+n].reshape(v.shape)).detach().requires_grad_(); at += n
    assert at == d.numel()
    return q


def score_grad(model, p, dev):
    g,s,y=dev
    z=functional_call(model,p,(g,s,12))[:,-1]
    target=y[:,-1]
    hit=(z.argmax(-1)==target).reshape(2,-1)
    correct=z.gather(1,target[:,None]).squeeze(1)
    other=z.masked_fill(nn.functional.one_hot(target,N).bool(),-torch.inf).amax(1)
    margin=(correct-other).reshape(2,-1).amin(0)
    value=torch.sigmoid(margin/TAU).mean()
    grad=pack(torch.autograd.grad(value,tuple(p.values()))).detach()
    return float((hit[0]&hit[1]).double().mean()),float(value.detach()),grad


@torch.no_grad()
def devscore(model,p,dev):
    g,s,y=dev
    z=functional_call(model,p,(g,s,12))[:,-1]; hit=(z.argmax(-1)==y[:,-1]).reshape(2,-1)
    return float((hit[0]&hit[1]).double().mean())


def gradient(model,p,train):
    g,s,y=train
    loss=nn.functional.cross_entropy(functional_call(model,p,(g,s,DEPTH)).transpose(1,2),y)
    return pack(torch.autograd.grad(loss,tuple(p.values()))).detach(),float(loss.detach())


def clip(d):
    return d*min(1.,CAP/max(float(d.norm()),1e-15))


def project(d,a,active):
    # Project onto the halfspace a dot d >= 0, then restore the clipped norm
    # when the projected vector is nonzero. The norm cap is preserved.
    if not active or float(a@d)>=0 or float(a.norm())<1e-12:
        return d,False
    z=d-a*((a@d)/(a@a)); n=float(z.norm())
    return (z*(float(d.norm())/n) if n>1e-12 else torch.zeros_like(d)),True


def pick_guard(scores, peak, active):
    if not active:
        return 1.
    # Feasibility on the reused dev set only; zero is fallback, even if already below floor.
    return next((f for f,s in zip(FACTORS,scores) if s>=peak-TOL-1e-12),0.)


@torch.no_grad()
def readout(model,p,ev):
    g,s,y=ev
    z=functional_call(model,p,(g,s,16)); result={}
    for d in (8,12,16):
        pred=z[:,d-1].argmax(-1).reshape(3,-1); hit=pred==y[:,d-1].reshape(3,-1)
        result[str(d)]=dict(pair=float((hit[0]&hit[1]).double().mean()),original=float(hit[0].double().mean()),edited=float(hit[1].double().mean()),pred=pred.tolist())
    return result


def run(seed,steps):
    torch.set_num_threads(1);torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(seed+1);prng=random.Random(seed+700);seen=set()
    dev=roots(rng,prng,seen,[24]*3); ev=roots(rng,prng,seen,[48]*3)
    train_dev=data(dev,('g','c'),12); test=data(ev,('g','c','h'),16)
    model=Pointer();opt=torch.optim.Adam(model.parameters(),lr=.012);age=AGES[(seed-SEEDS[0])%4];initial_graphs=[]
    for t in range(age):
        g,s,y=make(rng,32,t%4,seen,4); initial_graphs.extend(g.tolist())
        opt.zero_grad(set_to_none=True);nn.functional.cross_entropy(model(g,s,4).transpose(1,2),y).backward();opt.step()
    model=model.double(); initial={k:v.detach().clone().requires_grad_() for k,v in model.named_parameters()}
    params={a:{k:v.detach().clone().requires_grad_() for k,v in initial.items()} for a in ARMS}
    peak={a:devscore(model,p,train_dev) for a,p in params.items()}
    history={a:[] for a in ARMS}; snapshots={a:[] for a in ARMS}; batches=[]
    for t in range(steps):
        counts=[5+int(i==t%3) for i in range(3)];rows=roots(rng,prng,seen,counts,train=True);batches.append(rows);batch=data(rows,('g','c'),DEPTH);factor=None
        for arm,p in params.items():
            g,loss=gradient(model,p,batch);before,smooth,a=score_grad(model,p,train_dev)
            peak[arm]=max(peak[arm],before); active=peak[arm]>=THRESHOLD
            raw=-LR*g; clipped=clip(raw); d=raw if arm=='sgd' else -.1*g if arm=='small_lr' else clipped
            changed=False
            if arm in ('projected','guarded'):
                d,changed=project(d,a,active)
            # All arms compute the same candidate dev evaluations; only guard uses them to choose.
            qs=[move(p,d*f) for f in FACTORS];scores=[devscore(model,q,train_dev) for q in qs]
            f=1.
            if arm=='guarded':
                f=pick_guard(scores,peak[arm],active);factor=f
            if arm=='yoked':
                assert factor is not None;f=factor
            q=qs[FACTORS.index(f)];after=scores[FACTORS.index(f)]
            row=dict(step=t+1,loss=loss,before=before,after=after,peak_before=peak[arm],smooth=smooth,active=active,projected=changed,raw_norm=float(raw.norm()),clipped_norm=float(clipped.norm()),direction_norm=float(d.norm()),update_norm=float((d*f).norm()),guard_grad_norm=float(a.norm()),dot_raw=float(a@raw),dot_direction=float(a@d),factor=f,candidate_scores=scores)
            assert all(math.isfinite(v) for v in row.values() if isinstance(v,(float,int)))
            history[arm].append(row);peak[arm]=max(peak[arm],after);params[arm]=q;snapshots[arm].append(q)
    # Evaluate the entire fixed schedule only after training finishes. Never used for any decision.
    baseline=readout(model,initial,test)
    arms={a:dict(history=history[a],trajectory=[readout(model,p,test) for p in snapshots[a]]) for a in ARMS}
    return dict(seed=seed,age=age,steps=steps,dev=dev,readout=ev,initial_graphs=initial_graphs,batches=batches,baseline=baseline,arms=arms)


def outcome(seq):
    v=np.asarray(seq); peak=np.maximum.accumulate(v)
    enters=np.flatnonzero(v>=THRESHOLD)
    collapse=bool(np.any(v[enters[0]:]<.5)) if len(enters) else False
    # A recovered collapse means a subsequent return to the competence threshold.
    recovery=False
    if collapse:
        first_bad=enters[0]+np.flatnonzero(v[enters[0]:]<.5)[0]
        recovery=bool(np.any(v[first_bad+1:]>=THRESHOLD))
    return dict(final=float(v[-1]),area=float(v[1:].mean()),max_drawdown=float((peak-v).max()),entry=int(enters[0]) if len(enters) else None,collapse=collapse,recovery=recovery,sequence=v.tolist())


def summarize(runs):
    out={}
    for arm in ARMS:
        rows=[outcome([r['baseline']['12']['pair']]+[v['12']['pair'] for v in r['arms'][arm]['trajectory']]) for r in runs]
        hist=[h for r in runs for h in r['arms'][arm]['history']]
        out[arm]=dict(final=float(np.mean([r['final'] for r in rows])),area=float(np.mean([r['area'] for r in rows])),drawdown=float(np.mean([r['max_drawdown'] for r in rows])),entered=sum(r['entry'] is not None for r in rows),collapsed=sum(r['collapse'] for r in rows),recovered=sum(r['recovery'] for r in rows),active=sum(h['active'] for h in hist),projected=sum(h['projected'] for h in hist),reduced=sum(h['factor']<1 for h in hist),rejected=sum(h['factor']==0 for h in hist),mean_update_norm=float(np.mean([h['update_norm'] for h in hist])),by_seed=rows)
    return dict(primary=PRIMARY,n_seeds=len(runs),n_readout_roots=sum(len(r['readout']) for r in runs),baseline=float(np.mean([r['baseline']['12']['pair'] for r in runs])),arms=out,primary_delta=out['projected']['final']-out['clipped']['final'],primary_by_seed=[a['final']-b['final'] for a,b in zip(out['projected']['by_seed'],out['clipped']['by_seed'])],evidence='PUBLIC_DEVELOPMENT_ONLY; training seeds are units; readout never used in controller')


def audit_receipt(receipt):
    assert summarize(receipt['runs'])==receipt['summary']; counts=dict(eval_graphs=0,training_graphs=0,predictions=0,updates=0)
    for r in receipt['runs']:
        seen=set()
        def verify(rows,train):
            for x in rows:
                path=walk(x['g'],x['s']); on=set(path[:-1]); changed=walk(x['c'],x['s']); dif=[i for i,(a,b) in enumerate(zip(x['g'],x['c'])) if a!=b]
                assert len(on)>=5 and min(2,len(on)-5)==x['stratum'] and len(dif)==1 and dif[0] in on and changed[-1]!=path[-1]
                if train:assert dif[0] in path[:DEPTH] and changed[DEPTH]!=path[DEPTH]
                else:
                    h=[i for i,(a,b) in enumerate(zip(x['g'],x['h'])) if a!=b];assert len(h)==1 and h[0] not in on and walk(x['h'],x['s'])[-1]==path[-1]
                for k in ('g','c') if train else ('g','c','h'):
                    assert tuple(x[k]) not in seen;seen.add(tuple(x[k]));counts['training_graphs' if train else 'eval_graphs']+=1
        verify(r['dev'],False);verify(r['readout'],False)
        for g in r['initial_graphs']:
            assert tuple(g) not in seen;seen.add(tuple(g));counts['training_graphs']+=1
        for b in r['batches']: assert len(b)==16;verify(b,True)
        labels={str(d):np.asarray([[walk(x[k],x['s'],d)[-1] for x in r['readout']] for k in ('g','c','h')]) for d in (8,12,16)}
        for obs in [r['baseline'],*[v for arm in r['arms'].values() for v in arm['trajectory']]]:
            for d,y in labels.items():
                z=obs[d];p=np.asarray(z['pred']);assert p.shape==y.shape;hit=p==y;assert z['pair']==(hit[0]&hit[1]).mean() and z['original']==hit[0].mean() and z['edited']==hit[1].mean();counts['predictions']+=p.size
        for name,arm in r['arms'].items():
            prior=0.
            for i,h in enumerate(arm['history']):
                assert h['step']==i+1 and h['active']==(h['peak_before']>=THRESHOLD) and h['peak_before']>=max(prior,h['before'])-1e-12
                prior=max(h['peak_before'],h['after']);assert h['candidate_scores'][-1]==h['before'] and h['candidate_scores'][FACTORS.index(h['factor'])]==h['after']
                if name=='guarded':assert h['factor']==pick_guard(h['candidate_scores'],h['peak_before'],h['active'])
                elif name=='yoked':assert h['factor']==r['arms']['guarded']['history'][i]['factor']
                else:assert h['factor']==1.
                if name in ('projected','guarded','clipped','yoked'):assert h['direction_norm']<=CAP+1e-10
                if h['projected']:assert h['dot_direction']>=-1e-9 and h['active'] and h['dot_raw']<0
                assert np.isclose(h['update_norm'],h['factor']*h['direction_norm']);counts['updates']+=1
    return counts


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS));p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--audit',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(set(a.seeds))==len(a.seeds)<=8 or not 1<=a.steps<=48:p.error('bounded distinct seeds and fresh output')
    t=time.monotonic()
    if a.audit: result=audit_receipt(json.loads(a.audit.read_bytes()))
    else:
        runs=[]
        for s in a.seeds:
            r=run(s,a.steps);runs.append(r);print(json.dumps({'seed':s,'baseline':r['baseline']['12']['pair'],'final':{k:v['trajectory'][-1]['12']['pair'] for k,v in r['arms'].items()}}),flush=True)
        result=dict(runs=runs,summary=summarize(runs),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),elapsed_seconds=time.monotonic()-t)
    with a.out.open('x') as f:json.dump(result,f,allow_nan=False)
    print(json.dumps(result.get('summary',result),indent=2),flush=True)
