"""SLT-BPD-02: phase-weighted verified trace supervision, SVD proxy only."""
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

from stability import N, Pointer, data, make, move, roots, walk

SEEDS = tuple(range(261, 269))
AGES = (44, 52, 60, 68)
ARMS = ('ce', 'terminal', 'full', 'phase', 'time_shift', 'pooled', 'random_basis', 'random_a', 'random_b')
D, R, STEPS, RANK, LR, CAP, AUX = 8, 12, 24, 4, .5, .4, .5
SITE = 'query.weight'
MASS = np.arange(1, D+1, dtype=float) / (D*(D+1)/2)


class VirtualPointer(Pointer):
    def forward(self, graph, start, depth, virtual=None):
        h = self.emb(start)
        values = self.emb(graph)
        rows = []
        for t in range(depth):
            q = self.query(h) if virtual is None else nn.functional.linear(h, virtual[t], self.query.bias)
            a = (q @ self.emb.weight.T / math.sqrt(12)).softmax(-1)
            h = self.cell(torch.bmm(a[:, None, :], values).squeeze(1), h)
            rows.append(self.head(h))
        return torch.stack(rows, 1)


def value(z, target):
    correct = z.gather(1, target[:, None]).squeeze(1)
    rival = z.masked_fill(nn.functional.one_hot(target, N).bool(), -torch.inf).logsumexp(1)
    m = (correct-rival).reshape(2, -1)
    return torch.sigmoid(-(torch.logsumexp(-m/.5, dim=0)-math.log(2))).mean()


def gradients(model, p, train, anchor):
    # The virtual tensor stays attached to W, so both the local and tied
    # gradients are returned by the same backward traversal.
    k = list(p).index(SITE)
    v = p[SITE][None].expand(R, -1, -1)
    g, s, y = anchor
    obj = value(functional_call(model, p, (g, s, R, v))[:, -1], y[:, -1])
    pg, *a = torch.autograd.grad(obj, (v, *p.values()))
    err = float((pg.sum(0)-a[k]).abs().max())
    v = p[SITE][None].expand(D, -1, -1)
    g, s, y = train
    z = functional_call(model, p, (g, s, D, v))
    ls = nn.functional.cross_entropy(z.transpose(1, 2), y, reduction='none').mean(0)
    gs, hs = [], []
    for t, loss in enumerate(ls):
        h, *b = torch.autograd.grad(loss, (v, *p.values()), retain_graph=t+1<D)
        err = max(err, float((h.sum(0)-b[k]).abs().max()))
        assert float(h[t+1:].abs().max()) == 0 if t+1<D else True
        gs.append(pack(b).detach()); hs.append(h[t].detach())
    assert err < 1e-10
    return pack(a).detach(), pg.detach(), torch.stack(gs), torch.stack(hs), ls.detach(), err


def contract(c, h, v, u):
    """Physical Gram contraction for arbitrary independent rank-one directions."""
    v, u = v/v.norm(dim=0), u/u.norm(dim=1)[:, None]
    gram = (v.T@v)*(u@u.T)
    if int(torch.linalg.matrix_rank(gram, atol=1e-10, rtol=1e-10)) != gram.shape[0]:
        raise ValueError('dependent dictionary')
    cp = torch.einsum('roi,ko,ik->rk', c, u, v)
    hp = torch.einsum('roi,ko,ik->rk', h, u, v)
    return cp, torch.linalg.solve(gram, hp.T).T


def scores(p, a, pg, gs, hs, seed, shift):
    u, _, vh = torch.linalg.svd(p[SITE].detach(), full_matrices=False)
    rng = torch.Generator().manual_seed(seed)
    ru = torch.linalg.qr(torch.randn(u.shape[0], RANK, generator=rng, dtype=u.dtype)).Q
    rv = torch.linalg.qr(torch.randn(vh.shape[1], RANK, generator=rng, dtype=u.dtype)).Q
    c, h = contract(pg[:D], hs, vh[:RANK].T, u[:, :RANK].T)
    rc, rh = contract(pg[:D], hs, rv, ru.T)
    out = dict(full=-(gs@a), phase=-(c*h).sum(1), time_shift=-(c.roll(shift, 0)*h).sum(1), pooled=-(c.mean(0)*h).sum(1), random_basis=-(rc*rh).sum(1))
    return {k:v.tolist() for k,v in out.items()}, dict(C=c.tolist(), H=h.tolist(), random_C=rc.tolist(), random_H=rh.tolist())


def weights(arm, score, sham):
    if arm=='ce': return np.ones(D)/D
    if arm=='terminal': return np.eye(D)[-1]
    if arm in ('random_a','random_b'): return MASS[np.array(sham[int(arm[-1]=='b')])]
    w = np.empty(D); w[np.argsort(score[arm], kind='stable')] = MASS
    return w


def displacement(gs, w, arm):
    base = gs.mean(0); bn = float(base.norm())
    aux = torch.tensor(w, dtype=gs.dtype)@gs; an = float(aux.norm())
    direction = base if arm=='ce' else base+AUX*bn*aux/max(an, 1e-15)
    d = -min(LR*bn, CAP)*direction/max(float(direction.norm()), 1e-15)
    return d, bn, an


@torch.no_grad()
def observe(model, p, panel):
    g,s,y=panel; z=functional_call(model,p,(g,s,R))[:, -1]; pred=z.argmax(1).reshape(2,-1); hit=pred==y[:,-1].reshape(2,-1)
    return dict(pair=float((hit[0]&hit[1]).double().mean()), original=float(hit[0].double().mean()), edited=float(hit[1].double().mean()), pred=pred.tolist(), smooth=float(value(z,y[:,-1])))


def run(seed, steps):
    torch.set_num_threads(1); torch.manual_seed(seed); rng=torch.Generator().manual_seed(seed+1); prng=random.Random(seed+700); nrng=np.random.default_rng(seed+900); seen=set()
    anchor=roots(rng,prng,seen,[24]*3); readout=roots(rng,prng,seen,[48]*3); audits=[roots(rng,prng,seen,[12]*3) for _ in range(steps)]
    ap=data(anchor,('g','c'),R); ep=data(readout,('g','c'),R); model=VirtualPointer(); opt=torch.optim.Adam(model.parameters(),lr=.012); age=AGES[(seed-SEEDS[0])%4]; initial_graphs=[]
    for t in range(age):
        g,s,y=make(rng,32,t%4,seen,4);initial_graphs.extend(g.tolist());opt.zero_grad(set_to_none=True);nn.functional.cross_entropy(model(g,s,4).transpose(1,2),y).backward();opt.step()
    model=model.double(); initial={k:v.detach().clone().requires_grad_() for k,v in model.named_parameters()}; ps={a:{k:v.detach().clone().requires_grad_() for k,v in initial.items()} for a in ARMS}; histories={a:[] for a in ARMS}; batches=[]; local=[]
    for t in range(steps):
        rows=roots(rng,prng,seen,[5+int(i==t%3) for i in range(3)],train=True); batches.append(rows); train=data(rows,('g','c'),D); shift=int(nrng.integers(1,D)); sham=[nrng.permutation(D).tolist() for _ in range(2)]
        for arm,p in ps.items():
            a,pg,gs,hs,ls,err=gradients(model,p,train,ap); score,bank=scores(p,a,pg,gs,hs,seed*100+t,shift); w=weights(arm,score,sham); d,bn,an=displacement(gs,w,arm)
            if arm=='ce':
                panel=data(audits[t],('g','c'),R); before=observe(model,p,panel); obs={}; predicted={}
                for k in ARMS:
                    dk,_,_=displacement(gs,weights(k,score,sham),k); obs[k]=observe(model,move(p,dk),panel); predicted[k]=float(a@dk)
                local.append(dict(before=before,after=obs,predicted=predicted))
            histories[arm].append(dict(step=t+1,shift=shift,sham=sham,score=score,bank=bank,weights=w.tolist(),losses=ls.tolist(),base_norm=bn,aux_norm=an,step_norm=float(d.norm()),closure=err,predicted=float(a@d)))
            ps[arm]=move(p,d)
    return dict(seed=seed,age=age,steps=steps,anchor=anchor,readout=readout,audits=audits,batches=batches,initial_graphs=initial_graphs,baseline=observe(model,initial,ep),arms={a:dict(final=observe(model,p,ep),history=histories[a]) for a,p in ps.items()},local=local)


def summarize(runs):
    by_seed={a:[r['arms'][a]['final']['pair'] for r in runs] for a in ARMS}; final={a:float(np.mean(v)) for a,v in by_seed.items()}; local=[x for r in runs for x in r['local']]
    return dict(seeds=len(runs),steps=runs[0]['steps'],baseline=float(np.mean([r['baseline']['pair'] for r in runs])),final=final,by_seed=by_seed,primary_by_seed=(np.array(by_seed['phase'])-by_seed['time_shift']).tolist(),local_exact={a:float(np.mean([x['after'][a]['pair']-x['before']['pair'] for x in local])) for a in ARMS},local_smooth={a:float(np.mean([x['after'][a]['smooth']-x['before']['smooth'] for x in local])) for a in ARMS},max_closure=max(h['closure'] for r in runs for a in ARMS for h in r['arms'][a]['history']),evidence='PUBLIC_DEVELOPMENT_ONLY; SVD phase-credit proxy, no learned native BPD')


def audit(receipt):
    assert summarize(receipt['runs'])==receipt['summary']; counts=dict(graphs=0,predictions=0,updates=0)
    for r in receipt['runs']:
        seen=set()
        def add(g):
            assert tuple(g) not in seen;seen.add(tuple(g));counts['graphs']+=1
        def verify(rows,train):
            for x in rows:
                p=walk(x['g'],x['s']); q=walk(x['c'],x['s']); dif=[i for i,(a,b) in enumerate(zip(x['g'],x['c'])) if a!=b]
                assert len(dif)==1 and dif[0] in p[:-1] and q[-1]!=p[-1] and len(set(p[:-1]))>=5 and x['stratum']==min(2,len(set(p[:-1]))-5)
                if train: assert dif[0] in p[:D] and q[D]!=p[D]
                else:
                    hd=[i for i,(a,b) in enumerate(zip(x['g'],x['h'])) if a!=b];assert len(hd)==1 and hd[0] not in p[:-1] and walk(x['h'],x['s'])[-1]==p[-1]
                for k in ('g','c') if train else ('g','c','h'):add(x[k])
        for x in (r['anchor'],r['readout'],*r['audits']):verify(x,False)
        for g in r['initial_graphs']:add(g)
        for b in r['batches']:assert len(b)==16;verify(b,True)
        def check(obs,rows):
            y=np.array([[walk(x[k],x['s'])[-1] for x in rows] for k in ('g','c')]);pred=np.array(obs['pred']);assert pred.shape==y.shape;h=pred==y
            assert obs['pair']==(h[0]&h[1]).mean() and obs['original']==h[0].mean() and obs['edited']==h[1].mean() and 0<=obs['smooth']<=1;counts['predictions']+=pred.size
        check(r['baseline'],r['readout'])
        for arm,a in r['arms'].items():
            check(a['final'],r['readout']);assert len(a['history'])==r['steps']
            for h in a['history']:
                c=np.array(h['bank']['C']); b=np.array(h['bank']['H']);rc=np.array(h['bank']['random_C']);rb=np.array(h['bank']['random_H']);shift=h['shift']
                for k,v in [('phase',-(c*b).sum(1)),('time_shift',-(np.roll(c,shift,axis=0)*b).sum(1)),('pooled',-(c.mean(0)*b).sum(1)),('random_basis',-(rc*rb).sum(1))]:assert np.allclose(h['score'][k],v,rtol=1e-10,atol=1e-12)
                assert np.array_equal(h['weights'],weights(arm,h['score'],h['sham'])) and abs(sum(h['weights'])-1)<1e-12 and np.isclose(h['step_norm'],min(LR*h['base_norm'],CAP),rtol=1e-10,atol=1e-12) and h['closure']<1e-10;counts['updates']+=1
        for panel,h in zip(r['audits'],r['local']):
            check(h['before'],panel)
            for x in h['after'].values():check(x,panel)
    return counts


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS));p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--audit',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(set(a.seeds))==len(a.seeds)<=8 or not 1<=a.steps<=STEPS:p.error('fresh output and bounded distinct seeds')
    t=time.monotonic()
    if a.audit: result=audit(json.loads(a.audit.read_bytes()))
    else:
        rows=[]
        for s in a.seeds:
            rows.append(run(s,a.steps));print(json.dumps(summarize([rows[-1]])),flush=True)
        result=dict(runs=rows,summary=summarize(rows),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),elapsed_seconds=time.monotonic()-t)
    with a.out.open('x') as f:json.dump(result,f,allow_nan=False)
    print(json.dumps(result.get('summary',result),indent=2),flush=True)
