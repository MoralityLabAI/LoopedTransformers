"""SLT-BPD-01: public CPU component-response proxy and revision selection.
Uses an SVD dictionary, not a trained BPD factor fit or pretrained LM.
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

from stability import N, Pointer, data, make, move, roots, walk

SEEDS = tuple(range(251, 259))
ARMS = ('uniform', 'uniform_repeat', 'loss', 'full', 'component', 'random_basis')
AGES = (44, 52, 60, 68)
STEPS, CANDIDATES, DEPTH, TARGET, RANK, CAP, LR = 24, 4, 8, 12, 4, .4, .5
SITE = 'query.weight'
PRIMARY = 'component minus full final R12 pair accuracy'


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


def digest(p):
    h = hashlib.sha256()
    for k, v in sorted(p.items()):
        h.update(k.encode()); h.update(str(tuple(v.shape)).encode()); h.update(str(v.dtype).encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def normalize_factors(v, u):
    # W = (V U)^T; normalize individual outer products before solving Gram.
    if v.ndim != 2 or u.ndim != 2 or v.shape[1] != u.shape[0] or not v.shape[1]:
        raise ValueError('factor shapes')
    v, u = v.double(), u.double()
    vn, un = v.norm(dim=0), u.norm(dim=1)
    if not bool(torch.isfinite(v).all() and torch.isfinite(u).all() and (vn > 0).all() and (un > 0).all()):
        raise ValueError('nonfinite or zero factor')
    v, u = v/vn, u/un[:, None]
    gram = (v.T@v)*(u@u.T)
    if int(torch.linalg.matrix_rank(gram, atol=1e-10, rtol=1e-10)) != gram.shape[0]:
        raise ValueError('rank deficient physical component span')
    return v, u, gram


def factor_response(pass_grad, deltas, v, u):
    """Exact projected first derivative for arbitrary independent rank-one factors.

    pass_grad [R,out,in], deltas [candidates,out,in], V [in,k], U [k,out].
    G is the physical Frobenius Gram, not an activation covariance.
    """
    v, u, gram = normalize_factors(v, u)
    if pass_grad.ndim != 3 or deltas.ndim != 3 or pass_grad.shape[1:] != deltas.shape[1:] or pass_grad.shape[1:] != (u.shape[1], v.shape[0]):
        raise ValueError('response shapes')
    if not bool(torch.isfinite(pass_grad).all() and torch.isfinite(deltas).all()):
        raise ValueError('nonfinite response')
    c = torch.einsum('roi,ko,ik->rk', pass_grad.double(), u, v)
    b = torch.einsum('aoi,ko,ik->ak', deltas.double(), u, v)
    beta = torch.linalg.solve(gram, b.T).T
    return c, beta, beta @ c.sum(0)


def value(model, p, panel, virtual=None):
    g, s, y = panel
    z = functional_call(model, p, (g, s, TARGET, virtual))[:, -1]
    target = y[:, -1]
    true = z.gather(1, target[:, None]).squeeze(1)
    other = z.masked_fill(nn.functional.one_hot(target, N).bool(), -torch.inf).logsumexp(1)
    margins = (true-other).reshape(2, -1)
    smooth_min = -.5*(torch.logsumexp(-margins/.5, dim=0)-math.log(2))
    return torch.sigmoid(smooth_min/.5).mean()


def target_gradient(model, p, anchor):
    vg = value(model, p, anchor)
    full = torch.autograd.grad(vg, tuple(p.values()))
    virtual = p[SITE].detach().repeat(TARGET, 1, 1).requires_grad_()
    vv = value(model, p, anchor, virtual)
    pg = torch.autograd.grad(vv, virtual)[0].detach()
    k = list(p).index(SITE)
    closure = float((pg.sum(0)-full[k]).abs().max())
    assert abs(float(vg.detach()-vv.detach())) < 1e-12 and closure < 1e-10
    return pack(full).detach(), pg, float(vg.detach()), closure


def candidate(model, p, panel):
    g, s, y = panel
    loss = nn.functional.cross_entropy(functional_call(model, p, (g, s, DEPTH)).transpose(1, 2), y)
    grad = torch.autograd.grad(loss, tuple(p.values()))
    d = -LR*pack(grad).detach()
    d *= min(1., CAP/max(float(d.norm()), 1e-15))
    at = sum(v.numel() for k, v in list(p.items())[:list(p).index(SITE)])
    w = d[at:at+p[SITE].numel()].reshape(p[SITE].shape)
    return d, w, float(loss.detach())


@torch.no_grad()
def observe(model, p, panel):
    g, s, y = panel
    z = functional_call(model, p, (g, s, TARGET))[:, -1]
    pred = z.argmax(1).reshape(-1, g.shape[0]//2)
    hit = pred == y[:, -1].reshape(pred.shape)
    return dict(pair=float((hit[0]&hit[1]).double().mean()), pred=pred.tolist(), smooth=float(value(model,p,panel)))


def select(arm, scores, random_ids):
    if arm in ('uniform', 'uniform_repeat'):
        return random_ids[ARMS.index(arm)]
    return int(np.argmax(scores[arm]))


def basis(p, seed):
    u, _, vh = torch.linalg.svd(p[SITE].detach(), full_matrices=False)
    rng = torch.Generator().manual_seed(seed)
    ru = torch.linalg.qr(torch.randn(u.shape[0], RANK, generator=rng, dtype=u.dtype)).Q
    rv = torch.linalg.qr(torch.randn(vh.shape[1], RANK, generator=rng, dtype=u.dtype)).Q
    return (vh[:RANK].T, u[:, :RANK].T), (rv, ru.T)


def run(seed, steps):
    torch.set_num_threads(1); torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed+1); prng = random.Random(seed+700)
    nrng = np.random.default_rng(seed+900); seen = set()
    anchor = roots(rng, prng, seen, [24]*3); readout = roots(rng, prng, seen, [48]*3)
    audits = [roots(rng, prng, seen, [12]*3) for _ in range(steps)]
    ap = data(anchor, ('g','c'), TARGET); ep = data(readout, ('g','c'), TARGET)
    model = VirtualPointer(); opt = torch.optim.Adam(model.parameters(), lr=.012)
    age = AGES[(seed-SEEDS[0])%len(AGES)]; initial_graphs = []
    for t in range(age):
        g,s,y=make(rng,32,t%4,seen,4); initial_graphs.extend(g.tolist()); opt.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(model(g,s,4).transpose(1,2),y).backward(); opt.step()
    model = model.double(); initial = {k:v.detach().clone().requires_grad_() for k,v in model.named_parameters()}
    ps = {a:{k:v.detach().clone().requires_grad_() for k,v in initial.items()} for a in ARMS}
    history = {a:[] for a in ARMS}; pools = []; local = []
    for t in range(steps):
        pool = [roots(rng,prng,seen,[5+int(i==t%3) for i in range(3)],train=True) for _ in range(CANDIDATES)]
        pools.append(pool); panels = [data(x,('g','c'),DEPTH) for x in pool]
        random_ids = nrng.integers(CANDIDATES,size=2).tolist()
        for arm,p in ps.items():
            before = digest(p); full, pg, base, err = target_gradient(model,p,ap)
            candidates = [candidate(model,p,d) for d in panels]
            ds = torch.stack([x[0] for x in candidates]); ws = torch.stack([x[1] for x in candidates])
            b1,b2 = basis(p,seed*100+t)
            c,b,m = factor_response(pg,ws,*b1); rc,rb,rm = factor_response(pg,ws,*b2)
            fs=ds@full; qs=torch.einsum('aoi,oi->a',ws,pg.sum(0)); residual=fs-m
            # Verify direct projected physical response and invariance to reordering passes.
            v,u,_=normalize_factors(*b1); projected=torch.einsum('ak,ko,ik->aoi',b,u,v)
            check=float((m-torch.einsum('aoi,oi->a',projected,pg.sum(0))).abs().max())
            assert check < 1e-10 and torch.allclose(m,b@c.flip(0).sum(0),atol=1e-10,rtol=1e-10)
            scores=dict(loss=[x[2] for x in candidates],full=fs.tolist(),component=m.tolist(),random_basis=rm.tolist())
            idx=select(arm,scores,random_ids); q=move(p,ds[idx]); after=digest(q)
            assert before!=after
            row=dict(step=t+1,before=before,after=after,choice=idx,random_ids=random_ids,scores=scores,
                     query_response=qs.tolist(),residual=residual.tolist(),C=c.tolist(),B=b.tolist(),random_C=rc.tolist(),random_B=rb.tolist(),
                     norms=ds.norm(dim=1).tolist(),closure=err,projection_error=check,anchor=base)
            if arm=='uniform':
                panel=data(audits[t],('g','c'),TARGET); control=observe(model,p,panel)
                observed=[observe(model,move(p,d),panel) for d in ds]
                # Test a unit physical component at one virtual execution, and the shared update prediction on the anchor.
                fd=None
                if t==0:
                    virtual=p[SITE].detach().repeat(TARGET,1,1); perturb=torch.outer(u[0],v[:,0]); a=virtual.clone(); z=virtual.clone(); a[0]+=1e-6*perturb;z[0]-=1e-6*perturb
                    with torch.no_grad(): measured=float((value(model,p,ap,a)-value(model,p,ap,z))/(2e-6))
                    fd=dict(analytic=float(c[0,0]),measured=measured,error=abs(measured-float(c[0,0])))
                    assert fd['error']<1e-6, fd
                local.append(dict(step=t+1,baseline=control,candidates=observed,fd=fd))
            history[arm].append(row); ps[arm]=q
    return dict(seed=seed,age=age,steps=steps,anchor=anchor,readout=readout,audits=audits,pools=pools,initial_graphs=initial_graphs,
                baseline=observe(model,initial,ep),arms={a:dict(final=observe(model,p,ep),history=history[a]) for a,p in ps.items()},local=local)


def summary(runs):
    scores={a:[r['arms'][a]['final']['pair'] for r in runs] for a in ARMS}
    result={a:float(np.mean(x)) for a,x in scores.items()}
    local={a:[] for a in ARMS}; errors={a:[] for a in ('full','component','random_basis')}
    for r in runs:
        for h,o in zip(r['arms']['uniform']['history'],r['local']):
            gain=np.array([x['pair']-o['baseline']['pair'] for x in o['candidates']]); smooth=np.array([x['smooth']-o['baseline']['smooth'] for x in o['candidates']])
            for a in ARMS: local[a].append(float(gain[select(a,h['scores'],h['random_ids'])]))
            for a in errors: errors[a].extend((np.array(h['scores'][a])-smooth).tolist())
    return dict(primary=PRIMARY,seeds=len(runs),steps=runs[0]['steps'],final=result,by_seed=scores,
                primary_by_seed=(np.array(scores['component'])-scores['full']).tolist(),
                local_audit_gain={a:float(np.mean(x)) for a,x in local.items()},local_smooth_prediction_mae={a:float(np.mean(np.abs(x))) for a,x in errors.items()},
                baseline=float(np.mean([r['baseline']['pair'] for r in runs])),evidence='PUBLIC_DEVELOPMENT_ONLY; SVD physical-component proxy, no native BPD fit')


def audit_receipt(receipt):
    assert summary(receipt['runs'])==receipt['summary']; counts=dict(graphs=0,predictions=0,decisions=0,selected_graph_presentations=0)
    for r in receipt['runs']:
        seen=set()
        def add(g):
            assert tuple(g) not in seen;seen.add(tuple(g));counts['graphs']+=1
        def verify(rows,train):
            for x in rows:
                path=walk(x['g'],x['s']); cp=walk(x['c'],x['s']);diff=[i for i,(a,b) in enumerate(zip(x['g'],x['c'])) if a!=b]
                assert len(diff)==1 and diff[0] in path[:-1] and cp[-1]!=path[-1] and len(set(path[:-1]))>=5 and min(2,len(set(path[:-1]))-5)==x['stratum']
                if train: assert diff[0] in path[:DEPTH] and cp[DEPTH]!=path[DEPTH]
                else: assert sum(a!=b for a,b in zip(x['g'],x['h']))==1 and walk(x['h'],x['s'])[-1]==path[-1]
                for k in ('g','c') if train else ('g','c','h'):add(x[k])
        verify(r['anchor'],False);verify(r['readout'],False)
        for panel in r['audits']:verify(panel,False)
        for g in r['initial_graphs']:add(g)
        for pool in r['pools']:
            assert len(pool)==CANDIDATES
            for rows in pool: assert len(rows)==16;verify(rows,True)
        def check(obs,rows):
            y=np.array([[walk(x[k],x['s'])[-1] for x in rows] for k in ('g','c')]);p=np.array(obs['pred']);assert p.shape==y.shape
            hit=p==y;assert obs['pair']==(hit[0]&hit[1]).mean() and 0<=obs['smooth']<=1;counts['predictions']+=p.size
        check(r['baseline'],r['readout'])
        for a in ARMS:
            arm=r['arms'][a];check(arm['final'],r['readout']);prior=None
            for t,h in enumerate(arm['history']):
                assert h['step']==t+1 and h['choice']==select(a,h['scores'],h['random_ids']) and (prior is None or prior==h['before']) and h['after']!=h['before'];prior=h['after']
                assert max(h['norms'])<=CAP+1e-12 and h['closure']<1e-10 and h['projection_error']<1e-10
                for field in ('component','random_basis'):
                    c,b=(h['C'],h['B']) if field=='component' else (h['random_C'],h['random_B'])
                    assert np.allclose(np.array(b)@np.array(c).sum(0),h['scores'][field],rtol=1e-10,atol=1e-12)
                assert np.allclose(np.array(h['scores']['component'])+h['residual'],h['scores']['full'],rtol=1e-10,atol=1e-12)
                counts['decisions']+=1;counts['selected_graph_presentations']+=32
        for panel,h in zip(r['audits'],r['local']):
            check(h['baseline'],panel)
            for o in h['candidates']:check(o,panel)
            if h['fd']:assert h['fd']['error']<1e-6
    return counts


def algebra_check():
    rng=torch.Generator().manual_seed(17);g=torch.randn(3,5,4,generator=rng,dtype=torch.double);d=torch.randn(4,5,4,generator=rng,dtype=torch.double)
    v=torch.randn(4,3,generator=rng,dtype=torch.double);u=torch.randn(3,5,generator=rng,dtype=torch.double)
    c,b,s=factor_response(g,d,v,u);vn,un,_=normalize_factors(v,u);A=torch.einsum('ko,ik->oik',un,vn).reshape(20,3)
    P=A@torch.linalg.pinv(A);direct=d.reshape(4,20)@P@g.sum(0).flatten();scale=torch.tensor([.01,3.,100.],dtype=torch.double)
    _,_,rescaled=factor_response(g,d,v*scale,u/scale[:,None]);err=float((s-direct).abs().max());gauge=float((s-rescaled).abs().max())
    assert max(err,gauge)<1e-10
    try:factor_response(g,d,v[:,[0,0]],u[[0,0]])
    except ValueError:pass
    else:raise AssertionError('dependent factor span accepted')
    return dict(nonorthogonal_projection_error=err,reciprocal_rescale_error=gauge,dependent_rejected=True,pass_permutation_error=float((s-b@c.flip(0).sum(0)).abs().max()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',nargs='+',type=int,default=list(SEEDS));p.add_argument('--steps',type=int,default=STEPS);p.add_argument('--audit',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(set(a.seeds))==len(a.seeds)<=8 or not 1<=a.steps<=STEPS:p.error('fresh output and bounded distinct seeds')
    start=time.monotonic();torch.set_num_threads(1)
    if a.audit:result=audit_receipt(json.loads(a.audit.read_bytes()))
    else:
        runs=[]
        for seed in a.seeds:
            runs.append(run(seed,a.steps));print(json.dumps(summary([runs[-1]])),flush=True)
        result=dict(runs=runs,summary=summary(runs),algebra=algebra_check(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),elapsed_seconds=time.monotonic()-start)
    with a.out.open('x') as f:json.dump(result,f,allow_nan=False)
    print(json.dumps(result.get('summary',result),indent=2))
