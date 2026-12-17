"""SLT-06: frozen stage-wise evaluation allocation, public development only.
Uses the SLT-05 pointer model/task and four-step SGD response definition.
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

N, H, LR, EPS, DOSE = 10, 4, .5, 1e-5, .2
BUDGET, PILOT, POOL, BLOCKS = 72, 8, 72, 5
FIT_SEEDS = (111, 112, 113, 114)
TEST_SEEDS = tuple(range(121, 129))
ARMS = ('static', 'equal', 'stage', 'stage_shrink', 'global', 'fresh', 'sham')
U = torch.full((4,), .25, dtype=torch.double)
Q = np.array([[1/math.sqrt(2),1/math.sqrt(6),1/math.sqrt(12)],[-1/math.sqrt(2),1/math.sqrt(6),1/math.sqrt(12)],[0,-2/math.sqrt(6),1/math.sqrt(12)],[0,0,-3/math.sqrt(12)]])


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
            attn = (self.query(h) @ self.emb.weight.T / math.sqrt(12)).softmax(-1)
            h = self.cell(torch.bmm(attn[:, None, :], values).squeeze(1), h)
            rows.append(self.head(h))
        return torch.stack(rows, 1)


def make(rng, n, kind, seen, depth):
    graphs, starts = [], []
    while len(graphs) < n:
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
    graph, start = torch.stack(graphs), torch.stack(starts)
    h = start
    ys = []
    for _ in range(depth):
        h = graph.gather(1, h[:, None]).squeeze(1)
        ys.append(h)
    return graph, start, torch.stack(ys, 1)


def walk(g, s, d=12):
    path = [s]
    for _ in range(d):
        path.append(g[path[-1]])
    return path


def strata(rng, prng, seen, n):
    rows = [[], [], []]
    for _ in range(40000):
        if all(len(r) == n for r in rows):
            return rows
        g, s, _ = make(rng, 1, 0, seen, 12)
        g, s = g[0].tolist(), int(s[0])
        path = walk(g, s); on = set(path[:-1]); off = set(range(N))-on
        if len(on) < 5 or not off:
            continue
        i = min(2, len(on)-5)
        if len(rows[i]) == n:
            continue
        c, h = [], []
        for u in range(N):
            for v in range(N):
                if v == g[u]:
                    continue
                e = g.copy(); e[u] = v
                if tuple(e) in seen:
                    continue
                y = walk(e, s)[-1]
                if u in on and y != path[-1]:
                    c.append((e, y))
                elif u in off and y == path[-1]:
                    h.append(e)
        if not c or not h:
            continue
        e, y = prng.choice(c); sham = prng.choice(h)
        seen.update((tuple(e), tuple(sham)))
        rows[i].append(dict(g=g, s=s, c=e, h=sham, y=path[-1], yc=y))
    raise RuntimeError('generation cap')


def audit(worlds):
    seen = set(); count = 0
    for groups in worlds:
        for i, group in enumerate(groups):
            for r in group:
                g, c, h, s = (r[k] for k in ('g','c','h','s'))
                path = walk(g,s); on = set(path[:-1])
                assert min(2,len(on)-5) == i and len(on)>=5
                assert path[-1] == r['y'] == walk(h,s)[-1]
                assert walk(c,s)[-1] == r['yc'] != r['y']
                ce = [j for j in range(N) if g[j]!=c[j]]
                he = [j for j in range(N) if g[j]!=h[j]]
                assert len(ce)==len(he)==1 and ce[0] in on and he[0] not in on
                for x in (g,c,h):
                    assert tuple(x) not in seen; seen.add(tuple(x)); count+=1
    return count


def tensors(groups):
    r = [r for group in groups for r in group]
    return (torch.tensor([a[k] for k in ('g','c','h') for a in r]),
            torch.tensor([a['s'] for a in r]).repeat(3),
            torch.tensor([a[k] for k in ('y','yc','y') for a in r]))


def update(model,p,shards,w):
    g,s,y = (torch.cat(xs) for xs in zip(*shards))
    logits = functional_call(model,p,(g,s,y.shape[1]))
    ls = nn.functional.cross_entropy(logits.transpose(1,2),y,reduction='none').reshape(4,-1).mean(1)
    grad = torch.autograd.grad(w@ls,tuple(p.values()))
    return {k:(v-LR*d).detach().requires_grad_() for (k,v),d in zip(p.items(),grad)}


def rollout(model,p,block,w):
    for i,shards in enumerate(block):
        p = update(model,p,shards,w if i==0 else U)
    return p


def read(model,p,data):
    g,s,y=data
    l=functional_call(model,p,(g,s,12))[:,-1]
    m=(l.gather(1,y[:,None]).squeeze(1)-l.masked_fill(nn.functional.one_hot(y,N).bool(),-torch.inf).logsumexp(1)).reshape(3,-1)
    return -.25*torch.logsumexp(-m[:2]/.25,dim=0),l.argmax(1).reshape(3,-1)


def response(model,p,block,groups):
    data=tensors(groups); cols=[]
    for v in torch.tensor(Q).T:
        states=[rollout(model,p,block,U+sign*EPS*v) for sign in (-1,1)]
        with torch.no_grad(): lo,hi=[read(model,q,data)[0] for q in states]
        cols.append(((hi-lo)/(2*EPS)).numpy())
    return np.stack(cols,1).reshape(3,-1,3)


def allocation(v,budget=BUDGET,minimum=4):
    v=np.asarray(v); n=np.full(3,minimum,dtype=int)
    assert budget>=3*minimum and np.isfinite(v).all() and min(v)>=0
    for _ in range(budget-int(n.sum())):
        n[int(np.argmax(v/(n*(n+1))))]+=1
    return n


def fit(path):
    raw=path.read_bytes(); receipt=json.loads(raw)
    runs=receipt['runs']; assert tuple(r['seed'] for r in runs)==FIT_SEEDS
    shape=[]; offline=0
    for r in runs:
        h=r['arms']['static']['history']; assert len(h)==BLOCKS
        v=[]
        for t,x in enumerate(h):
            assert x['block']==t
            a=np.array(x['root_responses']); assert a.shape==(3,56,3) and np.isfinite(a).all()
            offline+=a.shape[0]*a.shape[1]
            vv=a[:,8:].var(1).sum(1); v.append(vv/max(vv.mean(),1e-15))
        shape.append(v)
    stage=np.mean(shape,axis=0); glob=stage.mean(0)
    plans={k:[allocation(v).tolist() for v in x] for k,x in [('stage',stage),('stage_shrink',.5*stage+.5),('global',np.repeat(glob[None,:],BLOCKS,0))]}
    return dict(schema='slt06.frozen.v1',fit_seeds=list(FIT_SEEDS),test_seeds=list(TEST_SEEDS),source_sha256=hashlib.sha256(raw).hexdigest(),offline_root_measurements=offline,stage_shapes=stage.tolist(),global_shape=glob.tolist(),plans=plans,budget=BUDGET,primary='stage vs equal conditional with-replacement risk; all other contrasts descriptive',scope='public development, fixed block index stage proxy, no sealed confirmation')


def risk(pool,n):
    v=pool.var(1).sum(1)
    return float(sum(v/n)/9)


def evaluate(model,p,groups):
    data=tensors(groups)
    with torch.no_grad():
        m,pred=read(model,p,data); hit=pred==data[2].reshape(3,-1); pair=hit[0]&hit[1]
        return dict(paired=float(pair.double().mean()),margin=float(m.mean()),accuracy=float(hit[0].double().mean()),sham_correct=float((hit[0]&hit[2]).double().mean()),pred=pred.tolist())


def run(seed,policy):
    torch.set_num_threads(1);torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(seed+1); prng=random.Random(seed+700); nrng=np.random.default_rng(seed+900); seen=set()
    readout=strata(rng,prng,seen,48); worlds=[strata(rng,prng,seen,PILOT+POOL) for _ in range(BLOCKS)]
    verified=audit([readout,*worlds]); model=Pointer(); opt=torch.optim.Adam(model.parameters(),lr=.012)
    for i in range(50):
        g,s,y=make(rng,32,i%4,seen,4);opt.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(model(g,s,4).transpose(1,2),y).backward(); opt.step()
    model=model.double();initial={k:v.detach().clone().requires_grad_() for k,v in model.named_parameters()}
    params={a:{k:v.detach().clone().requires_grad_() for k,v in initial.items()} for a in ARMS}
    history={a:[] for a in ARMS};risk_rows=[]
    for t,groups in enumerate(worlds):
        block=[[make(rng,8,j,seen,4) for j in range(4)] for _ in range(H)]
        orders=[nrng.permutation(POOL) for _ in range(3)]; sham=nrng.normal(size=3); sham/=np.linalg.norm(sham)
        for arm,p in params.items():
            a=response(model,p,block,groups); pilot,pool=a[:,:PILOT],a[:,PILOT:]
            pv=pilot.var(1,ddof=1).sum(1); fresh=allocation(.25*pv+.75*pv.mean(),BUDGET-3*PILOT)
            counts={k:np.asarray(policy['plans'][k][t]) for k in ('stage','stage_shrink','global')}
            counts.update(equal=np.full(3,24),static=np.full(3,24),sham=np.full(3,24),fresh=fresh,oracle=allocation(pool.var(1).sum(1)))
            if arm=='static':
                rr={k:risk(pool,n) for k,n in counts.items() if k not in ('static','sham')}
                risk_rows.append(dict(block=t,risks=rr,counts={k:n.tolist() for k,n in counts.items()},pool_var=pool.var(1).sum(1).tolist(),pool_mean=pool.mean((0,1)).tolist()))
            n=counts[arm]; xs=[v[o[:k]] for v,o,k in zip(pool,orders,n)]; c=np.mean([x.mean(0) for x in xs],0)
            z=np.zeros(3) if arm=='static' else sham if arm=='sham' else c/max(np.linalg.norm(c),1e-15)
            w=U+torch.tensor(DOSE*Q@z); assert w.min()>=0 and abs(float(w.sum())-1)<1e-12
            params[arm]=rollout(model,p,block,w)
            history[arm].append(dict(block=t,n=n.tolist(),weights=w.tolist(),response=c.tolist(),root_responses=a.tolist(),indices=[o[:k].tolist() for o,k in zip(orders,n)]))
    return dict(seed=seed,baseline=evaluate(model,initial,readout),arms={a:dict(evaluate(model,p,readout),history=history[a]) for a,p in params.items()},risk=risk_rows,verified_variants=verified,readout=readout,worlds=worlds)


def summarize(rows,policy):
    keys=rows[0]['risk'][0]['risks']; means={k:float(np.mean([x['risks'][k] for r in rows for x in r['risk']])) for k in keys}
    ratios={k:v/means['equal'] for k,v in means.items()}
    # Continuous with-replacement root-equivalent accounting, no wall-clock savings asserted.
    saved=BUDGET*(1-ratios['stage']); breakeven=math.ceil(policy['offline_root_measurements']/saved) if saved>0 else None
    return dict(seeds=len(rows),checkpoints=len(rows)*BLOCKS,conditional_risk=means,relative_risk=ratios,primary_by_seed=[float(np.mean([x['risks']['stage']-x['risks']['equal'] for x in r['risk']])) for r in rows],offline_root_measurements=policy['offline_root_measurements'],stage_root_equivalent_saved_per_decision=saved,modeled_break_even_decisions=breakeven,arms={a:dict(paired=float(np.mean([r['arms'][a]['paired'] for r in rows])),margin=float(np.mean([r['arms'][a]['margin'] for r in rows])),delta_by_seed=[r['arms'][a]['paired']-r['arms']['equal']['paired'] for r in rows]) for a in ARMS},verified_variants=sum(r['verified_variants'] for r in rows),evidence='PUBLIC_DEVELOPMENT_ONLY; frozen public seed split; conditional finite-pool risk, not actual compute savings')


def write(path,x):
    with path.open('x') as f: json.dump(x,f,allow_nan=False,indent=2 if 'runs' not in x else None)


if __name__=='__main__':
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    f=sub.add_parser('fit');f.add_argument('receipt',type=Path);f.add_argument('--out',type=Path,required=True)
    e=sub.add_parser('evaluate');e.add_argument('policy',type=Path);e.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.out.exists(): p.error('fresh output required')
    if a.cmd=='fit': write(a.out,fit(a.receipt))
    else:
        raw=a.policy.read_bytes(); policy=json.loads(raw);assert policy['schema']=='slt06.frozen.v1' and policy['fit_seeds']==list(FIT_SEEDS) and policy['test_seeds']==list(TEST_SEEDS) and policy['budget']==BUDGET
        start=time.monotonic();rows=[]
        for seed in TEST_SEEDS:
            r=run(seed,policy);rows.append(r);print(json.dumps(summarize([r],policy)),flush=True)
        summary=summarize(rows,policy);write(a.out,dict(summary=summary,runs=rows,policy=policy,policy_sha256=hashlib.sha256(raw).hexdigest(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),elapsed_seconds=time.monotonic()-start));print(json.dumps(summary,indent=2))
