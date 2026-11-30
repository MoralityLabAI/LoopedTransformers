"""LRES-03B: exact progress calibration on frozen CPU graph-state proxies.
The adjacency transition proposal is provided to every model. This is not a transformer.
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

N, T, MAX = 24, 4, 16
DEPTHS = (1, 2, 3, 4, 5, 6, 8, 12, 16)
FAMILIES = ('chain', 'branch_tree')


def make_splits(seed, counts=(512, 192, 256)):
    rng = np.random.default_rng(seed)
    seen = set()
    splits = []
    for count in counts:
        rows = []
        for family in range(len(FAMILIES)):
            for _ in range(count):
                while True:
                    path = rng.permutation(N)
                    length = N if family == 0 else 18
                    edges = np.empty(N, dtype=np.int64)
                    edges[path[:length-1]] = path[1:length]
                    edges[path[length-1]] = path[length-1]
                    if family:
                        edges[path[length:]] = rng.choice(path[:length-1], N-length)
                    key = tuple(edges)
                    if key not in seen:
                        seen.add(key)
                        break
                start = int(path[rng.integers(0, length-MAX)])
                labels = [start]
                for _ in range(MAX):
                    labels.append(int(edges[labels[-1]]))
                assert len(set(labels)) == MAX+1
                rows.append((edges, labels, family))
        rng.shuffle(rows)
        splits.append(tuple(torch.tensor(np.array([r[i] for r in rows])) for i in range(3)))
    assert len(seen) == sum(counts)*len(FAMILIES)
    return splits


class Core(nn.Module):
    def __init__(self):
        super().__init__()
        # The same pointwise weights act on every node. The exact adjacency
        # pushforward is an input feature, not an independently learned search.
        self.net = nn.Sequential(nn.Linear(3, 16), nn.Tanh(), nn.Linear(16, 1))

    def forward(self, h, edges, p):
        proposal = torch.zeros_like(h).scatter_add(1, edges, h)
        return self.net(torch.stack((h, proposal, p), -1)).squeeze(-1).softmax(-1)


def onehot(y):
    return F.one_hot(y, N).float()


def train(seed, data, steps):
    torch.manual_seed(seed)
    model = Core()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.025)
    edges, labels, _ = data
    g = torch.Generator().manual_seed(seed+1)
    start = time.process_time()
    for _ in range(steps):
        i = torch.randint(len(edges), (64,), generator=g)
        p = h = onehot(labels[i, 0])
        loss = 0.
        for t in range(1, T+1):
            h = model(h, edges[i], p)
            loss = loss + F.nll_loss(h.clamp_min(1e-12).log(), labels[i, t])/T
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval(), time.process_time()-start


@torch.no_grad()
def trace(model, data, weights=None, fault=0.):
    edges, labels, _ = data
    p = h = prev = onehot(labels[:, 0])
    out = [h]
    sources = []
    for t in range(1, MAX+1):
        candidate = (1-fault)*model(h, edges, p)+fault*h
        s = torch.stack([candidate, h, prev, p], -1)
        sources.append(s)
        if t > T and weights is not None:
            w = weights[(t-T-1)%len(weights)]
            candidate = (s*w).sum(-1)
        prev, h = h, candidate
        out.append(h)
    return torch.stack(out), torch.stack(sources)


def simplex_ls(x, y):
    """Exact small convex quadratic, enumerating all nonempty active faces."""
    x = np.asarray(x, dtype=np.float64).reshape(-1, 4)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    gram, rhs = x.T@x, x.T@y
    best = None
    for k in range(1, 5):
        for idx in itertools.combinations(range(4), k):
            a = gram[np.ix_(idx, idx)]
            b = rhs[list(idx)]
            system = np.block([[a, np.ones((k,1))], [np.ones((1,k)), np.zeros((1,1))]])
            z = np.linalg.lstsq(system, np.r_[b,1.], rcond=None)[0][:-1]
            if min(z) < -1e-8:
                continue
            w = np.zeros(4)
            w[list(idx)] = np.maximum(z,0.)
            w /= w.sum()
            cost = w@gram@w-2*w@rhs
            if best is None or cost < best[0]:
                best = (cost,w)
    assert best is not None
    return best[1]


@torch.no_grad()
def calibrate(model, data, seed, fault=0.):
    _, s = trace(model, data, fault=fault)
    x = s[T:2*T].numpy()
    y = onehot(data[1][:, T+1:2*T+1]).transpose(0,1).numpy()
    d = x[...,0]-x[...,1]
    alpha = np.clip(np.sum(d*(y-x[...,1])) / max(np.sum(d*d),1e-12),0,1)
    weights = simplex_ls(x,y)
    phase = np.array([simplex_ls(x[i],y[i]) for i in range(T)])
    rng = np.random.default_rng(seed)
    shuffled = y.copy()
    # Preserve each family's target distribution while breaking pairing.
    for f in range(len(FAMILIES)):
        idx = np.flatnonzero(data[2].numpy()==f)
        for i in range(T):
            shuffled[i,idx] = y[i,rng.permutation(idx)]
    shuf = np.array([simplex_ls(x[i],shuffled[i]) for i in range(T)])
    return float(alpha),weights,phase,shuf


@torch.no_grad()
def score(model,data,weights=None,fault=0.):
    start = time.process_time()
    h,_ = trace(model,data,weights,fault)
    labels, family = data[1].T, data[2]
    ok = h.argmax(-1)==labels
    brier = (h-onehot(labels)).square().sum(-1)
    elapsed = time.process_time()-start
    return {'depth': {str(d): {'acc':float(ok[d].float().mean()),
                                  'brier':float(brier[d].mean()),
                                  **{f:float(ok[d,family==i].float().mean()) for i,f in enumerate(FAMILIES)}} for d in DEPTHS},
            'late_macro_acc':float(ok[T+1:].float().mean()),
            'late_macro_brier':float(brier[T+1:].mean()),
            'cpu_s':elapsed,'core_calls':MAX}


def run(seeds, steps):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    records=[]
    for root in range(seeds):
        seed=10000*(root+1)
        tr,ca,te=make_splits(seed)
        model, train_s=train(seed+1,tr,steps)
        a,w,phase,shuf=calibrate(model,ca,seed+2)
        # All arms share one frozen core and make exactly MAX calls; stop also
        # computes and discards proposals to preserve call count.
        controls={'plain':None,'stop4':[[0,1,0,0]],'damp025':[[.25,.75,0,0]],
                  'damp05':[[.5,.5,0,0]],'damp075':[[.75,.25,0,0]],
                  'near_identity':[[.97,.01,.01,.01]]}
        fitted={'progress_alpha':[[a,1-a,0,0]],'progress_pool':w[None,:],
                'progress_phase':phase,'shuffled_phase':shuf}
        convert=lambda x:None if x is None else torch.tensor(np.array(x),dtype=torch.float32)
        # Choose fixed comparator using calibration only. Ties prefer lower Brier.
        cs={k:score(model,ca,convert(v)) for k,v in controls.items()}
        best=max(cs,key=lambda k:(cs[k]['late_macro_acc'],-cs[k]['late_macro_brier']))
        arms={k:score(model,te,convert(v)) for k,v in {**controls,**fitted}.items()}
        # Positive control: exact progress target on clean frozen trajectory.
        # Predeclared primary fault is 35% mixing with old state; calibration
        # remains simplex-constrained (may be unable to invert this fault).
        fa,fw,fp,fs=calibrate(model,ca,seed+3,fault=.35)
        fault={k:score(model,te,convert(v),fault=.35) for k,v in {'plain':None,'progress_alpha':[[fa,1-fa,0,0]],'progress_phase':fp,'stop4':[[0,1,0,0]]}.items()}
        records.append({'root':root,'train_cpu_s':train_s,'alpha':a,'weights':w.tolist(),'phase_weights':phase.tolist(),'shuffled_weights':shuf.tolist(),'best_fixed_cal':best,'cal_fixed':cs,'test':arms,'fault_alpha':fa,'fault_phase_weights':fp.tolist(),'fault_test':fault})
        print(f"root {root}: 4-pass {arms['plain']['depth']['4']['acc']:.4f}, 16-pass {arms['plain']['depth']['16']['acc']:.4f}, alpha {a:.5f}, fixed {best}",flush=True)
    return {'protocol':'lres03b-v1','torch':str(torch.__version__),'seeds':seeds,'steps':steps,'records':records}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,default=8)
    p.add_argument('--steps',type=int,default=160)
    p.add_argument('--out',type=Path,default=Path('progress_receipts.json'))
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a.seeds,a.steps),indent=2,allow_nan=False)+'\n')
