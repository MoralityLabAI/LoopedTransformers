"""TRM-SET-02: continuous set-register closure, CPU development pilot."""
import hashlib
import importlib.util
import json
import platform
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('set01', HERE.parent / 'trm_set_01/experiment.py')
parent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)
SEEDS = (11, 23, 47)
ARMS = {'persistent': (0., 0.), 'closure': (1., 0.), 'trajectory': (1., 1.), 'reset': (0., 0.)}
DEPTHS = (8, 16, 32, 128)
STEPS = 500
RADII = (.0001, .001, .01, .025, .05, .1, .2, .4)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split():
    train, old = parent.splits()
    seen = {tuple(t[1][:8]) for ts in list(train.values()) + list(old.values()) for t in ts}
    dev = {}
    for j, n in enumerate((4, 8, 16, 32)):
        for k, d in enumerate(DEPTHS):
            for motif in (0, 1):
                ts = []
                start = 3000000 + (j*8+k*2+motif)*10000
                for root in range(start, start+10000):
                    t = parent.task(root, n, d, bool(motif))
                    if t is None or tuple(t[1][:8]) in seen:
                        continue
                    seen.add(tuple(t[1][:8])); ts.append(t)
                    if len(ts) == 32: break
                assert len(ts) == 32
                dev[f'{n}/{d}/{motif}'] = ts
    ids = [t[0] for ts in list(train.values())+list(old.values())+list(dev.values()) for t in ts]
    assert len(ids) == len(set(ids)) == len(seen) == 2304
    return train, dev


class Policy(nn.Module):
    def __init__(self, reset):
        super().__init__()
        self.encoder = nn.Linear(2,16)
        self.core = nn.Linear(16,16)
        self.op = nn.Embedding(8,16)
        self.head = nn.Linear(16,2)
        self.reset = reset

    def advance(self, h, op):
        return torch.tanh(self.core(h)+self.op(op))

    def forward(self, initial, ops):
        h = self.encoder(initial)
        zs, outputs = [], []
        for i in range(ops.shape[1]):
            z = self.advance(h,ops[:,i,None])
            logits = self.head(z)
            zs.append(z); outputs.append(logits)
            if self.reset and i+1 < ops.shape[1]:
                p = logits.sigmoid()
                h = self.encoder((p>=.5).float()+(p-p.detach()))
            else:
                h = z
        return torch.stack(outputs,1), torch.stack(zs,1)


def table():
    states = torch.tensor([[a,b] for a in range(2) for b in range(2)],dtype=torch.float32)
    ops = torch.arange(8).repeat_interleave(4)
    truth = torch.tensor([parent.local(a,b,o) for o in range(8) for a in range(2) for b in range(2)],dtype=torch.float32)
    return states, states.repeat(8,1), ops, truth


def fit(arm, seed, train):
    torch.manual_seed(seed)
    m = Policy(arm=='reset')
    rng = torch.Generator().manual_seed(seed+1000)
    opt = torch.optim.AdamW(m.parameters(),lr=.004)
    _,px,po,py = table()
    lc,lt = ARMS[arm]
    for i in range(STEPS):
        bits,ops = train[4 if i%2==0 else 8]
        ix = torch.randint(len(bits),(32,),generator=rng)
        truth = bits[ix,1:]
        logits,z = m(bits[ix,0],ops[ix])
        pz = m.advance(m.encoder(px),po)
        task = F.binary_cross_entropy_with_logits(logits,truth)
        primitive = F.binary_cross_entropy_with_logits(m.head(pz),py)
        local = F.mse_loss(pz,m.encoder(py))
        trajectory = F.mse_loss(z,m.encoder(truth))
        loss = task+.25*primitive+lc*local+lt*trajectory
        opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()


def assess(m,bits,ops):
    logits,_ = m(bits[:,0],ops)
    pred = (logits>=0).long()
    truth = bits[:,1:].long()
    exact = (pred==truth).all(3).all(2)
    masks = [format(sum(int(v)<<i for i,v in enumerate(row)),'x') for row in exact.tolist()]
    errors = (pred!=truth).sum((1,2,3)).tolist()
    return {'strict':int(exact.all(1).sum()),'final':int(exact[:,-1].sum()),
            'prefix_hits':int(exact.sum()),'trace_masks':masks,'bit_errors':errors}


def geometry(m):
    s,x,o,y = table()
    z = m.advance(m.encoder(x),o)
    residual = (z-m.encoder(y)).norm(dim=-1)
    p = m.encoder(s)
    return {'primitive_exact':int(((m.head(z)>=0)==y.bool()).all(1).sum()),
            'residual_l2_max':float(residual.max()),'residual_l2_mean':float(residual.mean()),
            'prototype_readout_min_margin':float((m.head(p)*(2*s-1)).min()),
            'prototype_min_separation':float(torch.pdist(p).min())}


def word_tree(m):
    s,_,_,_ = table()
    h = m.encoder(s); truth = s.long(); out = []
    lut = torch.tensor([parent.local(a,b,o) for o in range(8) for a in range(2) for b in range(2)]).reshape(8,4,2)
    for d in range(1,6):
        ops = torch.arange(8).repeat(len(h))
        h = m.advance(h.repeat_interleave(8,0),ops)
        truth = lut[ops,(truth[:,0]*2+truth[:,1]).repeat_interleave(8)]
        pred = (m.head(h)>=0).long()
        out.append({'depth':d,'nodes':len(h),'correct':int((pred==truth).all(1).sum())})
        if m.reset: h = m.encoder(pred.float())
    return out


def box_screen(m):
    # Ordinary float64 interval screening; no directed rounding or formal proof.
    s,x,o,y = table()
    p = m.encoder(s).double(); starts = m.encoder(x).double(); ends = m.encoder(y).double()
    w = m.core.weight.double(); b = m.core.bias.double(); op = m.op(o).double()
    hw = m.head.weight.double(); hb = m.head.bias.double()
    center = starts@w.T+b+op
    out = []
    for r in RADII:
        spread = w.abs().sum(1)*r
        lo = (center-spread).tanh(); hi = (center+spread).tanh()
        slack = torch.minimum(lo-(ends-r),(ends+r)-hi).min()
        margin = ((p@hw.T+hb)*(2*s.double()-1)-r*hw.abs().sum(1)).min()
        out.append({'r':r,'transition_slack':float(slack),'readout_margin':float(margin),
                    'screen_pass':bool(slack>1e-8 and margin>1e-8)})
    return out


def run():
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    train,dev = split()
    enc = {n:parent.encode(ts,n) for n,ts in train.items()}
    de = {k:parent.encode(ts,int(k.split('/')[0])) for k,ts in dev.items()}
    r = {'schema':'trm-set-02/v1','python':platform.python_version(),'torch':torch.__version__,
         'source_sha256':sha(Path(__file__)),'parent_sha256':sha(Path(parent.__file__)),
         'train_roots':{str(n):[t[0] for t in ts] for n,ts in train.items()},
         'dev_roots':{k:[t[0] for t in ts] for k,ts in dev.items()},'steps':STEPS,'batch':32,
         'arms':ARMS,'seeds':SEEDS,'confirmation_authorized':False,'results':[]}
    for seed in SEEDS:
        for arm in ARMS:
            m = fit(arm,seed,enc)
            with torch.no_grad():
                item = {'seed':seed,'arm':arm,'params':sum(p.numel() for p in m.parameters()),
                        'geometry':geometry(m),'word_tree':word_tree(m),'box_screen':box_screen(m),
                        'programs':{k:assess(m,*v) for k,v in de.items()}}
            r['results'].append(item)
            print(seed,arm,item['geometry'],sum(a['strict'] for a in item['programs'].values()),item['word_tree'][-1],flush=True)
    return r


if __name__=='__main__':
    (HERE/'receipt.json').write_text(json.dumps(run(),sort_keys=True,separators=(',',':'))+'\n')
