"""TRM-SET-01: two-register set programs, development-only CPU pilot."""
import hashlib
import json
import platform
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
OPS = ('union', 'intersection', 'difference', 'complement_a', 'copy_ab', 'swap', 'complement_b', 'copy_ba')
SEEDS = (11, 23, 47)
WIDTH = 16
STEPS = 500
BATCH = 32
MOTIF = (5, 4)


def step(a, b, op, mask):
    if op == 0: return a | b, b
    if op == 1: return a & b, b
    if op == 2: return a & (mask ^ b), b
    if op == 3: return mask ^ a, b
    if op == 4: return a, a
    if op == 5: return b, a
    if op == 6: return a, mask ^ b
    if op == 7: return b, b
    raise ValueError(op)


def local(a, b, op):
    return ((max(a,b), b), (min(a,b), b), (a*(1-b), b), (1-a,b),
            (a,a), (b,a), (a,1-b), (b,b))[op]


def audit():
    for op in range(8):
        for a in range(2):
            for b in range(2):
                assert step(a,b,op,1) == local(a,b,op)
    for op in range(8):
        for a in range(16):
            for b in range(16):
                bits = [local((a>>i)&1, (b>>i)&1,op) for i in range(4)]
                assert step(a,b,op,15) == tuple(sum(x[j]<<i for i,x in enumerate(bits)) for j in range(2))
    return 2048


def task(root, n, d, novel):
    rng = random.Random(root)
    a,b = rng.randrange(1<<n), rng.randrange(1<<n)
    ops = [rng.randrange(8) for _ in range(d)]
    if novel:
        i = rng.randrange(d-1)
        ops[i:i+2] = MOTIF
    elif any(tuple(ops[i:i+2]) == MOTIF for i in range(d-1)):
        return None
    trace = [(a,b)]
    for op in ops:
        a,b = step(a,b,op,(1<<n)-1)
        trace.append((a,b))
    return root, ops, trace


def splits():
    seen = set()
    def cohort(start, n, d, novel, count):
        out = []
        for root in range(start,start+10000):
            t = task(root,n,d,novel)
            if t is None or tuple(t[1][:8]) in seen: continue
            seen.add(tuple(t[1][:8]))
            out.append(t)
            if len(out)==count: break
        assert len(out)==count
        return out
    train = {n:cohort(1000000+n*10000,n,8,False,256) for n in (4,8)}
    dev = {}
    for j,n in enumerate((4,8,16,32)):
        for k,d in enumerate((8,16,32)):
            for novel in (False,True):
                dev[f'{n}/{d}/{int(novel)}'] = cohort(2000000+(j*6+k*2+int(novel))*10000,n,d,novel,32)
    roots = [t[0] for ts in list(train.values())+list(dev.values()) for t in ts]
    assert len(roots)==len(set(roots))==len(seen)==1280
    return train,dev


def encode(ts,n):
    registers = torch.tensor([t[2] for t in ts],dtype=torch.long)
    bits = ((registers[...,None] >> torch.arange(n)) & 1).transpose(2,3).float()
    return bits, torch.tensor([t[1] for t in ts])


class Policy(nn.Module):
    def __init__(self, persistent):
        super().__init__()
        self.encoder = nn.Linear(2,WIDTH)
        self.core = nn.Linear(WIDTH,WIDTH)
        self.op = nn.Embedding(8,WIDTH)
        self.head = nn.Linear(WIDTH,2)
        self.persistent = persistent

    def forward(self, initial, ops):
        h = self.encoder(initial)
        outputs=[]
        for i in range(ops.shape[1]):
            z = torch.tanh(self.core(h) + self.op(ops[:,i])[:,None,:])
            logits = self.head(z)
            outputs.append(logits)
            if self.persistent:
                h=z
            elif i+1 < ops.shape[1]:
                p=logits.sigmoid()
                hard=(p>=0.5).float()
                h=self.encoder(hard+(p-p.detach()))
        return torch.stack(outputs,1)


def fit(persistent,seed,train):
    torch.manual_seed(seed)
    model=Policy(persistent)
    rng=torch.Generator().manual_seed(seed+1000)
    opt=torch.optim.AdamW(model.parameters(),lr=0.004)
    loss=0.
    for i in range(STEPS):
        bits,ops=train[4 if i%2==0 else 8]
        ix=torch.randint(len(bits),(BATCH,),generator=rng)
        pred=model(bits[ix,0],ops[ix])
        loss=F.binary_cross_entropy_with_logits(pred,bits[ix,1:])
        opt.zero_grad(); loss.backward(); opt.step()
    return model.eval(),float(loss.detach())


def evaluate(model,bits,ops):
    pred=(model(bits[:,0],ops)>=0).long()
    truth=bits[:,1:].long()
    exact=(pred==truth).all(3).all(2)
    vals=(pred.transpose(2,3) * (2**torch.arange(bits.shape[2]))).sum(-1)
    return {'final':int(exact[:,-1].sum()),'strict':int(exact.all(1).sum()),
            'prefix_hits':int(exact.sum()),'bit_errors':int((pred!=truth).sum()),'predictions':vals.tolist()}


def run():
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    train,dev=splits()
    train_enc={n:encode(ts,n) for n,ts in train.items()}
    dev_enc={k:encode(ts,int(k.split('/')[0])) for k,ts in dev.items()}
    primitives=torch.tensor([[[a,b]] for op in range(8) for a in range(2) for b in range(2)],dtype=torch.float32)
    p_ops=torch.tensor([[op] for op in range(8) for _ in range(4)])
    p_truth=torch.tensor([local(a,b,op) for op in range(8) for a in range(2) for b in range(2)])
    r={'schema':'trm-set-01/v1','python':platform.python_version(),'torch':torch.__version__,
       'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
       'oracle_checks':audit(),'train_roots':{str(n):[t[0] for t in train[n]] for n in train},
       'dev_roots':{k:[t[0] for t in ts] for k,ts in dev.items()},'steps':STEPS,'batch':BATCH,
       'width':WIDTH,'confirmation_authorized':False,'results':[]}
    for seed in SEEDS:
        for persistent in (True,False):
            model,loss=fit(persistent,seed,train_enc)
            with torch.no_grad():
                p=(model(primitives,p_ops)[:,0,0]>=0).long()
                item={'seed':seed,'model':'persistent' if persistent else 'reset',
                      'params':sum(p.numel() for p in model.parameters()),'last_train_loss':loss,
                      'primitive_exact':int((p==p_truth).all(1).sum()),'primitive_predictions':p.tolist(),
                      'arms':{k:evaluate(model,*x) for k,x in dev_enc.items()}}
            r['results'].append(item)
            print(item['model'],seed,item['primitive_exact'],sum(a['strict'] for a in item['arms'].values()),flush=True)
    return r


if __name__=='__main__':
    r=run()
    (HERE/'receipt.json').write_text(json.dumps(r,sort_keys=True,separators=(',',':'))+'\n')
