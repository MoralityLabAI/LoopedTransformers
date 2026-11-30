"""CPU pilot: transfer recurrent register state across independent models."""
import argparse
import json
import time
from pathlib import Path
import torch
from torch import nn


def oracle(x):
    s = torch.zeros(len(x), dtype=torch.long)
    out = []
    for op in x.T:
        s = torch.where(op < 4, s ^ op, op - 4)
        out.append(s)
    return torch.stack(out, 1)


def prefixes():
    ids = torch.randperm(4096, generator=torch.Generator().manual_seed(20261130))
    p = (ids[:, None] // (8 ** torch.arange(4))) % 8
    return p[:3072], p[3072:3584], p[3584:]


class Loop(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.start = nn.Parameter(torch.zeros(w))
        self.emb = nn.Embedding(8, w)
        self.attn = nn.MultiheadAttention(w, 2, batch_first=True)
        self.n1 = nn.LayerNorm(w)
        self.ff = nn.Sequential(nn.Linear(w, 2*w), nn.GELU(), nn.Linear(2*w, w))
        self.n2 = nn.LayerNorm(w)
        self.head = nn.Linear(w, 4)

    def step(self, h, op):
        z = torch.stack((h, self.emb(op)), 1)
        h = self.n1(h + self.attn(z[:, :1], z, z, need_weights=False)[0][:, 0])
        return self.n2(h + self.ff(h))

    def run(self, x, h=None):
        h = self.start.expand(len(x), -1) if h is None else h
        out = []
        for op in x.T:
            h = self.step(h, op)
            out.append(h)
        return torch.stack(out, 1)


def fit(seed, w, steps, train):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed+1000)
    m = Loop(w)
    opt = torch.optim.AdamW(m.parameters(), lr=.003)
    for _ in range(steps):
        p = train[torch.randint(len(train), (96,), generator=g)]
        x = torch.cat((p, torch.randint(8, (96, 3), generator=g)), 1)
        loss = nn.functional.cross_entropy(m.head(m.run(x)).flatten(0,1), oracle(x).flatten())
        opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()


def maps(x, y, g):
    a, b = x.mean(0), y.mean(0)
    xc, yc = x-a, y-b
    def ortho(z):
        u, _, vh = torch.linalg.svd(xc.T @ z, full_matrices=False)
        return u @ vh
    w = ortho(yc)
    ws = ortho(yc[torch.randperm(len(y), generator=g)])
    wr = torch.linalg.qr(torch.randn(x.shape[1], x.shape[1], generator=g))[0]
    ridge = torch.linalg.solve(xc.T @ xc + .1*torch.eye(x.shape[1]), xc.T @ yc)
    return {'procrustes': lambda h: (h-a)@w+b,
            'shuffled_fit': lambda h: (h-a)@ws+b,
            'random_rotation': lambda h: (h-a)@wr+b,
            'ridge': lambda h: (h-a)@ridge+b,
            'identity': lambda h: h,
            'mean': lambda h: b.expand_as(h)}


@torch.no_grad()
def evaluate(a, b, cal, test, seed):
    g = torch.Generator().manual_seed(seed+8000)
    fs = maps(a.run(cal)[:, -1], b.run(cal)[:, -1], g)
    donor = test.roll(1, 0)
    keep = oracle(test)[:, -1] != oracle(donor)[:, -1]
    r, d = test[keep], donor[keep]
    suffix = torch.randint(4, (len(r), 3), generator=g)
    target = oracle(torch.cat((d, suffix), 1))[:, -1]
    factual = oracle(torch.cat((r, suffix), 1))[:, -1]
    ha, hb = a.run(d)[:, -1], b.run(d)[:, -1]
    hr = b.run(r)[:, -1]
    def score(h):
        return int((b.head(b.run(suffix, h)[:, -1]).argmax(-1) == target).sum())
    op = suffix[:, 0]
    scale = (hb-hb.mean(0)).square().mean().sqrt().clamp_min(1e-8)
    return {'n': len(r), 'source_native': int((a.head(a.run(suffix, ha)[:, -1]).argmax(-1) == target).sum()),
            'recipient_factual': int((b.head(b.run(suffix, hr)[:, -1]).argmax(-1) == factual).sum()),
            'recipient_no_patch': score(hr), 'native_donor': score(hb),
            'arms': {k: {'correct': score(f(ha)), 'one_step_defect': float((f(a.step(ha, op))-b.step(f(ha), op)).square().mean().sqrt()/scale)} for k, f in fs.items()}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--width', type=int, default=24)
    p.add_argument('--steps', type=int, default=400)
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--out', type=Path, default=Path('receipt.json'))
    args = p.parse_args()
    assert args.width > 0 and args.width % 2 == 0 and args.seeds >= 2
    torch.set_num_threads(1)
    start = time.monotonic()
    train, cal, test = prefixes()
    models = [fit(i+17, args.width, args.steps, train) for i in range(args.seeds)]
    pairs = {f'{i+17}->{j+17}': evaluate(a,b,cal,test,100*i+j) for i,a in enumerate(models) for j,b in enumerate(models) if i != j}
    out = {'schema':'plato-dyn-01-v0','device':'cpu','torch':torch.__version__,'width':args.width,'steps':args.steps,'seeds':args.seeds,'prefix_split':[len(train),len(cal),len(test)],'pairs':pairs,'wall_seconds':time.monotonic()-start}
    args.out.write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
