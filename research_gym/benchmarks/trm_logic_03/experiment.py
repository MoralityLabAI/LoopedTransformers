"""TRM-LOGIC-03: exhaustive primitive fidelity, actual early exit, CPU only."""
import base64
import hashlib
import json
import platform
import sys
import time
import zlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'trm_resume_01'))
from gym import OPS, apply, make_task  # noqa: E402

SEEDS = (11, 23, 47)
ARMS = (('tied48', 48, True), ('untied48', 48, False), ('untied26', 26, False))
DEPTHS = (4, 8, 16, 32)
EPOCHS = 300
MODES = ('1', '2', '4', 'a95', 'a99')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def features(v, o, a):
    b = torch.arange(4)
    return torch.cat(((v[:, None] >> b) & 1, F.one_hot(o, 5),
                      (a[:, None] >> b) & 1), dim=1).float()


def task(root, depth):
    x, program = make_task(root, depth)
    trace = [x]
    for op, a in program:
        trace.append(apply(op, trace[-1], a))
    return root, program, trace


def key(t):
    return (t[2][0], tuple((op, 0 if op == 'NOT' else a % 4 if op == 'ROL' else a)
                            for op, a in t[1][:4]))


def split():
    # Exclude every prior LOGIC-02 canonical prefix and RESUME-01 root prefix.
    # Root ranges are pinned in the parent LOGIC-02 README.
    old = list(range(100000, 101024)) + list(range(64))
    old += [r for start in (240000, 280000, 360000) for r in range(start, start+64)]
    seen = {key(task(r, 4)) for r in old}
    dev = {}
    for d in DEPTHS:
        ts = []
        for r in range(500000 + d*10000, 510000 + d*10000):
            t = task(r, d)
            if key(t) not in seen:
                seen.add(key(t))
                ts.append(t)
            if len(ts) == 64:
                break
        assert len(ts) == 64
        dev[d] = ts
    assert len({t[0] for ts in dev.values() for t in ts}) == 256
    return dev


class Policy(nn.Module):
    def __init__(self, width, tied):
        super().__init__()
        self.encoder = nn.Linear(13, width)
        self.cores = nn.ModuleList(nn.Linear(width, width) for _ in range(1 if tied else 4))
        self.head = nn.Linear(width, 4)
        self.tied = tied

    def update(self, z, h, i):
        return torch.tanh(z + self.cores[0 if self.tied else i](h))

    def forward(self, x):
        z = self.encoder(x)
        h = torch.zeros_like(z)
        outs = []
        for i in range(4):
            h = self.update(z, h, i)
            outs.append(self.head(h))
        return torch.stack(outs, 1)


def fit(width, tied, seed, x, y):
    torch.manual_seed(seed)
    model = Policy(width, tied)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    rng = torch.Generator().manual_seed(seed + 1000)
    for _ in range(EPOCHS):
        # Every epoch sees the whole table exactly once, balanced by opcode.
        ix = torch.stack([torch.randperm(256, generator=rng) + 256*i for i in range(5)])
        for batch in ix.reshape(5, 4, 64).transpose(0, 1).reshape(4, 320):
            pred = model(x[batch])
            loss = F.binary_cross_entropy_with_logits(pred, y[batch, None].expand_as(pred))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


def decode(logits):
    return ((logits >= 0).long() * (2 ** torch.arange(4))).sum(-1)


def predict(model, x, mode):
    z = model.encoder(x)
    h = torch.zeros_like(z)
    n = len(x)
    if not mode.startswith('a'):
        for i in range(int(mode)):
            h = model.update(z, h, i)
        return decode(model.head(h)), torch.full((n,), int(mode))
    threshold = int(mode[1:]) / 100
    active = torch.arange(n)
    values = torch.empty(n, dtype=torch.long)
    loops = torch.empty_like(values)
    for i in range(4):
        h = model.update(z, h, i)
        logits = model.head(h)
        done = (logits.abs().sigmoid().amin(1) >= threshold) if i < 3 else torch.ones(len(h), dtype=torch.bool)
        values[active[done]] = decode(logits[done])
        loops[active[done]] = i + 1
        if bool(done.all()):
            break
        active, z, h = active[~done], z[~done], h[~done]
    return values, loops


def dense_reference(model, x, mode):
    logits = model(x)
    if mode.startswith('a'):
        ok = logits.abs().sigmoid().amin(2) >= int(mode[1:])/100
        loops = torch.where(ok.any(1), ok.int().argmax(1)+1, 4)
    else:
        loops = torch.full((len(x),), int(mode))
    return decode(logits[torch.arange(len(x)), loops-1]), loops


def rollout(model, ts, mode):
    trace = torch.tensor([t[2] for t in ts])
    ops = torch.tensor([[OPS.index(op) for op, _ in t[1]] for t in ts])
    args = torch.tensor([[a for _, a in t[1]] for t in ts])
    v = trace[:, 0]
    cost = torch.zeros(len(ts), dtype=torch.long)
    pred = []
    for i in range(ops.shape[1]):
        x = features(v, ops[:, i], args[:, i])
        v, loops = predict(model, x, mode)
        cost += loops
        pred.append(v)
    values = torch.stack(pred, 1)
    correct = values == trace[:, 1:]
    return {'final': int(correct[:, -1].sum()), 'trace': int(correct.all(1).sum()),
            'loops': int(cost.sum()), 'values': values.tolist(), 'root_cost': cost.tolist()}


def bench(model, x, mode):
    for _ in range(5):
        predict(model, x, mode)
    samples = []
    for _ in range(21):
        start = time.perf_counter_ns()
        predict(model, x, mode)
        samples.append(time.perf_counter_ns() - start)
    return samples


def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p = torch.tensor([(v, o, a) for o in range(5) for v in range(16) for a in range(16)])
    x = features(p[:, 0], p[:, 1], p[:, 2])
    truth = torch.tensor([apply(OPS[o], v, a) for v, o, a in p.tolist()])
    y = ((truth[:, None] >> torch.arange(4)) & 1).float()
    dev = split()
    r = {'schema': 'trm-logic-03/v1', 'python': platform.python_version(), 'torch': torch.__version__,
         'source_sha256': sha(Path(__file__)), 'gym_sha256': sha(HERE.parent/'trm_resume_01/gym.py'),
         'prior_root_manifest': 'TRM-LOGIC-02 README at 1e9cd7f7be52cca95f1bb777dae88236cf60f3ed',
         'epochs': EPOCHS,
         'roots': {str(d): [t[0] for t in ts] for d, ts in dev.items()}, 'results': [],
         'confirmation_authorized': False}
    timing = []
    for seed in SEEDS:
        for name, width, tied in ARMS:
            m = fit(width, tied, seed, x, y)
            item = {'seed': seed, 'model': name, 'params': sum(p.numel() for p in m.parameters()),
                    'width': width, 'primitive': {}, 'program': {}}
            with torch.no_grad():
                for mode in MODES:
                    v, loops = predict(m, x, mode)
                    ref, ref_loops = dense_reference(m, x, mode)
                    assert torch.equal(v, ref) and torch.equal(loops, ref_loops), (name, seed, mode)
                    item['primitive'][mode] = {'correct_by_op': (v == truth).reshape(5, 256).sum(1).tolist(),
                                              'predictions': v.tolist(), 'loops': loops.tolist()}
                    for d, ts in dev.items():
                        item['program'][f'{d}/{mode}'] = rollout(m, ts, mode)
                # Fixed and active paths use real compute; benchmark both sizes.
                for batch in (64, 1280):
                    for mode in ('4', 'a95', 'a99'):
                        timing.append({'seed': seed, 'model': name, 'batch': batch, 'mode': mode,
                                       'ns': bench(m, x[:batch], mode)})
            r['results'].append(item)
            print(name, seed, item['primitive']['4']['correct_by_op'], file=sys.stderr, flush=True)
    return r, timing


if __name__ == '__main__':
    r, timing = run()
    (HERE/'receipt.json').write_text(json.dumps(r, sort_keys=True, separators=(',', ':'))+'\n')
    (HERE/'timing.json').write_text(json.dumps(timing, sort_keys=True, separators=(',', ':'))+'\n')
    # Archive can be split into small transport chunks; lossless canonical JSON.
    data = base64.b64encode(zlib.compress((HERE/'receipt.json').read_bytes(), 9)).decode()
    (HERE/'receipt.zlib.b64').write_text(data+'\n')
