"""TRM-LOGIC-02: development-only primitive learning and free rollout."""
import hashlib
import json
import platform
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'trm_resume_01'))
from gym import OPS, apply, make_task  # noqa: E402

SEEDS = (11, 23, 47)
DEPTHS = (4, 8, 16)
STEPS = 300
BATCH = 128
THRESHOLD = 0.95


def bits(x):
    return [(x >> i) & 1 for i in range(4)]


def key(initial, program):
    return (initial, tuple((op, 0 if op == 'NOT' else a % 4 if op == 'ROL' else a)
                           for op, a in program))


def task(root, depth):
    x, program = make_task(root, depth)
    trace = [x]
    for op, a in program:
        trace.append(apply(op, trace[-1], a))
    return root, program, trace


def split():
    seen = set()
    train = []
    for root in range(100000, 110000):
        t = task(root, 4)
        k = key(t[2][0], t[1])
        if k not in seen:
            train.append(t)
            seen.add(k)
        if len(train) == 1024:
            break
    dev = {}
    for d in DEPTHS:
        cohort = []
        for root in range(200000 + d * 10000, 210000 + d * 10000):
            t = task(root, d)
            # Reject collisions even at the four-instruction prefix level.
            k = key(t[2][0], t[1][:4])
            if k not in seen:
                cohort.append(t)
                seen.add(k)
            if len(cohort) == 64:
                break
        assert len(cohort) == 64
        dev[d] = cohort
    assert len(train) == 1024 and len(seen) == 1216
    assert len({t[0] for t in train + sum(dev.values(), [])}) == 1216
    return train, dev


def features(values, ops, args):
    b = torch.arange(4)
    return torch.cat(((values[:, None] >> b) & 1, F.one_hot(ops, 5),
                      (args[:, None] >> b) & 1), dim=1).float()


def encode_tasks(tasks):
    return (torch.tensor([t[2] for t in tasks]),
            torch.tensor([[OPS.index(op) for op, _ in t[1]] for t in tasks]),
            torch.tensor([[a for _, a in t[1]] for t in tasks]))


class Policy(nn.Module):
    def __init__(self, tied):
        super().__init__()
        self.tied = tied
        h = 48 if tied else 26
        self.encoder = nn.Linear(13, h)
        self.cores = nn.ModuleList(nn.Linear(h, h) for _ in range(1 if tied else 4))
        self.head = nn.Linear(h, 4)

    def forward(self, x):
        z = self.encoder(x)
        h = torch.zeros_like(z)
        outputs = []
        for i in range(4):
            h = torch.tanh(z + self.cores[0 if self.tied else i](h))
            outputs.append(self.head(h))
        return torch.stack(outputs, dim=1)


def fit(tied, seed, x, y):
    torch.manual_seed(seed)
    model = Policy(tied)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    rng = torch.Generator().manual_seed(seed + 1000)
    for _ in range(STEPS):
        ix = torch.randint(len(x), (BATCH,), generator=rng)
        pred = model(x[ix])
        loss = F.binary_cross_entropy_with_logits(pred, y[ix, None].expand_as(pred))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def predict(model, x, mode):
    p = model(x).sigmoid()
    if mode == 'adaptive':
        confidence = torch.maximum(p, 1-p).amin(dim=2)
        eligible = confidence >= THRESHOLD
        loops = torch.where(eligible.any(dim=1), eligible.int().argmax(dim=1)+1, 4)
    else:
        loops = torch.full((len(x),), int(mode))
    chosen = p[torch.arange(len(x)), loops-1]
    value = ((chosen >= 0.5).long() * (2 ** torch.arange(4))).sum(dim=1)
    return value, loops


def roll(model, data, mode, corruption='clean'):
    trace, op, arg = data
    n, depth = op.shape
    v = trace[:, 0].clone()
    correct = []
    cost = torch.zeros(n, dtype=torch.long)
    for i in range(depth):
        if i == depth//2 and corruption != 'clean':
            # Exogenous corruption at the true midpoint, independent of prior model errors.
            v = trace[:, i] ^ 1
            if corruption == 'repair':
                v = trace[:, 0].clone()
                for j in range(i):
                    v, loops = predict(model, features(v, op[:, j], arg[:, j]), mode)
                    cost += loops
        v, loops = predict(model, features(v, op[:, i], arg[:, i]), mode)
        cost += loops
        correct.append(v == trace[:, i+1])
    return torch.stack(correct, 1), cost


def pack(matrix, cost):
    # One hex mask per root; bit i is exact correctness after instruction i.
    masks = (matrix.long() * (2 ** torch.arange(matrix.shape[1]))).sum(1).tolist()
    return {'trace_masks': ','.join(format(m, 'x') for m in masks),
            'loops': ','.join(map(str, cost.tolist()))}


def metrics(matrix, cost):
    return {'final': int(matrix[:, -1].sum()), 'strict_trace': int(matrix.all(1).sum()),
            'prefix_hits': int(matrix.sum()), 'total_loops': int(cost.sum())}


def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train, dev = split()
    trace, op, arg = encode_tasks(train)
    x = features(trace[:, :-1].flatten(), op.flatten(), arg.flatten())
    y = ((trace[:, 1:].flatten()[:, None] >> torch.arange(4)) & 1).float()
    p = torch.tensor([(v, o, a) for o in range(5) for v in range(16) for a in range(16)])
    px = features(p[:, 0], p[:, 1], p[:, 2])
    py = torch.tensor([apply(OPS[o], v, a) for v, o, a in p.tolist()])
    receipt = {'schema': 'trm-logic-02/v1', 'python': platform.python_version(),
               'torch': torch.__version__, 'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'gym_sha256': hashlib.sha256((Path(__file__).parent.parent / 'trm_resume_01/gym.py').read_bytes()).hexdigest(),
               'train_roots': [t[0] for t in train], 'dev_roots': {str(d): [t[0] for t in ts] for d, ts in dev.items()},
               'training_primitive_rows': len(x), 'unique_raw_primitives': int(torch.unique(x, dim=0).shape[0]),
               'seeds': SEEDS, 'steps': STEPS, 'batch': BATCH, 'threshold': THRESHOLD,
               'evidence': 'descriptive development benchmark', 'confirmation_authorized': False,
               'results': []}
    for seed in SEEDS:
        for tied in (True, False):
            model = fit(tied, seed, x, y)
            item = {'seed': seed, 'model': 'tied' if tied else 'untied',
                    'params': sum(p.numel() for p in model.parameters()), 'primitive_exact': {}, 'arms': {}}
            with torch.no_grad():
                for mode in ('1', '2', '4', 'adaptive'):
                    v, _ = predict(model, px, mode)
                    item['primitive_exact'][mode] = int((v == py).sum())
                for d, tasks in dev.items():
                    data = encode_tasks(tasks)
                    for mode, corrupt in [('1', 'clean'), ('2', 'clean'), ('4', 'clean'),
                                          ('adaptive', 'clean'), ('4', 'ignore'), ('4', 'repair')]:
                        matrix, cost = roll(model, data, mode, corrupt)
                        item['arms'][f'{d}/{mode}/{corrupt}'] = {**metrics(matrix, cost), **pack(matrix, cost)}
            receipt['results'].append(item)
    return receipt


if __name__ == '__main__':
    print(json.dumps(run(), sort_keys=True, separators=(',', ':')))
