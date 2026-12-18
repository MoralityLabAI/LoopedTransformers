"""Development-only Transport-JEPA pilot on synthetic permutation paths."""
import argparse
import json
import math
import platform
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

N, D, DEPTH, CUT = 8, 16, 4, 2
ARMS = ('task', 'aligned', 'shuffled')
FIT_SEEDS = (11, 23, 37)
ROOTS, CONT = 64, 8
DEV_SEED = 800001
STEPS, BATCH, WEIGHT = 400, 64, 1.0


def permutations(g, b, depth):
    return torch.rand(b, depth, N, generator=g).argsort(-1)


def inputs(g, b, depth=DEPTH):
    p = permutations(g, b, depth)
    s = torch.randint(N, (b,), generator=g)
    a = F.one_hot(p, N).float()
    return a, F.one_hot(s, N).float()


def gather_nodes(x, q):
    return x.gather(1, q[..., None].expand(-1, -1, x.shape[-1]))


def transport(a, s, q):
    b, t, n, _ = a.shape
    a = a.gather(2, q[:, None, :, None].expand(b, t, n, n))
    a = a.gather(3, q[:, None, None, :].expand(b, t, n, n))
    return a, s.gather(1, q)


def oracle(a, s):
    for x in a.unbind(1):
        s = torch.bmm(s[:, None, :], x).squeeze(1)
    return s.argmax(-1)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.init = nn.Linear(1, D)
        self.pos = nn.Parameter(torch.randn(N, D) * .4)
        self.slot = nn.Parameter(torch.randn(N, D, D) * (.5 / math.sqrt(D)))
        self.shared = nn.Linear(D, D)
        self.residual = nn.Linear(D, D, bias=False)
        self.head = nn.Linear(D, 1)

    def start(self, s):
        return torch.tanh(self.init(s[..., None]) + self.pos)

    def advance(self, h, a):
        states = []
        for x in a.unbind(1):
            m = x.transpose(1, 2) @ h
            h = torch.tanh(self.shared(m) + torch.einsum('bnd,ndk->bnk', m, self.slot)
                           + .25 * self.residual(h) + self.pos)
            states.append(h)
        return h, states

    def logits(self, h):
        return self.head(h).squeeze(-1)

    def forward(self, a, s):
        return self.advance(self.start(s), a)


def train(seed, arm, steps):
    torch.manual_seed(seed)
    model, teacher = Model(), Model()
    teacher.load_state_dict(model.state_dict())
    teacher.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    g = torch.Generator().manual_seed(10000 + seed)
    for _ in range(steps):
        a, s = inputs(g, BATCH)
        q = permutations(g, BATCH, 1)[:, 0]
        ap, sp = transport(a, s, q)
        y, yp = oracle(a, s), oracle(ap, sp)
        h, _ = model(a, s)
        hp, states = model(ap, sp)
        with torch.no_grad():
            _, targets = teacher(a, s)
        align = q.roll(1, 1) if arm == 'shuffled' else q
        aux = torch.stack([F.mse_loss(z, gather_nodes(t, align))
                           for z, t in zip(states, targets)]).mean()
        loss = .5 * (F.cross_entropy(model.logits(h), y) + F.cross_entropy(model.logits(hp), yp))
        loss = loss + (0. if arm == 'task' else WEIGHT) * aux
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for dst, src in zip(teacher.parameters(), model.parameters()):
                dst.lerp_(src, .02)
    return model.eval()


@torch.no_grad()
def evaluate(model):
    rows = []
    for root in range(ROOTS):
        g = torch.Generator().manual_seed(DEV_SEED + root)
        a, s = inputs(g, 1, CUT)
        q = permutations(g, 1, 1)[:, 0]
        ap, sp = transport(a, s, q)
        h, _ = model(a, s)
        native, _ = model(ap, sp)
        aligned = gather_nodes(h, q)
        wrong = gather_nodes(h, q.roll(1, 1))
        suffix = F.one_hot(permutations(g, CONT, DEPTH - CUT), N).float()
        # Suffix lives in receiver coordinates and was unseen by both prefixes.
        target = oracle(torch.cat([ap.expand(CONT, -1, -1, -1), suffix], 1), sp.expand(CONT, -1))
        row = {'root': root, 'alignment_mse': (native - aligned).square().mean().item(),
               'node_variance': native.var(1, unbiased=False).mean().item()}
        for name, z in [('native', native), ('correct', aligned), ('wrong', wrong), ('zero', torch.zeros_like(native))]:
            end, _ = model.advance(z.expand(CONT, -1, -1), suffix)
            row[name] = (model.logits(end).argmax(-1) == target).int().tolist()
        rows.append(row)
    return rows


def summarize(runs):
    out = {}
    for arm in ARMS:
        rows = [r for run in runs if run['arm'] == arm for r in run['rows']]
        out[arm] = {key: sum(sum(r[key]) for r in rows) / (len(rows)*CONT)
                    for key in ('native', 'correct', 'wrong', 'zero')}
        out[arm].update({key: sum(r[key] for r in rows)/len(rows)
                         for key in ('alignment_mse', 'node_variance')})
    def rate(arm, root, key):
        return sum(sum(run['rows'][root][key]) for run in runs if run['arm']==arm)/(len(FIT_SEEDS)*CONT)
    primary = [rate('aligned', i, 'correct')-rate('task', i, 'correct') for i in range(ROOTS)]
    sham = [rate('shuffled', i, 'correct')-rate('task', i, 'correct') for i in range(ROOTS)]
    causal = [rate('aligned', i, 'correct')-rate('aligned', i, 'wrong') for i in range(ROOTS)]
    mean = lambda x: sum(x)/len(x)
    return {'arms':out, 'primary_delta':mean(primary), 'matched_training_sham_delta':mean(sham),
            'sham_abs_root_max':max(map(abs, sham)), 'aligned_correct_minus_wrong':mean(causal),
            'root_effects':primary, 'sham_root_effects':sham, 'causal_root_effects':causal}


def checks():
    g = torch.Generator().manual_seed(7)
    a,s = inputs(g, 128)
    q = permutations(g, 128, 1)[:,0]
    ap,sp = transport(a,s,q)
    y = oracle(a,s)
    assert torch.equal(oracle(ap,sp), (q == y[:,None]).int().argmax(1))
    assert torch.equal(transport(ap,sp,q.argsort(1))[0],a)
    assert torch.equal(transport(ap,sp,q.argsort(1))[1],s)
    assert not (q == q.roll(1,1)).any()
    assert torch.equal(a.sum(-1), torch.ones_like(a.sum(-1)))
    assert torch.equal(a.sum(-2), torch.ones_like(a.sum(-2)))
    # Exact oracle state transport across a disjoint receiver continuation.
    prefix = F.one_hot(oracle(a[:,:CUT],s),N).float()
    transported = prefix.gather(1,q)
    suffix,_ = inputs(g,128,DEPTH-CUT)
    target = oracle(torch.cat([ap[:,:CUT],suffix],1),sp)
    assert torch.equal(oracle(suffix,transported),target)
    assert (oracle(suffix,prefix.gather(1,q.roll(1,1))) != target).all()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps', type=int, default=STEPS)
    parser.add_argument('--out', type=Path, default=Path('receipt.json'))
    parser.add_argument('--checks-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    checks()
    if args.checks_only:
        print('8 exact-vectorized assertions passed'); return
    runs = []
    for seed in FIT_SEEDS:
        for arm in ARMS:
            model = train(seed, arm, args.steps)
            runs.append({'seed':seed,'arm':arm,'rows':evaluate(model)})
            print(seed, arm, flush=True)
    result = {'experiment':'TRANSPORT-JEPA-01', 'evidence':'development_only', 'torch':str(torch.__version__),
              'python':platform.python_version(), 'steps':args.steps, 'fit_seeds':FIT_SEEDS,
              'roots':ROOTS, 'continuations_per_root':CONT, 'dev_seed':DEV_SEED,
              'summary':summarize(runs), 'runs':runs}
    args.out.write_text(json.dumps(result, sort_keys=True, separators=(',',':'))+'\n')
    print(json.dumps({k:v for k,v in result['summary'].items() if not k.endswith('effects')},indent=2))


if __name__ == '__main__':
    main()
