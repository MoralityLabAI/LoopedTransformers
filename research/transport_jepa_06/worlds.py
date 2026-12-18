"""Synchronous table problems with a separate symbolic interpreter."""

import torch
import torch.nn.functional as F

TASKS = ("reach", "hop", "deduction", "binding", "mod5", "compose")
CAP = 8
FEATURES = CAP * 3 + 5 + 6 + 2


def world(g, b, n, depth, shift=False):
    """Generate b examples per task. Global names vary even for n < CAP."""
    ids = torch.rand(6, b, CAP, generator=g).argsort(-1)[..., :n]
    initial = torch.randint(2, (6, b, n), generator=g)
    initial[:2] = F.one_hot(torch.randint(n, (2, b), generator=g), n)
    initial[4:] = torch.randint(5, (2, b, n), generator=g)
    names = F.one_hot(ids, CAP)
    tasks = F.one_hot(torch.arange(6), 6)[:, None, None].expand(6, b, n, 6)
    now = initial
    xs, ys = [], []
    # Graph tables encode incoming neighbors. The hop task is bijective.
    for step in range(depth):
        a, c = torch.randint(n, (2, 6, b, n), generator=g)
        a[1] = torch.rand(b, n, generator=g).argsort(-1)
        a[3] = torch.rand(b, n, generator=g).argsort(-1)
        op = torch.randint(2, (6, b, n), generator=g)
        op[0] = (torch.rand(b, n, generator=g) < 0.35).long()
        c[0] = torch.where(op[0].bool(), c[0], a[0])
        c[1] = a[1]
        c[3] = a[3]
        op[1] = 0
        op[3:5] = 0
        op[5] = int((depth - 1 - step if shift else step) >= depth // 2)
        value = torch.randint(5, (6, b, n), generator=g)
        value[:4] = 0
        left = F.one_hot(ids.gather(2, a), CAP)
        right = F.one_hot(ids.gather(2, c), CAP)
        left[4:] = 0
        right[4:] = 0
        features = torch.cat(
            (names, left, right, F.one_hot(value, 5), tasks, F.one_hot(op, 2)), -1
        )
        xs.append(features.flatten(0, 1).float())
        u, v = now.gather(2, a), now.gather(2, c)
        now = torch.stack(
            (
                u[0] | v[0],
                u[1],
                torch.where(op[2].bool(), u[2] & v[2], u[2] | v[2]),
                u[3],
                (now[4] + value[4]) % 5,
                torch.where(op[5].bool(), now[5] * 2, now[5] + value[5]) % 5,
            )
        )
        ys.append(now.flatten(0, 1))
    return F.one_hot(initial.flatten(0, 1), 5).float(), torch.stack(xs), torch.stack(ys)


def oracle(batch):
    """Slow scalar ceiling, reconstructing references from tokens alone."""
    init, x, _ = batch
    result = []
    state = init.argmax(-1).tolist()
    for data in x.tolist():
        nxt = []
        for tokens, old in zip(data, state, strict=True):
            env = {t.index(1): v for t, v in zip(tokens, old, strict=True)}
            dst = []
            for t, v in zip(tokens, old, strict=True):
                family = t[29:35].index(1)
                op = t[-1]
                if family < 4:
                    u = env[t[8:16].index(1)]
                    w = env[t[16:24].index(1)]
                    if family == 0:
                        v = max(u, w)
                    elif family == 2:
                        v = min(u, w) if op else max(u, w)
                    else:
                        v = u
                else:
                    k = t[24:29].index(1)
                    v = (2 * v if family == 5 and op else v + k) % 5
                dst.append(v)
            nxt.append(dst)
        result.append(nxt)
        state = nxt
    return torch.tensor(result)


def panel_set(seed):
    batches = {}
    for i, (key, n, d, shift) in enumerate(
        [
            ("cal", 6, 3, False),
            ("dev", 6, 3, False),
            ("size", 8, 3, False),
            ("depth", 6, 5, False),
            ("reverse", 6, 3, True),
        ]
    ):
        g = torch.Generator().manual_seed(4000000 + 10 * seed + i)
        batch = world(g, 64, n, d, shift)
        assert torch.equal(batch[-1], oracle(batch))
        batches[key] = batch
    return batches
