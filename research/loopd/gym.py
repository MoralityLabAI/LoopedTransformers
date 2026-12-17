"""LT-LOOPD-01: CPU development reference, frozen tied recurrent Transformer."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

V, D, H, DEPTH = 32, 48, 4, 4


class Adapter(nn.Module):
    def __init__(self, rank=8):
        super().__init__()
        self.a = nn.Linear(D, rank, bias=False)
        self.b = nn.Linear(rank, 3 * D, bias=False)
        nn.init.zeros_(self.b.weight)
        self.mask = nn.Parameter(torch.zeros(D))

    def forward(self, x):
        return self.b(self.a(x))


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.pos = nn.Embedding(128, D)
        self.n1, self.n2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.qkv = nn.Linear(D, 3 * D)
        self.out = nn.Linear(D, D)
        self.ff = nn.Sequential(nn.Linear(D, 2 * D), nn.GELU(), nn.Linear(2 * D, D))
        self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, V))

    def block(self, x, cache=None, adapter=None, causal=True):
        b, n, _ = x.shape
        z = self.n1(x)
        qkv = self.qkv(z)
        if adapter is not None:
            qkv = qkv + adapter(z)
        q, k, v = (t.reshape(b, n, H, D // H).transpose(1, 2) for t in qkv.chunk(3, -1))
        p = 0 if cache is None else cache[0].size(2)
        if cache is not None:
            k, v = torch.cat((cache[0], k), 2), torch.cat((cache[1], v), 2)
        mask = None
        if causal:
            mask = torch.arange(p + n)[None, :] <= (p + torch.arange(n))[:, None]
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.out(a.transpose(1, 2).reshape(b, n, D))
        return x + self.ff(self.n2(x)), (k, v)

    def full(self, tokens, caches=None):
        p = 0 if caches is None else caches[0][0].size(2)
        x = self.emb(tokens) + self.pos(torch.arange(p, p + tokens.size(1)))
        result = []
        for r in range(DEPTH):
            x, kv = self.block(x, None if caches is None else caches[r])
            result.append(kv)
        return self.head(x), result

    def draft(self, caches, adapter, width):
        p = caches[0][0].size(2)
        x = adapter.mask[None, None, :] + self.pos(torch.arange(p, p + width))[None, :, :]
        x = x.expand(caches[0][0].size(0), -1, -1)
        x, _ = self.block(x, caches[0], adapter, causal=False)
        return self.head(x)


def crop(caches, length):
    return [(k[:, :, :length, :], v[:, :, :length, :]) for k, v in caches]


@torch.no_grad()
def teacher(model, prefix, steps):
    logits, cache = model.full(prefix)
    ys, distributions = [], []
    for _ in range(steps):
        pred = logits[:, -1].argmax(-1)
        ys.append(pred[:, None])
        distributions.append(logits[:, -1].softmax(-1))
        logits, cache = model.full(pred[:, None], cache)
    return torch.cat(ys, 1), torch.stack(distributions, 1)


def train(model, adapter, roots, steps=120):
    with torch.no_grad():
        _, cache = model.full(roots)
        labels, target = teacher(model, roots, 3)
    optim = torch.optim.AdamW(adapter.parameters(), lr=0.01)
    losses = []
    for _ in range(steps):
        logits = model.draft(cache, adapter, 3)
        logq = logits.log_softmax(-1)
        loss = ((target - logq.exp()).abs().sum(-1).mean()
                + 0.1 * F.kl_div(logq, target, reduction='sum') / labels.numel()
                + 0.1 * F.cross_entropy(logits.flatten(0, 1), labels.flatten()))
        optim.zero_grad()
        loss.backward()
        optim.step()
        losses.append(float(loss.detach()))
    return [losses[0], losses[-1]]


@torch.no_grad()
def speculative(model, adapter, prefix, steps, width, mode='learned', audit=True):
    logits, cache = model.full(prefix)
    generated, accepted, proposed, calls, rejects = [], 0, 0, 0, 0
    position_accept, position_reach = [0] * width, [0] * width
    while len(generated) < steps:
        k = min(width, steps - len(generated))
        draft = model.draft(cache, adapter, k).argmax(-1)
        if mode == 'forced_reject':
            draft[0, 0] = (logits[0, -1].argmax() + 1) % V
        elif mode == 'oracle':
            draft, _ = teacher(model, torch.cat((prefix, torch.tensor([generated], dtype=torch.long)), 1), k)
        p = cache[0][0].size(2)
        trial_logits, trial_cache = model.full(draft, cache)
        calls += 1
        proposed += k
        expected = torch.cat((logits[:, -1:], trial_logits[:, :-1]), 1).argmax(-1)
        a = 0
        for j in range(k):
            position_reach[j] += 1
            if draft[0, j] != expected[0, j]:
                break
            position_accept[j] += 1
            a += 1
        generated.extend(draft[0, :a].tolist())
        accepted += a
        if a == k:
            logits, cache = trial_logits, trial_cache
        else:
            rejects += 1
            correction = expected[:, a:a + 1]
            generated.append(int(correction.item()))
            logits, cache = model.full(correction, crop(trial_cache, p + a))
            calls += 1
        assert all(kv[0].size(2) == prefix.size(1) + len(generated) for kv in cache)
        if audit:
            fresh_logits, fresh = model.full(torch.cat((prefix, torch.tensor([generated])), 1))
            assert logits[:, -1].argmax(-1).item() == fresh_logits[:, -1].argmax(-1).item()
            for (k1, v1), (k2, v2) in zip(cache, fresh):
                torch.testing.assert_close(k1, k2, atol=2e-5, rtol=2e-5)
                torch.testing.assert_close(v1, v2, atol=2e-5, rtol=2e-5)
    return generated, dict(accepted=accepted, proposed=proposed, verifier_calls=calls,
                           rejects=rejects, position_accept=position_accept, position_reach=position_reach)


def run():
    torch.set_num_threads(1)
    torch.manual_seed(20261207)
    model = Model().eval().requires_grad_(False)
    adapter = Adapter()
    roots = torch.randint(V, (96, 8))
    start = time.perf_counter()
    loss = train(model, adapter, roots)
    assert loss[-1] < loss[0]
    test = torch.randint(V, (16, 8))
    rows = []
    for i, prefix in enumerate(test):
        prefix = prefix[None, :]
        baseline, _ = teacher(model, prefix, 24)
        for width, mode in [(1, 'learned'), (2, 'learned'), (3, 'learned'), (4, 'learned'), (8, 'learned'), (3, 'forced_reject'), (3, 'oracle')]:
            tokens, counts = speculative(model, adapter, prefix, 24, width, mode)
            assert tokens == baseline[0].tolist(), (i, width, mode)
            if mode == 'forced_reject':
                assert counts['accepted'] == 0 and counts['rejects'] == 24
            if mode == 'oracle':
                assert counts['accepted'] == 24 and counts['rejects'] == 0
            rows.append(dict(root=i, prefix=prefix[0].tolist(), width=width, mode=mode,
                             tokens=tokens, baseline=baseline[0].tolist(), **counts))
    return dict(experiment='LT-LOOPD-01', seed=20261207, torch=torch.__version__,
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                evidence='synthetic engineering development only', teacher='random frozen single checkpoint',
                train_roots=96, dev_roots=16, loss=loss, parity_cases=len(rows),
                tokens_checked=len(rows)*24, wall_seconds=time.perf_counter()-start, rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='receipt.json')
    args = parser.parse_args()
    receipt = run()
    Path(args.out).write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({k: v for k, v in receipt.items() if k != 'rows'}, indent=2))
