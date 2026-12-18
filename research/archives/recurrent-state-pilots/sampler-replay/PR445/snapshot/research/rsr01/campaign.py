"""RSR-01: CPU-only recurrent sampler replay, with a quantized STE reference."""
import argparse
import copy
import json
import math
import operator
import resource
import time
from functools import reduce
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("pg", "tis", "score", "full", "atw", "boundary", "lowrank", "jacobian")
DEPTHS = (1, 2, 4, 8, 16)
BITS = (32, 8, 4)
TASKS = ("pointer", "xor")
H = 48
BATCH = 32
STEPS = 48
SYNC = 8
RANK = 4


def rng(seed):
    return torch.Generator().manual_seed(seed)


def data(task, root, depth, n):
    g = rng(root)
    if task == "pointer":
        edges = torch.randint(8, (n, 8), generator=g)
        start = torch.randint(8, (n,), generator=g)
        x = torch.cat((F.one_hot(edges, 8).reshape(n, 64),
                       F.one_hot(start, 8)), dim=1).float()
        y = start.clone()
        for _ in range(depth):
            y = edges.gather(1, y[:, None]).squeeze(1)
        # Independent scalar oracle checks every label.
        ref = []
        for row, p in zip(edges.tolist(), start.tolist()):
            for _ in range(depth):
                p = row[p]
            ref.append(p)
    else:
        vals = torch.randint(2, (n, 16), generator=g)
        x = F.pad(vals.float() * 2 - 1, (0, 56))
        y = vals[:, :depth].sum(1) % 2
        ref = [reduce(operator.xor, row[:depth], 0) for row in vals.tolist()]
    assert y.tolist() == ref
    return x, y


class Model(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.enc = nn.Linear(72, H)
        self.a = nn.Linear(H, H)
        self.b = nn.Linear(H, H)
        self.out = nn.Linear(H, classes)


def quant(x, bits):
    if bits == 32:
        return x
    levels = (1 << (bits - 1)) - 1
    # Per-tensor symmetric fake quantization, scale detached.
    scale = x.detach().abs().amax().clamp_min(1e-8) / levels
    return (x / scale).round().clamp(-levels, levels) * scale


def ste(x, target):
    # Exact forward values, identity derivative with respect to x.
    return target.detach() + (x - x.detach())


def linear(layer, x, old=None, bits=32):
    if old is None:
        return layer(x)
    w = ste(layer.weight, quant(old.weight, bits))
    b = ste(layer.bias, quant(old.bias, bits))
    return F.linear(x, w, b)


def reference(model, old, x, depth, bits):
    """Forward values from stale quantized sampler; chosen STE Jacobian."""
    h = torch.tanh(linear(model.enc, x, old.enc, bits))
    h = ste(h, quant(h, bits))
    trace = [h]
    pre = []
    for _ in range(depth):
        for layer, sampler in ((model.a, old.a), (model.b, old.b)):
            p = torch.tanh(linear(layer, h, sampler, bits))
            pre.append(p)
            h = ste(p, quant(p, bits))
            trace.append(h)
    logits = linear(model.out, h, old.out, bits)
    logits = ste(logits, quant(logits, bits))
    return logits, trace, pre


def replay(model, old, x, depth, bits, arm, trace, pre, target):
    h = torch.tanh(model.enc(x))
    distances = [1 - F.cosine_similarity(h.detach(), trace[0], dim=-1)]
    probes = []
    count = 0
    if arm in ("full", "atw", "jacobian"):
        h = ste(h, trace[0])
        count += trace[0].numel() * 4
    for i in range(2 * depth):
        layer, sampler = (model.a, old.a) if i % 2 == 0 else (model.b, old.b)
        p = torch.tanh(layer(h))
        distances.append(1 - F.cosine_similarity(p.detach(), trace[i+1], dim=-1))
        if arm == "jacobian":
            with torch.no_grad():
                # Local Jacobian probe in a fixed unit direction; no second derivatives.
                v = torch.where(torch.arange(H) % 2 == 0, 1., -1.) / math.sqrt(H)
                jp = F.linear(v, layer.weight) * (1 - p.detach().square())
                jq = F.linear(v, quant(sampler.weight, bits)) * (1 - pre[i].square())
                probes.append((jp-jq).norm(dim=-1) / jq.norm(dim=-1).clamp_min(1e-8))
        h = p
        if arm in ("full", "atw", "jacobian") or (arm == "boundary" and i % 2 == 1):
            h = ste(h, trace[i+1])
            count += trace[i+1].numel() * 4
        elif arm == "lowrank" and i % 2 == 1:
            with torch.no_grad():
                delta = trace[i+1] - h.detach()
                u, s, vh = torch.linalg.svd(delta, full_matrices=False)
                k = min(RANK, s.numel())
                correction = (u[:, :k] * s[:k]) @ vh[:k]
                count += 4 * k * (delta.shape[0] + delta.shape[1] + 1)
            h = h + correction
    z = model.out(h)
    if arm in ("full", "atw", "boundary", "lowrank", "jacobian"):
        z = ste(z, target)
        count += target.numel() * 4
    weight = torch.ones(x.shape[0])
    if arm == "atw":
        weight = (1 - torch.stack(distances).amax(0) / .1).clamp(0, 1)
    if arm == "jacobian":
        weight = (1 - torch.stack(probes).amax(0) / .5).clamp(0, 1)
    return z, weight.detach(), count, torch.stack(distances).amax(0).mean().item()


def sampled(q, y, root):
    u = torch.rand((q.shape[0], 1), generator=rng(root))
    a = (u > q.cumsum(1)).sum(1).clamp_max(q.shape[1]-1)
    baseline = q.gather(1, y[:, None]).squeeze(1)
    reward = (a == y).float()
    return a, reward - baseline, reward


def objective(z, q, a, advantage, weight, arm):
    logp = z.log_softmax(1).gather(1, a[:, None]).squeeze(1)
    if arm == "score":
        score = z.gather(1, a[:, None]).squeeze(1) - (z*q).sum(1)
        return -(advantage * score).mean()
    if arm == "tis":
        mu = q.gather(1, a[:, None]).squeeze(1).clamp_min(1e-12)
        weight = weight * (logp.detach().exp() / mu).clamp_max(2.)
    return -(advantage * weight * logp).mean()


def flat_grad(loss, model):
    return torch.cat([g.reshape(-1) for g in torch.autograd.grad(loss, model.parameters())])


def compare(g, ref):
    ng, nr = g.norm().item(), ref.norm().item()
    return {"cosine": float(F.cosine_similarity(g, ref, dim=0)) if min(ng, nr) > 1e-12 else None,
            "relative_error": (g-ref).norm().item() / max(nr, 1e-12),
            "gradient_norm": ng, "reference_norm": nr}


def diagnostic(model, old, task, seed, bits, depth):
    x, y = data(task, seed, depth, BATCH)
    z, trace, pre = reference(model, old, x, depth, bits)
    target = z.detach()
    q = target.softmax(1)
    a, adv, _ = sampled(q, y, seed+1)
    weight = torch.ones(BATCH)
    ref = flat_grad(objective(z, q, a, adv, weight, "pg"), model)
    trace = [v.detach() for v in trace]
    pre = [v.detach() for v in pre]
    rows = []
    for arm in ARMS:
        zz, w, size, dist = replay(model, old, x, depth, bits, arm, trace, pre, target)
        g = flat_grad(objective(zz, q, a, adv, w, arm), model)
        row = compare(g, ref)
        row.update(arm=arm, bits=bits, depth=depth, task=task,
                   weight_mean=w.mean().item(), weight_zero=(w==0).float().mean().item(),
                   replay_payload_estimate_bytes=size, activation_distance=dist)
        if bits == 32 and old is model and arm in ("pg", "tis", "score", "full", "boundary", "lowrank"):
            assert row["relative_error"] < 2e-5, row
        if arm in ("full", "atw", "boundary", "lowrank", "jacobian"):
            assert torch.equal(zz.detach(), target)
        rows.append(row)
    return rows


def selfcheck():
    torch.manual_seed(101)
    m = Model(8)
    old = copy.deepcopy(m)
    x, y = data("pointer", 202, 4, BATCH)
    z = torch.randn(BATCH, 8, requires_grad=True)
    target = torch.randn_like(z)
    q = target.softmax(1)
    a, adv, _ = sampled(q, y, 101)
    w = torch.ones(BATCH)
    g1 = torch.autograd.grad(objective(z, q, a, adv, w, "score"), z)[0]
    g2 = torch.autograd.grad(objective(ste(z, target), q, a, adv, w, "pg"), z)[0]
    assert torch.allclose(g1, g2, atol=1e-7, rtol=1e-6)
    for bits in BITS:
        zs, hs, _ = reference(m, old, x, 4, bits)
        with torch.no_grad():
            h = quant(torch.tanh(F.linear(x, quant(old.enc.weight,bits), quant(old.enc.bias,bits))),bits)
            for _ in range(4):
                for layer in (old.a,old.b):
                    h = quant(torch.tanh(F.linear(h,quant(layer.weight,bits),quant(layer.bias,bits))),bits)
            expected = quant(F.linear(h,quant(old.out.weight,bits),quant(old.out.bias,bits)),bits)
        assert torch.equal(zs.detach(), expected)
        assert torch.equal(hs[-1].detach(), h)
    diagnostic(m, m, "pointer", 301, 32, 4)


@torch.no_grad()
def evaluate(model, task, seed, bits):
    rows = []
    for depth in DEPTHS:
        x, y = data(task, seed+depth, depth, 128)
        z, _, _ = reference(model, model, x, depth, bits)
        q = z.softmax(1)
        rows.append({"depth": depth, "correct": int((z.argmax(1)==y).sum()),
                     "n": len(y), "expected_reward": q.gather(1,y[:,None]).mean().item()})
    return rows


def train(task, seed, bits, arm):
    torch.manual_seed(seed)
    model = Model(8 if task == "pointer" else 2)
    old = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    start = time.monotonic()
    samples = []
    for step in range(STEPS):
        if step % SYNC == 0:
            old.load_state_dict(model.state_dict())
        depth = (1,2,4)[step % 3]
        root = 10000000 + 10000*seed + 2*step
        x, y = data(task, root, depth, BATCH)
        with torch.no_grad():
            target, trace, pre = reference(model, old, x, depth, bits)
            q = target.softmax(1)
            a, adv, reward = sampled(q, y, root+1)
        z, w, size, dist = replay(model, old, x, depth, bits, arm, trace, pre, target)
        loss = objective(z, q, a, adv, w, arm)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        opt.step()
        samples.append((reward.mean().item(), w.mean().item(), size, dist))
    elapsed = time.monotonic() - start
    return {"task": task, "seed": seed, "bits": bits, "arm": arm,
            "steps": STEPS, "sync": SYNC, "parameters": sum(p.numel() for p in model.parameters()),
            "train_reward": sum(s[0] for s in samples)/STEPS,
            "weight_mean": sum(s[1] for s in samples)/STEPS,
            "payload_estimate_bytes": sum(s[2] for s in samples),
            "activation_distance_mean": sum(s[3] for s in samples)/STEPS,
            "train_seconds": elapsed,
            "evaluation": evaluate(model, task, 90000000 + 1000*seed, bits)}


def run(seed, output):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    selfcheck()
    t0 = time.monotonic()
    diagnostics, training = [], []
    for task in TASKS:
        torch.manual_seed(seed)
        m = Model(8 if task == "pointer" else 2)
        stale = copy.deepcopy(m)
        # Fixed controlled mismatch independent of outcomes.
        with torch.no_grad():
            for p in stale.parameters():
                p.add_(torch.randn_like(p)*.015)
        for bits in BITS:
            for depth in DEPTHS:
                for lag, old in (("fresh",m),("perturbed",stale)):
                    rows = diagnostic(m, old, task, 50000000+1000*seed+depth, bits, depth)
                    for row in rows:
                        row.update(seed=seed, lag=lag)
                    diagnostics.extend(rows)
            for arm in ARMS:
                training.append(train(task, seed, bits, arm))
            print(task, bits, "completed", flush=True)
    result = {"schema":"rsr01/v1", "seed":seed, "torch":torch.__version__,
              "diagnostics":diagnostics, "training":training,
              "wall_seconds":time.monotonic()-t0,
              "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    assert result["peak_rss_kib"] < 6*1024*1024
    assert len(diagnostics)==len(TASKS)*len(BITS)*len(DEPTHS)*2*len(ARMS)
    assert len(training)==len(TASKS)*len(BITS)*len(ARMS)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


def aggregate(directory, output):
    import statistics
    files = sorted(directory.rglob("seed-*.json"))
    runs = [json.loads(p.read_text()) for p in files]
    assert sorted(r["seed"] for r in runs) == list(range(5))
    assert all(r["schema"]=="rsr01/v1" for r in runs)
    assert all(len(r["training"])==48 and len(r["diagnostics"])==480 for r in runs)
    rows = [r for run in runs for r in run["training"]]
    diag = [r for run in runs for r in run["diagnostics"]]
    out = {"training": [], "gradient": [], "seeds": [r["seed"] for r in runs],
           "peak_rss_kib": max(r["peak_rss_kib"] for r in runs),
           "wall_seconds": [r["wall_seconds"] for r in runs]}
    for task in TASKS:
        for bits in BITS:
            for arm in ARMS:
                group = sorted((r for r in rows if (r["task"],r["bits"],r["arm"])==(task,bits,arm)),key=lambda r:r["seed"])
                base = sorted((r for r in rows if (r["task"],r["bits"],r["arm"])==(task,bits,"pg")),key=lambda r:r["seed"])
                assert len(group)==len(base)==5
                for depth in DEPTHS:
                    ix = DEPTHS.index(depth)
                    vals = [r["evaluation"][ix]["correct"]/r["evaluation"][ix]["n"] for r in group]
                    control = [r["evaluation"][ix]["correct"]/r["evaluation"][ix]["n"] for r in base]
                    delta = [a-b for a,b in zip(vals,control)]
                    out["training"].append({"task":task,"bits":bits,"arm":arm,"depth":depth,
                        "accuracy_mean":statistics.mean(vals),"paired_delta_mean":statistics.mean(delta),
                        "paired_deltas":delta,"expected_reward_mean":statistics.mean(r["evaluation"][ix]["expected_reward"] for r in group),
                        "train_seconds_mean":statistics.mean(r["train_seconds"] for r in group),
                        "payload_estimate_mean":statistics.mean(r["payload_estimate_bytes"] for r in group)})
                    for lag in ("fresh","perturbed"):
                        d = [r for r in diag if (r["task"],r["bits"],r["arm"],r["depth"],r["lag"])==(task,bits,arm,depth,lag)]
                        assert len(d)==5
                        cos = [r["cosine"] for r in d if r["cosine"] is not None]
                        out["gradient"].append({"task":task,"bits":bits,"arm":arm,"depth":depth,"lag":lag,
                            "cosine_mean":statistics.mean(cos) if cos else None,"zero_gradient_seeds":5-len(cos),
                            "relative_error_mean":statistics.mean(r["relative_error"] for r in d),
                            "weight_mean":statistics.mean(r["weight_mean"] for r in d)})
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    print("Verified five seed receipts; research effects are reported, not CI pass criteria.")
    print("| Task | Bits | Arm | Depth 16 acc. | Paired delta |")
    print("|---|---:|---|---:|---:|")
    for row in out["training"]:
        if row["depth"]==16:
            print("| {} | {} | {} | {:.3f} | {:+.3f} |".format(row["task"],row["bits"],row["arm"],row["accuracy_mean"],row["paired_delta_mean"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=range(5))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--aggregate", type=Path)
    args = parser.parse_args()
    if args.aggregate is not None:
        aggregate(args.aggregate,args.output)
    elif args.seed is not None:
        run(args.seed,args.output)
    else:
        parser.error("provide --seed or --aggregate")
