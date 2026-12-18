"""LT-RLENS-01: development-only class-VJP lens on frozen LOOPSCOPE checkpoints."""
from __future__ import annotations
import argparse
from contextlib import ExitStack, contextmanager, nullcontext
import hashlib
import inspect
import json
import math
from pathlib import Path
import time
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F


class ForwardAs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, proxy):
        return value

    @staticmethod
    def backward(ctx, grad):
        return None, grad


@contextmanager
def relevance_rules(model):
    """LOOPSCOPE has centered LayerNorm and GELU, not RMSNorm/SwiGLU."""
    original_gelu = F.gelu

    def gelu(x, approximate="none"):
        value = original_gelu(x, approximate=approximate)
        if approximate == "tanh":
            factor = 0.5 * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))
        elif approximate == "none":
            factor = 0.5 * (1 + torch.erf(x / math.sqrt(2)))
        else:
            raise ValueError(approximate)
        return ForwardAs.apply(value.detach(), x * factor.detach())

    def ln(m, x):
        value = F.layer_norm(x, m.normalized_shape, m.weight, m.bias, m.eps)
        dims = tuple(range(x.ndim - len(m.normalized_shape), x.ndim))
        z = x - x.mean(dims, keepdim=True)
        proxy = z * (z.square().mean(dims, keepdim=True) + m.eps).rsqrt().detach()
        if m.weight is not None:
            proxy = proxy * m.weight
        if m.bias is not None:
            proxy = proxy + m.bias
        return ForwardAs.apply(value.detach(), proxy)

    with ExitStack() as stack:
        for m in model.modules():
            if isinstance(m, nn.LayerNorm):
                stack.enter_context(patch.object(m, "forward", lambda x, m=m: ln(m, x)))
        stack.enter_context(patch.object(F, "gelu", gelu))
        yield


def trace(model, tokens, loops, relp=False, grad=False, shift=None):
    states, delivered = [], []

    def hook(_module, _args, x):
        if shift is not None and len(states) == shift[0]:
            y = x.clone()
            y[:, -1] += shift[1]
            delivered.append((y[:, -1] - x[:, -1]).norm(dim=-1))
            x = y
        if grad and not x.requires_grad:
            x.requires_grad_(True)
        states.append(x)
        return x

    if shift is not None and not 0 <= shift[0] < loops:
        raise ValueError("shift site outside trace")
    h = model.core[-1].register_forward_hook(hook)
    try:
        with relevance_rules(model) if relp else nullcontext():
            logits = model.readout(model(tokens, loops)[-1])
    finally:
        h.remove()
    if len(states) != loops or (shift is not None and len(delivered) != 1):
        raise RuntimeError("loop hook contract violated")
    return logits, states, delivered


def fit(model, tokens, loops, n_classes, batch, relp):
    total, norms = None, []
    for x in tokens.split(batch):
        y, states, _ = trace(model, x, loops, relp=relp, grad=True)
        cols = []
        for c in range(n_classes):
            grads = torch.autograd.grad(y[:, c].sum(), states, retain_graph=c+1 < n_classes)
            cols.append(torch.stack([g[:, -1].detach().double().cpu().sum(0) for g in grads]))
        a = torch.stack(cols, dim=1)
        total = a if total is None else total + a
        norms.append(torch.stack([s[:, -1].detach().float().cpu().norm(dim=-1) for s in states]))
    return (total / len(tokens)).float(), torch.cat(norms, dim=1).median(dim=1).values


def roots(make_batch, cfg, start, count, seen):
    n, k, t = cfg["n_nodes"], cfg["max_train_depth"], cfg["loops"]
    rows, xs, hs = [], [], []
    for seed in range(start, start + count):
        depth = None if cfg.get("fixed_depth", False) else torch.full((1,), k)
        x, hops = make_batch(n, 1, seed, max(k, t), depth)
        edges = sorted(x[0, :2*n].reshape(n, 2).tolist())
        graph = hashlib.sha256(json.dumps(edges).encode()).hexdigest()
        if graph in seen:
            raise ValueError("duplicate graph root; retain invalid receipt and audit split")
        seen.add(graph)
        rows.append({"root_id": graph, "seed": seed, "tokens": x[0].tolist(), "hops": hops[0].tolist()})
        xs.append(x)
        hs.append(hops)
    return rows, torch.cat(xs), torch.cat(hs)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="utf-8")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rank(scores, c):
    return 1 + int((scores > scores[c]).sum())  # optimistic ties; separately record tie count


@torch.no_grad()
def score_root(model, x, hops, row, maps, doses, k, loops):
    clean, states, _ = trace(model, x, loops)
    answer, intermediate = int(hops[k-1]), int(hops[0])
    n = clean.shape[-1]
    g = torch.Generator().manual_seed(row["seed"] + 7777777)
    foil = (answer + int(torch.randint(1, n, (), generator=g))) % n
    margin = lambda y: float(y[0, answer] - y[0, foil])
    record = {**row, "answer": answer, "intermediate": intermediate, "foil": foil,
              "distinct_intermediate": intermediate not in (answer, int(x[0,-1])),
              "clean_correct": int(clean.argmax(-1).item() == answer), "clean_margin": margin(clean),
              "readouts": [], "interventions": {}}
    for s, state in enumerate(states):
        h = state[0, -1]
        scores = {name: a[s].to(h) @ h for name, a in maps.items()}
        scores["logit"] = model.readout(h)
        record["readouts"].append({name: {"intermediate_rank": rank(v, intermediate),
            "answer_rank": rank(v, answer), "intermediate_ties": int((v == v[intermediate]).sum()),
            "answer_ties": int((v == v[answer]).sum())} for name, v in scores.items()})
    for s in sorted({0, loops-2}):
        h = states[s][0, -1]
        directions = {name: (a[s, answer]-a[s, foil]).to(h) for name, a in maps.items()}
        directions["logit"] = model.head.weight[answer] - model.head.weight[foil]
        for j in range(2):
            directions[f"sham{j}"] = torch.randn(h.shape, generator=g).to(h)
        arm = {}
        for name, v in directions.items():
            norm = float(v.norm())
            if not math.isfinite(norm) or norm < 1e-12:
                raise RuntimeError(f"degenerate direction: {name}, site {s+1}, root {row['root_id']}")
            dose = float(doses[s])
            y, _, actual = trace(model, x, loops, shift=(s, -dose * v / norm))
            delivered = float(actual[0].item())
            if not math.isclose(delivered, dose, rel_tol=1e-4, abs_tol=1e-6):
                raise RuntimeError("intervention dose mismatch")
            damage = record["clean_margin"] - margin(y)
            arm[name] = {"margin_damage": damage, "bounded_damage": math.tanh(damage / 2),
                         "correct": int(y.argmax(-1).item() == answer), "delivered_norm": delivered}
        record["interventions"][str(s+1)] = arm
    return record


def run(args):
    from research_gym.scripts.loopscope_toy import LoopedChase, make_batch
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    if args.device.startswith("cuda"):
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = ck["cfg"]
    n, k, loops = cfg["n_nodes"], cfg["max_train_depth"], cfg["loops"]
    if loops < 2 or k < 2 or args.fit < 1 or args.pilot < 2 or args.batch < 1 or args.fit >= 1000000:
        raise ValueError("need >=2 loops/hops, positive batch/fit, >=2 pilot roots and fit < 1M")
    model = LoopedChase(n, cfg["d"], cfg["layers"], cfg["heads"])
    model.load_state_dict(ck["model"], strict=True)
    model.to(args.device).eval().requires_grad_(False)
    seen = set()
    fit_rows, xf, _ = roots(make_batch, cfg, args.root_base, args.fit, seen)
    dev_rows, xd, hd = roots(make_batch, cfg, args.root_base + 1000000, args.pilot, seen)
    dump(out / "registration.json", {"experiment": "LT-RLENS-01", "checkpoint_sha256": sha(args.checkpoint),
        "script_sha256": sha(Path(__file__)), "model_source_sha256": sha(Path(inspect.getsourcefile(LoopedChase))), "config": cfg, "fit_roots": fit_rows, "dev_roots": dev_rows,
        "primary": "(R-J) bounded final answer-vs-foil margin damage at loop 1", "dose": "0.1*fit median cursor L2",
        "scientific_min_effect": "0.05", "target_effect": "0.15", "planned_comparisons": args.comparisons,
        "confirmation_opened": False, "torch": str(torch.__version__), "device": args.device,
        "cuda_version": torch.version.cuda, "gpu": torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else None})
    dump(out / "fsi_registration.json", {"schema_version": 1, "experiment_id": "LT-RLENS-01-binary-damage-diagnostic",
        "target_population": "development permutation graphs, conditional on frozen checkpoint", "evaluation_mode": "sampled",
        "alpha": "0.05", "minimum_effect": "0.05", "planned_comparisons": args.comparisons,
        "hypothesis_preregistered": True, "sealed_readout": False, "clusters_independent": True,
        "exchangeable_pair_labels": False})
    xf = xf.to(args.device)
    with torch.no_grad():
        native = model.readout(model(xf[:2], loops)[-1])
        j, sj, _ = trace(model, xf[:2], loops)
        r, sr, _ = trace(model, xf[:2], loops, relp=True)
        if not torch.equal(native, j) or not torch.equal(j, r) or not all(torch.equal(a,b) for a,b in zip(sj,sr)):
            raise RuntimeError("forward parity failed")
    j, norms = fit(model, xf, loops, n, args.batch, False)
    r, rnorms = fit(model, xf, loops, n, args.batch, True)
    if not torch.equal(norms, rnorms) or not torch.isfinite(j).all() or not torch.isfinite(r).all():
        raise RuntimeError("fit parity/finite check failed")
    maps, doses = {"J": j, "R": r}, 0.1 * norms
    if not (doses > 0).all():
        raise RuntimeError("zero intervention dose")
    torch.save({"maps": maps, "doses": doses}, out / "maps.pt")
    rows = []
    with (out / "cases.jsonl").open("x", encoding="utf-8") as f, (out / "fsi_cases.jsonl").open("x", encoding="utf-8") as b:
        for x, hops, root in zip(xd, hd, dev_rows):
            row = score_root(model, x[None].to(args.device), hops, root, maps, doses, k, loops)
            rows.append(row)
            f.write(json.dumps(row, allow_nan=False)+"\n"); f.flush()
            a = row["interventions"]["1"]
            event = lambda name: row["clean_correct"] * (1 - a[name]["correct"])
            b.write(json.dumps({"case_id": root["root_id"], "root_id": root["root_id"],
                "candidate_correct": event("R"), "control_correct": event("J")})+"\n"); b.flush()
    pilot = []
    for row in rows:
        a = row["interventions"]["1"]
        d = lambda name: a[name]["bounded_damage"]
        pilot.append({"unit_id": row["root_id"], "paired_effect": str((d("R")-d("J"))/2),
                      "sham_effects": [str((d("sham0")-d("sham1"))/2)]})
    dump(out / "pilot.json", {"schema_version": 1, "experiment_id": "LT-RLENS-01", "independent_unit": "fresh permutation graph, conditional on checkpoint",
        "alpha": "0.05", "scientific_min_effect": "0.05", "target_effect": "0.15", "measurement_resolution": "0.001",
        "sham_quantile": "0.95", "sham_confidence": "0.95", "planned_comparisons": args.comparisons,
        "confirm_units_planned": 256, "pilot_from_development_only": True, "heldout_sealed": False,
        "units_independent": True, "pilot": pilot})
    mean = lambda vals: sum(vals)/len(vals) if vals else None
    curves = {name: [mean([int(z["readouts"][s][name]["intermediate_rank"] <= 3)
        for z in rows if z["distinct_intermediate"]]) for s in range(loops)] for name in ("J", "R", "logit")}
    effects = {s: {name: mean([z["interventions"][s][name]["margin_damage"] for z in rows])
        for name in ("J", "R", "logit", "sham0", "sham1")} for s in rows[0]["interventions"]}
    dump(out / "report.json", {"status": "DEVELOPMENT_ONLY", "n_fit": len(fit_rows), "n_pilot": len(rows),
        "clean_accuracy": mean([z["clean_correct"] for z in rows]),
        "capability_qualified": mean([z["clean_correct"] for z in rows]) >= 0.90, "n_distinct_intermediate": sum(z["distinct_intermediate"] for z in rows),
        "intermediate_top3_optimistic": curves, "mean_margin_damage": effects,
        "primary_pilot_mean": mean([float(p["paired_effect"]) for p in pilot]), "forward_parity": True,
        "peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20 if args.device.startswith("cuda") else None,
        "wall_seconds": time.monotonic()-start, "hashes": {p.name: sha(p) for p in out.iterdir() if p.is_file()}})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--fit", type=int, default=128)
    p.add_argument("--pilot", type=int, default=64)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--root-base", type=int, default=202612130000)
    p.add_argument("--comparisons", type=int, default=1)
    run(p.parse_args())
