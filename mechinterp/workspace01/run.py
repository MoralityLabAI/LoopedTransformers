"""WORKSPACE-01: development-only horizon-conditioned causal lens on native LoopedChase."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics

import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from experiments.spectral_state_cost_v0.spc04_trained_dynamics import (
    N_NODES, TRAIN_STEPS, train_model, prompt_and_recurrence, weight_sha256,
)
from research_gym.scripts.loopscope_toy import make_batch

TRAIN_SEED = 541201
ROOT_SEED = 541202
CALIBRATION = 512
DEVELOPMENT = 64
DEPTH = 1
HORIZON = 3
DOSE = 0.05
MIN_MARGIN = 0.20
ARMS = ("probe", "label_shuffle", "token_norm_sham", "instantaneous", "future_oracle")


def root_registry(n_cal, n_dev):
    """Reject duplicate permutations across the two observer partitions only."""
    seen, roots = set(), []
    for seed in range(ROOT_SEED, ROOT_SEED + 10 * (n_cal + n_dev)):
        tokens, _ = make_batch(N_NODES, 1, seed, HORIZON)
        edges = tokens[0, :2 * N_NODES].reshape(N_NODES, 2).tolist()
        key = tuple(dst for src, dst in sorted(edges))
        if key in seen:
            continue
        seen.add(key)
        roots.append({"seed": seed, "permutation": key,
                      "root_id": hashlib.sha256(bytes(key)).hexdigest(),
                      "split": "observer_fit" if len(roots) < n_cal else "development"})
        if len(roots) == n_cal + n_dev:
            return roots[:n_cal], roots[n_cal:]
    raise RuntimeError("root registry exhausted")


def fit_probe(x, y):
    """Centered ridge scores; no dev inputs or labels used for fitting."""
    mean = x.mean(0)
    z = x - mean
    target = F.one_hot(y, N_NODES).double()
    bias = target.mean(0)
    gram = z.T @ z
    ridge = 0.001 * float(gram.diag().mean())
    if ridge <= 0:
        raise ValueError("degenerate calibration state")
    w = torch.linalg.solve(gram + ridge * torch.eye(len(mean), dtype=x.dtype),
                           z.T @ (target - bias))
    return mean, w, bias


def foil_for(scores, gold):
    copy = scores.detach().clone()
    copy[gold] = -torch.inf
    return int(copy.argmax())


def normalize(v, dose):
    norm = v.norm()
    if not torch.isfinite(norm) or float(norm) <= 1e-14:
        raise ValueError("degenerate intervention direction")
    return v * (dose / norm)


def match_tokens(v, reference):
    """Preserve the actual candidate dose at every token, including zeros."""
    norm = v.norm(dim=-1, keepdim=True)
    target = reference.norm(dim=-1, keepdim=True)
    if torch.any((target > 1e-14) & (norm <= 1e-14)):
        raise ValueError("degenerate token-matched control")
    result = v * (target / norm.clamp_min(1e-30))
    if not torch.allclose(result.norm(dim=-1), reference.norm(dim=-1),
                          atol=1e-10, rtol=1e-10):
        raise AssertionError("token norm mismatch")
    return result


def trace(model, seed):
    step, states, tokens, hops, gap = prompt_and_recurrence(model, seed, HORIZON)
    if gap > 1e-10:
        raise AssertionError(f"native forward mismatch {gap}")
    return step, states, tokens, hops, gap


def evaluate_root(model, root, probe, shuffled):
    step, states, tokens, hops, gap = trace(model, root["seed"])
    h = states[DEPTH].detach().requires_grad_(True)
    current_gold, final_gold = int(hops[0, DEPTH-1]), int(hops[0, HORIZON-1])
    mean, w, bias = probe
    scores = (h.detach().flatten() - mean) @ w + bias
    probe_foil = foil_for(scores, current_gold)
    _, ws, _ = shuffled

    def readout(x):
        return model.readout(x[:, -1])[0]

    def future(x):
        for _ in range(HORIZON - DEPTH):
            x = step(x)
        return readout(x)

    z_now = readout(h)
    z_final = future(h)
    final_foil = foil_for(z_final, final_gold)
    margin = lambda z: z[final_gold] - z[final_foil]
    base_margin = float(margin(z_final).detach())
    g_now = torch.autograd.grad(z_now[current_gold] - z_now[probe_foil], h)[0]
    g_future = torch.autograd.grad(margin(z_final), h)[0]

    dose = DOSE * float(h.detach().norm())
    candidate = normalize((w[:, current_gold] - w[:, probe_foil]).reshape_as(h), dose)
    rng = torch.Generator().manual_seed(root["seed"] + 700000)
    sham = torch.randn(h.shape, dtype=h.dtype, generator=rng)
    directions = {
        "probe": candidate,
        "label_shuffle": match_tokens(
            (ws[:, current_gold] - ws[:, probe_foil]).reshape_as(h), candidate),
        "token_norm_sham": match_tokens(sham, candidate),
        "instantaneous": normalize(g_now, dose),
        "future_oracle": normalize(g_future, dose),
    }

    def outcome(z):
        return {"logits": z.tolist(), "margin": float(margin(z)),
                "prediction": int(z.argmax()), "correct": int(z.argmax()) == final_gold}

    arms = {}
    with torch.no_grad():
        baseline = outcome(z_final.detach())
        for name, v in directions.items():
            if abs(float(v.norm()) - dose) > 1e-9 * max(1., dose):
                raise AssertionError("global norm mismatch")
            # Fixed gold/foil across every arm. Check the composed native derivative
            # at a small fraction of the intervention dose, not at the causal dose.
            slope = float((g_future * v).sum())
            eta = 1e-3
            fd = float((margin(future(h + eta*v)) - margin(future(h - eta*v))) / (2*eta))
            err = abs(fd-slope) / max(1., abs(slope))
            if not math.isfinite(err) or err > 1e-4:
                raise AssertionError(f"future derivative check failed: {name} {err}")
            arms[name] = {
                "plus": outcome(future(h+v)), "minus": outcome(future(h-v)),
                "dose": float(v.norm()), "per_token_dose": v.norm(dim=-1)[0].tolist(),
                "first_order_margin_change": slope, "central_difference": fd,
                "relative_derivative_error": err,
            }
    return {**root, "tokens": tokens[0].tolist(), "gold_hops": hops[0].tolist(),
            "forward_gap": gap, "current_gold": current_gold, "final_gold": final_gold,
            "probe_foil": probe_foil, "final_foil": final_foil,
            "probe_prediction": int(scores.argmax()), "probe_scores": scores.tolist(),
            "current_native_prediction": int(z_now.argmax()), "baseline": baseline,
            "arms": arms}


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def run(smoke=False):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    n_cal, n_dev = (16, 4) if smoke else (CALIBRATION, DEVELOPMENT)
    cal, dev = root_registry(n_cal, n_dev)
    steps = 0 if smoke else TRAIN_STEPS
    model, _, training = train_model(TRAIN_SEED, steps=steps)
    model = model.eval().double()
    for p in model.parameters():
        p.requires_grad_(False)
    with sdpa_kernel([SDPBackend.MATH]):
        x, y = [], []
        for root in cal:
            _, states, _, hops, _ = trace(model, root["seed"])
            x.append(states[DEPTH].flatten())
            y.append(int(hops[0, DEPTH-1]))
        x, y = torch.stack(x), torch.tensor(y)
        probe = fit_probe(x, y)
        shuffled = fit_probe(x, y[torch.randperm(len(y), generator=torch.Generator().manual_seed(ROOT_SEED))])
        rows = [evaluate_root(model, root, probe, shuffled) for root in dev]

    def mean(xs):
        return statistics.mean(xs)

    controls = ("label_shuffle", "token_norm_sham")
    paired = {
        name: [r["arms"]["probe"]["plus"]["margin"] - r["arms"][name]["plus"]["margin"] for r in rows]
        for name in controls
    }
    floor = max(abs(r["arms"][name]["plus"]["margin"] - r["baseline"]["margin"])
                for r in rows for name in controls)
    summary = {
        "current_probe_accuracy": mean([r["probe_prediction"] == r["current_gold"] for r in rows]),
        "current_native_accuracy": mean([r["current_native_prediction"] == r["current_gold"] for r in rows]),
        "baseline_final_accuracy": mean([r["baseline"]["correct"] for r in rows]),
        "arm_plus_accuracy": {a: mean([r["arms"][a]["plus"]["correct"] for r in rows]) for a in ARMS},
        "arm_minus_accuracy": {a: mean([r["arms"][a]["minus"]["correct"] for r in rows]) for a in ARMS},
        "paired_margin_probe_minus_control": {a: mean(v) for a, v in paired.items()},
        "max_absolute_plus_sham_margin_change_development": floor,
        "provisional_margin_floor": max(MIN_MARGIN, floor),
        "maximum_derivative_error": max(r["arms"][a]["relative_derivative_error"] for r in rows for a in ARMS),
    }
    return {"campaign": "WORKSPACE-01", "phase": "untrained_smoke" if smoke else "trained_development",
            "evidence_class": "instrument_smoke" if smoke else "development_pilot_only",
            "confirmation_authorized": False, "confirmation_roots_opened": 0,
            "model": "native LoopedChase", "device": "cpu", "dtype": "float64",
            "training": training, "evaluation_weights_sha256": weight_sha256(model),
            "source_commit": os.getenv("GITHUB_SHA"),
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "torch_version": torch.__version__, "depth": DEPTH, "terminal_depth": HORIZON,
            "relative_dose": DOSE, "minimum_margin_effect": MIN_MARGIN,
            "oracle_assisted": True, "external_api_calls": 0,
            "observer_fit_roots": cal, "observer_fit_labels": y.tolist(),
            "observer_fit_sha256": digest({"roots": cal, "labels": y.tolist()}),
            "development_registry_sha256": digest(dev),
            "checkpoint_count": 1, "development_graph_count": len(dev),
            "training_graph_overlap_audited": False,
            "summary": summary, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.smoke)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(result["summary"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
