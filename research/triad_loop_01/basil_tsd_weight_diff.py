"""Track 1A: Per-layer / per-matrix Frobenius & spectral diff between Basil-1B and Basil-1B-TSD.

Computes exact FP32 diffs on all scalar/norm/adaLN/DiagonalWrite/LoopholeNorm/sigma_map tensors
and Q4_1 / Q8_0 diffs (plus optional streaming BF16 exact check) across all 14 DDiT blocks
(P_0..P_1, C_0..C_4, D_0..D_6), loop_write, loophole_norm, embed, and output/lm_head.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import torch.nn.functional as F

_engine_env = os.environ.get("XDNA2_DELI_ENGINE")
if _engine_env and _engine_env not in sys.path:
    sys.path.insert(0, _engine_env)

from npu_deli.weights import DeliWeightStore


def _spectral_norm(mat: torch.Tensor, n_iter: int = 35) -> float:
    m = mat.float()
    if m.ndim != 2:
        return float(m.norm().item())
    if min(m.shape) <= 256:
        return float(torch.linalg.svdvals(m)[0].item())
    g = torch.Generator().manual_seed(42)
    v = torch.randn(m.shape[1], generator=g, dtype=torch.float32)
    v = v / v.norm().clamp_min(1e-12)
    for _ in range(n_iter):
        u = m @ v
        u = u / u.norm().clamp_min(1e-12)
        v = m.T @ u
        v = v / v.norm().clamp_min(1e-12)
    return float((m @ v).norm().item())


def _stage_of(name: str) -> str:
    if name.startswith("backbone.layers."):
        idx = int(name.split(".")[2])
        if idx <= 1:
            return f"prelude_P{idx}"
        if idx <= 6:
            return f"core_C{idx - 2}"
        return f"coda_D{idx - 7}"
    if "loop_write" in name:
        return "loop_write"
    if "loophole_norm" in name:
        return "loophole_norm"
    if "sigma_map" in name:
        return "sigma_map"
    if "backbone.norm" in name:
        return "final_norm"
    if "output" in name or "lm_head" in name:
        return "lm_head"
    if "embed" in name:
        return "embed"
    return "other"


def _group_of(name: str) -> str:
    if name.startswith("backbone.layers."):
        idx = int(name.split(".")[2])
        if idx <= 1:
            return "prelude"
        if idx <= 6:
            return "core"
        return "coda"
    return _stage_of(name)


def compute_diff(base_dir: Path, tsd_dir: Path) -> Dict[str, Any]:
    s_base = DeliWeightStore(base_dir, backend=None, preload_npu_bos=False)
    s_tsd = DeliWeightStore(tsd_dir, backend=None, preload_npu_bos=False)

    per_tensor: Dict[str, Any] = {}
    layer_summary: Dict[str, Dict[str, float]] = {}

    def _record(name: str, w0: torch.Tensor, w1: torch.Tensor, precision: str, do_spec: bool = True) -> None:
        w0f = w0.float()
        w1f = w1.float()
        diff = w1f - w0f
        n0 = float(w0f.norm().item())
        nd = float(diff.norm().item())
        rel_frob = nd / max(n0, 1e-12)
        cos = float(F.cosine_similarity(w0f.reshape(1, -1), w1f.reshape(1, -1)).item()) if n0 > 0 else 1.0
        max_abs = float(diff.abs().max().item())
        entry: Dict[str, Any] = {
            "shape": list(w0f.shape),
            "numel": int(w0f.numel()),
            "precision": precision,
            "stage": _stage_of(name),
            "group": _group_of(name),
            "base_frob": round(n0, 6),
            "diff_frob": round(nd, 6),
            "rel_frob": round(rel_frob, 6),
            "cosine": round(cos, 6),
            "max_abs": round(max_abs, 6),
        }
        if do_spec and w0f.ndim == 2:
            s0 = _spectral_norm(w0f)
            s1 = _spectral_norm(w1f)
            sd = _spectral_norm(diff)
            entry["base_sigma1"] = round(s0, 6)
            entry["tsd_sigma1"] = round(s1, 6)
            entry["diff_sigma1"] = round(sd, 6)
            entry["rel_spec"] = round(sd / max(s0, 1e-12), 6)
        per_tensor[name] = entry

        st = entry["stage"]
        if st not in layer_summary:
            layer_summary[st] = {"diff_sq": 0.0, "base_sq": 0.0, "numel": 0, "n_tensors": 0}
        layer_summary[st]["diff_sq"] += nd * nd
        layer_summary[st]["base_sq"] += n0 * n0
        layer_summary[st]["numel"] += int(w0f.numel())
        layer_summary[st]["n_tensors"] += 1

    # 1. Exact FP32 scalars (norms, adaLN, loop_write.gate/log_rate, loophole_norm, sigma_map, mlp biases)
    for k in sorted(s_base.scalars.keys()):
        if k in s_tsd.scalars:
            _record(k, s_base.scalars[k], s_tsd.scalars[k], "fp32_exact", do_spec=(s_base.scalars[k].ndim == 2))

    # 2. Q4_1 linear matrices (58 matrices: 14*4 layer mats + loop_write.proj + output/lm_head)
    q4_base = s_base.manifest.get("q4_matrices", {})
    q4_tsd = s_tsd.manifest.get("q4_matrices", {})
    for k in sorted(q4_base.keys()):
        if k in q4_tsd:
            w0 = s_base.dequant_matrix_cpu(k)
            w1 = s_tsd.dequant_matrix_cpu(k)
            _record(k, w0, w1, "q4_1_dequant", do_spec=True)

    # 3. Q8_0 embedding table
    if "embed_q8_0" in s_base.manifest and "embed_q8_0" in s_tsd.manifest:
        # Dequantize in chunks to save RAM
        vocab = s_base.manifest["embed_q8_0"]["shape"][0]
        diff_sq = 0.0
        base_sq = 0.0
        dot = 0.0
        n1_sq = 0.0
        max_abs = 0.0
        for st in range(0, vocab, 4096):
            ids = torch.arange(st, min(st + 4096, vocab), dtype=torch.long)
            e0 = s_base.embed(ids).float()
            e1 = s_tsd.embed(ids).float()
            d = e1 - e0
            diff_sq += float(d.pow(2).sum().item())
            base_sq += float(e0.pow(2).sum().item())
            n1_sq += float(e1.pow(2).sum().item())
            dot += float((e0 * e1).sum().item())
            max_abs = max(max_abs, float(d.abs().max().item()))
        n0 = base_sq ** 0.5
        nd = diff_sq ** 0.5
        rel_frob = nd / max(n0, 1e-12)
        cos = dot / max(n0 * (n1_sq ** 0.5), 1e-12)
        per_tensor["backbone.vocab_embed.embedding"] = {
            "shape": list(s_base.manifest["embed_q8_0"]["shape"]),
            "numel": int(s_base.manifest["embed_q8_0"]["shape"][0] * s_base.manifest["embed_q8_0"]["shape"][1]),
            "precision": "q8_0_dequant",
            "stage": "embed",
            "group": "embed",
            "base_frob": round(n0, 6),
            "diff_frob": round(nd, 6),
            "rel_frob": round(rel_frob, 6),
            "cosine": round(cos, 6),
            "max_abs": round(max_abs, 6),
        }
        layer_summary["embed"] = {"diff_sq": diff_sq, "base_sq": base_sq, "numel": 65536 * 2048, "n_tensors": 1}

    # Aggregate stage & group summaries
    stage_agg: Dict[str, Any] = {}
    for st, v in sorted(layer_summary.items()):
        stage_agg[st] = {
            "rel_frob": round((v["diff_sq"] ** 0.5) / max(v["base_sq"] ** 0.5, 1e-12), 6),
            "diff_frob": round(v["diff_sq"] ** 0.5, 6),
            "base_frob": round(v["base_sq"] ** 0.5, 6),
            "numel": v["numel"],
            "n_tensors": v["n_tensors"],
        }

    group_tmp: Dict[str, Dict[str, float]] = {}
    for k, e in per_tensor.items():
        g = e["group"]
        if g not in group_tmp:
            group_tmp[g] = {"diff_sq": 0.0, "base_sq": 0.0, "numel": 0, "fp32_diff_sq": 0.0, "fp32_base_sq": 0.0}
        group_tmp[g]["diff_sq"] += e["diff_frob"] ** 2
        group_tmp[g]["base_sq"] += e["base_frob"] ** 2
        group_tmp[g]["numel"] += e["numel"]
        if e["precision"] == "fp32_exact":
            group_tmp[g]["fp32_diff_sq"] += e["diff_frob"] ** 2
            group_tmp[g]["fp32_base_sq"] += e["base_frob"] ** 2

    group_agg = {
        g: {
            "rel_frob_all": round((v["diff_sq"] ** 0.5) / max(v["base_sq"] ** 0.5, 1e-12), 6),
            "rel_frob_fp32_exact": round((v["fp32_diff_sq"] ** 0.5) / max(v["fp32_base_sq"] ** 0.5, 1e-12), 6)
            if v["fp32_base_sq"] > 0
            else None,
            "numel": int(v["numel"]),
        }
        for g, v in sorted(group_tmp.items())
    }

    # DiagonalWrite & LoopholeNorm exact diagnostics
    def _dw_stats(store: DeliWeightStore) -> Dict[str, Any]:
        gate = store.scalars["backbone.loop_write.gate"].float()
        lr = store.scalars["backbone.loop_write.log_rate"].float()
        delta = F.softplus(gate)
        alpha = torch.exp(-delta * torch.exp(lr))
        w_proj = store.dequant_matrix_cpu("backbone.loop_write.proj.weight").float()
        eff_in = delta.unsqueeze(1) * w_proj
        sv = torch.linalg.svdvals(eff_in)
        ln_w = store.scalars["backbone.loophole_norm.weight"].float()
        return {
            "alpha_min": round(float(alpha.min()), 6),
            "alpha_median": round(float(alpha.median()), 6),
            "alpha_max": round(float(alpha.max()), 6),
            "alpha_gt_1_count": int((alpha > 1.0).sum().item()),
            "delta_median": round(float(delta.median()), 6),
            "delta_w_sigma1": round(float(sv[0]), 6),
            "delta_w_sigma_med": round(float(sv.median()), 6),
            "loophole_norm_mean": round(float(ln_w.mean()), 6),
            "loophole_norm_std": round(float(ln_w.std()), 6),
            "loophole_norm_rms": round(float(ln_w.pow(2).mean().sqrt()), 6),
        }

    dw_base = _dw_stats(s_base)
    dw_tsd = _dw_stats(s_tsd)

    # Top 20 changed tensors by rel_frob (FP32 exact & all)
    top_fp32 = sorted(
        [(k, v["rel_frob"], v["stage"], v["max_abs"]) for k, v in per_tensor.items() if v["precision"] == "fp32_exact"],
        key=lambda x: -x[1],
    )[:20]
    top_q4 = sorted(
        [(k, v["rel_frob"], v["stage"], v.get("rel_spec", 0.0)) for k, v in per_tensor.items() if v["precision"] == "q4_1_dequant"],
        key=lambda x: -x[1],
    )[:20]

    total_numel = sum(v["numel"] for v in per_tensor.values())
    inv_freq_numel = int(s_base.scalars["backbone.rotary_emb.inv_freq"].numel()) if "backbone.rotary_emb.inv_freq" in s_base.scalars else 0

    s_base.close()
    s_tsd.close()

    payload = {
        "schema": "triad_loop_01.basil_tsd_weight_diff.v1",
        "base_model": "Rhine-AI/basil-1b",
        "tsd_model": "Rhine-AI/basil-1b-tsd",
        "total_elements_accounted": total_numel,
        "rotary_inv_freq_buffer": inv_freq_numel,
        "trainable_parameters_exact": total_numel - inv_freq_numel,
        "diagonal_write_and_loophole": {"basil_1b": dw_base, "basil_1b_tsd": dw_tsd},
        "group_summary": group_agg,
        "stage_summary": stage_agg,
        "top20_fp32_exact_changes": [
            {"tensor": k, "rel_frob": rf, "stage": st, "max_abs": ma} for k, rf, st, ma in top_fp32
        ],
        "top20_q4_linear_changes": [
            {"tensor": k, "rel_frob": rf, "stage": st, "rel_spec": rs} for k, rf, st, rs in top_q4
        ],
        "per_tensor": per_tensor,
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    payload["sha256"] = hashlib.sha256(raw).hexdigest()
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    models_dir = Path(os.environ.get("NPU_DELI_MODELS_DIR", "models"))
    ap.add_argument("--base-dir", type=Path, default=models_dir / "basil-1b-npu")
    ap.add_argument("--tsd-dir", type=Path, default=models_dir / "basil-1b-tsd-npu")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    res = compute_diff(args.base_dir, args.tsd_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} | trainable_params={res['trainable_parameters_exact']:,} | sha256={res['sha256'][:16]}")
    print("\n=== GROUP SUMMARY ===")
    for g, v in res["group_summary"].items():
        print(f"  {g:15s}: rel_frob_all={v['rel_frob_all']:.6f}  fp32_exact={v['rel_frob_fp32_exact']}  numel={v['numel']:,}")
    print("\n=== STAGE SUMMARY (14 BLOCKS + SPECIAL) ===")
    for st, v in res["stage_summary"].items():
        print(f"  {st:15s}: rel_frob={v['rel_frob']:.6f}  numel={v['numel']:,}")
    print("\n=== TOP 10 FP32 EXACT CHANGES ===")
    for row in res["top20_fp32_exact_changes"][:10]:
        print(f"  {row['tensor']:48s} rel_frob={row['rel_frob']:.6f}  max_abs={row['max_abs']:.6f}")
    print("\n=== TOP 10 Q4 LINEAR CHANGES ===")
    for row in res["top20_q4_linear_changes"][:10]:
        print(f"  {row['tensor']:48s} rel_frob={row['rel_frob']:.6f}  rel_spec={row['rel_spec']:.6f}")


if __name__ == "__main__":
    main()
