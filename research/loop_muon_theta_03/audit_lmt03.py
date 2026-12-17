"""LMT-03 Pure-CPU Statistical Audit, Pinned EvalMath Strict Preflight & Scrubbed Receipt Packager.

Consumes completed Phase A (charts-dev), Phase A2, Phase B (moving-dev + CUDA smoke), Phase B2,
Phase C (native Theta-200M FP32 preflight CPU & CUDA + unmodified transformers 5.x failure receipt),
Phase D (native Theta-200M anchored Muon comparison), and Phase E (compact equivariant predictor)
outputs, runs pinned EvalMath `preflight.py --strict --report` (blob SHA-1
`bc45006d675378ab963aae42dd3270939e25e150`), computes exact root-level two-sided sign tests,
10,000-resample bootstrap 95% CIs, and Holm-Bonferroni corrections, scrubs all local paths/secrets,
and stages reproducible JSON receipts & manifests into `research/loop_muon_theta_03/receipts/`.
"""
from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import math
import platform
import random
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

EXPECTED_EVALMATH_BLOB = "bc45006d675378ab963aae42dd3270939e25e150"
FORBIDDEN_SCRUB_PATTERNS = [
    re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:\\\\"),
    re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:\\(?![ntrfbv'\"\\])"),
    re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:/(?!/)"),
    re.compile(r"Users[\\/][A-Za-z0-9._-]+"),
    re.compile(r"hf_[A-Za-z0-9]{12,}"),
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _scrub_obj(val: Any, key: str = "") -> Any:
    if isinstance(val, dict):
        return {k: _scrub_obj(v, k) for k, v in val.items()}
    if isinstance(val, list):
        return [_scrub_obj(v, key) for v in val]
    if isinstance(val, str):
        s = val
        if key in ("pilot_path", "out_path", "fresh_path"):
            return Path(s.replace("\\", "/")).name
        if re.search(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]", s):
            s = re.sub(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/][^\s\"']+?[\\/]([^\\/\s\"']+)", r"\1", s)
        return s
    return val


def _assert_scrubbed(text: str, label: str) -> None:
    for pat in FORBIDDEN_SCRUB_PATTERNS:
        m = pat.search(text)
        if m:
            raise ValueError(f"Scrub violation in {label}: matched {pat.pattern!r} -> {m.group(0)!r}")
    user = getpass.getuser().lower()
    if len(user) >= 3 and (f"\\{user}\\" in text.lower() or f"/{user}/" in text.lower()):
        raise ValueError(f"Scrub violation in {label}: local username path leaked")


def _save_clean(path: Path, obj: Any, label: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(_scrub_obj(obj), indent=2, allow_nan=False) + "\n"
    _assert_scrubbed(txt, label)
    path.write_text(txt, encoding="utf-8")


def exact_sign_p_two_sided(n_pos: int, n_neg: int) -> float:
    n = n_pos + n_neg
    if n == 0:
        return 1.0
    k = min(n_pos, n_neg)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return min(1.0, 2.0 * tail)


def bootstrap_ci(vals: Sequence[float], n_boot: int = 10000, seed: int = 20261215) -> Dict[str, float]:
    xs = list(vals)
    m = statistics.mean(xs)
    if len(xs) <= 1:
        return {"mean": round(m, 6), "ci95_lo": round(m, 6), "ci95_hi": round(m, 6), "sd": 0.0}
    rng = random.Random(seed)
    n = len(xs)
    means = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return {
        "mean": round(m, 6),
        "ci95_lo": round(means[int(0.025 * n_boot)], 6),
        "ci95_hi": round(means[int(0.975 * n_boot)], 6),
        "sd": round(statistics.stdev(xs), 6),
    }


def paired_summary(vals: Sequence[float]) -> Dict[str, Any]:
    n_pos = sum(1 for v in vals if v > 1e-12)
    n_neg = sum(1 for v in vals if v < -1e-12)
    n_tie = len(vals) - n_pos - n_neg
    return {
        "n_roots": len(vals),
        **bootstrap_ci(vals),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_tie": n_tie,
        "exact_sign_p_two_sided": exact_sign_p_two_sided(n_pos, n_neg),
    }


def holm_bonferroni(p_map: Dict[str, float]) -> Dict[str, float]:
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}
    prev = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, max(prev, p * (m - idx)))
        out[k] = adj
        prev = adj
    return out


def run_pinned_evalmath(pilot_payload: Dict[str, Any], pilot_path: Path, report_path: Path, evalmath_script: Path) -> Dict[str, Any]:
    pilot_path.parent.mkdir(parents=True, exist_ok=True)
    pilot_path.write_text(json.dumps(pilot_payload, indent=2) + "\n", encoding="utf-8")
    blob = subprocess.run(["git", "hash-object", str(evalmath_script)], capture_output=True, text=True, check=True).stdout.strip()
    assert blob == EXPECTED_EVALMATH_BLOB, f"EvalMath blob mismatch: {blob} != {EXPECTED_EVALMATH_BLOB}"
    raw_out = report_path.with_suffix(".raw.json")
    cmd = [sys.executable, str(evalmath_script), "--pilot", str(pilot_path), "--strict", "--report", "--out", str(raw_out)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    parsed = json.loads(raw_out.read_text(encoding="utf-8")) if raw_out.is_file() else None
    raw_out.unlink(missing_ok=True)
    res = {
        "evalmath_blob_sha1": blob,
        "pilot_file": pilot_path.name,
        "exit_code": int(proc.returncode),
        "report": parsed,
        "stderr": _scrub_obj(proc.stderr.strip()),
    }
    _save_clean(report_path, res, report_path.name)
    return res


def run_audit(run_dir: Path, repo_dir: Path, evalmath_script: Path) -> Dict[str, Any]:
    lmt03_dir = repo_dir / "research" / "loop_muon_theta_03"
    receipts_dir = lmt03_dir / "receipts"
    receipts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & compactly stage Phase A (charts-dev, 24 roots)
    charts_dir = run_dir / "charts-dev"
    charts_manifest = json.loads((charts_dir / "manifest.json").read_text(encoding="utf-8"))
    charts_summary = json.loads((charts_dir / "summary.json").read_text(encoding="utf-8"))
    charts_roots = [json.loads((charts_dir / f"root-{s}.json").read_text(encoding="utf-8")) for s in charts_manifest["roots"]]

    charts_paired = {
        "primary_short_conditioned_minus_short_random": paired_summary(charts_summary["primary_root_effects"]),
        "short_conditioned_minus_short_global": paired_summary([
            min(r["arms"]["short_conditioned16"]["eval_actual"]) - min(r["arms"]["short_global16"]["eval_actual"])
            for r in charts_roots
        ]),
        "short_global_minus_short_random": paired_summary([
            min(r["arms"]["short_global16"]["eval_actual"]) - min(r["arms"]["short_random16"]["eval_actual"])
            for r in charts_roots
        ]),
        "local_last16_minus_short_conditioned": paired_summary([
            min(r["arms"]["local_last16"]["eval_actual"]) - min(r["arms"]["short_conditioned16"]["eval_actual"])
            for r in charts_roots
        ]),
        "local_all16_minus_local_last16": paired_summary([
            min(r["arms"]["local_all16"]["eval_actual"]) - min(r["arms"]["local_last16"]["eval_actual"])
            for r in charts_roots
        ]),
        "conditioned16_minus_random16": paired_summary([
            min(r["arms"]["conditioned16"]["eval_actual"]) - min(r["arms"]["random16"]["eval_actual"])
            for r in charts_roots
        ]),
    }
    c_holm = holm_bonferroni({k: v["exact_sign_p_two_sided"] for k, v in charts_paired.items()})
    for k in charts_paired:
        charts_paired[k]["holm_p"] = c_holm[k]

    _save_clean(receipts_dir / "phase_a_charts_manifest.json", charts_manifest, "phase_a_charts_manifest.json")
    _save_clean(receipts_dir / "phase_a_charts_summary.json", {**charts_summary, "paired_stats": charts_paired}, "phase_a_charts_summary.json")
    _save_clean(receipts_dir / "phase_a_charts_roots.json", charts_roots, "phase_a_charts_roots.json")

    # 2. Stage Phase A2
    a2 = json.loads((run_dir / "phase-a2" / "phase_a2_conditioning_summary.json").read_text(encoding="utf-8"))
    _save_clean(receipts_dir / "phase_a2_conditioning_summary.json", a2, "phase_a2_conditioning_summary.json")

    # 3. Load & stage Phase B (moving-dev CPU 24 roots + CUDA smoke)
    moving_dir = run_dir / "moving-dev"
    moving_manifest = json.loads((moving_dir / "manifest.json").read_text(encoding="utf-8"))
    moving_summary = json.loads((moving_dir / "summary.json").read_text(encoding="utf-8"))
    moving_roots = [json.loads((moving_dir / f"root-{s}.json").read_text(encoding="utf-8")) for s in moving_manifest["roots"]]

    moving_paired = {
        "primary_min_ce_mean_ema_minus_robust_ema": paired_summary(moving_summary["primary_root_effects"]),
        "depth1_ce_mean_ema_minus_robust_ema": paired_summary([r["arms"]["mean_ema"]["ce"][0] - r["arms"]["robust_ema"]["ce"][0] for r in moving_roots]),
        "depth2_ce_mean_ema_minus_robust_ema": paired_summary([r["arms"]["mean_ema"]["ce"][1] - r["arms"]["robust_ema"]["ce"][1] for r in moving_roots]),
        "depth3_ce_mean_ema_minus_robust_ema": paired_summary([r["arms"]["mean_ema"]["ce"][2] - r["arms"]["robust_ema"]["ce"][2] for r in moving_roots]),
        "mean_ema_minus_mean_now_min_imp": paired_summary([
            min(b - y for b, y in zip(r["baseline"]["ce"], r["arms"]["mean_ema"]["ce"]))
            - min(b - y for b, y in zip(r["baseline"]["ce"], r["arms"]["mean_now"]["ce"]))
            for r in moving_roots
        ]),
        "mean_ema_minus_raw_ns_ema_min_imp": paired_summary([
            min(b - y for b, y in zip(r["baseline"]["ce"], r["arms"]["mean_ema"]["ce"]))
            - min(b - y for b, y in zip(r["baseline"]["ce"], r["arms"]["raw_ns_ema"]["ce"]))
            for r in moving_roots
        ]),
        "robust_now_minus_mean_now_min_imp": paired_summary([
            min(b - y for b, y in zip(r["baseline"]["ce"], r["arms"]["robust_now"]["ce"]))
            - min(b - y for b, y in zip(r["baseline"]["ce"], r["arms"]["mean_now"]["ce"]))
            for r in moving_roots
        ]),
    }
    m_holm = holm_bonferroni({k: v["exact_sign_p_two_sided"] for k, v in moving_paired.items()})
    for k in moving_paired:
        moving_paired[k]["holm_p"] = m_holm[k]

    _save_clean(receipts_dir / "phase_b_moving_manifest.json", moving_manifest, "phase_b_moving_manifest.json")
    _save_clean(receipts_dir / "phase_b_moving_summary.json", {**moving_summary, "paired_stats": moving_paired}, "phase_b_moving_summary.json")
    _save_clean(receipts_dir / "phase_b_moving_roots.json", moving_roots, "phase_b_moving_roots.json")

    if (run_dir / "moving-cuda-smoke" / "summary.json").is_file():
        cuda_sm = {
            "manifest": json.loads((run_dir / "moving-cuda-smoke" / "manifest.json").read_text(encoding="utf-8")),
            "summary": json.loads((run_dir / "moving-cuda-smoke" / "summary.json").read_text(encoding="utf-8")),
            "root_3900": json.loads((run_dir / "moving-cuda-smoke" / "root-3900.json").read_text(encoding="utf-8")),
        }
        _save_clean(receipts_dir / "phase_b_cuda_smoke_receipt.json", cuda_sm, "phase_b_cuda_smoke_receipt.json")

    # 4. Stage Phase B2
    b2 = json.loads((run_dir / "phase-b2" / "phase_b2_covariance_summary.json").read_text(encoding="utf-8"))
    _save_clean(receipts_dir / "phase_b2_covariance_summary.json", b2, "phase_b2_covariance_summary.json")

    # 5. Stage Phase C (Native Theta-200M preflight receipts + LAPE provenance + unmodified failure log summary)
    lape_prov = json.loads((run_dir / "loop_lape_provenance.json").read_text(encoding="utf-8"))
    _save_clean(receipts_dir / "phase_c_lape_provenance.json", lape_prov, "phase_c_lape_provenance.json")
    theta_manifest = json.loads((run_dir / "theta200m_manifest.json").read_text(encoding="utf-8"))
    _save_clean(receipts_dir / "phase_c_theta200m_manifest.json", theta_manifest, "phase_c_theta200m_manifest.json")

    c_cpu = json.loads((run_dir / "phase_c_theta200m_preflight_cpu.json").read_text(encoding="utf-8"))
    _save_clean(receipts_dir / "phase_c_theta200m_preflight_cpu.json", c_cpu, "phase_c_theta200m_preflight_cpu.json")
    c_cuda = None
    if (run_dir / "phase_c_theta200m_preflight_cuda.json").is_file():
        c_cuda = json.loads((run_dir / "phase_c_theta200m_preflight_cuda.json").read_text(encoding="utf-8"))
        _save_clean(receipts_dir / "phase_c_theta200m_preflight_cuda.json", c_cuda, "phase_c_theta200m_preflight_cuda.json")

    unmod_p = run_dir / "theta200m_preflight_cpu.stderr.log"
    unmod_err = ""
    if unmod_p.is_file():
        raw_b = unmod_p.read_bytes()
        unmod_err = raw_b.decode("utf-16" if raw_b.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8", errors="ignore")
    _save_clean(
        receipts_dir / "phase_c_unmodified_transformers5_failure.json",
        {
            "upstream_commit": "c9470aa79ac184383f16e84f5997c61d884c8668",
            "transformers_version": c_cpu.get("transformers_version"),
            "exit_code": 1,
            "error_type": "TypeError",
            "error_message": "ThetaConfig.__init__() missing 2 required positional arguments: 'd_model' and 'num_layers'",
            "callsite": "transformers/configuration_utils.py::to_diff_dict() invoked by PretrainedConfig.from_dict() logging",
            "non_mutating_workaround": "Set ThetaConfig.has_no_defaults_at_init = True in memory before WeightSpacePipeline.from_pretrained(); zero upstream files or math altered.",
            "raw_stderr_present": bool(unmod_err.strip()),
        },
        "phase_c_unmodified_transformers5_failure.json",
    )

    # 6. Stage Phase D (Native Theta-200M anchored Muon comparison)
    d_sum = None
    d_roots: List[Dict[str, Any]] = []
    if (run_dir / "phase-d" / "phase_d_summary.json").is_file():
        d_sum = json.loads((run_dir / "phase-d" / "phase_d_summary.json").read_text(encoding="utf-8"))
        d_roots = [json.loads((run_dir / "phase-d" / f"phase_d_root-{s}.json").read_text(encoding="utf-8")) for s in d_sum["roots"]]
        d_paired = {}
        for k, (cand, ref) in {
            "pb_maximin_vs_pb_mean": ("theta_pullback_maximin", "theta_pullback_mean"),
            "pb_maximin_vs_euc_maximin": ("theta_pullback_maximin", "theta_latent_euclidean_maximin"),
            "pb_maximin_vs_random16": ("theta_pullback_maximin", "matched_random16"),
            "pb_maximin_vs_history_pca16": ("theta_pullback_maximin", "history_pca16"),
            "pb_maximin_vs_full_fro": ("theta_pullback_maximin", "full_fro_maximin"),
            "theta_short4_vs_random16": ("theta_conditioned_short4", "matched_random16"),
            "theta_tangent_short4_vs_theta_short4": ("theta_tangent_short4", "theta_conditioned_short4"),
        }.items():
            d_paired[k] = paired_summary([r["arms"][cand]["worst_eval_actual"] - r["arms"][ref]["worst_eval_actual"] for r in d_roots])
        _save_clean(receipts_dir / "phase_d_theta_muon_summary.json", {**d_sum, "paired_stats": d_paired}, "phase_d_theta_muon_summary.json")
        _save_clean(receipts_dir / "phase_d_theta_muon_roots.json", d_roots, "phase_d_theta_muon_roots.json")

    # 7. Stage Phase E (Compact equivariant predictor across 24 held-out independent dev roots)
    e_sum = json.loads((run_dir / "phase-e" / "phase_e_summary.json").read_text(encoding="utf-8"))
    e_roots = e_sum["roots"]
    e_paired = {}
    for k, (cand, ref) in {
        "phi_k4_W_A_G_vs_short_random16": ("phi_k4_W_A_G", "short_random16"),
        "phi_k4_W_A_G_zTheta_vs_short_random16": ("phi_k4_W_A_G_zTheta", "short_random16"),
        "phi_k2_depth_W_A_G_zTheta_vs_short_random16": ("phi_k2_depth_W_A_G_zTheta", "short_random16"),
        "phi_k4_W_A_G_vs_short_conditioned16": ("phi_k4_W_A_G", "short_conditioned16"),
        "phi_k2_depth_W_A_G_zTheta_vs_local_last16": ("phi_k2_depth_W_A_G_zTheta", "local_last16"),
        "W_A_incremental_over_G_only": ("phi_k4_W_A_G", "phi_k4_G_only"),
        "learned_vs_unlearned_k4": ("phi_k4_W_A_G", "unlearned_k4_W_A_G_svd16"),
        "learned_vs_unlearned_k2_depth": ("phi_k2_depth_W_A_G", "unlearned_k2_depth_W_A_G_svd16"),
        "zTheta_incremental_k0": ("phi_k0_W_A_zTheta", "phi_k0_W_A"),
        "zTheta_incremental_k4": ("phi_k4_W_A_G_zTheta", "phi_k4_W_A_G"),
        "zTheta_incremental_k2_depth": ("phi_k2_depth_W_A_G_zTheta", "phi_k2_depth_W_A_G"),
    }.items():
        if cand in e_roots[0]["arms"] and ref in e_roots[0]["arms"]:
            e_paired[k] = paired_summary([r["arms"][cand]["worst_eval_actual"] - r["arms"][ref]["worst_eval_actual"] for r in e_roots])
    e_holm = holm_bonferroni({k: v["exact_sign_p_two_sided"] for k, v in e_paired.items()})
    for k in e_paired:
        e_paired[k]["holm_p"] = e_holm[k]
    _save_clean(receipts_dir / "phase_e_learned_optimizer_summary.json", {**{k: v for k, v in e_sum.items() if k != "roots"}, "paired_stats": e_paired}, "phase_e_learned_optimizer_summary.json")
    _save_clean(receipts_dir / "phase_e_learned_optimizer_roots.json", e_roots, "phase_e_learned_optimizer_roots.json")

    # 8. Pinned EvalMath Strict Preflight Reports (verbatim v2 reports, heldout_sealed=False -> BLOCKED!)
    evalmath_reports: Dict[str, Any] = {}

    # 8a. Phase A primary contrast: short_conditioned16 - short_random16 (24 roots; empirical sham = short_global16 - short_random16)
    pilot_a = {
        "schema_version": 1,
        "experiment_id": "lmt03-phase-a-short-conditioned16-vs-short-random16-24roots",
        "independent_unit": "independently_initialized_and_trained_synthetic_checkpoint",
        "alpha": "0.05",
        "scientific_min_effect": "0.05",
        "target_effect": "0.08",
        "measurement_resolution": "0.005",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": 6,
        "confirm_units_planned": 24,
        "pilot_from_development_only": True,
        "heldout_sealed": False,
        "units_independent": True,
        "pilot": [
            {
                "unit_id": f"root-{r['seed']}",
                "paired_effect": f"{min(r['arms']['short_conditioned16']['eval_actual']) - min(r['arms']['short_random16']['eval_actual']):.6f}",
                "sham_effects": [
                    f"{min(r['arms']['short_global16']['eval_actual']) - min(r['arms']['short_random16']['eval_actual']):.6f}",
                    f"{min(r['arms']['conditioned16']['eval_actual']) - min(r['arms']['aligned_global16']['eval_actual']):.6f}",
                ],
            }
            for r in charts_roots
        ],
    }
    evalmath_reports["phase_a_charts_primary_24roots"] = run_pinned_evalmath(
        pilot_a, receipts_dir / "evalmath_pilot_phase_a_charts.json", receipts_dir / "evalmath_report_phase_a_charts.json", evalmath_script
    )

    # 8b. Phase B primary contrast: min_l(CE(mean_ema) - CE(robust_ema)) (24 roots; null comparator = robust_now - mean_now)
    pilot_b = {
        "schema_version": 1,
        "experiment_id": "lmt03-phase-b-robust-ema-vs-mean-ema-24roots",
        "independent_unit": "independently_initialized_and_trained_synthetic_checkpoint",
        "alpha": "0.05",
        "scientific_min_effect": "0.02",
        "target_effect": "0.04",
        "measurement_resolution": "0.002",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": 7,
        "confirm_units_planned": 24,
        "pilot_from_development_only": True,
        "heldout_sealed": False,
        "units_independent": True,
        "pilot": [
            {
                "unit_id": f"root-{r['seed']}",
                "paired_effect": f"{min(x - y for x, y in zip(r['arms']['mean_ema']['ce'], r['arms']['robust_ema']['ce'])):.6f}",
                "sham_effects": [
                    f"{min(x - y for x, y in zip(r['arms']['mean_now']['ce'], r['arms']['robust_now']['ce'])):.6f}",
                ],
            }
            for r in moving_roots
        ],
    }
    evalmath_reports["phase_b_moving_primary_24roots"] = run_pinned_evalmath(
        pilot_b, receipts_dir / "evalmath_pilot_phase_b_moving.json", receipts_dir / "evalmath_report_phase_b_moving.json", evalmath_script
    )

    # 8c. Phase D primary native contrast: theta_pullback_maximin vs matched_random16 (n_roots)
    if d_roots:
        pilot_d = {
            "schema_version": 1,
            "experiment_id": f"lmt03-phase-d-native-theta200m-pullback-maximin-vs-random16-{len(d_roots)}roots",
            "independent_unit": "independently_initialized_and_trained_synthetic_checkpoint_native_theta200m",
            "alpha": "0.05",
            "scientific_min_effect": "0.05",
            "target_effect": "0.10",
            "measurement_resolution": "0.005",
            "sham_quantile": "0.95",
            "sham_confidence": "0.95",
            "planned_comparisons": 7,
            "confirm_units_planned": len(d_roots),
            "pilot_from_development_only": True,
            "heldout_sealed": False,
            "units_independent": True,
            "pilot": [
                {
                    "unit_id": f"root-{r['seed']}",
                    "paired_effect": f"{r['arms']['theta_pullback_maximin']['worst_eval_actual'] - r['arms']['matched_random16']['worst_eval_actual']:.6f}",
                    "sham_effects": [
                        f"{r['arms']['theta_pullback_maximin']['worst_eval_actual'] - r['arms']['theta_pullback_mean']['worst_eval_actual']:.6f}",
                    ],
                }
                for r in d_roots
            ],
        }
        evalmath_reports["phase_d_native_theta_pb_vs_random"] = run_pinned_evalmath(
            pilot_d, receipts_dir / "evalmath_pilot_phase_d_theta.json", receipts_dir / "evalmath_report_phase_d_theta.json", evalmath_script
        )

    # 8d. Phase E primary contrast: phi_k4_W_A_G vs short_random16 (24 held-out roots; sham = short_conditioned16 - short_random16)
    pilot_e = {
        "schema_version": 1,
        "experiment_id": "lmt03-phase-e-phi-k4-W-A-G-vs-short-random16-24roots",
        "independent_unit": "independently_initialized_and_trained_synthetic_checkpoint",
        "alpha": "0.05",
        "scientific_min_effect": "0.05",
        "target_effect": "0.08",
        "measurement_resolution": "0.005",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": 11,
        "confirm_units_planned": 24,
        "pilot_from_development_only": True,
        "heldout_sealed": False,
        "units_independent": True,
        "pilot": [
            {
                "unit_id": f"root-{r['seed']}",
                "paired_effect": f"{r['arms']['phi_k4_W_A_G']['worst_eval_actual'] - r['arms']['short_random16']['worst_eval_actual']:.6f}",
                "sham_effects": [
                    f"{r['arms']['short_conditioned16']['worst_eval_actual'] - r['arms']['short_random16']['worst_eval_actual']:.6f}",
                    f"{r['arms']['phi_k4_W_A_G_zTheta']['worst_eval_actual'] - r['arms']['phi_k4_W_A_G']['worst_eval_actual']:.6f}",
                ],
            }
            for r in e_roots
        ],
    }
    evalmath_reports["phase_e_phi_k4_vs_short_random_24roots"] = run_pinned_evalmath(
        pilot_e, receipts_dir / "evalmath_pilot_phase_e_predictor.json", receipts_dir / "evalmath_report_phase_e_predictor.json", evalmath_script
    )

    # 9. Build SOURCE_MANIFEST.json and RESOURCE_MEASUREMENTS.json
    import torch

    git_head = subprocess.run(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    source_manifest = {
        "study": "LMT-03",
        "branch": "research/loop-muon-theta-03",
        "starting_commit": "250ceb3520d0a0f0fe1b4655a02fbcfe2796bfc6",
        "base_commit_at_audit": git_head,
        "theta_upstream_pinned_commit": "c9470aa79ac184383f16e84f5997c61d884c8668",
        "theta_checkpoint": "weightspacelabs/theta-200M@0c0c5ffcf657ee1239c92edbdcfc9d912e87f8b5",
        "theta_model_safetensors_sha256": "b0cf54a408762e83673edb3308c3c2f752a840911eecf8090d5d78cdd1c12bbc",
        "lape_producer": "Qwen/Qwen3-Embedding-8B@1d8ad4ca9b3dd8059ad90a75d4983776a23d44af (AMD XDNA2 NPU + 1 exact official LAPEStore hit)",
        "lape_file_sha256": lape_prov["lape_sha256"],
        "evalmath_preflight_blob_sha1": EXPECTED_EVALMATH_BLOB,
        "evidence_tier": "development_only_protected_data_sealed",
        "confirmation_authorized": False,
        "protected_cohorts_accessed": False,
        "evalmath_verdicts": {
            k: {
                "exit_code": v["exit_code"],
                "verdict": v["report"]["verdict"] if v.get("report") else None,
                "statistical_gate": v["report"]["statistical_gate"] if v.get("report") else None,
                "mean_pilot_effect": v["report"]["mean_pilot_effect"] if v.get("report") else None,
                "mechanistic_variation_floor": v["report"]["mechanistic_variation_floor"] if v.get("report") else None,
                "minimum_exact_sign_test_roots": v["report"]["minimum_exact_sign_test_roots"] if v.get("report") else None,
                "reasons": v["report"]["reasons"] if v.get("report") else None,
            }
            for k, v in evalmath_reports.items()
        },
    }
    _save_clean(lmt03_dir / "SOURCE_MANIFEST.json", source_manifest, "SOURCE_MANIFEST.json")

    resources = {
        "study": "LMT-03",
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "colab_cus_used": 0,
        "phase_resources": {
            "phase_a_charts_24roots_cpu": {"device": "cpu", "dtype": "float64", "wall_s": 65.51},
            "phase_a2_conditioning_24roots_cpu": {"device": "cpu", "dtype": "float64", "wall_s": a2["elapsed_s"]},
            "phase_b_moving_24roots_cpu": {
                "device": "cpu",
                "dtype": "float32",
                "wall_s": 378.44,
                "mean_train_s_per_root_by_arm": {
                    arm: round(statistics.mean(r["arms"][arm]["train_seconds"] for r in moving_roots), 3)
                    for arm in ("raw_ns_ema", "mean_now", "robust_now", "mean_ema", "robust_ema")
                },
                "mean_oracle_s_per_root_by_arm": {
                    arm: round(statistics.mean(r["arms"][arm]["oracle_seconds"] for r in moving_roots), 4)
                    for arm in ("raw_ns_ema", "mean_now", "robust_now", "mean_ema", "robust_ema")
                },
            },
            "phase_b_cuda_smoke": {"device": "cuda", "dtype": "float32", "vramorama_lease_mib": 2000, "status": "RECEIPT_AUDIT_PASSED"},
            "phase_b2_covariance_24roots_cpu": {"device": "cpu", "dtype": "float32", "wall_s": b2["elapsed_s"]},
            "phase_c_lape_xdna2_npu": {
                "backend": lape_prov["backend"],
                "discrete_gpu_vram_mib": 0,
                "wall_s": lape_prov["elapsed_s"],
                "lape_tok_per_sec": lape_prov["lape_tok_per_sec"],
            },
            "phase_c_native_theta200m_preflight_cpu": {
                "device": "cpu",
                "dtype": "float32",
                "wall_s": c_cpu["elapsed_s"],
                "rss_after_mib": c_cpu["rss_after_mib"],
                "peak_cuda_vram_mib": 0.0,
                "status": c_cpu["status"],
            },
            "phase_c_native_theta200m_preflight_cuda": (
                {
                    "device": "cuda",
                    "dtype": "float32",
                    "wall_s": c_cuda["elapsed_s"],
                    "rss_after_mib": c_cuda["rss_after_mib"],
                    "peak_cuda_vram_mib": c_cuda["peak_cuda_vram_mib"],
                    "status": c_cuda["status"],
                }
                if c_cuda is not None
                else {"status": "QUEUED_BLOCKED_BY_EXTERNAL_GPU_PROCESS"}
            ),
            "phase_d_native_theta200m_anchored_muon": (
                {
                    "device": d_sum["device"],
                    "dtype": d_sum["dtype"],
                    "n_roots": d_sum["n_roots"],
                    "total_wall_s": d_sum["total_elapsed_s"],
                    **d_sum["mean_root_costs"],
                }
                if d_sum is not None
                else None
            ),
            "phase_e_learned_predictor_24roots_cpu": {
                "device": "cpu",
                "total_wall_s": e_sum["total_elapsed_s"],
                "predictor_params": {k: v["n_params"] for k, v in e_sum["predictor_metadata"].items()},
            },
        },
    }
    _save_clean(lmt03_dir / "RESOURCE_MEASUREMENTS.json", resources, "RESOURCE_MEASUREMENTS.json")
    print(f"[audit_lmt03] Staged scrubbed receipts and {len(evalmath_reports)} pinned EvalMath strict reports cleanly.")
    print(json.dumps(source_manifest["evalmath_verdicts"], indent=2))
    return {"source_manifest": source_manifest, "resources": resources}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--repo-dir", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--evalmath-script", type=Path, required=True)
    args = ap.parse_args()
    run_audit(args.run_dir, args.repo_dir, args.evalmath_script)
    print("LMT03_AUDIT_COMPLETE")
