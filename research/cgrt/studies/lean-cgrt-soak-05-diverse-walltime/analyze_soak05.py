"""Aggregate SOAK-05 training summaries, matched wall-time evaluations, unique wins over
`strong_auto`, and theorem-root paired bootstrap 95% CIs across 10M/30M nutrition levels.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def paired_boot(a: Dict[str, float], b: Dict[str, float], n_boot: int = 4000, seed: int = 2027) -> Dict[str, Any]:
    keys = sorted(set(a) & set(b))
    if not keys:
        return {"n": 0, "diff": 0.0, "ci95": [0.0, 0.0]}
    va = np.array([a[k] for k in keys], dtype=np.float64)
    vb = np.array([b[k] for k in keys], dtype=np.float64)
    d = va - vb
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    lo, hi = np.quantile(d[idx].mean(axis=1), [0.025, 0.975])
    return {
        "n": len(keys), "mean_a": round(float(va.mean()), 4), "mean_b": round(float(vb.mean()), 4),
        "diff": round(float(d.mean()), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "a_wins": int(((va == 1) & (vb == 0)).sum()), "b_wins": int(((va == 0) & (vb == 1)).sum()),
    }


def _arm_vec(rows_by_arm: Dict[str, List[Dict[str, Any]]], arm: str, suites=None) -> Dict[str, float]:
    return {
        r["key"]: 1.0 if r["verified_standalone"] else 0.0
        for r in rows_by_arm.get(arm, [])
        if suites is None or r["suite"] in suites
    }


def _gmean(rows_by_arm: Dict[str, List[Dict[str, Any]]], arms: List[str], suites=None) -> Dict[str, float]:
    acc: Dict[str, List[float]] = {}
    for arm in arms:
        for k, v in _arm_vec(rows_by_arm, arm, suites).items():
            acc.setdefault(k, []).append(v)
    return {k: float(np.mean(vs)) for k, vs in acc.items()}


def summarize_walltime(eval_paths: List[str]) -> Dict[str, Any]:
    rows_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    mismatches = 0
    budget_s = None
    for ep in eval_paths:
        obj = json.loads(Path(ep).read_text(encoding="utf-8"))
        budget_s = obj.get("time_budget_s", budget_s)
        mismatches += int(obj.get("mismatches", 0))
        for arm, rs in obj.get("rows_by_arm", {}).items():
            rows_by_arm.setdefault(arm, []).extend(rs)

    arms_sum: Dict[str, Any] = {}
    for arm, rows in sorted(rows_by_arm.items()):
        by_s = {}
        for sl in sorted({r["suite"] for r in rows}):
            sub = [r for r in rows if r["suite"] == sl]
            by_s[sl] = {
                "n": len(sub), "verified": sum(1 for r in sub if r["verified_standalone"]),
                "rate": round(sum(1 for r in sub if r["verified_standalone"]) / max(1, len(sub)), 4),
                "mean_wall_s": round(float(np.mean([r["wall_s"] for r in sub])), 3),
                "mean_beam_s": round(float(np.mean([r["beam_s"] for r in sub])), 3),
                "mean_lean_s": round(float(np.mean([r["lean_s"] for r in sub])), 3),
                "mean_calls": round(float(np.mean([r["lean_calls"] for r in sub])), 2),
                "total_gflops": round(sum(r["exec_gflops"] for r in sub), 3),
            }
        sws = [r["wall_s"] for r in rows if r["verified_standalone"]]
        arms_sum[arm] = {
            "n": len(rows), "verified": sum(1 for r in rows if r["verified_standalone"]),
            "rate": round(sum(1 for r in rows if r["verified_standalone"]) / max(1, len(rows)), 4),
            "mean_wall_s": round(float(np.mean([r["wall_s"] for r in rows])), 3),
            "p95_wall_s": round(float(np.quantile([r["wall_s"] for r in rows], 0.95)), 3),
            "mean_solve_s": round(float(np.mean(sws)), 3) if sws else 0.0,
            "mean_beam_s": round(float(np.mean([r["beam_s"] for r in rows])), 3),
            "mean_lean_s": round(float(np.mean([r["lean_s"] for r in rows])), 3),
            "mean_calls": round(float(np.mean([r["lean_calls"] for r in rows])), 2),
            "total_gflops": round(sum(r["exec_gflops"] for r in rows), 3),
            "by_suite": by_s,
        }

    unique_over_sa: Dict[str, Any] = {}
    if "strong_auto" in rows_by_arm:
        sa_ok = {r["key"] for r in rows_by_arm["strong_auto"] if r["verified_standalone"]}
        for arm, rows in sorted(rows_by_arm.items()):
            if arm == "strong_auto":
                continue
            wins = [
                {"key": r["key"], "suite": r["suite"], "tactics": r["tactics"], "wall_s": r["wall_s"], "axioms": r["axioms"]}
                for r in rows if r["verified_standalone"] and r["key"] not in sa_ok
            ]
            losses = [r["key"] for r in rows if (not r["verified_standalone"]) and r["key"] in sa_ok]
            unique_over_sa[arm] = {"n_unique_wins": len(wins), "n_losses": len(losses), "net": len(wins) - len(losses), "wins": wins}

    REAL = {"mathcan_v435", "soak03_43x"}
    ALL = {"mathcan_v435", "soak03_43x", "em1990_sealed"}
    groups: Dict[str, List[str]] = {}
    for pref in (
        "s05_base_loop_10m", "s05_base_loop_30m",
        "s05_divinit_loop_10m", "s05_divinit_loop_30m",
        "s05_divinit_flat_10m", "s05_divinit_flat_30m",
        "s05_divraw_loop_10m", "s05_divraw_loop_30m",
    ):
        ms = [k for k in sorted(rows_by_arm) if k.startswith(pref + "_s") and "+" not in k and "then" not in k and "rerank" not in k]
        if len(ms) >= 2:
            groups[pref] = ms

    boot: Dict[str, Any] = {}
    def add_pair(lbl, a, b, sset=ALL):
        if a in rows_by_arm and b in rows_by_arm:
            boot[lbl] = paired_boot(_arm_vec(rows_by_arm, a, sset), _arm_vec(rows_by_arm, b, sset))

    for pref_a, pref_b in [
        ("s05_divinit_loop_30m", "s05_divinit_loop_10m"),
        ("s05_divinit_loop_10m", "s05_divinit_flat_10m"),
        ("s05_divinit_loop_30m", "s05_base_loop_30m"),
        ("s05_divinit_loop_10m", "s05_base_loop_10m"),
    ]:
        if pref_a in groups and pref_b in groups:
            boot[f"3seed_{pref_a}__vs__{pref_b}__real184"] = paired_boot(_gmean(rows_by_arm, groups[pref_a], REAL), _gmean(rows_by_arm, groups[pref_b], REAL))
            boot[f"3seed_{pref_a}__vs__{pref_b}__all232"] = paired_boot(_gmean(rows_by_arm, groups[pref_a], ALL), _gmean(rows_by_arm, groups[pref_b], ALL))

    for a_arm, b_arm in [
        ("s05_divinit_loop_30m_s17", "s05_divinit_loop_10m_s17"),
        ("s05_divinit_loop_30m_s17", "s05_divinit_flat_30m_s17"),
        ("s05_divinit_loop_10m_s17", "s05_divinit_flat_10m_s17"),
        ("s05_divinit_loop_30m_s17", "s05_base_loop_30m_s17"),
        ("s05_divinit_loop_10m_s17", "s05_base_loop_10m_s17"),
        ("s05_divinit_loop_30m_s17", "s05_divraw_loop_30m_s17"),
        ("s05_divinit_loop_10m_s17", "s05_divraw_loop_10m_s17"),
        ("s05_divinit_loop_30m_s29", "s04_ing_loop100k_flop_10m_s29"),
        ("s05_divinit_loop_10m_s29", "s04_ing_loop100k_flop_10m_s29"),
    ]:
        if a_arm in rows_by_arm and b_arm in rows_by_arm:
            add_pair(f"{a_arm}__vs__{b_arm}__real184", a_arm, b_arm, REAL)
            add_pair(f"{a_arm}__vs__{b_arm}__all232", a_arm, b_arm, ALL)

    if "s05_divinit_loop_30m" in groups and "s05_divinit_flat_30m_s17" in rows_by_arm:
        boot["3seed_divinit_loop_30m__vs__flat_30m_s17__real184"] = paired_boot(_gmean(rows_by_arm, groups["s05_divinit_loop_30m"], REAL), _arm_vec(rows_by_arm, "s05_divinit_flat_30m_s17", REAL))
        boot["3seed_divinit_loop_30m__vs__flat_30m_s17__all232"] = paired_boot(_gmean(rows_by_arm, groups["s05_divinit_loop_30m"], ALL), _arm_vec(rows_by_arm, "s05_divinit_flat_30m_s17", ALL))

    if "s05_divinit_loop_30m" in groups and "s05_base_loop_30m_s17" in rows_by_arm:
        boot["3seed_divinit_loop_30m__vs__base_loop_30m_s17__real184"] = paired_boot(_gmean(rows_by_arm, groups["s05_divinit_loop_30m"], REAL), _arm_vec(rows_by_arm, "s05_base_loop_30m_s17", REAL))
        boot["3seed_divinit_loop_30m__vs__base_loop_30m_s17__all232"] = paired_boot(_gmean(rows_by_arm, groups["s05_divinit_loop_30m"], ALL), _arm_vec(rows_by_arm, "s05_base_loop_30m_s17", ALL))

    if "s05_divinit_loop_30m" in groups and "strong_auto" in rows_by_arm:
        boot["3seed_divinit_loop_30m__vs__strong_auto__real184"] = paired_boot(_gmean(rows_by_arm, groups["s05_divinit_loop_30m"], REAL), _arm_vec(rows_by_arm, "strong_auto", REAL))
        boot["3seed_divinit_loop_30m__vs__strong_auto__all232"] = paired_boot(_gmean(rows_by_arm, groups["s05_divinit_loop_30m"], ALL), _arm_vec(rows_by_arm, "strong_auto", ALL))

    if "strong_auto" in rows_by_arm:
        for arm in sorted(rows_by_arm):
            if arm != "strong_auto" and ("+auto" in arm or "then" in arm or "rerank" in arm or "_30m_s" in arm or arm.startswith("s04_")):
                add_pair(f"{arm}__vs__strong_auto__all232", arm, "strong_auto", ALL)
                add_pair(f"{arm}__vs__strong_auto__real184", arm, "strong_auto", REAL)

    return {
        "time_budget_s": budget_s, "mismatches": mismatches,
        "arms": arms_sum, "unique_over_strong_auto": unique_over_sa,
        "groups": {k: {"seeds": v, "mean_all": round(float(np.mean([arms_sum[m]["verified"] for m in v])), 2), "std_all": round(float(np.std([arms_sum[m]["verified"] for m in v], ddof=1)), 2)} for k, v in groups.items()},
        "paired_bootstrap_95ci": boot,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wall-json", action="append", required=True)
    ap.add_argument("--train-summary", default="")
    ap.add_argument("--dataset-audit", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    by_budget: Dict[str, List[str]] = {}
    for wp in a.wall_json:
        b = str(json.loads(Path(wp).read_text(encoding="utf-8")).get("time_budget_s"))
        by_budget.setdefault(b, []).append(wp)

    out = {
        "schema": "lean_cgrt_soak_05.results_summary.v1",
        "walltime_benchmarks": {b: summarize_walltime(ps) for b, ps in sorted(by_budget.items())},
        "train_summaries": json.loads(Path(a.train_summary).read_text(encoding="utf-8")) if a.train_summary and Path(a.train_summary).exists() else None,
        "dataset_audit": json.loads(Path(a.dataset_audit).read_text(encoding="utf-8")) if a.dataset_audit and Path(a.dataset_audit).exists() else None,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {a.out} (budgets={sorted(by_budget.keys())})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
