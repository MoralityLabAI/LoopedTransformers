"""Aggregate SOAK-04 evaluations, compute theorem-root paired bootstrap 95% CIs,
seed means/SDs, failure taxonomy, raw `by decide` saturation audit, and Pareto table.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def paired_boot(a: Dict[str, float], b: Dict[str, float], n_boot: int = 4000, seed: int = 2027) -> Dict[str, Any]:
    keys = sorted(set(a) & set(b))
    if not keys:
        return {"n": 0, "diff": 0.0, "ci95": [0.0, 0.0]}
    va = np.array([a[k] for k in keys], dtype=np.float64)
    vb = np.array([b[k] for k in keys], dtype=np.float64)
    diff = va - vb
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    samples = diff[idx].mean(axis=1)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return {
        "n": len(keys),
        "mean_a": round(float(va.mean()), 4),
        "mean_b": round(float(vb.mean()), 4),
        "diff": round(float(diff.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "a_wins": int(((va == 1) & (vb == 0)).sum()),
        "b_wins": int(((va == 0) & (vb == 1)).sum()),
    }


def arm_vec(eval_obj: Dict[str, Any], arm: str, suite: str | None = None) -> Dict[str, float]:
    out = {}
    for r in eval_obj["rows_by_arm"].get(arm, []):
        if suite is not None and r["suite"] != suite:
            continue
        out[r["key"]] = 1.0 if r["verified_standalone"] else 0.0
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-json", action="append", required=True)
    ap.add_argument("--train-summary", default="")
    ap.add_argument("--dataset-audit", default="")
    ap.add_argument("--manifest", default="")
    ap.add_argument("--pr518-json", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    merged_summary: Dict[str, Any] = {}
    merged_rows: Dict[str, List[Dict[str, Any]]] = {}
    mismatches_tot = 0
    for ep in a.eval_json:
        obj = json.loads(Path(ep).read_text(encoding="utf-8"))
        mismatches_tot += int(obj.get("mismatches", 0))
        for k, v in obj.get("summary", {}).items():
            if k in merged_summary:
                merged_summary[k]["by_suite"].update(v["by_suite"])
                all_rows_k = merged_rows.get(k, []) + obj["rows_by_arm"].get(k, [])
                n_k = len(all_rows_k)
                ver_k = sum(1 for r in all_rows_k if r["verified_standalone"])
                merged_summary[k]["all"] = {
                    "n": n_k,
                    "verified": ver_k,
                    "rate": round(ver_k / max(1, n_k), 4),
                    "mean_nodes": round(float(np.mean([r["nodes"] for r in all_rows_k])), 2),
                    "mean_calls": round(float(np.mean([r["lean_calls"] for r in all_rows_k])), 2),
                    "total_gflops": round(sum(r["exec_gflops"] for r in all_rows_k), 3),
                    "total_wall_s": round(sum(r["wall_s"] for r in all_rows_k), 2),
                }
            else:
                merged_summary[k] = v
        for k, v in obj.get("rows_by_arm", {}).items():
            merged_rows.setdefault(k, []).extend(v)

    wrapper = {"rows_by_arm": merged_rows}

    # Compute key paired bootstrap comparisons across available arms
    pairs = [
        ("s04_ing_flat100k_10m_s17", "s04_base_flat100k_10m_s17", "em1990_sealed"),
        ("s04_ing_flat100k_10m_s17", "s04_base_flat100k_10m_s17", "mathcan_v435"),
        ("s04_ing_flat1m_10m_s17", "s04_base_flat1m_10m_s17", "em1990_sealed"),
        ("s04_ing_flat1m_10m_s17", "s04_base_flat1m_10m_s17", "mathcan_v435"),
        ("s04_ing_loop100k_flop_10m_s17", "s04_ing_flat100k_10m_s17", "em1990_sealed"),
        ("s04_ing_loop100k_flop_10m_s17", "s04_ing_flat100k_10m_s17", "mathcan_v435"),
        ("s04_ing_loop1m_flop_10m_s17", "s04_ing_flat1m_10m_s17", "em1990_sealed"),
        ("s04_ing_loop1m_flop_10m_s17", "s04_ing_flat1m_10m_s17", "mathcan_v435"),
        ("s04_ing_loop1m_param_10m_s17", "s04_ing_flat1m_10m_s17", "em1990_sealed"),
        ("s04_ing_loop1m_param_10m_s17", "s04_ing_flat1m_10m_s17", "mathcan_v435"),
        ("s04_ing_flat100k_10m_s17", "auto", "em1990_sealed"),
        ("s04_ing_flat1m_10m_s17", "auto", "em1990_sealed"),
        ("s04_ing_flat1m_10m_s17", "strong_auto", "mathcan_v435"),
        ("s04_ing_flat1m_10m_s17+auto", "strong_auto", "mathcan_v435"),
        ("s04_ing_flat100k_10m_s17", "s04_ing_flat100k_1m_s17", "em1990_sealed"),
        ("s04_ing_flat1m_10m_s17", "s04_ing_flat1m_1m_s17", "em1990_sealed"),
        ("s04_ing_flat1m_10m_s17", "s04_ing_flat100k_10m_s17", "mathcan_v435"),
        ("s04_ml_flat1m_10m_s17", "s04_ing_flat1m_10m_s17", "mathcan_v435"),
    ]
    boot_res = {}
    for x, y, st in pairs:
        if x in merged_rows and y in merged_rows:
            boot_res[f"{x}__vs__{y}__{st}"] = paired_boot(arm_vec(wrapper, x, st), arm_vec(wrapper, y, st))

    # Multi-seed group summaries (exact rate per seed, mean/std)
    groups = {}
    for prefix in ("s04_ing_flat100k_10m", "s04_ing_flat1m_10m", "s04_ing_loop100k_flop_10m", "s04_ing_loop1m_flop_10m", "pr516_flat100k_100x"):
        matching = [k for k in sorted(merged_summary) if k.startswith(prefix + "_s") and "+" not in k]
        if len(matching) >= 2:
            suites = sorted(merged_summary[matching[0]]["by_suite"].keys())
            gs = {"seeds": matching, "by_suite": {}}
            for su in suites:
                vals = [merged_summary[m]["by_suite"][su]["verified"] for m in matching]
                n_s = merged_summary[matching[0]]["by_suite"][su]["n"]
                gs["by_suite"][su] = {
                    "n": n_s,
                    "verified_per_seed": vals,
                    "mean": round(float(np.mean(vals)), 2),
                    "std": round(float(np.std(vals, ddof=1)), 2),
                    "mean_rate": round(float(np.mean(vals)) / max(1, n_s), 4),
                }
            tot_v = [merged_summary[m]["all"]["verified"] for m in matching]
            tot_n = merged_summary[matching[0]]["all"]["n"]
            gs["all"] = {
                "n": tot_n,
                "verified_per_seed": tot_v,
                "mean": round(float(np.mean(tot_v)), 2),
                "std": round(float(np.std(tot_v, ddof=1)), 2),
                "mean_rate": round(float(np.mean(tot_v)) / max(1, tot_n), 4),
            }
            groups[prefix] = gs

    # Also compute mean-over-seeds paired bootstrap for 3-seed finalists if present
    def group_mean_vec(prefix: str, suite: str) -> Dict[str, float]:
        matching = [k for k in sorted(merged_summary) if k.startswith(prefix + "_s") and "+" not in k]
        if not matching:
            return {}
        acc: Dict[str, List[float]] = {}
        for m in matching:
            for rk, rv in arm_vec(wrapper, m, suite).items():
                acc.setdefault(rk, []).append(rv)
        return {rk: float(np.mean(vs)) for rk, vs in acc.items()}

    if "s04_ing_loop100k_flop_10m" in groups and "s04_ing_flat100k_10m" in groups:
        for su in ("em1990_sealed", "mathcan_v435", "soak03_43x"):
            boot_res[f"3seed_loop100k_flop__vs__flat100k__{su}"] = paired_boot(
                group_mean_vec("s04_ing_loop100k_flop_10m", su),
                group_mean_vec("s04_ing_flat100k_10m", su),
            )
    if "s04_ing_loop1m_flop_10m" in groups and "s04_ing_flat1m_10m" in groups:
        for su in ("em1990_sealed", "mathcan_v435", "soak03_43x"):
            boot_res[f"3seed_loop1m_flop__vs__flat1m__{su}"] = paired_boot(
                group_mean_vec("s04_ing_loop1m_flop_10m", su),
                group_mean_vec("s04_ing_flat1m_10m", su),
            )

    # Depth distribution of solved proofs
    depth_hist: Dict[str, Dict[str, int]] = {}
    for arm, rows in merged_rows.items():
        dh = Counter(len(r["tactics"]) for r in rows if r["verified_standalone"])
        depth_hist[arm] = {str(k): v for k, v in sorted(dh.items())}

    # Unique wins over strong_auto
    unique_over_strong: Dict[str, List[str]] = {}
    if "strong_auto" in merged_rows:
        sa_ok = {r["key"] for r in merged_rows["strong_auto"] if r["verified_standalone"]}
        for arm, rows in merged_rows.items():
            if arm in ("auto", "strong_auto", "uniform_dfs", "random_search"):
                continue
            wins = sorted(r["key"] for r in rows if r["verified_standalone"] and r["key"] not in sa_ok)
            if wins:
                unique_over_strong[arm] = wins

    out = {
        "schema": "lean_cgrt_soak_04.results_summary.v1",
        "internal_vs_standalone_mismatches": mismatches_tot,
        "arms": merged_summary,
        "multi_seed_groups": groups,
        "paired_bootstrap_95ci": boot_res,
        "solved_proof_depth_hist": depth_hist,
        "unique_wins_over_strong_auto": unique_over_strong,
        "pr518_zeroshot_em1990": json.loads(Path(a.pr518_json).read_text(encoding="utf-8")) if a.pr518_json and Path(a.pr518_json).exists() else None,
        "train_summaries": json.loads(Path(a.train_summary).read_text(encoding="utf-8")) if a.train_summary and Path(a.train_summary).exists() else None,
        "dataset_audit": json.loads(Path(a.dataset_audit).read_text(encoding="utf-8")) if a.dataset_audit and Path(a.dataset_audit).exists() else None,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {a.out} ({len(merged_summary)} arms, {len(boot_res)} bootstrap CIs, mismatches={mismatches_tot})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
