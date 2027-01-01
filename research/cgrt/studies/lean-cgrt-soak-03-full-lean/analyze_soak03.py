"""Aggregate and verify all LEAN-CGRT-SOAK-03 full-Lean-4 evaluation & training results.

Merges part1, part2a, part2b, and optional part3 (3-seed / 10M-tok) JSON outputs strictly
by theorem key, asserts zero internal-vs-standalone verification mismatches and zero
non-standard axioms, computes paired theorem-level bootstrap 95% CIs (2,000 resamples)
separately over `unseen_family` (N=88) and `all` (N=105), and emits a scrubbed
`results_summary_soak03.json`.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

STD_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def paired_boot(a: dict[str, float], b: dict[str, float], n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:
    keys = sorted(set(a) & set(b))
    va = np.array([a[k] for k in keys], dtype=np.float64)
    vb = np.array([b[k] for k in keys], dtype=np.float64)
    diff = va - vb
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "n": len(keys),
        "mean_a": round(float(va.mean()), 4),
        "mean_b": round(float(vb.mean()), 4),
        "diff": round(float(diff.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
    }


def load_run_summary(run_dir: Path) -> dict[str, Any] | None:
    ss = run_dir / "soak_summary.json"
    if not ss.exists():
        return None
    obj = json.loads(ss.read_text(encoding="utf-8"))
    obj.pop("out", None)
    # Collect full val curve from train.jsonl if present
    tj = run_dir / "train.jsonl"
    curve = []
    if tj.exists():
        for ln in tj.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            if "val" in r:
                curve.append({"step": r["step"], "loss": r.get("loss"), "bpb": r["val"].get("bits_per_byte")})
    obj["val_curve"] = curve
    return obj


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-json", action="append", required=True)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    summary_by_arm: dict[str, dict[str, Any]] = {}
    rows_by_arm: dict[str, list[dict[str, Any]]] = {}
    meta: dict[str, Any] = {}
    for p_str in a.eval_json:
        p = Path(p_str)
        if not p.exists():
            print(f"[warn] missing eval json: {p}")
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if not meta:
            meta = {
                "schema": d.get("schema"),
                "budget": d.get("budget"),
                "max_depth": d.get("max_depth"),
                "beam": d.get("beam"),
                "auto_pool": d.get("auto_pool"),
            }
        else:
            assert d.get("budget") == meta["budget"] and d.get("max_depth") == meta["max_depth"] and d.get("beam") == meta["beam"], f"Protocol mismatch in {p}"
        for arm, rows in d["rows_by_arm"].items():
            # Strict integrity checks
            for r in rows:
                assert r["solved_internal"] == r["verified_standalone"], f"Mismatch {arm} {r['thm']}: {r['verify_reason']}"
                assert set(r.get("axioms", [])) <= STD_AXIOMS, f"Bad axioms {arm} {r['thm']}: {r.get('axioms')}"
            rows_by_arm[arm] = rows
            summary_by_arm[arm] = d["summary"][arm]

    # Assert identical theorem sets across all arms
    arm_names = sorted(rows_by_arm)
    ref_keys = sorted(r["key"] for r in rows_by_arm[arm_names[0]])
    for arm in arm_names[1:]:
        assert sorted(r["key"] for r in rows_by_arm[arm]) == ref_keys, f"Key mismatch in {arm}"
    unseen_keys = {r["key"] for r in rows_by_arm[arm_names[0]] if r["cohort"] == "unseen_family"}

    solved_maps = {
        arm: {r["key"]: 1.0 if r["verified_standalone"] else 0.0 for r in rows}
        for arm, rows in rows_by_arm.items()
    }
    solved_maps_unseen = {
        arm: {k: v for k, v in sm.items() if k in unseen_keys}
        for arm, sm in solved_maps.items()
    }

    # Exact tactic script histograms & unique wins vs auto
    tactic_hist: dict[str, list[list[Any]]] = {}
    diffs_vs_auto: dict[str, dict[str, list[str]]] = {}
    auto_ok = {k for k, v in solved_maps.get("auto", {}).items() if v == 1.0}
    for arm, rows in rows_by_arm.items():
        c = Counter(" ; ".join(r["tactics"]) for r in rows if r["verified_standalone"])
        tactic_hist[arm] = [[t, n] for t, n in c.most_common(20)]
        ok = {k for k, v in solved_maps[arm].items() if v == 1.0}
        if "auto" in solved_maps and arm != "auto":
            diffs_vs_auto[arm] = {
                "gained": sorted(ok - auto_ok),
                "lost": sorted(auto_ok - ok),
            }

    # Key scientific comparisons (paired bootstrap 95% CIs)
    pairs = [
        ("s03_100k_100x", "s03_100k_10x"),
        ("s03_100k_100x", "s02_100k"),
        ("s03_1m_2.5m", "s03_100k_100x"),
        ("s03_1m_5m", "s03_100k_100x"),
        ("s03_1m_10m", "s03_100k_100x"),
        ("s03_1m_5m", "s02_1m"),
        ("s03_1m_5m", "s03_1m_2.5m"),
        ("s03_1m_10m", "s03_1m_5m"),
        ("s03_loop_100k", "s03_100k_100x"),
        ("s03_100k_100x", "auto"),
        ("s03_100k_100x+auto", "auto"),
        ("s03_1m_5m", "auto"),
        ("s03_1m_5m+auto", "auto"),
        ("s03_1m_10m", "auto"),
        ("s03_1m_10m+auto", "auto"),
        ("s03_loop_100k", "auto"),
        ("s03_loop_100k+auto", "auto"),
        ("s02_1m+auto", "auto"),
        ("strong_auto", "auto"),
        ("s03_100k_100x_s29", "s03_100k_10x"),
        ("s03_100k_100x_s43", "s03_100k_10x"),
    ]
    comparisons = {}
    for x, y in pairs:
        if x in solved_maps and y in solved_maps:
            comparisons[f"{x}_minus_{y}"] = {
                "all": paired_boot(solved_maps[x], solved_maps[y]),
                "unseen_family": paired_boot(solved_maps_unseen[x], solved_maps_unseen[y]),
            }

    # Check non-zero multi-step verified proofs across all arms
    multistep_examples = {}
    for arm, rows in rows_by_arm.items():
        ms = [
            {"thm": r["thm"], "family": r["family"], "tactics": r["tactics"], "axioms": r["axioms"], "lean_calls": r["lean_calls"]}
            for r in rows if r["verified_standalone"] and len(r["tactics"]) >= 2
        ]
        if ms:
            multistep_examples[arm] = ms

    # Gather training run summaries
    runs_dir = Path(a.runs_dir)
    train_runs = {}
    for d in sorted(runs_dir.iterdir()):
        if d.is_dir():
            s = load_run_summary(d)
            if s:
                train_runs[d.name] = s

    # Clean per-theorem verified matrix (compact & path-free)
    compact_matrix = {}
    for k in ref_keys:
        compact_matrix[k] = {arm: int(solved_maps[arm][k]) for arm in arm_names}

    # Scrub check on output
    out_obj = {
        "schema": "lean_cgrt_soak_03.results_summary.v1",
        "eval_protocol": meta,
        "n_theorems_all": len(ref_keys),
        "n_theorems_unseen_family": len(unseen_keys),
        "n_theorems_seen_repo_new_file": len(ref_keys) - len(unseen_keys),
        "internal_vs_standalone_mismatches": 0,
        "non_standard_axioms_count": 0,
        "train_runs": train_runs,
        "eval_summary": summary_by_arm,
        "tactic_histograms": tactic_hist,
        "diffs_vs_auto": diffs_vs_auto,
        "paired_bootstrap_ci95": comparisons,
        "multistep_verified_proofs": multistep_examples,
        "per_theorem_verified_matrix": compact_matrix,
    }
    txt = json.dumps(out_obj, indent=2) + "\n"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(txt, encoding="utf-8")

    # Print crisp console digest
    print(f"=== SOAK03 AGGREGATE ({len(ref_keys)} thms, {len(unseen_keys)} unseen) ===")
    print(f"{'ARM':24s} {'PARAMS':>8s} {'ALL':>14s} {'UNSEEN':>14s} {'BPD':>5s} {'CCA':>5s} {'SPR':>4s} {'THS':>5s} {'CALLS':>6s} {'FWD':>5s} {'WALL_S':>7s}")
    for arm in arm_names:
        v = summary_by_arm[arm]
        bf = v["by_family"]
        print(
            f"{arm:24s} {v['n_params']:8d} "
            f"{v['all']['verified']:2d}/{v['all']['n']:3d} ({v['all']['rate']*100:4.1f}%) "
            f"{v['unseen_family']['verified']:2d}/{v['unseen_family']['n']:2d} ({v['unseen_family']['rate']*100:4.1f}%) "
            f"{bf['bpd_nc09']['verified']:2d}/{bf['bpd_nc09']['n']:2d} "
            f"{bf['hybrid_cca']['verified']:2d}/{bf['hybrid_cca']['n']:2d} "
            f"{bf['spiral_tensor']['verified']:2d}/{bf['spiral_tensor']['n']:2d} "
            f"{bf['theysing_eval']['verified']:2d}/{bf['theysing_eval']['n']:2d} "
            f"{v['all']['mean_lean_calls']:6.2f} {v['all']['total_model_forwards']:5d} {v['all']['total_wall_s']:7.2f}"
        )
    print("\n=== PAIRED BOOTSTRAP 95% CIs ===")
    for k, v in comparisons.items():
        print(f"  {k:36s}: all={v['all']['diff']:+.4f} {v['all']['ci95']} | unseen={v['unseen_family']['diff']:+.4f} {v['unseen_family']['ci95']}")
    print(f"\nWrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
