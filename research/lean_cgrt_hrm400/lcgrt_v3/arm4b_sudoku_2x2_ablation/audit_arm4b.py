"""Read-only replay of Arm 4B at bed6fb7. See AUDIT.md for scope and usage."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics as stats
from dataclasses import asdict
from functools import lru_cache
from itertools import pairwise, permutations, product
from pathlib import Path

import numpy as np

from lcgrt_v3.arm4_sudoku_cgrt_vs_trm import sudoku_engine as engine
from lcgrt_v3.arm4b_sudoku_2x2_ablation import fresh_families as fresh

HERE = Path(fresh.__file__).resolve().parent
SEEDS = ("17", "29", "43")
OOD = ("fam2_fresh_hard", "fam3_fresh_extreme", "fam4_centrosym_hard")
MODELS = (
    "G0_S0_Dense_PreLN",
    "G1_S0_Peer_PreLN",
    "G0_S1_Dense_Stab",
    "G1_S1_Peer_Stab",
    "TRM_MLP_Base",
    "TRM_MLP_Stab",
)
LOOP = ("8", "16", "24", "32", "48", "64", "96")
TRM = ("1", "2", "4", "6", "8", "12", "16", "24")


def check(ok, context):
    if not ok:
        raise ValueError(f"Audit failed at {context}")


@lru_cache(maxsize=1)
def template_columns():
    """One row per cell, one column per possible spatial rearrangement.

    The canonical grid is (row_shift + column) mod 9 before digit relabeling.
    Subtracting a common row shift preserves the three residue classes (bands).
    Subtracting a multiple of three from every column permutes entire stacks.
    Both constants can be absorbed in the digit labels. Thus we can fix the
    first row shift to zero and the first column to the first stack.
    """
    triples = tuple(permutations(range(3)))
    lines = np.array(
        [
            [3 * band + i for band, group in zip(order, groups) for i in group]
            for order in triples
            for groups in product(triples, repeat=3)
        ],
        dtype=np.uint8,
    )
    rows = lines[lines[:, 0] == 0]
    cols = lines[lines[:, 0] < 3]
    shifts = 3 * (rows % 3) + rows // 3
    grids = (shifts[:, None, :, None] + cols[None, :, None, :]) % 9
    return np.ascontiguousarray(grids.reshape(-1, 81).T)


def template_completion(clues):
    """Find a compatible permutation from clues alone. This uses search."""
    candidates = template_columns()
    board = np.asarray(clues).reshape(9, 9)
    for view in (board, board.T):
        flat = view.ravel()
        first = {}
        same = []
        for pos in np.flatnonzero(flat):
            digit = int(flat[pos])
            if digit in first:
                same.append((first[digit], pos))
            else:
                first[digit] = pos

        # Repeated digits must occupy the same template symbol.
        keep = np.arange(candidates.shape[1])
        for a, b in same:
            keep = keep[candidates[a, keep] == candidates[b, keep]]
            if not keep.size:
                break
        for index in keep:
            symbols = candidates[:, index]
            mapping = {int(symbols[i]): d for d, i in first.items()}
            if len(mapping) != len(first):
                continue
            free = iter(sorted(set(range(1, 10)) - set(first)))
            for s in range(9):
                if s not in mapping:
                    mapping[s] = next(free)
            out = np.array([mapping[int(s)] for s in symbols]).reshape(9, 9)
            return (out if view is board else out.T).ravel().tolist()
    return None


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_puzzles(cache):
    if cache:

        def load(name):
            raw = read_json(cache / name)["splits"]
            return {k: [engine.SudokuPuzzle(**r) for r in rows] for k, rows in raw.items()}

        return load("sudoku_bench_tr500_id80_h60_e30.json"), load("arm4b_fresh_families_v1.json")

    old = engine.generate_sudoku_benchmark(
        n_train=500, n_val_id=80, n_val_ood_hard=60, n_val_ood_extreme=30, seed=20261219
    )
    exclude = {hashlib.sha256(bytes(p.clues)).hexdigest()[:16] for g in old.values() for p in g}
    return old, fresh.generate_fresh_families(seed=20261220, exclude_hashes=exclude)


def audit_puzzles(old, new, data):
    check(fresh.family_stats(new) == data["fresh_families"], "split metadata")
    expected = {
        "arm4": "84fd087efe1a252e76d546addce668854c8ccd3e2f88253fe4f383d873eac134",
        "arm4b": "d7a0f3e1d33508036249f51ad9e92dc592300d415f6c10690839feb44ec9b650",
    }
    seen = set()
    results = {}
    for arm, groups in (("arm4", old), ("arm4b", new)):
        rows = {name: [asdict(p) for p in group] for name, group in groups.items()}
        raw = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
        check(hashlib.sha256(raw).hexdigest() == expected[arm], f"{arm} split digest")
        counts = {}
        for name, group in groups.items():
            for p in group:
                tag = p.puzzle_id
                clues = tuple(p.clues)
                check(clues not in seen and len(clues) == len(p.solution) == 81, tag)
                seen.add(clues)
                check(engine.is_valid_solution(clues, p.solution), tag)
                check(sum(bool(x) for x in clues) == p.n_clues, tag)
                check(template_completion(clues) == list(p.solution), f"{tag} template")
                grid, _, unsat, _ = engine.lean_propagate(clues)
                check(not unsat and grid.count(0) == p.prop_remaining, tag)
                check((0 not in grid) == p.prop_solvable, tag)
                n, sol, nodes, backtracks = engine.solve_with_stats(clues, limit_solutions=2)
                check(n == 1 and sol == list(p.solution), f"{tag} uniqueness")
                check((nodes, backtracks) == (p.branch_nodes, p.backtracks), tag)
            counts[name] = len(group)
        results[arm] = {"split_sha256": hashlib.sha256(raw).hexdigest(), "unique_and_template_solved": counts}
    check(len(seen) == 1390, "distinct inputs")
    return results


def audit_previous(old):
    result = read_json(HERE.parent / "arm4_sudoku_cgrt_vs_trm" / "extrapolation_summary.json")
    hard = [x["LCGRT-Raw"]["depth_scaling"]["val_ood_hard"] for x in result["per_seed"].values()]
    counts = {k: [v[k]["n_solved"] for v in hard] for k in ("32", "64")}
    check(counts == {"32": [33, 35], "64": [44, 45]}, "Arm 4 raw clues")
    valid = {p.puzzle_id for g in ("val_ood_hard", "val_ood_extreme") for p in old[g]}
    cert = result["lean4_pure_neural_certification"]
    for k, n in (("pure_k64", 80), ("consensus_k32", 83)):
        ids = cert[k + "_puzzle_ids"]
        rec = cert[k + "_unique_ood"]
        check(len(ids) == len(set(ids)) == n and set(ids) <= valid, k)
        check(rec["passed"] and rec["n_certified"] == rec["n_total"] == n, k)
    return counts


def mean_sd(values):
    return {"mean": round(stats.mean(values), 2), "std": round(stats.stdev(values), 2)}


def depth_grid(name):
    return TRM if name.startswith("TRM") else LOOP


def audit_cells(data):
    runs = data["per_seed"]
    check(data["config"]["seeds"] == list(map(int, SEEDS)), "seed order")
    check(set(runs) == set(SEEDS), "seeds")
    check(set(data["param_counts"]) == set(MODELS), "model set")
    n_rows = 0
    ratios = []
    spectra = []
    for m in MODELS:
        timing = data["clean_latency_benchmark"]["by_model"][m]
        depths = depth_grid(m)
        check(set(timing) == set(depths), m)
        for t in timing.values():
            check(t["batch_size"] == 60 and t["batch_median_ms"] > 0, m)
            check(abs(t["batch_median_ms"] / 60 - t["ms_per_puzzle"]) < 0.00006, m)
            ratios.append(100 * t["batch_iqr_ms"] / t["batch_median_ms"])
        for seed in SEEDS:
            run = runs[seed][m]
            train = run["train"]
            check(run["params"] == data["param_counts"][m], (seed, m))
            check((train["steps"], train["batch_size"], train["nan_steps"]) == (2200, 128, 0), m)
            audit = run["spectral"]
            if m.endswith("Stab"):
                check(audit["ws_sv_gt1"] == 0 and audit["ws_sigma1"] <= 0.92, (seed, m))
                spectra.append(audit["ws_sigma1"])
        for fam in ("fam1_fresh_id", *OOD):
            for k in depths:
                agg = data["aggregate_3seed"][m]["by_family"][fam][k]
                rows = [runs[s][m]["eval"][fam][k] for s in SEEDS]
                for row in rows:
                    n, hits = row["n"], row["n_solved"]
                    check(n == data["fresh_families"][fam]["n"] and 0 <= hits <= n, (m, fam, k))
                    check(round(100 * hits / n, 2) == row["solve_rate_pct"], (m, fam, k))
                    check(row["nonfinite_grids"] == 0, (m, fam, k, "nonfinite logits"))
                    n_rows += 1
                for metric in ("solve_rate_pct", "empty_cell_acc_pct", "mean_violations"):
                    check(mean_sd([x[metric] for x in rows]) == agg[metric], (m, fam, k, metric))
                norms = [x["final_state_norm"] for x in rows]
                norm = "inf" if "inf" in norms else round(stats.mean(norms), 3)
                check(agg["final_state_norm"] == norm, (m, fam, k, "norm"))
                check(agg["clean_ms_per_puzzle"] == timing[k]["ms_per_puzzle"], (m, k))
    return {
        "seed_family_depth_rows": n_rows,
        "calibrated_depths": len(ratios),
        "iqr_over_median_pct_min_median_max": [
            round(x, 2) for x in (min(ratios), stats.median(ratios), max(ratios))
        ],
        "adapter_sigma_range": [min(spectra), max(spectra)],
    }


def effects(scores):
    a, b, c, d, base, stab = scores
    return {
        k: round(v, 2)
        for k, v in {
            "G0_S0": a,
            "G1_S0": b,
            "G0_S1": c,
            "G1_S1": d,
            "TRM_MLP_Base": base,
            "TRM_MLP_Stab": stab,
            "graph_effect_without_stab": b - a,
            "graph_effect_with_stab": d - c,
            "stab_effect_without_graph": c - a,
            "stab_effect_with_graph": d - b,
            "interaction_graph_x_stab": (d - c) - (b - a),
            "trm_stab_gain": stab - base,
            "peer_stab_minus_trm_stab": d - stab,
            "dense_stab_minus_trm_stab": c - stab,
        }.items()
    }


def score_at_depth(data, model, depth):
    counts = [[data["per_seed"][s][model]["eval"][f][depth]["n_solved"] for f in OOD] for s in SEEDS]
    totals = list(map(sum, counts))
    return {
        "depth": int(depth),
        "median_ms_per_puzzle": data["clean_latency_benchmark"]["by_model"][model][depth]["ms_per_puzzle"],
        "ood_by_seed": totals,
        "ood_weighted_pct": round(100 * sum(totals) / (140 * len(SEEDS)), 2),
        "family_pct": [
            round(100 * sum(v) / (len(SEEDS) * data["fresh_families"][f]["n"]), 2)
            for f, v in zip(OOD, zip(*counts))
        ],
    }


def audit_budgets(data):
    timing = data["clean_latency_benchmark"]["by_model"]
    matched = data["clean_time_matched_3seed"]
    checks = 0
    fixed = {}
    for anchor in ("16", "32", "64", "96"):
        label = "t_K" + anchor
        budget = timing[MODELS[3]][anchor]["ms_per_puzzle"]
        check(matched["anchor_ms_per_puzzle"][label] == budget, label)
        if anchor in ("64", "96"):
            fixed[label] = {}
            for m in MODELS:
                choices = [k for k in depth_grid(m) if timing[m][k]["ms_per_puzzle"] <= budget]
                fixed[label][m] = score_at_depth(data, m, choices[-1])
        for fam in ("fam1_fresh_id", *OOD):
            scores = []
            for m in MODELS:
                keys = depth_grid(m)
                times = [timing[m][k]["ms_per_puzzle"] for k in keys]
                check(all(a < b for a, b in pairwise(times)) and times[0] <= budget, m)
                idx = max(i for i, t in enumerate(times) if t <= budget)
                interpolated, best = [], []
                for s in SEEDS:
                    obs = data["per_seed"][s][m]["eval"][fam]
                    pct = [round(100 * obs[k]["n_solved"] / obs[k]["n"], 2) for k in keys]
                    interpolated.append(float(np.interp(budget, times, pct)))
                    best.append(max(pct[: idx + 1]))
                ref = matched["by_family"][fam][label]["models"][m]
                check(mean_sd(interpolated) == ref["interp_solve_pct"], (label, fam, m))
                check(mean_sd(best) == ref["best_le_budget_solve_pct"], (label, fam, m, "best"))
                scores.append(mean_sd(interpolated)["mean"])
                checks += 1
            if fam in OOD:
                check(
                    effects(scores) == data["clean_factorial_2x2_decomposition"][label][fam],
                    (label, fam, "contrasts"),
                )
    return {"model_family_budget_cells": checks, "deepest_measured_within_budget": fixed}


def audit_receipts(data):
    pools = data["lean4_solution_certification"]["pools"]
    results = {}
    for m, suffix in ((MODELS[2], "_K96"), (MODELS[3], "_K96"), (MODELS[5], "_T24")):
        pool = pools[m + suffix]
        score = score_at_depth(data, m, depth_grid(m)[-1])
        n = pool["n_union_solved"]
        # Necessary bounds only. No puzzle-level hit records were retained.
        check(max(score["ood_by_seed"]) <= n <= min(140, sum(score["ood_by_seed"])), m)
        check(pool["passed"] and pool["total_ood_puzzles"] == 140, m)
        check(pool["union_coverage_pct"] == round(100 * n / 140, 2), m)
        check(sum(c["n_certified"] for c in pool["chunks"]) == pool["n_certified"] == n, m)
        for chunk in pool["chunks"]:
            check(chunk["passed"] and chunk["n_certified"] == chunk["n_total"], m)
            check(chunk["axioms"] == ["Quot.sound", "propext"], m)
        results[m] = {**score, "reported_union_only": n}
    return results


def replay_references(groups):
    items = [(p.puzzle_id, p.clues, p.solution) for f in OOD for p in groups[f]]
    check(len(items) == 140, "reference count")
    receipts = []
    for i in range(0, len(items), 28):
        rec = engine.certify_solutions_in_lean4(items[i : i + 28], timeout_s=270)
        check(rec["passed"] and rec["n_certified"] == 28, rec)
        check(rec["axioms"] == ["Quot.sound", "propext"], rec)
        receipts.append(rec["source_sha256"])
    return {"reference_grids": len(items), "source_sha256_prefixes": receipts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="Read both existing dataset files instead of regenerating")
    parser.add_argument(
        "--lean", action="store_true", help="Certify reference grids using the local Lean toolchain"
    )
    args = parser.parse_args()
    data = read_json(HERE / "summary.json")
    old, new = load_puzzles(args.cache)
    result = {
        "seeds": SEEDS,
        "family_order": OOD,
        "datasets": audit_puzzles(old, new, data),
        "arm4_raw_hard_by_seed_17_29": audit_previous(old),
        "counts": audit_cells(data),
        "budget_checks": audit_budgets(data),
        "depth_sweep_ood_pct": {
            m: {k: score_at_depth(data, m, k)["ood_weighted_pct"] for k in depth_grid(m)} for m in MODELS
        },
        "original_pool_arithmetic_only": audit_receipts(data),
        "independent_lean_reference_check": replay_references(new) if args.lean else None,
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
