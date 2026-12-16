"""Phase C: Empirical Search-Verification Asymmetry Audit (Gamma(x) = C_construction / C_verification).

Runs entirely on CPU before any GPU allocation:
  1. Measures cold & warm check-only latency on valid, invalid, and malformed certificates.
  2. Runs all strong conventional solvers + verifier-only enumeration under hard budgets.
  3. Computes Gamma(x) against the STRONGEST conventional solver per (family, tier).
  4. Applies the Phase C advancement / retirement gate honestly and saves complete receipts.
"""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

from lsa.certificate_search import Verdict
from research.loop_utility_02.gym import (
    CertInstance,
    generate_family_suite,
    solve_exact_cover_algx,
    solve_exact_cover_milp,
    solve_graph_coloring_dsatur,
    solve_graph_coloring_enum,
    solve_graph_coloring_milp,
    solve_lean_tactics,
    solve_sat_dpll,
    solve_sat_enum,
    solve_sat_milp,
    solve_sat_walksat,
    solve_scheduling_cp,
    solve_scheduling_milp,
    solve_subset_sum_dp,
    solve_subset_sum_enum,
    solve_subset_sum_mitm,
    verify_certificate,
)


def _invalid_and_malformed(inst: CertInstance) -> tuple[Any, Any]:
    fam = inst.family
    if fam == "graph_coloring":
        n = int(inst.payload["n"])
        return [0] * n, [0] * (n - 1) + ["bad"]
    if fam == "subset_sum":
        return [0], [0, 0]
    if fam == "exact_cover":
        return [0], [0, 0, -1]
    if fam == "constrained_scheduling":
        n = int(inst.payload["n_jobs"])
        return [[0, 0]] * n, [[0]] * n
    if fam == "synthetic_sat":
        n = int(inst.payload["n_vars"])
        return [0] * n, [2] * n
    if fam == "lean_proofs":
        return "rfl", "sorry"
    raise ValueError(fam)


def _pct(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    idx = min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))
    return s[idx]


def audit_family_tier(
    family: str,
    tier: str,
    instances: list[CertInstance],
    budget_ms: float = 1000.0,
) -> dict[str, Any]:
    solvers_by_fam = {
        "graph_coloring": [
            ("dsatur_bt", lambda x: solve_graph_coloring_dsatur(x, budget_ms)),
            ("highs_milp", lambda x: solve_graph_coloring_milp(x, budget_ms)),
            ("verifier_enum", lambda x: solve_graph_coloring_enum(x, min(250.0, budget_ms))),
        ],
        "subset_sum": [
            ("bitset_dp", lambda x: solve_subset_sum_dp(x, budget_ms)),
            ("mitm", lambda x: solve_subset_sum_mitm(x, budget_ms)),
            ("verifier_enum", lambda x: solve_subset_sum_enum(x, min(250.0, budget_ms))),
        ],
        "exact_cover": [
            ("alg_x", lambda x: solve_exact_cover_algx(x, budget_ms)),
            ("highs_milp", lambda x: solve_exact_cover_milp(x, budget_ms)),
        ],
        "constrained_scheduling": [
            ("cp_mrv", lambda x: solve_scheduling_cp(x, budget_ms)),
            ("highs_milp", lambda x: solve_scheduling_milp(x, budget_ms)),
        ],
        "synthetic_sat": [
            ("dpll_mom", lambda x: solve_sat_dpll(x, budget_ms)),
            ("walksat", lambda x: solve_sat_walksat(x, budget_ms)),
            ("highs_milp", lambda x: solve_sat_milp(x, budget_ms)),
            ("verifier_enum", lambda x: solve_sat_enum(x, min(250.0, budget_ms))),
        ],
        "lean_proofs": [
            ("lean_tactics", lambda x: solve_lean_tactics(x, max(4000.0, budget_ms))),
        ],
    }

    solver_list = solvers_by_fam[family]
    # Skip brute enumeration on huge tiers where it is guaranteed 100% timeout
    if tier in ("medium", "hard") and family in ("graph_coloring", "subset_sum", "synthetic_sat"):
        solver_list = [(n, fn) for n, fn in solver_list if n != "verifier_enum"]

    per_solver: dict[str, list[dict[str, Any]]] = {name: [] for name, _ in solver_list}
    cold_check_invalid_ms = None
    warm_check_valid_ms: list[float] = []
    warm_check_invalid_ms: list[float] = []
    warm_check_malformed_ms: list[float] = []
    best_solve_ms_per_inst: list[float] = []
    any_solved_count = 0
    unsat_proven_count = 0

    for i, inst in enumerate(instances):
        inv_cand, mal_cand = _invalid_and_malformed(inst)
        chk_inv = verify_certificate(inst, inv_cand)
        chk_mal = verify_certificate(inst, mal_cand)
        assert chk_mal.verdict == Verdict.REJECT, f"Malformed candidate NOT rejected on {inst.identity.instance_id}: {chk_mal}"
        if i == 0:
            cold_check_invalid_ms = chk_inv.check_wall_ms
        warm_check_invalid_ms.append(chk_inv.check_wall_ms)
        warm_check_malformed_ms.append(chk_mal.check_wall_ms)

        best_ms = budget_ms
        inst_solved = False
        inst_unsat = False
        valid_cert = None
        for sname, sfn in solver_list:
            sr = sfn(inst)
            per_solver[sname].append({
                "instance_id": inst.identity.instance_id,
                "status": sr.status,
                "verified": sr.verified,
                "wall_ms": round(sr.wall_ms, 4),
                "verify_wall_ms": round(sr.verify_wall_ms, 4),
                "peak_mem_kib": sr.peak_mem_kib,
                "nodes": sr.nodes,
            })
            if sr.status == "SOLVED" and sr.verified:
                inst_solved = True
                valid_cert = sr.certificate
                best_ms = min(best_ms, sr.wall_ms)
            elif sr.status == "UNSAT":
                inst_unsat = True
                best_ms = min(best_ms, sr.wall_ms)
        if valid_cert is not None:
            # Time warm valid check separately (repeat 5x for non-Lean to avoid timer floor noise)
            if family == "lean_proofs":
                cv = verify_certificate(inst, valid_cert)
                assert cv.verdict == Verdict.PASS
                warm_check_valid_ms.append(cv.check_wall_ms)
            else:
                t_v0 = time.perf_counter()
                for _ in range(20):
                    cv = verify_certificate(inst, valid_cert)
                    assert cv.verdict == Verdict.PASS
                warm_check_valid_ms.append(((time.perf_counter() - t_v0) * 1000.0) / 20.0)
        if inst_solved:
            any_solved_count += 1
        elif inst_unsat:
            unsat_proven_count += 1
        best_solve_ms_per_inst.append(best_ms)

    solver_summary: dict[str, Any] = {}
    for sname, recs in per_solver.items():
        ws = [r["wall_ms"] for r in recs]
        n_sol = sum(1 for r in recs if r["status"] == "SOLVED" and r["verified"])
        n_uns = sum(1 for r in recs if r["status"] == "UNSAT")
        n_to = sum(1 for r in recs if r["status"] == "TIMEOUT")
        solver_summary[sname] = {
            "solved": n_sol,
            "unsat": n_uns,
            "timeout": n_to,
            "solve_rate": round(n_sol / len(recs), 4),
            "timeout_rate": round(n_to / len(recs), 4),
            "median_wall_ms": round(statistics.median(ws), 4),
            "p95_wall_ms": round(_pct(ws, 95), 4),
            "max_peak_mem_kib": max(r["peak_mem_kib"] for r in recs),
        }

    med_check_ms = statistics.median(warm_check_valid_ms) if warm_check_valid_ms else statistics.median(warm_check_invalid_ms)
    med_best_const_ms = statistics.median(best_solve_ms_per_inst)
    gamma_median = med_best_const_ms / max(med_check_ms, 1e-4)

    # Strongest conventional solver summary
    strongest_name = max(
        solver_summary.keys(),
        key=lambda k: (solver_summary[k]["solved"] + solver_summary[k]["unsat"], -solver_summary[k]["median_wall_ms"]),
    )
    strongest = solver_summary[strongest_name]

    # Phase C advancement assessment (strictly an engineering gate, not a complexity claim)
    if tier == "unsat":
        gate = "UNSAT_SOUNDNESS_CONTROL"
    elif strongest["solve_rate"] >= 0.99 and strongest["median_wall_ms"] < 15.0:
        gate = "CONVENTIONAL_DOMINANT_SUB_15MS"
    elif gamma_median >= 50.0 and (strongest["median_wall_ms"] >= 15.0 or strongest["timeout_rate"] > 0.0):
        gate = "ASYMMETRY_QUALIFIED_ADVANCE"
    else:
        gate = "LOW_ASYMMETRY_OR_SLOW_CHECKER"

    return {
        "family": family,
        "tier": tier,
        "n_instances": len(instances),
        "budget_ms": budget_ms,
        "any_conventional_solved": any_solved_count,
        "unsat_proven": unsat_proven_count,
        "cold_check_invalid_ms": round(cold_check_invalid_ms or 0.0, 4),
        "median_warm_check_valid_ms": round(statistics.median(warm_check_valid_ms), 5) if warm_check_valid_ms else None,
        "median_warm_check_invalid_ms": round(statistics.median(warm_check_invalid_ms), 5),
        "median_warm_check_malformed_ms": round(statistics.median(warm_check_malformed_ms), 5),
        "median_best_construction_ms": round(med_best_const_ms, 4),
        "p95_best_construction_ms": round(_pct(best_solve_ms_per_inst, 95), 4),
        "gamma_median": round(gamma_median, 2),
        "strongest_solver": strongest_name,
        "strongest_solve_rate": strongest["solve_rate"],
        "strongest_timeout_rate": strongest["timeout_rate"],
        "strongest_median_ms": strongest["median_wall_ms"],
        "solvers": solver_summary,
        "phase_c_gate": gate,
    }


def main() -> None:
    t0 = time.perf_counter()
    # Clean per-tier sample counts (keep Lean modest since each kernel call is ~300-600ms)
    family_counts = {
        "graph_coloring": {"small": 16, "medium": 16, "hard": 16, "unsat": 6},
        "subset_sum": {"small": 16, "medium": 16, "hard": 16, "unsat": 6},
        "exact_cover": {"small": 16, "medium": 16, "hard": 16, "unsat": 6},
        "constrained_scheduling": {"small": 16, "medium": 16, "hard": 16, "unsat": 6},
        "synthetic_sat": {"small": 16, "medium": 16, "hard": 16, "unsat": 6},
        "lean_proofs": {"small": 6, "medium": 6, "hard": 6, "unsat": 3},
    }
    results: list[dict[str, Any]] = []
    print(f"{'Family':<23} {'Tier':<7} {'Check(ms)':>10} {'BestConst(ms)':>14} {'Gamma':>10} {'Strongest':<14} {'Solv%':>6} {'TO%':>5} {'Gate'}", flush=True)
    for fi, (fam, tmap) in enumerate(family_counts.items()):
        for ti, (tier, cnt) in enumerate(tmap.items()):
            insts = generate_family_suite(fam, tier, cnt, seed=20261215 + 100 * fi + 10 * ti)
            budget = 1000.0 if fam != "lean_proofs" else 4000.0
            rec = audit_family_tier(fam, tier, insts, budget_ms=budget)
            results.append(rec)
            chk_show = rec["median_warm_check_valid_ms"] if rec["median_warm_check_valid_ms"] is not None else rec["median_warm_check_invalid_ms"]
            print(
                f"{fam:<23} {tier:<7} {chk_show:10.4f} {rec['median_best_construction_ms']:14.3f} "
                f"{rec['gamma_median']:10.1f} {rec['strongest_solver']:<14} "
                f"{rec['strongest_solve_rate']*100:5.1f}% {rec['strongest_timeout_rate']*100:4.0f}% {rec['phase_c_gate']}",
                flush=True,
            )

    out_dir = Path(__file__).resolve().parent / "receipts"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "evidence_class": "cpu_empirical_asymmetry_audit; no_gpu_allocated",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "rows": results,
    }
    out_p = out_dir / "phase_c_asymmetry_audit.json"
    out_p.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nSaved {out_p} in {summary['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
