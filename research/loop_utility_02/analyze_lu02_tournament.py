"""Phase D & E Live Tournament Statistical, Economic, and Monitorability Analysis.

Reads all live JSONL receipts produced by `run_live_gpu_tournament.py`, computes:
  1. Per-family & overall solve rates, UNSAT false-positive checks, censored TTFV medians/p90,
     proposal diversity, dedup/parse rates, token/stage/VRAM budgets, and Pareto budget curves.
  2. Exact paired contingency tables `(n00, n01, n10, n11)`, exact two-sided McNemar p-values,
     paired bootstrap 95% CIs, and Provisional Advancement Gate verdicts (`>= +5 pp` or `>= 20%` cost).
  3. Phase E conditional novel success `p_a(H)` by step/mechanism and Monitorability Coefficient
     `M_lambda(Z)` separating theoretical in-sample feature value from realized held-out CV value.
  4. Runs EvalMath `preflight.py --report --strict` on the tournament design and records receipts.
"""
from __future__ import annotations

import collections
import json
import math
from pathlib import Path
import random
import subprocess
import sys
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from lsa.certificate_search import monitorability_coefficient


ROOT = Path(__file__).resolve().parent
RECEIPT_DIR = ROOT / "receipts"
EVALMATH_ROOT = Path(
    r"C:\Users\patri\.gemini\antigravity\brain\fe27686e-7d38-4c50-860d-7286bc946c06\scratch\EvalMath"
)
EVALMATH_PREFLIGHT = EVALMATH_ROOT / "skills" / "evalmath-mechinterp-power" / "scripts" / "preflight.py"
FSI_BRIDGE = ROOT.parent.parent / "research_gym" / "scripts" / "evalmath_fsi_gate.py"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _quantile(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (pos - lo) * (s[hi] - s[lo]))


def _exact_mcnemar_p(n01: int, n10: int) -> float:
    """Exact two-sided binomial McNemar p-value over discordant pairs (n01, n10)."""
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def _paired_bootstrap_ci(diffs: list[float], n_boot: int = 5000, seed: int = 2026) -> tuple[float, float]:
    if not diffs:
        return 0.0, 0.0
    rng = random.Random(seed)
    n = len(diffs)
    means = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        means.append(s)
    means.sort()
    return float(means[int(0.025 * n_boot)]), float(means[int(0.975 * n_boot)])


def summarize_arm_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    sat = [r for r in rows if r["satisfiable_label"] == "satisfiable"]
    unsat = [r for r in rows if r["satisfiable_label"] == "unsatisfiable"]
    n_sat = len(sat)
    n_ok = sum(1 for r in sat if r["certified"])
    n_unsat_fp = sum(1 for r in unsat if r["certified"])

    # Censored time-to-first-valid-certificate: unresolved censored at budget_ms (zero survivor bias!)
    censored_ttfv = [
        float(r["time_to_first_valid_ms"]) if r["certified"] and r["time_to_first_valid_ms"] is not None else float(r["budget_ms"])
        for r in sat
    ]
    solved_only_ttfv = [float(r["time_to_first_valid_ms"]) for r in sat if r["certified"] and r["time_to_first_valid_ms"] is not None]

    total_props = sum(int(r["proposals_attempted"]) for r in sat)
    total_uniq = sum(int(r["unique_proposals"]) for r in sat)
    total_dedup = sum(int(r["dedup_reject_hits"]) for r in sat)
    total_parse_fail = sum(int(r["parse_failures"]) for r in sat)
    total_unknown = sum(int(r["unknown_verdicts"]) for r in sat)

    # Pareto curve: solve rate achievable within sub-budget t_ms (direct live timestamps!)
    pareto = {}
    for t_ms in (500, 1000, 2000, 4000, 6000, 8000):
        cnt = sum(1 for r in sat if r["certified"] and r["time_to_first_valid_ms"] is not None and float(r["time_to_first_valid_ms"]) <= t_ms)
        pareto[f"{t_ms}ms"] = round(100.0 * cnt / max(1, n_sat), 2)

    return {
        "n_sat": n_sat,
        "n_solved": n_ok,
        "solve_rate_pct": round(100.0 * n_ok / max(1, n_sat), 2),
        "n_unsat": len(unsat),
        "unsat_false_positives": n_unsat_fp,
        "censored_ttfv_median_ms": round(_quantile(censored_ttfv, 0.50), 2),
        "censored_ttfv_p90_ms": round(_quantile(censored_ttfv, 0.90), 2),
        "solved_only_ttfv_median_ms": round(_quantile(solved_only_ttfv, 0.50), 2) if solved_only_ttfv else None,
        "mean_wall_ms": round(sum(float(r["total_wall_ms"]) for r in sat) / max(1, n_sat), 2),
        "mean_decode_ms": round(sum(float(r["decode_wall_ms"]) for r in sat) / max(1, n_sat), 2),
        "mean_verify_ms": round(sum(float(r["verify_wall_ms"]) for r in sat) / max(1, n_sat), 2),
        "mean_proposals": round(total_props / max(1, n_sat), 2),
        "diversity_ratio": round(total_uniq / max(1, total_props), 4),
        "dedup_reject_hits": total_dedup,
        "parse_failure_rate": round(total_parse_fail / max(1, total_props), 4),
        "unknown_verdicts": total_unknown,
        "mean_tokens": round(sum(int(r["tokens_generated"]) for r in sat) / max(1, n_sat), 1),
        "mean_loop_stages": round(sum(int(r["loop_stages_executed"]) for r in sat) / max(1, n_sat), 1),
        "peak_vram_mb": round(max((float(r["peak_vram_mb"]) for r in rows), default=0.0), 1),
        "pareto_solve_pct": pareto,
    }


def paired_contrast(
    rows_by_arm: dict[str, dict[str, dict[str, Any]]],
    arm_treat: str,
    arm_ctrl: str,
    *,
    family_filter: str | None = None,
) -> dict[str, Any]:
    """Compute exact paired (n00, n01, n10, n11), McNemar p, bootstrap CI, and advancement gate."""
    t_map = rows_by_arm.get(arm_treat, {})
    c_map = rows_by_arm.get(arm_ctrl, {})
    common_ids = sorted(set(t_map.keys()) & set(c_map.keys()))

    n00 = n01 = n10 = n11 = 0
    solve_diffs: list[float] = []
    wall_t: list[float] = []
    wall_c: list[float] = []
    per_fam_diffs: dict[str, list[float]] = collections.defaultdict(list)

    for iid in common_ids:
        rt, rc = t_map[iid], c_map[iid]
        if rt["satisfiable_label"] != "satisfiable":
            continue
        if family_filter is not None and rt["family"] != family_filter:
            continue
        yt = 1 if rt["certified"] else 0
        yc = 1 if rc["certified"] else 0
        if yc == 0 and yt == 0:
            n00 += 1
        elif yc == 0 and yt == 1:
            n01 += 1
        elif yc == 1 and yt == 0:
            n10 += 1
        else:
            n11 += 1
        d = float(yt - yc)
        solve_diffs.append(d)
        per_fam_diffs[rt["family"]].append(d)
        wall_t.append(float(rt["total_wall_ms"]))
        wall_c.append(float(rc["total_wall_ms"]))

    n = len(solve_diffs)
    if n == 0:
        return {"treat": arm_treat, "ctrl": arm_ctrl, "n_roots": 0}
    rate_t = (n01 + n11) / n
    rate_c = (n10 + n11) / n
    delta_pp = 100.0 * (rate_t - rate_c)
    ci_lo, ci_hi = _paired_bootstrap_ci([100.0 * x for x in solve_diffs])
    fam_macro_pp = 100.0 * sum(sum(v) / len(v) for v in per_fam_diffs.values()) / max(1, len(per_fam_diffs))
    mean_wt = sum(wall_t) / n
    mean_wc = sum(wall_c) / n
    cost_red_pct = 100.0 * (1.0 - mean_wt / max(1e-9, mean_wc))

    # Provisional development advancement gate: >= +5 pp at identical budget OR >= 20% cost reduction at matched coverage
    gate_solve_pass = delta_pp >= 5.0
    gate_cost_pass = (rate_t >= rate_c - 1e-9) and (cost_red_pct >= 20.0)
    gate_pass = gate_solve_pass or gate_cost_pass

    return {
        "treat": arm_treat,
        "ctrl": arm_ctrl,
        "family_filter": family_filter or "ALL",
        "n_roots": n,
        "paired_table": {"n00": n00, "n01": n01, "n10": n10, "n11": n11},
        "treat_solve_pct": round(100.0 * rate_t, 2),
        "ctrl_solve_pct": round(100.0 * rate_c, 2),
        "delta_pp_case_weighted": round(delta_pp, 2),
        "delta_pp_family_macro": round(fam_macro_pp, 2),
        "bootstrap_95ci_pp": [round(ci_lo, 2), round(ci_hi, 2)],
        "mcnemar_p": round(_exact_mcnemar_p(n01, n10), 6),
        "treat_mean_wall_ms": round(mean_wt, 2),
        "ctrl_mean_wall_ms": round(mean_wc, 2),
        "cost_reduction_pct": round(cost_red_pct, 2),
        "gate_solve_ge_5pp": gate_solve_pass,
        "gate_cost_ge_20pct_matched": gate_cost_pass,
        "advancement_gate_passed": gate_pass,
    }


def analyze_conditional_success_and_monitorability(all_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Phase E: Conditional novel success p_a(H) and realized vs theoretical monitorability M_lambda(Z)."""
    # 1. Conditional novel success p_a(H) by (arm_id, step_index, action_id)
    cond_stats: dict[tuple[str, int, str], list[int]] = collections.defaultdict(list)
    for r in all_rows:
        if r["satisfiable_label"] != "satisfiable":
            continue
        for av in r.get("attempt_verdicts", []):
            key = (r["arm_id"], int(av["step"]), str(av["action_id"]))
            cond_stats[key].append(1 if av["verdict"] == "PASS" else 0)

    p_a_table = []
    for (aid, step, act), ys in sorted(cond_stats.items()):
        p_a_table.append({
            "arm_id": aid,
            "step": step,
            "action_id": act,
            "n_attempts": len(ys),
            "n_pass": sum(ys),
            "p_novel_pass": round(sum(ys) / max(1, len(ys)), 4),
        })

    # 2. Monitorability M_lambda(Z) for deciding whether to escalate from step-0 baseline (K=1)
    #    to extra recurrence/resampling/hybrid budget using ONLY step-0 lightweight logit signals Z_0!
    by_arm_inst: dict[str, dict[str, dict[str, Any]]] = collections.defaultdict(dict)
    for r in all_rows:
        if r["satisfiable_label"] == "satisfiable":
            by_arm_inst[r["arm_id"]][r["instance_id"]] = r

    mon_results: list[dict[str, Any]] = []
    pairs_for_mon = [
        ("C_qwen_k1_resample", "B_qwen_k1_single", "Qwen K=1 Resample over K=1 Single"),
        ("F_qwen_cascade", "B_qwen_k1_single", "Qwen VG Cascade over K=1 Single"),
        ("G_qwen_hybrid", "B_qwen_k1_single", "Qwen Hybrid over K=1 Single"),
        ("F_basil_cascade", "E_basil_k1", "Basil Native Cascade over K=1"),
        ("E_basil_k4", "E_basil_k1", "Basil Native K=4 over K=1"),
        ("F_basil_tsd_cascade", "E_basil_tsd_k1", "Basil-TSD Cascade over K=1"),
    ]

    for treat_arm, base_arm, label in pairs_for_mon:
        tm = by_arm_inst.get(treat_arm, {})
        bm = by_arm_inst.get(base_arm, {})
        ids = sorted(set(tm.keys()) & set(bm.keys()))
        if not ids:
            continue

        X_rows: list[list[float]] = []
        u_vals: list[float] = []  # signed utility y_treat - y_base in {-1, 0, +1}
        cost_ratio: list[float] = []  # normalized incremental wall cost in budget units
        for iid in ids:
            rt, rb = tm[iid], bm[iid]
            yt = 1.0 if rt["certified"] else 0.0
            yb = 1.0 if rb["certified"] else 0.0
            u_vals.append(yt - yb)
            dc = max(0.0, float(rt["total_wall_ms"]) - float(rb["total_wall_ms"])) / max(1.0, float(rt["budget_ms"]))
            cost_ratio.append(dc)
            obs0 = (rb.get("attempt_obs") or [{}])[0]
            X_rows.append([
                float(obs0.get("first_margin", 0.0)),
                float(obs0.get("mean_margin", 0.0)),
                float(obs0.get("min_margin", 0.0)),
                float(obs0.get("mean_entropy", 0.0)),
                float(obs0.get("n_tokens", 0.0)),
                1.0 if rb["family"] == "graph_coloring" else 0.0,
                1.0 if rb["family"] == "subset_sum" else 0.0,
            ])

        X = np.array(X_rows, dtype=float)
        u = np.array(u_vals, dtype=float)
        c = np.array(cost_ratio, dtype=float)
        n = len(u)

        lam_sweep = []
        for lam in (0.0, 0.02, 0.05, 0.10):
            v = u - lam * c  # net gain of taking treatment over static baseline
            v_static = max(0.0, float(np.mean(v)))
            v_oracle = float(np.mean(np.maximum(0.0, v)))

            # Theoretical in-sample feature-optimal value over quantile bins of mean_margin + family
            bins: dict[tuple[int, int], list[float]] = collections.defaultdict(list)
            med_m = float(np.median(X[:, 1]))
            for i in range(n):
                fam_k = 0 if X[i, 5] > 0.5 else (1 if X[i, 6] > 0.5 else 2)
                m_bin = 1 if X[i, 1] >= med_m else 0
                bins[(fam_k, m_bin)].append(float(v[i]))
            v_z_insample = sum(max(0.0, sum(vs)) for vs in bins.values()) / n

            # Realized held-out policy value (5-fold CV logistic classifier predicting v > 0)
            y_pos = (v > 0.0).astype(int)
            n_pos = int(y_pos.sum())
            if n_pos == 0:
                v_z_heldout = 0.0
            elif n_pos == n:
                v_z_heldout = float(np.mean(v))
            elif min(n_pos, n - n_pos) < 3:
                # Too few minority examples for 5-fold CV -> leave-one-out static majority
                v_z_heldout = v_static
            else:
                n_splits = min(5, int(min(n_pos, n - n_pos)))
                skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
                preds = np.zeros(n, dtype=float)
                for tr, te in skf.split(X, y_pos):
                    clf = LogisticRegression(C=0.5, max_iter=500)
                    mu = X[tr].mean(axis=0)
                    sd = X[tr].std(axis=0) + 1e-6
                    clf.fit((X[tr] - mu) / sd, y_pos[tr])
                    probs = clf.predict_proba((X[te] - mu) / sd)[:, 1]
                    # Act when expected value p*1 - lam*mean_cost > 0
                    thr = min(0.99, max(0.05, lam * float(np.mean(c[tr]))))
                    preds[te] = (probs > thr).astype(float)
                v_z_heldout = float(np.mean(preds * v))

            m_insample = monitorability_coefficient(v_z_insample, v_static, v_oracle, lam=lam, obs_cost=0.0)
            m_heldout = monitorability_coefficient(v_z_heldout, v_static, v_oracle, lam=lam, obs_cost=0.0)
            lam_sweep.append({
                "lambda": lam,
                "v_static": round(v_static, 5),
                "v_oracle": round(v_oracle, 5),
                "headroom": round(v_oracle - v_static, 5),
                "v_z_insample": round(v_z_insample, 5),
                "v_z_heldout": round(v_z_heldout, 5),
                "M_insample": None if m_insample is None else round(m_insample, 4),
                "M_heldout": None if m_heldout is None else round(m_heldout, 4),
            })

        mon_results.append({
            "pair": label,
            "treat": treat_arm,
            "base": base_arm,
            "n_roots": n,
            "n_gains": int((u > 0).sum()),
            "n_regressions": int((u < 0).sum()),
            "lam_sweep": lam_sweep,
        })

    return {"conditional_p_a": p_a_table, "monitorability": mon_results}


def run_evalmath_preflight_and_fsi(
    by_arm_inst: dict[str, dict[str, dict[str, Any]]],
    contrasts_to_audit: list[tuple[str, str, str]],
) -> dict[str, Any]:
    """Run EvalMath preflight.py (--report --strict) and FSI-01 bridge on primary contrasts."""
    import os

    out: dict[str, Any] = {"preflight": {}, "fsi_gate": {}}
    if not EVALMATH_PREFLIGHT.exists():
        return {"available": False}

    env = dict(os.environ)
    src_p = str(EVALMATH_ROOT / "src")
    env["PYTHONPATH"] = f"{src_p};{ROOT.parent.parent}" + (f";{env['PYTHONPATH']}" if env.get("PYTHONPATH") else "")

    for tag, arm_t, arm_c in contrasts_to_audit:
        tm = by_arm_inst.get(arm_t, {})
        cm = by_arm_inst.get(arm_c, {})
        ids = sorted(i for i in (set(tm.keys()) & set(cm.keys())) if tm[i]["satisfiable_label"] == "satisfiable")
        if not ids:
            continue

        # 1. EvalMath mechanistic-power preflight (--report --strict)
        pilot_rows = []
        case_lines = []
        for iid in ids:
            yt = 1 if tm[iid]["certified"] else 0
            yc = 1 if cm[iid]["certified"] else 0
            pilot_rows.append({"unit_id": iid, "paired_effect": str(yt - yc), "sham_effects": ["0"]})
            case_lines.append(json.dumps({
                "case_id": iid,
                "root_id": iid,
                "candidate_correct": yt,
                "control_correct": yc,
            }))

        pilot_spec = {
            "schema_version": 1,
            "experiment_id": f"lu02_dev_{tag}",
            "independent_unit": "fresh_generator_instance_root",
            "alpha": "0.05",
            "scientific_min_effect": "0.02",
            "target_effect": "0.05",
            "measurement_resolution": "0.01",
            "sham_quantile": "0.95",
            "sham_confidence": "0.95",
            "external_sham_floor": "0.02",
            "external_sham_source": "lu02_deterministic_replay_and_provisional_dev_floor",
            "planned_comparisons": 6,
            "confirm_units_planned": 120,
            "pilot_from_development_only": True,
            "heldout_sealed": True,
            "units_independent": True,
            "pilot": pilot_rows,
        }
        pilot_path = RECEIPT_DIR / f"evalmath_pilot_{tag}.json"
        rep_path = RECEIPT_DIR / f"evalmath_preflight_{tag}.json"
        pilot_path.write_text(json.dumps(pilot_spec, indent=2), encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(EVALMATH_PREFLIGHT), "--pilot", str(pilot_path), "--out", str(rep_path), "--report", "--strict"],
            capture_output=True, text=True, env=env,
        )
        rep_json = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.exists() else {}
        out["preflight"][tag] = {
            "returncode": proc.returncode,
            "verdict": rep_json.get("verdict"),
            "pilot_observation": rep_json.get("pilot_observation"),
            "statistical_gate": rep_json.get("statistical_gate"),
            "compute_allocation_verdict": rep_json.get("compute_allocation_verdict"),
            "mean_pilot_effect": rep_json.get("mean_pilot_effect"),
            "reasons": rep_json.get("reasons"),
            "next_action": rep_json.get("next_action"),
        }

        # 2. EvalMath FSI-01 bridge (honestly marking development cohort as non-preregistered/non-sealed)
        if FSI_BRIDGE.exists():
            cases_path = RECEIPT_DIR / f"fsi_cases_{tag}.jsonl"
            reg_path = RECEIPT_DIR / f"fsi_reg_{tag}.json"
            fsi_out_path = RECEIPT_DIR / f"fsi_report_{tag}.json"
            cases_path.write_text("\n".join(case_lines) + "\n", encoding="utf-8")
            reg_spec = {
                "schema_version": 1,
                "experiment_id": f"lu02_dev_{tag}",
                "target_population": "lu02_cert_search_dev_50_fresh_roots",
                "evaluation_mode": "sampled",
                "alpha": "0.05",
                "minimum_effect": "0.05",
                "planned_comparisons": 6,
                "min_independent_clusters": 20,
                "hypothesis_preregistered": False,
                "sealed_readout": False,
                "clusters_independent": True,
                "exchangeable_pair_labels": True,
            }
            reg_path.write_text(json.dumps(reg_spec, indent=2), encoding="utf-8")
            p_fsi = subprocess.run(
                [sys.executable, str(FSI_BRIDGE), "--cases", str(cases_path), "--registration", str(reg_path), "--report", str(fsi_out_path)],
                capture_output=True, text=True, env=env,
            )
            fsi_json = json.loads(fsi_out_path.read_text(encoding="utf-8")) if fsi_out_path.exists() else {}
            out["fsi_gate"][tag] = {
                "returncode": p_fsi.returncode,
                "verdict": fsi_json.get("verdict"),
                "case_effect_exact": fsi_json.get("case_effect_exact"),
                "candidate_only": fsi_json.get("candidate_only"),
                "baseline_only": fsi_json.get("baseline_only"),
                "p_exact": str(fsi_json.get("p_exact")),
                "stderr": p_fsi.stderr.strip(),
            }
    return out


def main() -> None:
    files = [
        RECEIPT_DIR / "phase_d_conventional.jsonl",
        RECEIPT_DIR / "phase_d_qwen3_0p6b.jsonl",
        RECEIPT_DIR / "phase_d_basil.jsonl",
        RECEIPT_DIR / "phase_d_basil_tsd.jsonl",
    ]
    all_rows: list[dict[str, Any]] = []
    loaded_files = []
    for fp in files:
        rs = _load_jsonl(fp)
        if rs:
            all_rows.extend(rs)
            loaded_files.append({"file": fp.name, "rows": len(rs)})

    # Build virtual "A_best_conventional" per instance (strongest qualified conventional solver per family:
    # DSATUR for graph_coloring, MitM for subset_sum, lean_tactics for lean_proofs)
    best_conv_map = {"graph_coloring": "A_dsatur", "subset_sum": "A_mitm", "lean_proofs": "A_lean_tactics"}
    for r in list(all_rows):
        if r["arm_id"] == best_conv_map.get(r["family"]):
            rc = dict(r)
            rc["arm_id"] = "A_best_conventional"
            all_rows.append(rc)

    by_arm: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    by_arm_fam: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    by_arm_inst: dict[str, dict[str, dict[str, Any]]] = collections.defaultdict(dict)
    for r in all_rows:
        by_arm[r["arm_id"]].append(r)
        by_arm_fam[(r["arm_id"], r["family"])].append(r)
        by_arm_inst[r["arm_id"]][r["instance_id"]] = r

    overall_summary = {aid: summarize_arm_rows(rs) for aid, rs in sorted(by_arm.items())}
    family_summary = {
        f"{aid}__{fam}": summarize_arm_rows(rs) for (aid, fam), rs in sorted(by_arm_fam.items())
    }

    # Primary paired contrasts
    contrast_specs = [
        ("F_qwen_cascade", "C_qwen_k1_resample", None),
        ("D_qwen_loop_k2", "C_qwen_k1_resample", None),
        ("C_qwen_k1_resample", "B_qwen_k1_single", None),
        ("F_qwen_cascade", "B_qwen_k1_single", None),
        ("G_qwen_hybrid", "B_qwen_k1_single", None),
        ("G_qwen_hybrid", "A_best_conventional", None),
        ("F_qwen_cascade", "A_best_conventional", None),
        ("F_qwen_cascade", "A_best_conventional", "lean_proofs"),
        ("G_qwen_hybrid", "A_best_conventional", "lean_proofs"),
        ("E_basil_k4", "E_basil_k1", None),
        ("F_basil_cascade", "E_basil_k4_resample", None),
        ("F_basil_cascade", "E_basil_k1", None),
        ("F_basil_cascade", "A_best_conventional", None),
        ("F_basil_cascade", "A_best_conventional", "lean_proofs"),
        ("E_basil_tsd_k4", "E_basil_tsd_k1", None),
        ("F_basil_tsd_cascade", "E_basil_tsd_k4_resample", None),
        ("F_basil_tsd_cascade", "A_best_conventional", None),
        ("F_basil_tsd_cascade", "A_best_conventional", "lean_proofs"),
    ]
    contrasts = [
        paired_contrast(by_arm_inst, t, c, family_filter=ff)
        for t, c, ff in contrast_specs
        if t in by_arm_inst and c in by_arm_inst
    ]

    phase_e = analyze_conditional_success_and_monitorability(all_rows)
    n_sat_roots = len({r["instance_id"] for r in all_rows if r["satisfiable_label"] == "satisfiable"})
    audit_pairs = [
        ("qwen_cascade_vs_resample", "F_qwen_cascade", "C_qwen_k1_resample"),
        ("qwen_hybrid_vs_conventional", "G_qwen_hybrid", "A_best_conventional"),
        ("basil_cascade_vs_resample", "F_basil_cascade", "E_basil_k4_resample"),
        ("basil_k4_vs_k1", "E_basil_k4", "E_basil_k1"),
        ("basil_cascade_vs_conventional", "F_basil_cascade", "A_best_conventional"),
        ("basil_tsd_cascade_vs_resample", "F_basil_tsd_cascade", "E_basil_tsd_k4_resample"),
    ]
    evalmath_res = run_evalmath_preflight_and_fsi(by_arm_inst, audit_pairs)

    out = {
        "loaded_files": loaded_files,
        "n_sat_roots": n_sat_roots,
        "overall_summary": overall_summary,
        "family_summary": family_summary,
        "paired_contrasts": contrasts,
        "phase_e": phase_e,
        "evalmath_preflight": evalmath_res,
    }
    out_path = RECEIPT_DIR / "phase_d_e_analysis.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== OVERALL LIVE TOURNAMENT SUMMARY (50 SAT + 6 UNSAT ROOTS) ===")
    for aid, s in overall_summary.items():
        if aid in ("A_dsatur", "A_highs_milp", "A_mitm", "A_bitset_dp", "A_lean_tactics"):
            continue
        print(
            f"{aid:22s} | solve={s['n_solved']:2d}/{s['n_sat']:2d} ({s['solve_rate_pct']:5.1f}%) "
            f"| unsat_fp={s['unsat_false_positives']} | med_ttfv={s['censored_ttfv_median_ms']:7.1f}ms "
            f"| mean_wall={s['mean_wall_ms']:7.1f}ms | props={s['mean_proposals']:4.2f} "
            f"| div={s['diversity_ratio']:.2f} | dedup={s['dedup_reject_hits']:3d} | vram={s['peak_vram_mb']:6.0f}MB"
        )

    print("\n=== PRIMARY PAIRED CONTRASTS & ADVANCEMENT GATE (+5pp or >=20% cost @ matched solve) ===")
    for c in contrasts:
        if c["n_roots"] == 0:
            continue
        pt = c["paired_table"]
        print(
            f"{c['treat']:20s} vs {c['ctrl']:20s} [{c['family_filter']:11s}] n={c['n_roots']:2d} | "
            f"({pt['n00']},{pt['n01']},{pt['n10']},{pt['n11']}) | "
            f"delta={c['delta_pp_case_weighted']:+6.2f}pp (95%CI {c['bootstrap_95ci_pp']}) "
            f"p={c['mcnemar_p']:.4f} | cost_red={c['cost_reduction_pct']:+6.1f}% | GATE={'PASS' if c['advancement_gate_passed'] else 'FAIL'}"
        )


if __name__ == "__main__":
    main()
