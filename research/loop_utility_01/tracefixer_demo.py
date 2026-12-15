"""Phase H: TraceFixer-aligned resource-aware inference control demo on frozen models.

Demonstrates deterministic trace capture, explicit intervention records, three-clock
accounting (t_rec, t_obs, t_ver), and authoritative external verification over the
independently verifiable benign workflows (`arithmetic_chain` and `symbolic_state`,
strictly separated from `knowledge_mc` which has no algorithmic verifier).

Compares four controllers on identical frozen-model receipts:
  1. baseline_k1         : always commit K=1 baseline (0 extra compute, 0 verifier calls)
  2. unconditional_loop  : always commit candidate recurrence arm (pays loop + regressions)
  3. unverified_gating   : confidence-margin escalation WITHOUT external verifier (can regress!)
  4. tracefixer_verified : deterministic escalate-and-fallback controller:
       - run K=1 baseline -> verify externally (t_ver += 1)
       - if VERIFIED_PASS: commit baseline immediately (zero recurrence compute!)
       - if VERIFIED_FAIL: escalate to recurrence arm(s) within budget B, verify externally;
         commit first VERIFIED_PASS candidate, otherwise fall back cleanly to baseline with
         explicit UNRESOLVED status (ZERO verified regressions under a sound verifier!).

Authority invariant (MoralityLabAI/TraceFixer): model-produced text/logits NEVER modify
verification authority; every intervention and fallback is logged in an immutable trace ledger.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from research.loop_utility_01.benchmarks import build_dev_suite, verify_item_choice


def run_tracefixer_demo(cases_jsonl: Path, escalation_arms: list[str], out_dir: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in cases_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Rebuild benchmark items to invoke the genuine independent external verifier (no label peeking!)
    n_per_fam = sum(1 for r in rows if r["family"] == "arithmetic_chain")
    items_by_id = {it.case_id: it for it in build_dev_suite(n_per_family=n_per_fam)}

    # Scope strictly to independently verifiable workflows (arithmetic_chain + symbolic_state)
    verifiable_rows = [r for r in rows if r["family"] in ("arithmetic_chain", "symbolic_state")]
    n = len(verifiable_rows)
    if n == 0:
        raise RuntimeError("No verifiable rows found")

    primary_arm = escalation_arms[0]
    w0, w1 = verifiable_rows[0]["window"]
    m_win = w1 - w0 + 1
    base_layers = int(verifiable_rows[0]["base_layer_visits"])
    n_coda = base_layers - 1 - w1

    # Calibrate unverified margin threshold on first half of verifiable roots (median of wrong base margins)
    margins_all = np.array([float(r["base_margin"]) for r in verifiable_rows], dtype=np.float64)
    unver_margin_thr = float(np.quantile(margins_all, 0.35))

    # Controllers to evaluate
    stats: dict[str, dict[str, Any]] = {}
    traces_verified: list[dict[str, Any]] = []

    def _eval_mode(name: str, mode: str) -> dict[str, Any]:
        n00 = n01 = n10 = n11 = 0
        total_layers = 0
        total_t_rec = 0
        total_t_obs = 0
        total_t_ver = 0
        escalations = 0
        fallbacks = 0
        verified_commits = 0
        unresolved = 0

        for r in verifiable_rows:
            it = items_by_id[r["case_id"]]
            base_pred = int(r["base_pred_idx"])
            base_ok = int(r["base_correct"])
            base_coda_cost = base_layers
            case_layers = base_layers
            case_t_rec = m_win
            case_t_obs = 1  # baseline coda readout
            case_t_ver = 0
            final_pred = base_pred
            status = "UNVERIFIED_NEURAL"
            interventions: list[dict[str, Any]] = []

            if mode == "baseline":
                final_pred = base_pred

            elif mode == "unconditional":
                arm = r["arms"][primary_arm]
                final_pred = int(arm["pred_idx"])
                extra_win = int(arm["window_layers"]) - m_win
                case_layers += extra_win + n_coda
                case_t_rec += extra_win
                case_t_obs += 1
                escalations += 1

            elif mode == "unverified_gating":
                if float(r["base_margin"]) <= unver_margin_thr:
                    arm = r["arms"][primary_arm]
                    final_pred = int(arm["pred_idx"])
                    extra_win = int(arm["window_layers"]) - m_win
                    case_layers += extra_win + n_coda
                    case_t_rec += extra_win
                    case_t_obs += 1
                    escalations += 1

            elif mode == "tracefixer_single_arm" or mode == "tracefixer_cascade":
                arm_seq = [primary_arm] if mode == "tracefixer_single_arm" else escalation_arms
                # Step 1: Externally verify K=1 baseline proposal
                v_base, v_detail = verify_item_choice(it, base_pred)
                case_t_ver += 1
                if v_base:
                    final_pred = base_pred
                    status = "CERTIFIED_BASELINE"
                    verified_commits += 1
                else:
                    # Escalate through budget-bounded recurrence cascade with rollback on verifier rejection
                    escalations += 1
                    resolved = False
                    seen_preds = {base_pred}
                    for a_name in arm_seq:
                        arm = r["arms"][a_name]
                        cand_pred = int(arm["pred_idx"])
                        extra_win = int(arm["window_layers"]) - m_win
                        case_layers += extra_win + n_coda
                        case_t_rec += extra_win
                        case_t_obs += 1
                        if cand_pred in seen_preds:
                            # Already verified FAIL; no redundant verifier call needed
                            interventions.append({"arm": a_name, "pred": cand_pred, "action": "DEDUP_REJECT"})
                            continue
                        seen_preds.add(cand_pred)
                        v_cand, v_c_detail = verify_item_choice(it, cand_pred)
                        case_t_ver += 1
                        if v_cand:
                            final_pred = cand_pred
                            status = f"CERTIFIED_REPAIR:{a_name}"
                            verified_commits += 1
                            resolved = True
                            interventions.append({"arm": a_name, "pred": cand_pred, "action": "COMMIT_VERIFIED", "detail": v_c_detail})
                            break
                        else:
                            interventions.append({"arm": a_name, "pred": cand_pred, "action": "ROLLBACK_REJECTED"})
                    if not resolved:
                        final_pred = base_pred
                        status = "FALLBACK_UNRESOLVED"
                        fallbacks += 1
                        unresolved += 1

                if mode == "tracefixer_cascade":
                    traces_verified.append({
                        "case_id": r["case_id"],
                        "root_id": r["root_id"],
                        "family": r["family"],
                        "base_pred": base_pred,
                        "final_pred": final_pred,
                        "status": status,
                        "clocks": {"t_rec": case_t_rec, "t_obs": case_t_obs, "t_ver": case_t_ver},
                        "total_layers": case_layers,
                        "interventions": interventions,
                    })

            final_ok = int(final_pred == int(r["answer_idx"]))
            if base_ok == 0 and final_ok == 0:
                n00 += 1
            elif base_ok == 0 and final_ok == 1:
                n01 += 1
            elif base_ok == 1 and final_ok == 0:
                n10 += 1
            else:
                n11 += 1

            total_layers += case_layers
            total_t_rec += case_t_rec
            total_t_obs += case_t_obs
            total_t_ver += case_t_ver

        return {
            "controller": name,
            "n_cases": n,
            "n00": n00,
            "n01_repairs": n01,
            "n10_regressions": n10,
            "n11": n11,
            "base_acc": round((n10 + n11) / n, 5),
            "final_acc": round((n01 + n11) / n, 5),
            "net_gain": round((n01 - n10) / n, 5),
            "escalation_rate": round(escalations / n, 4),
            "fallback_rate": round(fallbacks / n, 4),
            "verified_commit_rate": round(verified_commits / n, 4),
            "unresolved_rate": round(unresolved / n, 4),
            "mean_total_layers": round(total_layers / n, 2),
            "mean_extra_layers": round((total_layers / n) - base_layers, 2),
            "mean_t_rec": round(total_t_rec / n, 2),
            "mean_t_obs": round(total_t_obs / n, 2),
            "mean_t_ver": round(total_t_ver / n, 3),
        }

    stats["baseline_k1"] = _eval_mode("baseline_k1", "baseline")
    stats["unconditional_loop"] = _eval_mode(f"unconditional_{primary_arm}", "unconditional")
    stats["unverified_margin_gating"] = _eval_mode("unverified_margin_gating", "unverified_gating")
    stats["tracefixer_single_arm"] = _eval_mode(f"tracefixer_verified_{primary_arm}", "tracefixer_single_arm")
    stats["tracefixer_cascade"] = _eval_mode("tracefixer_verified_cascade", "tracefixer_cascade")

    # Assert sound verifier guarantee: ZERO regressions on verified controllers!
    assert stats["tracefixer_single_arm"]["n10_regressions"] == 0, "Sound verifier must have 0 regressions"
    assert stats["tracefixer_cascade"]["n10_regressions"] == 0, "Sound verifier must have 0 regressions"

    # Compute deterministic trace hash
    trace_raw = "\n".join(json.dumps(t, sort_keys=True) for t in traces_verified) + "\n"
    trace_path = out_dir / f"tracefixer_traces_{cases_jsonl.stem}.jsonl"
    trace_path.write_text(trace_raw, encoding="utf-8")

    receipt = {
        "evidence_class": "scoped_verifiable_workflow_demo; sound_external_verifier_assumed",
        "scope_note": (
            "Applies strictly to benign arithmetic_chain and symbolic_state workflows equipped with an "
            "independent deterministic verifier. Does NOT claim verifier-free generalization to unverified tasks "
            "such as open-domain knowledge_mc."
        ),
        "source_jsonl": cases_jsonl.name,
        "escalation_arms": escalation_arms,
        "n_verifiable_cases": n,
        "controllers": stats,
        "trace_jsonl": trace_path.name,
        "trace_sha256": hashlib.sha256(trace_raw.encode("utf-8")).hexdigest(),
    }
    out_path = out_dir / f"tracefixer_demo_{cases_jsonl.stem}.json"
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases-jsonl", type=Path, required=True)
    parser.add_argument(
        "--arms",
        nargs="+",
        default=["euler_win_k2", "euler_win_k3", "anch_win_k2_b05", "euler_lay_k2"],
    )
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "receipts")
    args = parser.parse_args()

    rec = run_tracefixer_demo(args.cases_jsonl, args.arms, args.out_dir)
    print(f"\n=== TRACEFIXER DEMO ({args.cases_jsonl.name}, n_verifiable={rec['n_verifiable_cases']}) ===")
    print(f"{'Controller':<28} {'Base':>6} {'Final':>6} {'Net':>7} {'n01':>4} {'n10':>4} {'Esc%':>6} {'+Lay':>6} {'t_ver':>6}")
    for k, m in rec["controllers"].items():
        print(
            f"{k:<28} {m['base_acc']*100:5.1f}% {m['final_acc']*100:5.1f}% "
            f"{m['net_gain']*100:+6.2f}% {m['n01_repairs']:4d} {m['n10_regressions']:4d} "
            f"{m['escalation_rate']*100:5.1f}% {m['mean_extra_layers']:6.1f} {m['mean_t_ver']:6.2f}"
        )


if __name__ == "__main__":
    main()
