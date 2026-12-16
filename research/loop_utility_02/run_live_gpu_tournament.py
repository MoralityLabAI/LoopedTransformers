"""Phase D: Live GPU Recurrent Proposal Tournament for LOOP-UTILITY-02.

Executes Arms A-G LIVE on CPU/RTX-3050 across Qwen3-0.6B, Basil-1B, and Basil-1B-TSD
under identical instances, fixed inert checkers, and identical end-to-end wall-clock budgets.

Usage:
    python run_live_gpu_tournament.py --lane conventional
    python run_live_gpu_tournament.py --lane qwen
    python run_live_gpu_tournament.py --lane basil
    python run_live_gpu_tournament.py --lane basil_tsd
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any

import torch

from lsa.certificate_search import ProposalActionSpec, SearchBudget, SearchContract, TerminalStatus, Verdict
from lsa.retrofit import RetrofitSpec
from research.loop_utility_02.controller import BoundedSearchController, ProposalStepOutput, SearchReceipt
from research.loop_utility_02.gym import (
    CertInstance,
    generate_family_suite,
    solve_graph_coloring_dsatur,
    solve_graph_coloring_milp,
    solve_lean_tactics,
    solve_subset_sum_dp,
    solve_subset_sum_mitm,
    verify_certificate,
)
from research.loop_utility_02.neural_proposers import (
    BasilRecurrentProposer,
    QwenRecurrentProposer,
    hybrid_local_repair,
)


ROOT = Path(__file__).resolve().parent
RECEIPT_DIR = ROOT / "receipts"

QWEN_DIR = Path(r"E:\Research_Engine\models\Qwen3-0.6B")
BASIL_DIR = Path(
    r"D:\Research_Engine\hf_cache\hub\models--Rhine-AI--basil-1b\snapshots\4a6f256d268118832c62fa6e27aa2df9c3d3bd75"
)
BASIL_TSD_DIR = Path(
    r"D:\Research_Engine\hf_cache\hub\models--Rhine-AI--basil-1b-tsd\snapshots\d7b35d413d3fcb9c174b7e52e7dcd61f161af283"
)

COHORT_SEED = 20269001


def build_tournament_cohort() -> list[tuple[CertInstance, float]]:
    """56 fresh independent roots (50 satisfiable + 6 unsat controls) with identical per-family wall caps."""
    items: list[tuple[CertInstance, float]] = []
    # 1. Graph coloring: 16 small (n=7, k=3) + 2 unsat @ 6000 ms
    for x in generate_family_suite("graph_coloring", "small", 16, seed=COHORT_SEED + 1):
        items.append((x, 6000.0))
    for x in generate_family_suite("graph_coloring", "unsat", 2, seed=COHORT_SEED + 2):
        items.append((x, 6000.0))

    # 2. Subset sum: 12 small (n=8) + 6 medium (n=24, 24-bit, Gamma=9155) + 2 unsat @ 6000 ms
    for x in generate_family_suite("subset_sum", "small", 12, seed=COHORT_SEED + 11):
        items.append((x, 6000.0))
    for x in generate_family_suite("subset_sum", "medium", 6, seed=COHORT_SEED + 12):
        items.append((x, 6000.0))
    for x in generate_family_suite("subset_sum", "unsat", 2, seed=COHORT_SEED + 13):
        items.append((x, 6000.0))

    # 3. Lean 4 proofs: 4 small + 6 medium + 6 hard + 2 unsat @ 8000 ms
    for x in generate_family_suite("lean_proofs", "small", 4, seed=COHORT_SEED + 21):
        items.append((x, 8000.0))
    for x in generate_family_suite("lean_proofs", "medium", 6, seed=COHORT_SEED + 22):
        items.append((x, 8000.0))
    for x in generate_family_suite("lean_proofs", "hard", 6, seed=COHORT_SEED + 23):
        items.append((x, 8000.0))
    for x in generate_family_suite("lean_proofs", "unsat", 2, seed=COHORT_SEED + 24):
        items.append((x, 8000.0))
    return items


def _make_contract(arm_id: str, family: str, budget_ms: float, max_proposals: int) -> SearchContract:
    return SearchContract(
        name=f"lu02_{arm_id}_{family}",
        spec_schema_version="lu02.cert_gym.v1",
        checker_family=family,
        proposal_actions=(
            ProposalActionSpec("k1_base", "frozen_k1", loop_k=1),
            ProposalActionSpec("k2_loop", "frozen_loop", loop_k=2),
            ProposalActionSpec("native_k4", "native_loop", loop_k=4),
            ProposalActionSpec("hybrid_repair", "hybrid_local", loop_k=1),
        ),
        history_schema_version="lu02.hist.v1",
        initial_budget=SearchBudget(
            max_proposals=max_proposals,
            max_verifier_calls=max_proposals,
            max_tokens=max_proposals * 64,
            max_loop_stages=max_proposals * 256,
            max_wall_ms=budget_ms,
        ),
    )


def _receipt_to_row(
    inst: CertInstance,
    budget_ms: float,
    arm_id: str,
    arm_group: str,
    model_id: str,
    rec: SearchReceipt,
    obs_list: list[dict[str, Any]],
    peak_vram_mb: float,
) -> dict[str, Any]:
    certified = rec.status == TerminalStatus.CERTIFIED
    # Soundness check: UNSAT instance MUST NEVER be certified!
    if inst.satisfiable_label == "unsatisfiable" and certified:
        raise RuntimeError(f"SOUNDNESS BREACH: UNSAT instance {inst.identity.instance_id} certified by {arm_id}!")
    cert_step = next((a["step_idx"] for a in rec.attempts if a["event"] == "PASS"), None)
    return {
        "instance_id": inst.identity.instance_id,
        "spec_sha256": inst.identity.spec_sha256,
        "family": inst.family,
        "tier": inst.tier,
        "satisfiable_label": inst.satisfiable_label,
        "size_metric": inst.size_metric,
        "budget_ms": budget_ms,
        "arm_id": arm_id,
        "arm_group": arm_group,
        "model_id": model_id,
        "status": rec.status.value,
        "certified": certified,
        "time_to_first_valid_ms": rec.time_to_cert_ms,
        "total_wall_ms": rec.total_wall_ms,
        "decode_wall_ms": rec.decode_wall_ms,
        "verify_wall_ms": rec.verify_wall_ms,
        "proposals_attempted": rec.proposals_attempted,
        "unique_proposals": rec.distinct_proposals,
        "verifier_calls": rec.verifier_calls,
        "dedup_reject_hits": rec.dedup_reject_hits,
        "parse_failures": rec.parse_failures,
        "unknown_verdicts": rec.unknown_verdicts,
        "tokens_generated": rec.tokens_generated,
        "loop_stages_executed": rec.loop_stages_executed,
        "clocks": rec.clocks,
        "baseline_was_certified": rec.baseline_was_certified,
        "certified_step_index": cert_step,
        "peak_vram_mb": round(float(max(peak_vram_mb, rec.peak_vram_mib)), 2),
        "attempt_obs": obs_list,
        "attempt_verdicts": [
            {
                "step": a["step_idx"],
                "action_id": a["action_id"],
                "parse_ok": a["parse_ok"],
                "dedup_hit": a["event"] == "DEDUP_REJECT",
                "verdict": a["event"],
                "reason": a["checker_reason"],
                "decode_ms": round(float(a["gen_wall_ms"]), 2),
                "verify_ms": round(float(a["verify_wall_ms"]), 2),
                "tokens": int(a["tokens_generated"]),
            }
            for a in rec.attempts
        ],
    }


def _warmup_lean() -> float:
    lp = generate_family_suite("lean_proofs", "small", 1, seed=999)[0]
    res = verify_certificate(lp, "omega", lean_timeout_s=30.0)
    return res.check_wall_ms


def run_conventional_lane(cohort: list[tuple[CertInstance, float]]) -> dict[str, Any]:
    """Arm A: Strong conventional symbolic baselines under identical instances and wall budgets."""
    t_start = time.perf_counter()
    lean_warm_ms = _warmup_lean()
    out_path = RECEIPT_DIR / "phase_d_conventional.jsonl"
    rows: list[dict[str, Any]] = []

    with out_path.open("w", encoding="utf-8") as fout:
        for inst, budget_ms in cohort:
            if inst.family == "graph_coloring":
                solvers = [("A_dsatur", solve_graph_coloring_dsatur), ("A_highs_milp", solve_graph_coloring_milp)]
            elif inst.family == "subset_sum":
                solvers = [("A_mitm", solve_subset_sum_mitm), ("A_bitset_dp", solve_subset_sum_dp)]
            else:
                solvers = [("A_lean_tactics", solve_lean_tactics)]

            for arm_id, fn in solvers:
                sres = fn(inst, budget_ms=budget_ms)
                certified = bool(sres.status == "SOLVED" and sres.verified)
                if inst.satisfiable_label == "unsatisfiable" and certified:
                    raise RuntimeError(f"SOUNDNESS BREACH in {arm_id} on {inst.identity.instance_id}")
                status = (
                    TerminalStatus.CERTIFIED.value
                    if certified
                    else (TerminalStatus.BUDGET_EXHAUSTED.value if sres.status == "TIMEOUT" else TerminalStatus.UNRESOLVED.value)
                )
                row = {
                    "instance_id": inst.identity.instance_id,
                    "spec_sha256": inst.identity.spec_sha256,
                    "family": inst.family,
                    "tier": inst.tier,
                    "satisfiable_label": inst.satisfiable_label,
                    "size_metric": inst.size_metric,
                    "budget_ms": budget_ms,
                    "arm_id": arm_id,
                    "arm_group": "A_conventional",
                    "model_id": "cpu_symbolic",
                    "status": status,
                    "certified": certified,
                    "time_to_first_valid_ms": sres.wall_ms if certified else None,
                    "total_wall_ms": sres.wall_ms,
                    "decode_wall_ms": max(0.0, sres.wall_ms - sres.verify_wall_ms),
                    "verify_wall_ms": sres.verify_wall_ms,
                    "proposals_attempted": max(1, sres.nodes) if inst.family == "lean_proofs" else 1,
                    "unique_proposals": max(1, sres.nodes) if inst.family == "lean_proofs" else 1,
                    "verifier_calls": max(1, sres.nodes) if inst.family == "lean_proofs" else (1 if certified else 0),
                    "dedup_reject_hits": 0,
                    "parse_failures": 0,
                    "unknown_verdicts": 0,
                    "tokens_generated": 0,
                    "loop_stages_executed": 0,
                    "clocks": {"t_rec": 0, "t_obs": 0, "t_ver": max(1, sres.nodes) if inst.family == "lean_proofs" else (1 if certified else 0)},
                    "baseline_was_certified": certified,
                    "certified_step_index": 0 if certified else None,
                    "peak_vram_mb": 0.0,
                    "solver_status": sres.status,
                    "solver_nodes": sres.nodes,
                    "solver_note": sres.note,
                }
                rows.append(row)
                fout.write(json.dumps(row) + "\n")
                fout.flush()

    elapsed_s = time.perf_counter() - t_start
    meta = {
        "lane": "conventional",
        "lean_warmup_ms": round(lean_warm_ms, 2),
        "n_rows": len(rows),
        "elapsed_s": round(elapsed_s, 2),
    }
    (RECEIPT_DIR / "phase_d_meta_conventional.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[conventional] done: {len(rows)} rows in {elapsed_s:.1f}s")
    return meta


def run_qwen_lane(cohort: list[tuple[CertInstance, float]]) -> dict[str, Any]:
    """Arms B, C, D, F (cascade), G (hybrid) live on Qwen3-0.6B BF16 RTX 3050."""
    t_start = time.perf_counter()
    lean_warm_ms = _warmup_lean()
    proposer = QwenRecurrentProposer(QWEN_DIR, device="cuda", dtype=torch.bfloat16)
    parity = proposer.qualify_parity(cohort[0][0])
    print(f"[qwen] loaded in {proposer.load_ms:.0f}ms | parity_passed={parity['passed']} max_diff={parity['prefill_k1_parity']['max_native_abs_diff']}")

    spec_win_k2 = RetrofitSpec(12, 15, stage_budget_k=2, granularity="window", integrator="euler", cache_semantics="kv_snapshot_restore")
    spec_lay_k2 = RetrofitSpec(12, 15, stage_budget_k=2, granularity="layer", integrator="euler", cache_semantics="kv_snapshot_restore")
    spec_anc_k2 = RetrofitSpec(12, 15, stage_budget_k=2, granularity="window", integrator="anchored_euler", anchor_beta=0.5, cache_semantics="kv_snapshot_restore")

    arms = [
        ("B_qwen_k1_single", "B_frozen_single", 1),
        ("C_qwen_k1_resample", "C_resampling", 6),
        ("D_qwen_loop_k2", "D_fixed_tf_recurrence", 6),
        ("F_qwen_cascade", "F_vg_cascade", 6),
        ("G_qwen_hybrid", "G_hybrid", 8),
    ]

    out_path = RECEIPT_DIR / "phase_d_qwen3_0p6b.jsonl"
    n_rows = 0
    max_vram_overall = 0.0

    with out_path.open("w", encoding="utf-8") as fout:
        for idx_i, (inst, budget_ms) in enumerate(cohort):
            input_ids = proposer.encode_prompt(inst)
            stop_json = inst.family != "lean_proofs"
            max_toks = 40 if (inst.family == "subset_sum" and inst.tier == "medium") else 30

            for arm_id, arm_group, max_props in arms:
                contract = _make_contract(arm_id, inst.family, budget_ms, max_props)
                ctrl = BoundedSearchController(contract)
                obs_list: list[dict[str, Any]] = []
                arm_peak_vram = [0.0]
                step0_seed = [None]

                def make_step_fn(aid: str):
                    def step_fn(ci: CertInstance, step: int, history: dict[str, Any], rem_ms: float) -> ProposalStepOutput:
                        deadline = time.perf_counter() + max(0.05, rem_ms / 1000.0)
                        seed = (hash((ci.identity.instance_id, aid, step)) & 0x7FFFFFFF)

                        if aid == "B_qwen_k1_single":
                            res = proposer.generate_native_k1(
                                input_ids, max_new_tokens=max_toks, temperature=0.0, seed=seed,
                                stop_on_json_close=stop_json, deadline_perf=deadline,
                            )
                            act_id, mech = "k1_greedy", "frozen_k1"
                        elif aid == "C_qwen_k1_resample":
                            temp = 0.0 if step == 0 else 0.85
                            res = proposer.generate_native_k1(
                                input_ids, max_new_tokens=max_toks, temperature=temp, top_p=0.95, seed=seed,
                                stop_on_json_close=stop_json, deadline_perf=deadline,
                            )
                            act_id = "k1_greedy" if step == 0 else f"k1_samp_s{step}"
                            mech = "frozen_k1_resample"
                        elif aid == "D_qwen_loop_k2":
                            temp = 0.0 if step == 0 else 0.85
                            res = proposer.generate_transactional(
                                input_ids, spec_win_k2, max_new_tokens=max_toks, temperature=temp, top_p=0.95, seed=seed,
                                stop_on_json_close=stop_json, deadline_perf=deadline,
                            )
                            act_id = "euler_win_k2_greedy" if step == 0 else f"euler_win_k2_s{step}"
                            mech = "tf_recurrence_k2"
                        elif aid == "F_qwen_cascade":
                            if step == 0:
                                res = proposer.generate_native_k1(
                                    input_ids, max_new_tokens=max_toks, temperature=0.0, seed=seed,
                                    stop_on_json_close=stop_json, deadline_perf=deadline,
                                )
                                act_id, mech = "cascade_s0_k1", "frozen_k1"
                            elif step == 1:
                                res = proposer.generate_transactional(
                                    input_ids, spec_win_k2, max_new_tokens=max_toks, temperature=0.0, seed=seed,
                                    stop_on_json_close=stop_json, deadline_perf=deadline,
                                )
                                act_id, mech = "cascade_s1_euler_win_k2", "tf_recurrence_k2"
                            elif step == 2:
                                res = proposer.generate_transactional(
                                    input_ids, spec_lay_k2, max_new_tokens=max_toks, temperature=0.6, top_p=0.95, seed=seed,
                                    stop_on_json_close=stop_json, deadline_perf=deadline,
                                )
                                act_id, mech = "cascade_s2_euler_lay_k2", "tf_recurrence_lay_k2"
                            elif step == 3:
                                res = proposer.generate_transactional(
                                    input_ids, spec_anc_k2, max_new_tokens=max_toks, temperature=0.7, top_p=0.95, seed=seed,
                                    stop_on_json_close=stop_json, deadline_perf=deadline,
                                )
                                act_id, mech = "cascade_s3_anch_win_k2", "tf_recurrence_anch_k2"
                            else:
                                res = proposer.generate_native_k1(
                                    input_ids, max_new_tokens=max_toks, temperature=0.9, top_p=0.95, seed=seed,
                                    stop_on_json_close=stop_json, deadline_perf=deadline,
                                )
                                act_id, mech = f"cascade_s{step}_k1_samp", "frozen_k1_resample"
                        else:  # G_qwen_hybrid
                            if step == 0:
                                res = proposer.generate_native_k1(
                                    input_ids, max_new_tokens=max_toks, temperature=0.0, seed=seed,
                                    stop_on_json_close=stop_json, deadline_perf=deadline,
                                )
                                act_id, mech = "hybrid_s0_k1", "frozen_k1"
                                from research.loop_utility_02.parsers import parse_inert_certificate
                                ok0, cand0, _ = parse_inert_certificate(ci.family, res["raw_text"])
                                step0_seed[0] = cand0 if ok0 else None
                            else:
                                rep_txt, rep_ms = hybrid_local_repair(
                                    ci, step0_seed[0], step_index=step, max_repair_ms=min(250.0, max(20.0, rem_ms * 0.5))
                                )
                                obs_list.append({"step": step, "action_id": f"hybrid_repair_s{step}", "repair_ms": round(rep_ms, 2)})
                                return ProposalStepOutput(
                                    action_id=f"hybrid_repair_s{step}",
                                    mechanism="hybrid_local_repair",
                                    raw_text=rep_txt,
                                    tokens_generated=0,
                                    loop_stages=0,
                                    coda_evals=0,
                                    decode_ms=rep_ms,
                                )

                        arm_peak_vram[0] = max(arm_peak_vram[0], float(res["peak_vram_mb"]))
                        obs_entry = {"step": step, "action_id": act_id, **res["obs_stats"], "kv_exact": res.get("kv_length_exact", True)}
                        obs_list.append(obs_entry)
                        return ProposalStepOutput(
                            action_id=act_id,
                            mechanism=mech,
                            raw_text=res["raw_text"],
                            tokens_generated=int(res["tokens_generated"]),
                            loop_stages=int(res["loop_stages"]),
                            coda_evals=1,
                            decode_ms=float(res["decode_ms"]),
                            peak_vram_mib=float(res["peak_vram_mb"]),
                        )
                    return step_fn

                rec = ctrl.run(inst, arm_id, make_step_fn(arm_id))
                max_vram_overall = max(max_vram_overall, arm_peak_vram[0])
                row = _receipt_to_row(inst, budget_ms, arm_id, arm_group, "Qwen3-0.6B-BF16", rec, obs_list, arm_peak_vram[0])
                fout.write(json.dumps(row) + "\n")
                fout.flush()
                n_rows += 1

            if (idx_i + 1) % 8 == 0 or (idx_i + 1) == len(cohort):
                print(f"[qwen] progress {idx_i + 1}/{len(cohort)} instances ({n_rows} rows, {time.perf_counter() - t_start:.1f}s)")

    proposer.close()
    elapsed_s = time.perf_counter() - t_start
    meta = {
        "lane": "qwen",
        "model": "Qwen3-0.6B-BF16",
        "load_ms": round(proposer.load_ms, 2),
        "lean_warmup_ms": round(lean_warm_ms, 2),
        "parity": parity,
        "provenance": proposer.provenance,
        "peak_vram_mb": round(max_vram_overall, 2),
        "n_rows": n_rows,
        "elapsed_s": round(elapsed_s, 2),
    }
    (RECEIPT_DIR / "phase_d_meta_qwen3_0p6b.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[qwen] COMPLETE: {n_rows} rows in {elapsed_s:.1f}s, peak_vram={max_vram_overall:.0f}MB")
    return meta


def run_basil_lane(cohort: list[tuple[CertInstance, float]], variant: str = "basil") -> dict[str, Any]:
    """Arms E (K=1,2,4 + K=4 resample) & F (native recurrent cascade) on Basil-1B or Basil-1B-TSD."""
    t_start = time.perf_counter()
    lean_warm_ms = _warmup_lean()
    ckpt_dir = BASIL_DIR if variant == "basil" else BASIL_TSD_DIR
    model_id = "Basil-1B-BF16" if variant == "basil" else "Basil-1B-TSD-BF16"
    pfx = "basil" if variant == "basil" else "basil_tsd"

    proposer = BasilRecurrentProposer(ckpt_dir, model_label=pfx, device="cuda")
    print(f"[{pfx}] loaded in {proposer.load_ms:.0f}ms | train_max_loops={proposer.train_max_loops}")

    arms = [
        (f"E_{pfx}_k1", "E_native_recurrence", 1),
        (f"E_{pfx}_k2", "E_native_recurrence", 1),
        (f"E_{pfx}_k4", "E_native_recurrence", 1),
        (f"E_{pfx}_k4_resample", "E_native_resample", 6),
        (f"F_{pfx}_cascade", "F_vg_native_cascade", 6),
    ]

    out_path = RECEIPT_DIR / f"phase_d_{pfx}.jsonl"
    n_rows = 0
    max_vram_overall = 0.0

    with out_path.open("w", encoding="utf-8") as fout:
        for idx_i, (inst, budget_ms) in enumerate(cohort):
            proposer.clear_prefix_cache()
            n_blocks = 1 if inst.family == "lean_proofs" else 2

            for arm_id, arm_group, max_props in arms:
                contract = _make_contract(arm_id, inst.family, budget_ms, max_props)
                ctrl = BoundedSearchController(contract)
                obs_list: list[dict[str, Any]] = []
                arm_peak_vram = [0.0]

                def make_step_fn(aid: str):
                    def step_fn(ci: CertInstance, step: int, history: dict[str, Any], rem_ms: float) -> ProposalStepOutput:
                        deadline = time.perf_counter() + max(0.05, rem_ms / 1000.0)
                        seed = (hash((ci.identity.instance_id, aid, step)) & 0x7FFFFFFF)

                        if aid.endswith("_k1"):
                            K, temp, act_id = 1, 0.0, f"{pfx}_k1_greedy"
                        elif aid.endswith("_k2"):
                            K, temp, act_id = 2, 0.0, f"{pfx}_k2_greedy"
                        elif aid.endswith("_k4"):
                            K, temp, act_id = 4, 0.0, f"{pfx}_k4_greedy"
                        elif aid.endswith("_k4_resample"):
                            K = 4
                            temp = 0.0 if step == 0 else 0.85
                            act_id = f"{pfx}_k4_s{step}"
                        else:  # cascade: K=1 -> K=2 -> K=4 -> stochastic K=4 resamples
                            if step == 0:
                                K, temp, act_id = 1, 0.0, f"{pfx}_cas_s0_k1"
                            elif step == 1:
                                K, temp, act_id = 2, 0.0, f"{pfx}_cas_s1_k2"
                            elif step == 2:
                                K, temp, act_id = 4, 0.0, f"{pfx}_cas_s2_k4"
                            else:
                                K, temp, act_id = 4, 0.85, f"{pfx}_cas_s{step}_k4_samp"

                        res = proposer.generate_block(
                            ci,
                            loops_k=K,
                            n_denoise_steps=12,
                            n_blocks=n_blocks,
                            temperature=temp,
                            top_p=0.95,
                            seed=seed,
                            deadline_perf=deadline,
                        )
                        arm_peak_vram[0] = max(arm_peak_vram[0], float(res["peak_vram_mb"]))
                        obs_list.append({
                            "step": step,
                            "action_id": act_id,
                            "loops_k": K,
                            "prefill_reused": res["prefill_reused"],
                            **res["obs_stats"],
                        })
                        return ProposalStepOutput(
                            action_id=act_id,
                            mechanism=f"native_basil_k{K}",
                            raw_text=res["raw_text"],
                            tokens_generated=int(res["tokens_generated"]),
                            loop_stages=int(res["loop_stages"]),
                            coda_evals=1,
                            decode_ms=float(res["decode_ms"]),
                            peak_vram_mib=float(res["peak_vram_mb"]),
                        )
                    return step_fn

                rec = ctrl.run(inst, arm_id, make_step_fn(arm_id))
                max_vram_overall = max(max_vram_overall, arm_peak_vram[0])
                row = _receipt_to_row(inst, budget_ms, arm_id, arm_group, model_id, rec, obs_list, arm_peak_vram[0])
                fout.write(json.dumps(row) + "\n")
                fout.flush()
                n_rows += 1

            if (idx_i + 1) % 8 == 0 or (idx_i + 1) == len(cohort):
                print(f"[{pfx}] progress {idx_i + 1}/{len(cohort)} instances ({n_rows} rows, {time.perf_counter() - t_start:.1f}s)")

    proposer.close()
    elapsed_s = time.perf_counter() - t_start
    meta = {
        "lane": pfx,
        "model": model_id,
        "ckpt_dir": str(ckpt_dir),
        "load_ms": round(proposer.load_ms, 2),
        "lean_warmup_ms": round(lean_warm_ms, 2),
        "train_max_loops": proposer.train_max_loops,
        "peak_vram_mb": round(max_vram_overall, 2),
        "n_rows": n_rows,
        "elapsed_s": round(elapsed_s, 2),
    }
    (RECEIPT_DIR / f"phase_d_meta_{pfx}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[{pfx}] COMPLETE: {n_rows} rows in {elapsed_s:.1f}s, peak_vram={max_vram_overall:.0f}MB")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lane", choices=("conventional", "qwen", "basil", "basil_tsd", "all"), default="all")
    args = parser.parse_args()

    RECEIPT_DIR.mkdir(parents=True, exist_ok=True)
    cohort = build_tournament_cohort()
    print(f"Built tournament cohort: {len(cohort)} fresh independent roots (seed={COHORT_SEED})")

    if args.lane in ("conventional", "all"):
        run_conventional_lane(cohort)
    if args.lane in ("qwen", "all"):
        run_qwen_lane(cohort)
    if args.lane in ("basil", "all"):
        run_basil_lane(cohort, "basil")
    if args.lane in ("basil_tsd", "all"):
        run_basil_lane(cohort, "basil_tsd")


if __name__ == "__main__":
    main()
