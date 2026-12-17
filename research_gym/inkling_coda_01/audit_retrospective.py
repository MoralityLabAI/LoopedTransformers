"""Retrospective audit & FSI-01/EvalMath bridge for pinned Inkling-2-Mini archive.

Replays and audits every real Inkling-2-Mini artifact in the pinned BPD archive
(18b225b28ee2f058ab0984e5384680b34538f0c7):
  1. 72-root Phase 1 development bank (incumbent, same-schedule logit, coda,
     singleton coda, BPD L5/L6 hybrids, SWL component-3 hybrid, zero-component
     50:50 edit-free blend, OOF visit curation, activation gate).
  2. 92-root historical readout tournament (23 frozen arms x 6 visits) and
     8-root native next-token continuation readout (23 arms x 6 visits).
  3. 8-root native Inkling-2-Mini 2304D writer/bank/message vectors (Pass 1->2->3
     phase rotation and CATLOOP matched-fiber/kernel bank geometry).
  4. 8-root GPU visit 17/29/41 query-deletion receipts and 2-root SWL01
     same-forward dose-calibrated donor intervention receipts.
  5. Emits paired FSI-01 JSONL + registrations and runs pinned EvalMath FSI-01.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

from gym import ARCHIVE, audit_archive, read_jsonl, require, summarize


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_mcnemar(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, j) for j in range(k + 1)) * (2.0 ** (-n))
    return min(1.0, 2.0 * tail)


def run_fsi_pair(evalmath_src: Path, fsi_script: Path, out_dir: Path, name: str,
                 exp_id: str, cases: list[dict], planned_comparisons: int = 1,
                 min_effect: str = "0.05") -> dict:
    cases_path = out_dir / f"{name}_cases.jsonl"
    reg_path = out_dir / f"{name}_registration.json"
    rep_path = out_dir / f"{name}_fsi.json"
    cases_path.write_text(
        "\n".join(json.dumps(c, sort_keys=True) for c in cases) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    reg = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "target_population": "retrospective exposed Inkling-2-Mini development roots",
        "evaluation_mode": "sampled",
        "alpha": "0.05",
        "minimum_effect": min_effect,
        "planned_comparisons": planned_comparisons,
        "hypothesis_preregistered": False,
        "sealed_readout": False,
        "clusters_independent": True,
        "exchangeable_pair_labels": True,
    }
    reg_path.write_text(json.dumps(reg, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    env = dict(**__import__("os").environ, PYTHONPATH=str(evalmath_src))
    proc = subprocess.run(
        [sys.executable, str(fsi_script), "--cases", str(cases_path),
         "--registration", str(reg_path), "--report", str(rep_path)],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    return {
        "fsi_report_file": rep_path.name,
        "verdict": rep["verdict"],
        "n_cases": rep["n_cases"],
        "n_clusters": rep["n_clusters"],
        "macro_effect": rep.get("cluster_macro_effect"),
        "primary_p_value": rep.get("p_unadjusted"),
        "adjusted_p_value": rep.get("p_bonferroni"),
        "bootstrap_95": rep.get("cluster_bootstrap_interval"),
        "hoeffding_bounds": rep.get("hoeffding_one_sided_effect_bounds"),
        "gate_reasons": rep.get("gate_reasons"),
        "stdout": proc.stdout.strip(),
    }


def analyze_72root(bpd_out: Path, fsi_dir: Path, evalmath_src: Path, fsi_script: Path) -> dict:
    ablation_path = bpd_out / "swl-hybrid/ablation/paired.jsonl"
    ablation_rows = read_jsonl(ablation_path)
    ablation_audit = audit_archive(ablation_rows)
    ablation_audit["source_sha256"] = sha256_file(ablation_path)

    live_paired_path = bpd_out / "readouts/development/paired.jsonl"
    live_rows = read_jsonl(live_paired_path)
    live_counts = {"A_incumbent": 0, "B_coda": 0, "C_same_sched_logit": 0}
    b_vs_a_cases = []
    b_vs_c_cases = []
    for r in live_rows:
        sa = int(r["A"] in (1, True, "pass"))
        sb = int(r["B"] in (1, True, "pass"))
        sc = int(r["C"] in (1, True, "pass"))
        live_counts["A_incumbent"] += sa
        live_counts["B_coda"] += sb
        live_counts["C_same_sched_logit"] += sc
        rid = r.get("root_id", r["id"])
        b_vs_a_cases.append({"case_id": r["id"], "root_id": rid, "candidate_correct": sb, "control_correct": sa})
        b_vs_c_cases.append({"case_id": r["id"], "root_id": rid, "candidate_correct": sb, "control_correct": sc})

    hyb_vs_zero_cases = [
        {"case_id": r["id"], "root_id": r["id"],
         "candidate_correct": int(r["statuses"]["hybrid"] == "pass"),
         "control_correct": int(r["statuses"]["ablation"] == "pass")}
        for r in ablation_rows
    ]
    zero_vs_coda_cases = [
        {"case_id": r["id"], "root_id": r["id"],
         "candidate_correct": int(r["statuses"]["ablation"] == "pass"),
         "control_correct": int(r["statuses"]["reference"] == "pass")}
        for r in ablation_rows
    ]

    public_grade = json.loads((bpd_out / "swl01/contest/public-score-breakdown.json").read_text(encoding="utf-8"))
    return {
        "public_phase1_leaderboard": public_grade,
        "ablation_72root": ablation_audit,
        "live_72root_counts": live_counts,
        "live_72root_sha256": sha256_file(live_paired_path),
        "fsi_contrasts": {
            "hybrid_vs_zero_component_72": run_fsi_pair(
                evalmath_src, fsi_script, fsi_dir, "archive72_hybrid_vs_zero",
                "INK-CODA-01-ARCH72-HYB-VS-ZERO", hyb_vs_zero_cases, planned_comparisons=4),
            "zero_component_vs_coda_72": run_fsi_pair(
                evalmath_src, fsi_script, fsi_dir, "archive72_zero_vs_coda",
                "INK-CODA-01-ARCH72-ZERO-VS-CODA", zero_vs_coda_cases, planned_comparisons=4),
            "coda_vs_incumbent_72": run_fsi_pair(
                evalmath_src, fsi_script, fsi_dir, "archive72_coda_vs_incumbent",
                "INK-CODA-01-ARCH72-CODA-VS-INC", b_vs_a_cases, planned_comparisons=4),
            "coda_vs_same_schedule_logit_72": run_fsi_pair(
                evalmath_src, fsi_script, fsi_dir, "archive72_coda_vs_sched_logit",
                "INK-CODA-01-ARCH72-CODA-VS-LOGIT", b_vs_c_cases, planned_comparisons=4),
        },
    }


def analyze_92root_and_8root(bpd_out: Path, fsi_dir: Path, evalmath_src: Path, fsi_script: Path) -> dict:
    hist_path = bpd_out / "tournament/ram/historical-development-token.jsonl"
    cur_path = bpd_out / "tournament/ram/current-native-dev-token.jsonl"
    hist_rows = read_jsonl(hist_path)
    cur_rows = read_jsonl(cur_path)

    key_arms = [
        "ladder/native_L0", "ladder/prior", "ladder/L2", "ladder/L3",
        "ladder/bpd.L4", "ladder/bpd.L5", "ladder/bpd.L6",
        "ladder/svd.L4", "ladder/svd.L5", "ladder/svd.L6",
        "ladder/random.L4", "ladder/random.L5", "ladder/random.L6",
        "ladder/permuted.L5", "acquisition/bpd-1", "acquisition/random-1",
    ]
    visits = sorted({r["visit"] for r in hist_rows})

    per_arm = {}
    root_mrr = defaultdict(lambda: defaultdict(list))
    root_top10 = defaultdict(lambda: defaultdict(list))
    for r in hist_rows:
        for arm in key_arms:
            rk = r["arms"][arm]["rank"]
            root_mrr[arm][r["root"]].append(1.0 / rk if rk else 0.0)
            root_top10[arm][r["root"]].append(int(bool(rk and rk <= 10)))

    for arm in key_arms:
        by_v = defaultdict(list)
        top10_rows = 0
        top1_rows = 0
        for r in hist_rows:
            rk = r["arms"][arm]["rank"]
            by_v[r["visit"]].append(1.0 / rk if rk else 0.0)
            if rk and rk <= 10:
                top10_rows += 1
            if r["arms"][arm]["top1_is_target"]:
                top1_rows += 1
        top10_roots = sum(int(any(vs)) for vs in root_top10[arm].values())
        per_arm[arm] = {
            "root_macro_mrr": float(np.mean([np.mean(vs) for vs in root_mrr[arm].values()])),
            "by_visit_mrr": {str(v): float(np.mean(by_v[v])) for v in visits},
            "top10_rows": top10_rows,
            "total_rows": len(hist_rows),
            "top10_roots": top10_roots,
            "total_roots": len(root_top10[arm]),
            "top1_rows": top1_rows,
        }

    # Native next-token 8-root summary
    cur_summary = {}
    for arm in key_arms:
        c_rows = [r["arms"][arm] for r in cur_rows]
        t10_rows = sum(int(bool(x["rank"] and x["rank"] <= 10)) for x in c_rows)
        t10_roots = len({r["root"] for r in cur_rows if r["arms"][arm]["rank"] and r["arms"][arm]["rank"] <= 10})
        cur_summary[arm] = {
            "top10_rows": t10_rows,
            "total_rows": len(cur_rows),
            "top10_roots": t10_roots,
            "total_roots": len({r["root"] for r in cur_rows}),
            "root_macro_mrr": float(np.mean([1.0 / x["rank"] if x["rank"] else 0.0 for x in c_rows])),
        }

    roots = sorted(root_mrr["ladder/L2"].keys())
    contrasts = {}
    fsi_contrasts = {}
    pairs = [
        ("L2_vs_bpd_L6", "ladder/L2", "ladder/bpd.L6"),
        ("L2_vs_random_L5", "ladder/L2", "ladder/random.L5"),
        ("bpd_L6_vs_svd_L6", "ladder/bpd.L6", "ladder/svd.L6"),
        ("bpd_L5_vs_svd_L5", "ladder/bpd.L5", "ladder/svd.L5"),
        ("bpd_L5_vs_random_L5", "ladder/bpd.L5", "ladder/random.L5"),
        ("bpd_L5_vs_permuted_L5", "ladder/bpd.L5", "ladder/permuted.L5"),
        ("bpd_L4_vs_random_L4", "ladder/bpd.L4", "ladder/random.L4"),
        ("bpd_L6_vs_native_L0", "ladder/bpd.L6", "ladder/native_L0"),
        ("acq_bpd1_vs_random1", "acquisition/bpd-1", "acquisition/random-1"),
    ]
    for slug, a, b in pairs:
        dmrr = [float(np.mean(root_mrr[a][r]) - np.mean(root_mrr[b][r])) for r in roots]
        ba = [int(any(root_top10[a][r])) for r in roots]
        bb = [int(any(root_top10[b][r])) for r in roots]
        bw = sum(x > y for x, y in zip(ba, bb))
        bl = sum(x < y for x, y in zip(ba, bb))
        contrasts[slug] = {
            "arm_a": a,
            "arm_b": b,
            "mrr_diff": summarize(dmrr),
            "any_visit_top10_a": sum(ba),
            "any_visit_top10_b": sum(bb),
            "any_visit_top10_wins": bw,
            "any_visit_top10_losses": bl,
            "any_visit_top10_mcnemar_p": exact_mcnemar(bw, bl),
        }
        cases = [
            {"case_id": r, "root_id": r, "candidate_correct": x, "control_correct": y}
            for r, x, y in zip(roots, ba, bb)
        ]
        fsi_contrasts[slug] = run_fsi_pair(
            evalmath_src, fsi_script, fsi_dir, f"hist92_{slug}",
            f"INK-CODA-01-HIST92-{slug.upper()}", cases, planned_comparisons=len(pairs))

    return {
        "historical_92_sha256": sha256_file(hist_path),
        "current_native_8_sha256": sha256_file(cur_path),
        "historical_92_arms": per_arm,
        "current_native_8_arms": cur_summary,
        "historical_92_contrasts": contrasts,
        "historical_92_fsi": fsi_contrasts,
    }


def analyze_native_vectors_and_gpu(bpd_out: Path) -> dict:
    # 1. Real 2304D Inkling-2-Mini vectors: Pass 1->2->3 rotation & CATLOOP query-kernel fraction
    vec_rows = []
    for p in sorted((bpd_out / "native").glob("vectors_*.npz")):
        with np.load(p) as z:
            w = z["writer_last_token"].astype(np.float64)  # (3, 2304)
            p2_b2 = z["pass2_bank2"][0].astype(np.float64)
            p2_b3 = z["pass2_bank3"][0].astype(np.float64)
            p2_q = z["pass2_query"].astype(np.float64)  # (4, 2304) Q,K,V,MoE
            p3_b2 = z["pass3_bank2"][0].astype(np.float64)
            p3_b3 = z["pass3_bank3"][0].astype(np.float64)
            p3_q = z["pass3_query"].astype(np.float64)

            def cos(u, v):
                return float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-12))

            def kernel_frac(vec, Q):
                # Orthonormal basis of the 4D query reader span row(Q)
                orth, _ = np.linalg.qr(Q.T)
                proj = orth @ (orth.T @ vec)
                e_obs = float(np.dot(proj, proj))
                e_tot = float(np.dot(vec, vec)) + 1e-12
                return {"observable_query_span_energy_frac": e_obs / e_tot,
                        "kernel_fiber_energy_frac": 1.0 - (e_obs / e_tot)}

            # Difference between pass3 writer and pass2 writer: how much lies in pass3 query span?
            dw23 = w[2] - w[1]
            dw12 = w[1] - w[0]
            lp = z["reference_logprobs"].astype(np.float64)
            vec_rows.append({
                "root": p.stem.replace("vectors_", ""),
                "sha256": sha256_file(p),
                "cos_w1_w2": cos(w[0], w[1]),
                "cos_w2_w3": cos(w[1], w[2]),
                "cos_w1_w3": cos(w[0], w[2]),
                "angle_w1_w2_deg": float(math.degrees(math.acos(max(-1.0, min(1.0, cos(w[0], w[1])))))),
                "angle_w2_w3_deg": float(math.degrees(math.acos(max(-1.0, min(1.0, cos(w[1], w[2])))))),
                "writer_norms": [float(np.linalg.norm(w[i])) for i in range(3)],
                "bank3_over_bank2_norm_p2": float(np.linalg.norm(p2_b3) / (np.linalg.norm(p2_b2) + 1e-12)),
                "bank3_over_bank2_norm_p3": float(np.linalg.norm(p3_b3) / (np.linalg.norm(p3_b2) + 1e-12)),
                "pass2_bank3_query_decomp": kernel_frac(p2_b3, p2_q),
                "pass3_bank3_query_decomp": kernel_frac(p3_b3, p3_q),
                "dw12_norm": float(np.linalg.norm(dw12)),
                "dw23_norm": float(np.linalg.norm(dw23)),
                "clean_ref_logp": float(lp[0]),
                "max_abs_ref_logp_shift": float(np.max(np.abs(lp - lp[0]))),
            })

    # 2. GPU visit 17/29/41 query-deletion receipts
    gpu_visits = {}
    for v in (17, 29, 41):
        spath = bpd_out / f"tournament/gpu/native-visit{v}-summary.json"
        if spath.exists():
            gpu_visits[str(v)] = {
                "sha256": sha256_file(spath),
                "summary": json.loads(spath.read_text(encoding="utf-8")),
            }
    early_late = read_jsonl(bpd_out / "tournament/gpu/native-early-late-paired.jsonl")
    swl_repair = json.loads((bpd_out / "swl01/contest/swl-dose-repair.json").read_text(encoding="utf-8"))

    return {
        "n_native_vector_roots": len(vec_rows),
        "pass_rotation_summary": {
            "mean_cos_w1_w2": float(np.mean([r["cos_w1_w2"] for r in vec_rows])),
            "std_cos_w1_w2": float(np.std([r["cos_w1_w2"] for r in vec_rows])),
            "mean_angle_w1_w2_deg": float(np.mean([r["angle_w1_w2_deg"] for r in vec_rows])),
            "mean_cos_w2_w3": float(np.mean([r["cos_w2_w3"] for r in vec_rows])),
            "std_cos_w2_w3": float(np.std([r["cos_w2_w3"] for r in vec_rows])),
            "mean_angle_w2_w3_deg": float(np.mean([r["angle_w2_w3_deg"] for r in vec_rows])),
            "mean_pass2_bank3_kernel_frac": float(np.mean([r["pass2_bank3_query_decomp"]["kernel_fiber_energy_frac"] for r in vec_rows])),
            "mean_pass3_bank3_kernel_frac": float(np.mean([r["pass3_bank3_query_decomp"]["kernel_fiber_energy_frac"] for r in vec_rows])),
        },
        "per_root_vectors": vec_rows,
        "gpu_visit_summaries": gpu_visits,
        "gpu_early_late_rows": len(early_late),
        "swl01_dose_repair": swl_repair,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True, help="Detached BPD checkout at 18b225b2")
    p.add_argument("--evalmath", type=Path, required=True, help="Pinned EvalMath checkout at 814bc8f")
    p.add_argument("--fsi-bridge", type=Path, required=True, help="Path to evalmath_fsi_gate.py")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    sha = subprocess.check_output(["git", "-C", str(args.archive), "rev-parse", "HEAD"], text=True).strip()
    require(sha == ARCHIVE, f"archive commit mismatch: {sha} != {ARCHIVE}")
    bpd_out = args.archive / "LoopedLensChallenge/outputs"
    args.out.mkdir(parents=True, exist_ok=True)
    fsi_dir = args.out / "fsi"
    fsi_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "schema_version": 1,
        "scope": "retrospective statistical & mechanistic audit of pinned real Inkling-2-Mini archive (BPD 18b225b2); zero fabricated NDIF data",
        "evidence_class": "retrospective_archived_inkling_measurements",
        "archive_commit": sha,
        "phase1_72root": analyze_72root(bpd_out, fsi_dir, args.evalmath / "src", args.fsi_bridge),
        "tournament_92root_and_8root": analyze_92root_and_8root(bpd_out, fsi_dir, args.evalmath / "src", args.fsi_bridge),
        "native_vectors_and_gpu_interventions": analyze_native_vectors_and_gpu(bpd_out),
        "public_competitor_inventory": {
            "scope": "documented public repositories only; no methods inferred from rank",
            "verified_public_entries": [
                {
                    "repo": "arihantbansal/looped-lens-challenge",
                    "rank": "2nd overall (0.8058 final across 184 ranked teams; 1st on held-out Dataset F at 0.5400)",
                    "license": "MIT",
                    "method": "Run-On Lens: RMS-normalized bias-free rank-32 residual update at a single visit (9 visits: 26,27,28,29,33,34,35,37,38), then executing Inkling's remaining layers including native coda in an isolated trace.",
                    "relevance_to_coda_hypothesis": "Directly reports static linear readouts (logit, tuned, ridge, gated translators) plateaued at 48-56% and 0% cross-family multi-hop, whereas propagating an edit through the remaining model + native coda reached 80.58%."
                },
                {
                    "repo": "albertlieyingadrian/steerlab (experiments/looped-lens)",
                    "rank": "research lab comparison (not yet submitted)",
                    "license": "MIT",
                    "method": "Compared act_in vs mlp_in (post_attention_layernorm.input, the depth-attention mix of completed blocks + active block + gated previous-pass message) with tuned/future/concept low-rank translators across 867 two-step questions; future_mlp_in beat starter by +4.8 pp in 8/8 CV folds.",
                    "relevance_to_coda_hypothesis": "Shows reading the pre-layer single state (act_in) misses the depth-attention block-bank mix that Inkling actually feeds into its MoE and coda."
                },
                {
                    "repo": "vedantpalit/looped-transformer-j-lens",
                    "rank": "independent interpretability study",
                    "license": "MIT",
                    "method": "Per-pass Jacobian lens J = E[dh_final/dh] across all 48 visits and Q/K/V/MLP message channels plus exit lenses for passes 1 and 2.",
                    "relevance_to_coda_hypothesis": "Independently reports that pass 1/2/3 linear readout maps are nearly unrelated because downstream computation differs across passes, matching our 76-degree pass-2->pass-3 writer rotation measurement."
                }
            ],
            "unverified_or_inaccessible_sources": [
                {
                    "name": "Saw's recinterp",
                    "status": "no public repository or documented source located across GitHub, HuggingFace, or web search; MoralityLabAI CATLOOP (LoopedTransformers PR #456, BPD PR #229) and BPD readouts integrated instead."
                },
                {
                    "name": "Phase 1 #1 Arnav Raj (0.9700 public) and other closed/unlinked leaderboard teams",
                    "status": "public leaderboard scores observable, but no verified public source code or method documentation located; methods deliberately not inferred from rank."
                }
            ]
        },
        "confirmation_authorized": False,
    }
    out_file = args.out / "retrospective_audit.json"
    out_file.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {out_file}", flush=True)
    rot = result["native_vectors_and_gpu_interventions"]["pass_rotation_summary"]
    print("Pass rotation:", json.dumps(rot, indent=2))
    print("72-root FSI verdicts:", {k: (v["verdict"], v["macro_effect"], v["adjusted_p_value"]) for k, v in result["phase1_72root"]["fsi_contrasts"].items()})
    print("92-root FSI verdicts:", {k: (v["verdict"], v["macro_effect"], v["adjusted_p_value"]) for k, v in result["tournament_92root_and_8root"]["historical_92_fsi"].items()})


if __name__ == "__main__":
    main()
