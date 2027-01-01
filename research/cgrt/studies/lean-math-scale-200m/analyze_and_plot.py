"""Analyze Track B scaling ladder results, compute paired theorem-level bootstrap
95% CIs across soak03 (105 thms) and mathcan_v435 (112 thms), scrub local paths,
and generate publication-grade scaling-law & OOD generalization plots.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA_ROOT = Path(r"D:\lean_math_scale_01")
STUDY_DIR = Path(__file__).resolve().parent


def scrub(obj: Any) -> Any:
    if isinstance(obj, str):
        s = re.sub(r"[A-Za-z]:\\Users\\[^\\]+\\", "<USER>/", obj)
        s = re.sub(r"[A-Za-z]:/Users/[^/]+/", "<USER>/", s)
        s = re.sub(r"D:\\lean_math_scale_01\\", "<RUN_ROOT>/", s)
        s = re.sub(r"D:\\lean_cgrt_soak03\\", "<SOAK03_ROOT>/", s)
        s = re.sub(r"D:/lean_math_scale_01/", "<RUN_ROOT>/", s)
        s = re.sub(r"D:/lean_cgrt_soak03/", "<SOAK03_ROOT>/", s)
        return s
    if isinstance(obj, list):
        return [scrub(x) for x in obj]
    if isinstance(obj, dict):
        return {k: scrub(v) for k, v in obj.items()}
    return obj


def paired_boot(a: dict[str, float], b: dict[str, float], n_boot: int = 2000, seed: int = 0) -> dict[str, Any]:
    keys = sorted(set(a) & set(b))
    if not keys:
        return {"n": 0, "diff": 0.0, "ci95": [0.0, 0.0]}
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


def vec(res_block: dict[str, Any], cohort_filter: str | None = None) -> dict[str, float]:
    out = {}
    for r in res_block.get("per_theorem", []):
        if cohort_filter and r.get("cohort") != cohort_filter:
            continue
        out[r["thm"]] = 1.0 if r.get("verified_solved") else 0.0
    return out


def main() -> None:
    auto_path = DATA_ROOT / "evals" / "auto_baselines.json"
    auto = json.loads(auto_path.read_text(encoding="utf-8")) if auto_path.exists() else {}
    corpus_manifest = json.loads((DATA_ROOT / "data" / "corpus_v1" / "corpus_manifest.json").read_text(encoding="utf-8"))
    mc_suite = json.loads((DATA_ROOT / "data" / "mathcan_v435_eval_120.json").read_text(encoding="utf-8"))

    order = ["1m_flat", "1m_loop2", "10m_flat", "10m_loop2", "10m_loop4", "50m_flat", "50m_loop2", "200m_flat", "200m_loop2"]
    runs: list[dict[str, Any]] = []
    evals: dict[str, dict[str, Any]] = {}
    for name in order:
        ep = DATA_ROOT / "evals" / f"{name}.json"
        sp = DATA_ROOT / "runs" / name / "summary.json"
        if not ep.exists() or not sp.exists():
            continue
        sm = json.loads(sp.read_text(encoding="utf-8"))
        ev = json.loads(ep.read_text(encoding="utf-8"))
        evals[name] = ev
        bpb = ev.get("bpb", {})
        s03 = ev.get("soak03_model", {})
        s03_pa = ev.get("soak03_model_plus_auto", {})
        mc = ev.get("mathcan_v435_model", {})
        mc_pa = ev.get("mathcan_v435_model_plus_auto", {})
        runs.append({
            "name": name,
            "preset": sm["preset"],
            "n_params": sm["n_params"],
            "eff_layers": sm["eff_layers"],
            "is_looped": sm["cfg"]["n_loops"] > 1,
            "n_loops": sm["cfg"]["n_loops"],
            "distinct_corpus_tokens": sm["distinct_corpus_tokens"],
            "seen_tokens": sm["seen_tokens"],
            "eq_epochs": sm["eq_epochs"],
            "steps_done": sm["steps_done"],
            "total_steps": sm["total_steps"],
            "stop_reason": sm["stop_reason"],
            "wall_s": sm["wall_s"],
            "mean_tok_per_s": sm["mean_tok_per_s"],
            "peak_vram_mb": sm["peak_vram_mb"],
            "best_ckpt_mb": sm["best_ckpt_mb"],
            "bpb": {k: v["bpb"] for k, v in bpb.items()},
            "soak03_model": {
                "all": s03.get("n_verified_solved", 0),
                "total": s03.get("n_total", 105),
                "unseen": s03.get("by_cohort", {}).get("unseen_family", {}).get("solved", 0),
                "bpd_nc09": s03.get("by_cohort", {}).get("seen_repo_new_file", {}).get("solved", 0),
                "mean_calls": s03.get("mean_lean_calls", 0),
                "top_patterns": s03.get("top_tactic_patterns", [])[:6],
                "mismatches": s03.get("internal_vs_standalone_mismatches", 0),
                "bad_axioms": s03.get("non_standard_axioms_count", 0),
            },
            "soak03_plus_auto": {
                "all": s03_pa.get("n_verified_solved", 0),
                "unseen": s03_pa.get("by_cohort", {}).get("unseen_family", {}).get("solved", 0),
                "mean_calls": s03_pa.get("mean_lean_calls", 0),
            },
            "mathcan_model": {
                "all": mc.get("n_verified_solved", 0),
                "total": mc.get("n_total", 112),
                "by_family": mc.get("by_family", {}),
                "mean_calls": mc.get("mean_lean_calls", 0),
                "top_patterns": mc.get("top_tactic_patterns", [])[:6],
                "mismatches": mc.get("internal_vs_standalone_mismatches", 0),
                "bad_axioms": mc.get("non_standard_axioms_count", 0),
            },
            "mathcan_plus_auto": {
                "all": mc_pa.get("n_verified_solved", 0),
                "by_family": mc_pa.get("by_family", {}),
                "mean_calls": mc_pa.get("mean_lean_calls", 0),
            },
            "whole_proof_soak03_p4": ev.get("whole_proof_soak03_p4", {}).get("n_verified_solved"),
            "whole_proof_mathcan_p4": ev.get("whole_proof_mathcan_p4", {}).get("n_verified_solved"),
        })

    # Paired bootstrap CIs
    cis: dict[str, Any] = {}
    if auto and runs:
        auto_s03 = vec(auto["soak03"]["auto"])
        auto_s03_u = vec(auto["soak03"]["auto"], "unseen_family")
        auto_mc = vec(auto["mathcan_v435"]["auto"])
        for r in runs:
            nm = r["name"]
            ev = evals[nm]
            cis[f"{nm}_vs_auto_soak03_all"] = paired_boot(vec(ev["soak03_model"]), auto_s03)
            cis[f"{nm}_vs_auto_soak03_unseen"] = paired_boot(vec(ev["soak03_model"], "unseen_family"), auto_s03_u)
            cis[f"{nm}_vs_auto_mathcan"] = paired_boot(vec(ev["mathcan_v435_model"]), auto_mc)
            cis[f"{nm}+auto_vs_auto_soak03"] = paired_boot(vec(ev["soak03_model_plus_auto"]), auto_s03)
            cis[f"{nm}+auto_vs_auto_mathcan"] = paired_boot(vec(ev["mathcan_v435_model_plus_auto"]), auto_mc)
        # Flat vs Looped matched-param pairs
        for a, b in [("1m_loop2", "1m_flat"), ("10m_loop2", "10m_flat"), ("10m_loop4", "10m_flat"), ("50m_loop2", "50m_flat")]:
            if a in evals and b in evals:
                cis[f"{a}_vs_{b}_soak03_unseen"] = paired_boot(vec(evals[a]["soak03_model"], "unseen_family"), vec(evals[b]["soak03_model"], "unseen_family"))
                cis[f"{a}_vs_{b}_mathcan"] = paired_boot(vec(evals[a]["mathcan_v435_model"]), vec(evals[b]["mathcan_v435_model"]))
        # Scale comparisons
        flat_names = [r["name"] for r in runs if not r["is_looped"]]
        if len(flat_names) >= 2:
            lo, hi = flat_names[0], flat_names[-1]
            cis[f"{hi}_vs_{lo}_soak03_unseen"] = paired_boot(vec(evals[hi]["soak03_model"], "unseen_family"), vec(evals[lo]["soak03_model"], "unseen_family"))
            cis[f"{hi}_vs_{lo}_mathcan"] = paired_boot(vec(evals[hi]["mathcan_v435_model"]), vec(evals[lo]["mathcan_v435_model"]))

    summary = {
        "schema": "lean_math_scale_01.results_summary.v1",
        "corpus": {
            "train_docs": corpus_manifest["train_docs"],
            "train_tokens": corpus_manifest["train_tokens"],
            "train_utf8_bytes": corpus_manifest["train_utf8_bytes"],
            "bytes_per_token": corpus_manifest["bytes_per_token"],
            "vocab_size": corpus_manifest["vocab_size"],
            "decontam_dropped_total": corpus_manifest["decontam_dropped_total"],
            "sources": corpus_manifest["sources"],
        },
        "mathcan_v435_suite": {
            "total_selected": mc_suite["total_selected"],
            "selected_by_subset": mc_suite["selected_by_subset"],
            "total_available_genuine": mc_suite["total_available_genuine"],
        },
        "baselines": {
            "soak03_auto": {k: auto["soak03"]["auto"][k] for k in ("n_verified_solved", "n_total", "by_cohort", "by_family", "mean_lean_calls", "wall_s", "top_tactic_patterns")} if auto else {},
            "soak03_strong_auto": {k: auto["soak03"]["strong_auto"][k] for k in ("n_verified_solved", "n_total", "by_cohort", "by_family", "mean_lean_calls", "wall_s", "top_tactic_patterns")} if auto else {},
            "mathcan_auto": {k: auto["mathcan_v435"]["auto"][k] for k in ("n_verified_solved", "n_total", "by_family", "mean_lean_calls", "wall_s", "top_tactic_patterns")} if auto else {},
            "mathcan_strong_auto": {k: auto["mathcan_v435"]["strong_auto"][k] for k in ("n_verified_solved", "n_total", "by_family", "mean_lean_calls", "wall_s", "top_tactic_patterns")} if auto else {},
        },
        "pr516_reference": {
            "auto_all": "53/105", "auto_unseen": "36/88",
            "tlm_102k_bpb": 3.2307, "tlm_102k_all": "38.7/105", "tlm_102k_unseen": "24.3/88",
            "tlm_1m_bpb": 2.6677, "tlm_1m_all": "37/105", "tlm_1m_unseen": "20/88",
        },
        "runs": runs,
        "paired_bootstrap_ci95": cis,
    }
    (STUDY_DIR / "results_summary.json").write_text(json.dumps(scrub(summary), indent=2), encoding="utf-8")

    # Scaling plot (3 panels: BPB scaling, soak03 OOD solve rate, mathcan v4.35 OOD solve rate)
    if runs:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=160)
        flat = [r for r in runs if not r["is_looped"]]
        loop = [r for r in runs if r["is_looped"]]

        # Panel 1: bits per byte vs params
        ax = axes[0]
        for key, lbl, col in [
            ("in_dist_proof", "ID proof", "#1f77b4"),
            ("in_dist_tactic", "ID tactic", "#2ca02c"),
            ("ood_soak03_tlm_val", "OOD soak03-val", "#d62728"),
            ("ood_twingold_fqt", "OOD TwinGoldFqt", "#9467bd"),
            ("ood_mathcan_v435", "OOD MathCan/GLN", "#ff7f0e"),
        ]:
            xs = [r["n_params"] for r in flat if key in r["bpb"]]
            ys = [r["bpb"][key] for r in flat if key in r["bpb"]]
            if xs:
                ax.plot(xs, ys, "-o", label=lbl, color=col, linewidth=1.8, markersize=5)
            xl = [r["n_params"] for r in loop if key in r["bpb"]]
            yl = [r["bpb"][key] for r in loop if key in r["bpb"]]
            if xl:
                ax.scatter(xl, yl, marker="D", color=col, s=36, alpha=0.85, zorder=5)
        ax.axhline(2.668, color="#d62728", linestyle=":", linewidth=1.0, alpha=0.6, label="PR#516 1M ID (2.67)")
        ax.set_xscale("log")
        ax.set_xlabel("Parameters (log scale)")
        ax.set_ylabel("Bits per UTF-8 byte (bpb)")
        ax.set_title("Compression Scaling (flat=line, loop=diamond)")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7, loc="upper right")

        # Panel 2: soak03 unseen_family (N=88)
        ax = axes[1]
        if flat:
            ax.plot([r["n_params"] for r in flat], [100 * r["soak03_model"]["unseen"] / 88 for r in flat], "-o", label="flat (model)", color="#1f77b4", lw=2)
            ax.plot([r["n_params"] for r in flat], [100 * r["soak03_plus_auto"]["unseen"] / 88 for r in flat], "--s", label="flat (+auto)", color="#1f77b4", alpha=0.65)
        if loop:
            ax.scatter([r["n_params"] for r in loop], [100 * r["soak03_model"]["unseen"] / 88 for r in loop], marker="D", s=55, color="#ff7f0e", label="looped (model)", zorder=5)
        if auto:
            au = 100 * auto["soak03"]["auto"]["by_cohort"]["unseen_family"]["solved"] / 88
            ax.axhline(au, color="black", linestyle="--", lw=1.2, label=f"auto ({au:.1f}%)")
        ax.set_xscale("log")
        ax.set_xlabel("Parameters (log scale)")
        ax.set_ylabel("Verified Solve Rate (%)")
        ax.set_title("OOD soak03 unseen_family (N=88, b=64)")
        ax.set_ylim(0, 65)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.5)

        # Panel 3: MathCan/GLN/Shtukas v4.35.0 (N=112)
        ax = axes[2]
        tot_mc = mc_suite["total_selected"]
        if flat:
            ax.plot([r["n_params"] for r in flat], [100 * r["mathcan_model"]["all"] / tot_mc for r in flat], "-o", label="flat (model)", color="#2ca02c", lw=2)
            ax.plot([r["n_params"] for r in flat], [100 * r["mathcan_plus_auto"]["all"] / tot_mc for r in flat], "--s", label="flat (+auto)", color="#2ca02c", alpha=0.65)
        if loop:
            ax.scatter([r["n_params"] for r in loop], [100 * r["mathcan_model"]["all"] / tot_mc for r in loop], marker="D", s=55, color="#d62728", label="looped (model)", zorder=5)
        if auto:
            amc = 100 * auto["mathcan_v435"]["auto"]["n_verified_solved"] / tot_mc
            ax.axhline(amc, color="black", linestyle="--", lw=1.2, label=f"auto ({amc:.1f}%)")
        ax.set_xscale("log")
        ax.set_xlabel("Parameters (log scale)")
        ax.set_ylabel("Verified Solve Rate (%)")
        ax.set_title(f"OOD MathCan/GLN/Shtukas v4.35 (N={tot_mc})")
        ax.set_ylim(0, 65)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7.5)

        fig.tight_layout()
        fig.savefig(STUDY_DIR / "scaling_ladder.png", dpi=160)
        plt.close(fig)
        print("Wrote scaling_ladder.png and results_summary.json")


if __name__ == "__main__":
    main()
