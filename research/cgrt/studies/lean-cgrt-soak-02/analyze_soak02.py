"""Aggregate all LEAN-CGRT-SOAK-02 receipts and compute theorem-clustered bootstrap CIs.

Produces a scrubbed, self-contained `results_summary.json` (zero local user paths,
zero tokens) suitable for committing alongside `RESULTS.md` in the study PR.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def _scrub(obj: Any) -> Any:
    """Replace local drive/user prefixes with canonical symbolic placeholders."""
    if isinstance(obj, str):
        s = re.sub(r"[A-Za-z]:\\Users\\[^\\]+\\", "<USER>/", obj)
        s = re.sub(r"[A-Za-z]:\\lean_cgrt_soak02\\", "<WORK_ROOT>/", s)
        s = s.replace("\\", "/")
        return s
    if isinstance(obj, dict):
        return {k: _scrub(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub(v) for v in obj]
    return obj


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
        "n_theorems": len(keys),
        "mean_a": round(float(va.mean()), 4),
        "mean_b": round(float(vb.mean()), 4),
        "diff": round(float(diff.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
    }


def _row_solved_map(run: dict[str, Any], budget_key: str) -> dict[str, float]:
    """Map tid -> 1.0 if solved & certified within budget_key (b1/b2/b4), else 0.0."""
    out: dict[str, float] = {}
    rows = run.get("rows", [])
    for r in rows:
        sz = r["size"]
        cap = {"b1": sz + 1, "b2": 2 * sz, "b4": 4 * sz + 4}[budget_key]
        ok = bool(r.get("certified", r.get("success", False))) and (
            r.get("expansions", r.get("table_goals", 10**9)) <= cap
        )
        out[r["tid"]] = 1.0 if ok else 0.0
    return out


def _sym_solved_map(run: dict[str, Any], budget_key: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for r in run.get("rows", []):
        sz = r["size"]
        cap = {"b1": sz + 1, "b2": 2 * sz, "b4": 4 * sz + 4}[budget_key]
        ok = bool(r.get("success", False)) and r.get("expansions", r.get("table_goals", 10**9)) <= cap
        out[r["tid"]] = 1.0 if ok else 0.0
    return out


def analyze(work_root: Path, out_json: Path) -> dict[str, Any]:
    hard_dir = work_root / "runs" / "soak02_hard"
    shared_dir = work_root / "runs" / "soak02_shared"

    # 1. Model-free baselines on soak02-graph-hard
    mf = json.loads((hard_dir / "baselines_modelfree.json").read_text()) if (hard_dir / "baselines_modelfree.json").exists() else {}
    mf_summary = {}
    for k, v in mf.get("runs", {}).items():
        if "exact_symbolic" in k:
            mf_summary[k] = {
                "summary": v.get("summary", v.get("budgets")),
                "seconds": v.get("seconds"),
                "lean_calls": v.get("lean_calls", 0),
                "mean_table_goals": v.get("mean_table_goals"),
                "mean_shortest": v.get("mean_shortest"),
            }
        else:
            mf_summary[k] = {
                "summary": v.get("summary", {}).get("all"),
                "seconds": v.get("seconds"),
                "lean_calls": v.get("lean_calls"),
                "certified": v.get("certificate", {}).get("passed"),
            }

    # 2. ProofNet 100K training summaries + Stage 2 evals
    pn_train = []
    pn_evals: dict[str, dict[str, Any]] = {}
    branch_fits: dict[str, Any] = {}
    pn_specs = [
        (arch, seed, "") for arch in ("flat", "loop", "hrm") for seed in (17, 29, 43)
    ] + [("loop", 17, "_rd")]
    for arch, seed, suffix in pn_specs:
        name = f"soak-pn-{arch}-100k_10x{suffix}_s{seed}"
        ss = hard_dir / name / "soak_summary.json"
        if ss.exists():
            pn_train.append(json.loads(ss.read_text()))
        bf = hard_dir / f"branch_{name}.json"
        if bf.exists():
            d = json.loads(bf.read_text())
            branch_fits[name] = {
                k: d.get(k) for k in (
                    "rows", "positives", "fit_theorems", "check_theorems",
                    "check_auc_learned", "check_auc_prior_score", "check_auc_mean_logp_only",
                    "contexts",
                )
            }
        ev = hard_dir / f"eval_{name}.json"
        if ev.exists():
            pn_evals[name] = json.loads(ev.read_text())
        for T in (16, 32):
            evt = hard_dir / f"eval_{name}_T{T}.json"
            if evt.exists():
                pn_evals[f"{name}_T{T}"] = json.loads(evt.read_text())

    # Aggregate 3-seed means/SDs and pooled theorem-level paired bootstrap CIs
    splits = ("test_mirror_id", "test_family", "test_mirror_deep")
    pn_agg: dict[str, Any] = {}
    pn_seed_rows: dict[tuple[str, str, str, str], dict[int, dict[str, float]]] = defaultdict(dict)
    for arch in ("flat", "loop", "hrm"):
        for sp in splits:
            for pol in ("best", "dfs", "cgrt", "cgrt_shuf"):
                b1s, b2s, b4s, gfs, calls, secs, exps, certs = [], [], [], [], [], [], [], []
                seeds_seen = []
                for seed in (17, 29, 43):
                    name = f"soak-pn-{arch}-100k_10x_s{seed}"
                    ev = pn_evals.get(name)
                    if not ev or f"{sp}/{pol}" not in ev["runs"]:
                        continue
                    run = ev["runs"][f"{sp}/{pol}"]
                    s = run["summary"]["all"]
                    b1s.append(s["b1"]); b2s.append(s["b2"]); b4s.append(s["b4"])
                    gfs.append(run["model_gflops"]); calls.append(run["lean_calls"])
                    secs.append(run["seconds"]); exps.append(s.get("mean_expansions_solved"))
                    certs.append(run["certificate"]["passed"])
                    seeds_seen.append(seed)
                    for bk in ("b1", "b2", "b4"):
                        pn_seed_rows[(arch, sp, pol, bk)][seed] = _row_solved_map(run, bk)
                if seeds_seen:
                    pn_agg[f"{arch}/{sp}/{pol}"] = {
                        "seeds": seeds_seen,
                        "b1_mean": round(float(np.mean(b1s)), 4),
                        "b1_sd": round(float(np.std(b1s, ddof=1)), 4) if len(b1s) > 1 else 0.0,
                        "b2_mean": round(float(np.mean(b2s)), 4),
                        "b2_sd": round(float(np.std(b2s, ddof=1)), 4) if len(b2s) > 1 else 0.0,
                        "b4_mean": round(float(np.mean(b4s)), 4),
                        "b4_sd": round(float(np.std(b4s, ddof=1)), 4) if len(b4s) > 1 else 0.0,
                        "mean_expansions_solved": round(float(np.mean([x for x in exps if x is not None])), 2),
                        "mean_gflops": round(float(np.mean(gfs)), 2),
                        "mean_lean_calls": round(float(np.mean(calls)), 1),
                        "mean_seconds": round(float(np.mean(secs)), 2),
                        "mean_certified": round(float(np.mean(certs)), 1),
                    }
        if arch != "flat":
            for T in (16, 32):
                for sp in splits:
                    b1s, b2s, b4s, gfs, calls, secs, certs, seeds_seen = [], [], [], [], [], [], [], []
                    for seed in (17, 29, 43):
                        name = f"soak-pn-{arch}-100k_10x_s{seed}_T{T}"
                        ev = pn_evals.get(name)
                        if not ev or f"{sp}/best" not in ev["runs"]:
                            continue
                        run = ev["runs"][f"{sp}/best"]
                        s = run["summary"]["all"]
                        b1s.append(s["b1"]); b2s.append(s["b2"]); b4s.append(s["b4"])
                        gfs.append(run["model_gflops"]); calls.append(run["lean_calls"])
                        secs.append(run["seconds"]); certs.append(run["certificate"]["passed"])
                        seeds_seen.append(seed)
                        for bk in ("b1", "b2", "b4"):
                            pn_seed_rows[(f"{arch}_T{T}", sp, "best", bk)][seed] = _row_solved_map(run, bk)
                    if seeds_seen:
                        pn_agg[f"{arch}_T{T}/{sp}/best"] = {
                            "seeds": seeds_seen,
                            "b1_mean": round(float(np.mean(b1s)), 4),
                            "b1_sd": round(float(np.std(b1s, ddof=1)), 4) if len(b1s) > 1 else 0.0,
                            "b2_mean": round(float(np.mean(b2s)), 4),
                            "b2_sd": round(float(np.std(b2s, ddof=1)), 4) if len(b2s) > 1 else 0.0,
                            "b4_mean": round(float(np.mean(b4s)), 4),
                            "b4_sd": round(float(np.std(b4s, ddof=1)), 4) if len(b4s) > 1 else 0.0,
                            "mean_gflops": round(float(np.mean(gfs)), 2),
                            "mean_lean_calls": round(float(np.mean(calls)), 1),
                            "mean_seconds": round(float(np.mean(secs)), 2),
                            "mean_certified": round(float(np.mean(certs)), 1),
                        }

    def _avg_over_seeds(key_tuple: tuple[str, str, str, str]) -> dict[str, float]:
        sd = pn_seed_rows.get(key_tuple, {})
        if not sd:
            return {}
        tids = sorted(set.intersection(*(set(m) for m in sd.values())))
        return {t: float(np.mean([sd[s][t] for s in sd])) for t in tids}

    # Theorem-clustered paired bootstrap 95% CIs (averaged per theorem across shared seeds)
    pn_cis: dict[str, Any] = {}
    for sp in splits:
        for bk in ("b1", "b2", "b4"):
            for arch in ("flat", "loop", "hrm"):
                a = _avg_over_seeds((arch, sp, "cgrt", bk))
                b = _avg_over_seeds((arch, sp, "best", bk))
                d = _avg_over_seeds((arch, sp, "dfs", bk))
                sh = _avg_over_seeds((arch, sp, "cgrt_shuf", bk))
                if a and b:
                    pn_cis[f"{sp}/{bk}/{arch}_cgrt_vs_best"] = paired_boot(a, b)
                if a and sh:
                    pn_cis[f"{sp}/{bk}/{arch}_cgrt_vs_shuf"] = paired_boot(a, sh)
                if d and b:
                    pn_cis[f"{sp}/{bk}/{arch}_dfs_vs_best"] = paired_boot(d, b)
                if d and f"{sp}/exact_symbolic" in mf.get("runs", {}):
                    sym = _sym_solved_map(mf["runs"][f"{sp}/exact_symbolic"], bk)
                    if sym:
                        pn_cis[f"{sp}/{bk}/{arch}_dfs_vs_exact_sym"] = paired_boot(d, sym)
            for arch in ("loop", "hrm"):
                a = _avg_over_seeds((arch, sp, "best", bk))
                f_ = _avg_over_seeds(("flat", sp, "best", bk))
                if a and f_:
                    pn_cis[f"{sp}/{bk}/{arch}_vs_flat_best"] = paired_boot(a, f_)
                d_a = _avg_over_seeds((arch, sp, "dfs", bk))
                d_f = _avg_over_seeds(("flat", sp, "dfs", bk))
                if d_a and d_f:
                    pn_cis[f"{sp}/{bk}/{arch}_vs_flat_dfs"] = paired_boot(d_a, d_f)
                for T in (16, 32):
                    t_m = _avg_over_seeds((f"{arch}_T{T}", sp, "best", bk))
                    if t_m and a:
                        pn_cis[f"{sp}/{bk}/{arch}_T{T}_vs_T8_best"] = paired_boot(t_m, a)

    # Random-depth control summary & T=16/32 vs T=8 CIs (loop_rd)
    rd_agg: dict[str, Any] = {}
    rd_cis: dict[str, Any] = {}
    for sp in splits:
        base_ev = pn_evals.get("soak-pn-loop-100k_10x_rd_s17")
        if not base_ev:
            continue
        for pol in ("best", "dfs", "cgrt", "cgrt_shuf"):
            if f"{sp}/{pol}" in base_ev["runs"]:
                run = base_ev["runs"][f"{sp}/{pol}"]
                rd_agg[f"loop_rd_T8/{sp}/{pol}"] = {
                    **run["summary"]["all"],
                    "gflops": run["model_gflops"],
                    "lean_calls": run["lean_calls"],
                    "seconds": run["seconds"],
                    "certified": run["certificate"]["passed"],
                }
        for T in (16, 32):
            ev_t = pn_evals.get(f"soak-pn-loop-100k_10x_rd_s17_T{T}")
            if ev_t and f"{sp}/best" in ev_t["runs"]:
                run = ev_t["runs"][f"{sp}/best"]
                rd_agg[f"loop_rd_T{T}/{sp}/best"] = {
                    **run["summary"]["all"],
                    "gflops": run["model_gflops"],
                    "lean_calls": run["lean_calls"],
                    "seconds": run["seconds"],
                    "certified": run["certificate"]["passed"],
                }
                for bk in ("b1", "b2", "b4"):
                    rd_cis[f"{sp}/{bk}/loop_rd_T{T}_vs_T8_best"] = paired_boot(
                        _row_solved_map(run, bk),
                        _row_solved_map(base_ev["runs"][f"{sp}/best"], bk),
                    )

    # 3. TacticLM & PPT runs (soak02_shared)
    shared_runs = []
    for d in sorted(shared_dir.iterdir()):
        if not d.is_dir():
            continue
        ss = d / "soak_summary.json"
        if not ss.exists():
            continue
        rec = json.loads(ss.read_text())
        m_p = d / "metrics.jsonl"
        val_hist = []
        if m_p.exists():
            for ln in m_p.read_text().splitlines():
                if not ln.strip():
                    continue
                obj = json.loads(ln)
                if "val" in obj:
                    val_hist.append({"step": obj["step"], **obj["val"]})
        rec["val_curve"] = val_hist
        shared_runs.append(rec)

    # 4. Stage 1 sealed_eval (if already run once)
    s1_path = shared_dir / "stage1_sealed_eval.json"
    s1_summary: dict[str, Any] = {}
    s1_cis: dict[str, Any] = {}
    if s1_path.exists():
        s1 = json.loads(s1_path.read_text())
        tlm_by_name = {r["run"]: r for r in s1.get("tlm", [])}
        ppt_by_name = {r["run"]: r for r in s1.get("ppt", [])}
        s1_summary = {
            "split": s1["split"],
            "tlm": [{k: v for k, v in r.items() if not k.endswith("_by_theorem")} for r in s1.get("tlm", [])],
            "ppt": [{k: v for k, v in r.items() if not k.endswith("_by_theorem")} for r in s1.get("ppt", [])],
        }
        pairs = [
            ("soak-tlm-loop-1m_p1m_s17", "soak-tlm-flat-1m_p1m_s17"),
            ("soak-tlm-hrm-1m_p1m_s17", "soak-tlm-flat-1m_p1m_s17"),
            ("soak-tlm-flat-5m_p1m_s17", "soak-tlm-flat-1m_p1m_s17"),
            ("soak-tlm-flat-1m_p2.5m_s17", "soak-tlm-flat-1m_p1m_s17"),
            ("soak-tlm-flat-1m_p2.5m_s17", "soak-tlm-flat-5m_p1m_s17"),
            ("soak-tlm-loop-100k_s17", "soak-tlm-flat-100k_s17"),
            ("soak-tlm-hrm-100k_s17", "soak-tlm-flat-100k_s17"),
            ("soak-tlm-flat-100k_100x_s17", "soak-tlm-flat-100k_s17"),
            ("soak-tlm-flat-1m_p5m_s17", "soak-tlm-flat-1m_p2.5m_s17"),
        ]
        for a_n, b_n in pairs:
            if a_n in tlm_by_name and b_n in tlm_by_name:
                s1_cis[f"tlm_bpb/{a_n}_minus_{b_n}"] = paired_boot(
                    tlm_by_name[a_n]["bpb_by_theorem"],
                    tlm_by_name[b_n]["bpb_by_theorem"],
                )
                if tlm_by_name[a_n].get("greedy_exact_by_theorem") and tlm_by_name[b_n].get("greedy_exact_by_theorem"):
                    s1_cis[f"tlm_em/{a_n}_minus_{b_n}"] = paired_boot(
                        tlm_by_name[a_n]["greedy_exact_by_theorem"],
                        tlm_by_name[b_n]["greedy_exact_by_theorem"],
                    )
        if "soak-ppt-a-100k_s17" in ppt_by_name and "soak-ppt-b-100k_s17" in ppt_by_name:
            s1_cis["ppt_top1/a_minus_b_s17"] = paired_boot(
                ppt_by_name["soak-ppt-a-100k_s17"]["top1_by_theorem"],
                ppt_by_name["soak-ppt-b-100k_s17"]["top1_by_theorem"],
            )
            s1_cis["ppt_loss/a_minus_b_s17"] = paired_boot(
                ppt_by_name["soak-ppt-a-100k_s17"]["loss_by_theorem"],
                ppt_by_name["soak-ppt-b-100k_s17"]["loss_by_theorem"],
            )

    # Multi-seed Stage 1 aggregates (sealed_eval)
    s1_multiseed: dict[str, Any] = {}
    if s1_path.exists():
        tlm_3s = [tlm_by_name[f"soak-tlm-flat-1m_p2.5m_s{s}"] for s in (17, 29, 43) if f"soak-tlm-flat-1m_p2.5m_s{s}" in tlm_by_name]
        if tlm_3s:
            s1_multiseed["tlm_flat_1m_p2.5m"] = {
                "n_seeds": len(tlm_3s),
                "bpb_mean": round(float(np.mean([r["bits_per_byte"] for r in tlm_3s])), 4),
                "bpb_sd": round(float(np.std([r["bits_per_byte"] for r in tlm_3s], ddof=1)), 4) if len(tlm_3s) > 1 else 0.0,
                "tok_acc_mean": round(float(np.mean([r["token_acc"] for r in tlm_3s])), 4),
                "greedy_exact_mean": round(float(np.mean([r["greedy_exact"] for r in tlm_3s])), 4),
            }
        ppt_3s = [ppt_by_name[f"soak-ppt-a-100k_s{s}"] for s in (17, 29, 43) if f"soak-ppt-a-100k_s{s}" in ppt_by_name]
        if ppt_3s:
            s1_multiseed["ppt_a_100k"] = {
                "n_seeds": len(ppt_3s),
                "loss_mean": round(float(np.mean([r["loss"] for r in ppt_3s])), 4),
                "loss_sd": round(float(np.std([r["loss"] for r in ppt_3s], ddof=1)), 4) if len(ppt_3s) > 1 else 0.0,
                "top1_mean": round(float(np.mean([r["top1"] for r in ppt_3s])), 4),
                "top1_sd": round(float(np.std([r["top1"] for r in ppt_3s], ddof=1)), 4) if len(ppt_3s) > 1 else 0.0,
                "auroc_mean": round(float(np.mean([r["auroc"] for r in ppt_3s])), 4),
                "auroc_sd": round(float(np.std([r["auroc"] for r in ppt_3s], ddof=1)), 4) if len(ppt_3s) > 1 else 0.0,
            }
            if "soak-ppt-b-100k_s17" in ppt_by_name:
                tids = sorted(set.intersection(*(set(r["top1_by_theorem"]) for r in ppt_3s)))
                avg_a = {t: float(np.mean([r["top1_by_theorem"][t] for r in ppt_3s])) for t in tids}
                s1_cis["ppt_top1/a_3seed_mean_minus_b_s17"] = paired_boot(avg_a, ppt_by_name["soak-ppt-b-100k_s17"]["top1_by_theorem"])

    out = _scrub({
        "schema": "lean_cgrt_soak_02.results_summary.v1",
        "modelfree_soak02_graph_hard": mf_summary,
        "proofnet_100k_training": pn_train,
        "proofnet_branch_fits_train_only": branch_fits,
        "proofnet_100k_stage2_agg": pn_agg,
        "proofnet_100k_paired_bootstrap_ci95": pn_cis,
        "proofnet_loop_rd_control": rd_agg,
        "proofnet_loop_rd_ci95": rd_cis,
        "shared_corpus_stage1_runs": shared_runs,
        "stage1_sealed_eval": s1_summary,
        "stage1_sealed_multiseed": s1_multiseed,
        "stage1_sealed_paired_bootstrap_ci95": s1_cis,
    })
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    import argparse, os
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-root", default=os.environ.get("LCGRT_WORK_ROOT", ""))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = analyze(Path(a.work_root), Path(a.out))
    print(json.dumps({
        "pn_train_runs": len(res["proofnet_100k_training"]),
        "pn_agg_keys": len(res["proofnet_100k_stage2_agg"]),
        "pn_ci_keys": len(res["proofnet_100k_paired_bootstrap_ci95"]),
        "shared_runs": len(res["shared_corpus_stage1_runs"]),
        "sealed_tlm": len(res["stage1_sealed_eval"].get("tlm", [])),
        "sealed_ppt": len(res["stage1_sealed_eval"].get("ppt", [])),
    }, indent=2))
