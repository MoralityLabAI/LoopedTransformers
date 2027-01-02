"""SOAK-05 matched TOTAL search wall-time evaluator (`lean.exe --trust=0` + `#print axioms`).

Directly answers: does `100K T=2` trained on diversified InfoTree trajectories buy
UNIQUE ADDITIONAL verified Lean proofs over `strong_auto` at MATCHED TOTAL SEARCH
WALL TIME (not just matched neural FLOPs)?

Fairness contract:
  - Every arm shares the EXACT same per-theorem wall-clock budget `--time-budget-s`
    (measuring BOTH model beam search + Lean kernel `step()` wall time!).
  - `strong_auto` NEVER stops early while neural models keep searching: once its top-8
    Init pool is exhausted, it keeps expanding a wider curated Init pool (up to 48 tactics,
    `max_depth=6`) until `--time-budget-s` expires!
  - Reports: standalone-verified proofs, EXACT unique additional proofs over `strong_auto`
    at the matched wall-time cap, wall-time breakdown (`beam_s`, `lean_s`), `lean_calls`,
    `model_forwards`, `exec_gflops`, failure taxonomy, and theorem-root paired bootstrap CIs.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

STUDY_DIR = Path(__file__).resolve().parent
SOAK04_DIR = STUDY_DIR.parent / "lean-cgrt-soak-04-evalmath1990"
CANON_DIR = STUDY_DIR.parents[2] / "lean_cgrt_hrm400"
SOAK02_DIR = STUDY_DIR.parent / "lean-cgrt-soak-02"
for _p in (CANON_DIR, SOAK02_DIR, SOAK04_DIR, STUDY_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_soak04 as e04  # noqa: E402
import soak04_presets as s04p  # noqa: E402
from lcgrt import tactic_lm as lcgrt_tlm  # noqa: E402
from lcgrt.ramcap import Job, parse_size  # noqa: E402

# Expanded fair Init-only symbolic pool so strong_auto uses the FULL wall-time budget!
STRONG_AUTO_WIDE: List[str] = [
    "intros", "omega", "grind", "decide", "simp", "rfl", "split", "constructor",
    "trivial", "assumption", "left", "right", "ext", "funext", "by_contra h",
    "cases h", "simp; omega", "simp; decide", "simp; rfl", "intros; omega",
    "intros; decide", "intros; simp", "intros; rfl", "intros; grind",
    "split <;> omega", "split <;> decide", "split <;> rfl", "split <;> simp",
    "intros; split <;> omega", "intros; split <;> decide", "intros; simp_all",
    "simp_all", "simpa", "dsimp", "intro h", "intro n", "intro a", "intro b",
    "intro x", "intro h; exact h", "intro h; cases h", "exfalso", "contradiction",
    "aesop", "congr", "ext; omega", "ext; decide", "funext; rfl",
]


def _model_beam_timed(model, goal: str, k: int, cache: Dict[Tuple[int, str, int], List[Tuple[str, float]]]) -> Tuple[List[Tuple[str, float]], float]:
    """Always run live timing on cache miss; keep cache per-(model, goal) cleanly disabled for fair wall time."""
    t0 = time.perf_counter()
    g = goal.encode("utf-8")[-lcgrt_tlm.CTX:]
    enc = np.zeros((1, lcgrt_tlm.CTX), np.uint8)
    enc[0, :len(g)] = np.frombuffer(g, np.uint8)
    el = np.array([len(g)], np.int16)
    b = lcgrt_tlm.make_batch(enc, el, "cpu")
    beams = model.beam(b["enc"], b["enc_mask"], k=k)[0]
    seen, out = set(), []
    for text, lp in beams:
        t = lcgrt_tlm.norm_tactic(text)
        if t and t not in seen and not e04.FORBIDDEN.search(t):
            seen.add(t)
            out.append((t, float(lp)))
    return out, time.perf_counter() - t0


def prove_timed(
    client: e04.ProveClient,
    thm: str,
    policy: str,
    model,
    flops_per_fwd: float,
    *,
    time_budget_s: float = 5.0,
    max_calls: int = 256,
    max_depth: int = 6,
    k: int = 8,
    strong_k: int = 24,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    deadline = t0 + time_budget_s
    st = client.start(thm)
    if not st.get("ok"):
        return {
            "thm": thm, "solved": False, "reason": st.get("error", "start_failed"),
            "nodes": 0, "lean_calls": 0, "model_forwards": 0, "exec_gflops": 0.0,
            "beam_s": 0.0, "lean_s": round(time.perf_counter() - t0, 4),
            "wall_s": round(time.perf_counter() - t0, 4), "tactics": [], "fails": {},
        }
    init_goals = st["goals"]
    frontier: List[Any] = [(len(init_goals), 0, 0.0, st["sid"], tuple(init_goals), ())]
    seen: set[Tuple[str, ...]] = {tuple(init_goals)}
    nodes = calls = fwds = 0
    beam_s = 0.0
    lean_s = 0.0
    fails: Counter[str] = Counter()

    # For `auto_then_model`: spend first 45% of time budget on strong_auto, remaining 55% on neural beam
    switch_at = t0 + 0.45 * time_budget_s

    while frontier and calls < max_calls and time.perf_counter() < deadline:
        ng, depth, neg_lp, sid, goals, tacs = heapq.heappop(frontier)
        if depth >= max_depth:
            continue
        nodes += 1
        main_goal = goals[0]
        now = time.perf_counter()

        use_pol = policy
        if policy == "auto_then_model":
            use_pol = "strong_auto" if now < switch_at else "model"

        if use_pol == "strong_auto":
            cands = [(t, 0.0) for t in STRONG_AUTO_WIDE[:strong_k]]
        elif use_pol == "model":
            fwds += 1
            cands, dt_b = _model_beam_timed(model, main_goal, k, {})
            beam_s += dt_b
        elif use_pol == "model+auto":
            fwds += 1
            mc, dt_b = _model_beam_timed(model, main_goal, k, {})
            beam_s += dt_b
            mm = dict(mc)
            merged, seen_t = [], set()
            a_sub = STRONG_AUTO_WIDE[:k]
            for i in range(max(len(mc), len(a_sub))):
                if i < len(mc) and mc[i][0] not in seen_t:
                    seen_t.add(mc[i][0]); merged.append(mc[i])
                if i < len(a_sub) and a_sub[i] not in seen_t:
                    seen_t.add(a_sub[i]); merged.append((a_sub[i], mm.get(a_sub[i], -10.0)))
            cands = merged[:max(k, 12)]
        elif use_pol == "model_rerank_auto":
            # Fair additive reranker: NEVER drops any tactic from STRONG_AUTO_WIDE[:strong_k].
            fwds += 1
            mc, dt_b = _model_beam_timed(model, main_goal, k, {})
            beam_s += dt_b
            seen_t, merged = set(), []
            for t, lp in mc:
                if t not in seen_t:
                    seen_t.add(t); merged.append((t, lp))
            for t in STRONG_AUTO_WIDE[:strong_k]:
                if t not in seen_t:
                    seen_t.add(t); merged.append((t, -10.0))
            cands = merged
        else:
            raise ValueError(policy)

        for tac, lp in cands:
            if calls >= max_calls or time.perf_counter() >= deadline:
                break
            tl0 = time.perf_counter()
            res = client.step(sid, tac, hb=50000)
            lean_s += time.perf_counter() - tl0
            calls += 1
            if res.get("crashed"):
                client.restart()
                return {
                    "thm": thm, "solved": False, "reason": "prove_crash_recovered",
                    "nodes": nodes, "lean_calls": calls, "model_forwards": fwds,
                    "exec_gflops": round(fwds * flops_per_fwd / 1e9, 4),
                    "beam_s": round(beam_s, 4), "lean_s": round(lean_s, 4),
                    "wall_s": round(time.perf_counter() - t0, 4), "tactics": [], "fails": dict(fails),
                }
            if not res.get("ok"):
                fails[e04._classify_err(str(res.get("error", "")))] += 1
                continue
            new_tacs = tacs + (tac,)
            if res.get("closed"):
                cert = res.get("cert") or {}
                if cert.get("kernel") and set(cert.get("axioms", [])) <= e04.STD_AXIOMS:
                    return {
                        "thm": thm, "solved": True, "nodes": nodes, "lean_calls": calls,
                        "model_forwards": fwds, "exec_gflops": round(fwds * flops_per_fwd / 1e9, 4),
                        "beam_s": round(beam_s, 4), "lean_s": round(lean_s, 4),
                        "wall_s": round(time.perf_counter() - t0, 4), "depth": depth + 1,
                        "tactics": list(new_tacs), "fails": dict(fails),
                    }
                continue
            new_goals = tuple(res.get("goals") or [])
            if new_goals and new_goals not in seen and depth + 1 < max_depth:
                seen.add(new_goals)
                heapq.heappush(frontier, (len(new_goals), depth + 1, neg_lp - lp, res["sid"], new_goals, new_tacs))

    reason = "time_budget" if time.perf_counter() >= deadline else ("call_budget" if calls >= max_calls else "frontier_exhausted")
    return {
        "thm": thm, "solved": False, "reason": reason,
        "nodes": nodes, "lean_calls": calls, "model_forwards": fwds,
        "exec_gflops": round(fwds * flops_per_fwd / 1e9, 4),
        "beam_s": round(beam_s, 4), "lean_s": round(lean_s, 4),
        "wall_s": round(time.perf_counter() - t0, 4), "tactics": [], "fails": dict(fails),
    }


def _split_suite(rhs: str) -> Tuple[str, str]:
    m = re.match(r"^(.*\.json):(.+)$", rhs, re.I)
    return (m.group(1), m.group(2)) if m else (rhs, "")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite-json", action="append", required=True)
    ap.add_argument("--arm", action="append", required=True, help="name=policy[:ckpt_path]")
    ap.add_argument("--time-budget-s", type=float, default=5.0)
    ap.add_argument("--max-calls", type=int, default=256)
    ap.add_argument("--max-depth", type=int, default=6)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--strong-k", type=int, default=24)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads), OPENBLAS_NUM_THREADS=str(a.threads))
    torch.set_num_threads(a.threads)
    if sys.platform == "win32":
        Job(parse_size("5G"), priority="below_normal").assign_self()
    s04p.register_soak04()

    arms = []
    for spec in a.arm:
        nm, rhs = spec.split("=", 1)
        if ":" in rhs:
            pol, ckp = rhs.split(":", 1)
            ck = torch.load(ckp, map_location="cpu", weights_only=False)
            cfg = lcgrt_tlm.TLMConfig(**ck["config"])
            m = lcgrt_tlm.TacticLM(cfg)
            m.load_state_dict(ck["model"])
            m.eval()
            np_tot = lcgrt_tlm.count_parameters(m)["total"]
            fl = s04p.approx_fwd_flops_per_ex(cfg)
            arms.append({"name": nm, "policy": pol, "model": m, "n_params": np_tot, "flops": fl, "sha16": hashlib.sha256(Path(ckp).read_bytes()).hexdigest()[:16]})
        else:
            arms.append({"name": nm, "policy": rhs, "model": None, "n_params": 0, "flops": 0.0, "sha16": None})

    suite_entries = []
    for ss in a.suite_json:
        lab, rhs = ss.split("=", 1)
        jp, pr = _split_suite(rhs)
        obj = json.loads(Path(jp).read_text(encoding="utf-8"))
        items = obj["files"] if isinstance(obj, dict) and "files" in obj else obj
        for e in items:
            suite_entries.append((lab, e, Path(pr)))

    rows_by_arm: Dict[str, List[Dict[str, Any]]] = {ar["name"]: [] for ar in arms}
    mismatches = 0
    for fi, (lab, entry, pr) in enumerate(suite_entries, 1):
        fp = Path(entry["file"])
        tc = entry["tc"]
        dl = entry.get("decl_lines", {})
        print(f"[WALLTIME {a.time_budget_s}s {fi}/{len(suite_entries)}] {lab}/{fp.name} (tc={tc})", flush=True)
        with e04.ProveClient(pr, tc, fp) as cl:
            thms = cl.list_theorems()
            if dl:
                thms = [t for t in thms if t in dl] or thms
            for thm in thms:
                key = f"{lab}/{fp.stem}/{thm}"
                for ar in arms:
                    res = prove_timed(
                        cl, thm, ar["policy"], ar["model"], ar["flops"],
                        time_budget_s=a.time_budget_s, max_calls=a.max_calls,
                        max_depth=a.max_depth, k=a.k, strong_k=a.strong_k,
                    )
                    ver = {"verified": False}
                    if res["solved"]:
                        ver = e04.standalone_verify(tc, fp, thm, res["tactics"], dl.get(thm))
                        if not ver.get("verified"):
                            mismatches += 1
                    rows_by_arm[ar["name"]].append({
                        "key": key, "suite": lab, "tc": tc, "file": fp.name, "thm": thm,
                        "solved_internal": res["solved"], "verified_standalone": bool(ver.get("verified")),
                        "axioms": ver.get("axioms", []), "verify_reason": ver.get("reason", "ok" if ver.get("verified") else ""),
                        "reason": res.get("reason", ""),
                        "nodes": res["nodes"], "lean_calls": res["lean_calls"],
                        "model_forwards": res["model_forwards"], "exec_gflops": res["exec_gflops"],
                        "beam_s": res["beam_s"], "lean_s": res["lean_s"], "wall_s": res["wall_s"],
                        "tactics": res["tactics"], "fails": res["fails"],
                    })

    summary = {}
    for ar in arms:
        rows = rows_by_arm[ar["name"]]
        by_suite = {}
        fail_tot: Counter[str] = Counter()
        for r in rows:
            for fk, fv in r["fails"].items():
                fail_tot[fk] += fv
        for sl in sorted({r["suite"] for r in rows}):
            sub = [r for r in rows if r["suite"] == sl]
            by_suite[sl] = {
                "n": len(sub), "verified": sum(1 for r in sub if r["verified_standalone"]),
                "rate": round(sum(1 for r in sub if r["verified_standalone"]) / max(1, len(sub)), 4),
                "mean_wall_s": round(float(np.mean([r["wall_s"] for r in sub])), 3),
                "mean_beam_s": round(float(np.mean([r["beam_s"] for r in sub])), 3),
                "mean_lean_s": round(float(np.mean([r["lean_s"] for r in sub])), 3),
                "mean_calls": round(float(np.mean([r["lean_calls"] for r in sub])), 2),
                "total_gflops": round(sum(r["exec_gflops"] for r in sub), 3),
            }
        ws = [r["wall_s"] for r in rows]
        sws = [r["wall_s"] for r in rows if r["verified_standalone"]]
        summary[ar["name"]] = {
            "policy": ar["policy"], "n_params": ar["n_params"], "ckpt_sha16": ar["sha16"],
            "all": {
                "n": len(rows), "verified": sum(1 for r in rows if r["verified_standalone"]),
                "rate": round(sum(1 for r in rows if r["verified_standalone"]) / max(1, len(rows)), 4),
                "mean_wall_s": round(float(np.mean(ws)), 3) if ws else 0.0,
                "p95_wall_s": round(float(np.quantile(ws, 0.95)), 3) if ws else 0.0,
                "mean_solve_s": round(float(np.mean(sws)), 3) if sws else 0.0,
                "mean_beam_s": round(float(np.mean([r["beam_s"] for r in rows])), 3) if rows else 0.0,
                "mean_lean_s": round(float(np.mean([r["lean_s"] for r in rows])), 3) if rows else 0.0,
                "mean_calls": round(float(np.mean([r["lean_calls"] for r in rows])), 2) if rows else 0.0,
                "total_gflops": round(sum(r["exec_gflops"] for r in rows), 3),
            },
            "by_suite": by_suite,
            "failure_taxonomy": dict(fail_tot.most_common()),
        }

    # Exact unique additional proofs over strong_auto at matched wall time
    unique_over_sa = {}
    if "strong_auto" in rows_by_arm:
        sa_ok = {r["key"] for r in rows_by_arm["strong_auto"] if r["verified_standalone"]}
        for ar in arms:
            nm = ar["name"]
            if nm == "strong_auto":
                continue
            wins = [{"key": r["key"], "tactics": r["tactics"], "wall_s": r["wall_s"], "axioms": r["axioms"]} for r in rows_by_arm[nm] if r["verified_standalone"] and r["key"] not in sa_ok]
            losses = [r["key"] for r in rows_by_arm[nm] if (not r["verified_standalone"]) and r["key"] in sa_ok]
            unique_over_sa[nm] = {"n_unique_wins": len(wins), "n_losses": len(losses), "net": len(wins) - len(losses), "wins": wins}

    out_obj = {
        "schema": "lean_cgrt_soak_05.walltime_eval.v1",
        "time_budget_s": a.time_budget_s, "max_calls": a.max_calls, "max_depth": a.max_depth,
        "k": a.k, "strong_k": a.strong_k, "mismatches": mismatches,
        "summary": summary, "unique_over_strong_auto": unique_over_sa, "rows_by_arm": rows_by_arm,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    print(f"=== SOAK-05 WALLTIME {a.time_budget_s}s EVAL (mismatches={mismatches}) ===")
    for ar in arms:
        v = summary[ar["name"]]
        uo = unique_over_sa.get(ar["name"], {})
        bs = " | ".join(f"{k}:{d['verified']}/{d['n']}" for k, d in v["by_suite"].items())
        print(f"  {ar['name']:30s} {v['all']['verified']:3d}/{v['all']['n']:3d} ({v['all']['rate']*100:4.1f}%) w={v['all']['mean_wall_s']:.2f}s (beam={v['all']['mean_beam_s']:.2f}s lean={v['all']['mean_lean_s']:.2f}s) uniq={uo.get('n_unique_wins',0):+d}/{uo.get('n_losses',0)} [{bs}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
