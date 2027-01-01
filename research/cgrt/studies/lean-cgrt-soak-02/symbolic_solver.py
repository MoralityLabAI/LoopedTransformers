"""Exact symbolic AND/OR solver and non-oracle public-heuristic baselines.

Evaluated on the exact same `soak02-graph` theorems and budgets as `ProofNet`
(`best`, `cgrt`, `cgrt_shuf`, `dfs`, `bfs`, `random_dfs`) to establish:
  1. `exact_symbolic`: least-fixpoint AND/OR solver (`lcgrt.extract.solve`) —
     the exact mathematical upper bound / oracle-free symbolic baseline on Horn graphs.
  2. `public_heuristic_bfs` / `public_heuristic_best`: transparent model-free
     ordering by (arity, syntactic-fact-match, non-cycle) using only public context.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from lcgrt.certify import certify, decl_name
from lcgrt.dataset import iter_records
from lcgrt.extract import optimal_script, solve
from lcgrt import fragment as F

BUDGETS = {"b1": lambda s: s + 1, "b2": lambda s: 2 * s, "b4": lambda s: 4 * s + 4}


def run_exact_symbolic_on_records(records: list[dict], *, certify_lean: bool = True) -> dict:
    """Solve each theorem symbolically via least-fixpoint AND/OR over Lean's table."""
    t0 = time.perf_counter()
    rows = []
    cert_items = []
    for r in records:
        ts = time.perf_counter()
        table = r["table"]
        size = solve(table)
        root = r["root"]
        ok = size.get(root, F.INF) < F.INF
        script = optimal_script(table, size, root) if ok else None
        # Honest Lean-call cost: least-fixpoint exploration must expand every reachable goal in `table`.
        expansions = len(table)
        dt = time.perf_counter() - ts
        rows.append({
            "tid": r["tid"],
            "family": r["family"],
            "depth": r["depth"],
            "size": r["proof"]["size"],
            "success": ok,
            "expansions": expansions,
            "shortest_len": len(script) if script else 0,
            "table_goals": expansions,
            "script": script,
            "solve_ms": round(dt * 1000, 3),
        })
        if certify_lean and ok and script:
            thm = F.Theorem(
                tid=r["tid"],
                family=r["family"],
                depth=r["depth"],
                seed=r["seed"],
                n_atoms=len(r["context"]["atoms"]),
                facts=[int(a[1:]) for _, a in r["context"]["facts"]],
                rules=[[[int(p[1:]) for p in pre], int(h[1:])] for _, pre, h in r["context"]["rules"]],
                goal=[int(x[1:]) for x in r["root"][4:-1].split(",")] if r["root"].startswith("and(") else [int(r["root"][1:])],
                arity3=r.get("arity3", False),
            )
            cert_items.append((r["tid"], thm, script))
    cert_summary = {"submitted": len(cert_items), "passed": 0, "source_sha256": None, "lean_version": None}
    if certify_lean and cert_items:
        rec = certify(cert_items)
        status = rec["status"]
        for row in rows:
            row["certified"] = bool(row["success"]) and status.get(decl_name(row["tid"])) == "passed"
        cert_summary = {
            "submitted": len(cert_items),
            "passed": rec["passed"],
            "source_sha256": rec["source_sha256"],
            "lean_version": rec["lean_version"],
        }
    else:
        for row in rows:
            row["certified"] = bool(row["success"])
    wall = time.perf_counter() - t0
    n = max(1, len(rows))
    summary = {
        "n": len(rows),
        "b1": round(sum(r["certified"] and r["expansions"] <= BUDGETS["b1"](r["size"]) for r in rows) / n, 4),
        "b2": round(sum(r["certified"] and r["expansions"] <= BUDGETS["b2"](r["size"]) for r in rows) / n, 4),
        "b4": round(sum(r["certified"] and r["expansions"] <= BUDGETS["b4"](r["size"]) for r in rows) / n, 4),
        "unbounded_certified": round(sum(r["certified"] for r in rows) / n, 4),
        "table_goals_mean": round(sum(r["table_goals"] for r in rows) / n, 2),
        "mean_expansions_solved": round(sum(r["expansions"] for r in rows if r["certified"]) / max(1, sum(r["certified"] for r in rows)), 2),
        "mean_shortest_len": round(sum(r["shortest_len"] for r in rows if r["certified"]) / max(1, sum(r["certified"] for r in rows)), 2),
        "wall_s": round(wall, 3),
        "model_gflops": 0.0,
        "certificate": cert_summary,
    }
    return {"policy": "exact_symbolic_and_or", "summary": summary, "rows": [
        {k: r[k] for k in ("tid", "family", "depth", "size", "success", "certified", "expansions", "table_goals", "solve_ms")}
        for r in rows
    ]}
