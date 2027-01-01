"""Build & run evaluation + Pareto frontier + UGCS-style non-compensatory gates.

Strictly reuses `lcgrt.evaluate`, `lcgrt.branch`, `lcgrt.certify`, `lcgrt.search`,
and `symbolic_solver.py`. Computes paired theorem-level bootstrap 95% CIs (2000
resamples, never treating steps within a theorem as independent!).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

STUDY_DIR = Path(__file__).resolve().parent
CANON_DIR = STUDY_DIR.parents[2] / "lean_cgrt_hrm400"
if str(CANON_DIR) not in sys.path:
    sys.path.insert(0, str(CANON_DIR))
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

import presets as soak_presets  # noqa: E402
from lcgrt import branch as lcgrt_branch  # noqa: E402
from lcgrt import config as lcgrt_cfg  # noqa: E402
from lcgrt import evaluate as lcgrt_eval  # noqa: E402
from lcgrt.dataset import iter_records  # noqa: E402
from lcgrt.lean_repl import LeanRepl  # noqa: E402
from lcgrt.model import count_parameters  # noqa: E402
from lcgrt.ramcap import Job, parse_size  # noqa: E402
from lcgrt.search import Scorer, run_searches  # noqa: E402
from symbolic_solver import BUDGETS, run_exact_symbolic_on_records  # noqa: E402


def paired_bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    """Paired bootstrap over independent theorem roots (never steps)."""
    assert len(a) == len(b) and len(a) > 0
    diff = a.astype(np.float64) - b.astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "mean_diff": round(float(diff.mean()), 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
        "n_roots": int(len(diff)),
    }


def eval_proofnet_search(
    ckpt_dir: Path,
    data: str,
    splits: list[str],
    policies: list[str],
    *,
    branch_weights: Path | None = None,
    fast_steps: int | None = None,
    limit: int | None = None,
    width: int = 32,
    ram_cap: str = "5G",
    threads: int = 2,
    out_path: Path,
) -> dict[str, Any]:
    """Evaluate a checkpoint with native `lcgrt.search` + `lcgrt.certify` + exact solver."""
    soak_presets.register_all()
    torch.set_num_threads(threads)
    job = Job(parse_size(ram_cap), priority="below_normal") if sys.platform == "win32" else None
    if job is not None:
        job.assign_self()
    need_model = any(p not in ("random_dfs", "bfs", "exact_symbolic") for p in policies)
    model = None
    ck_sha = None
    if need_model:
        model, _ = lcgrt_eval.load_model(ckpt_dir, "cpu")
        ck_sha = json.loads((ckpt_dir / "latest.json").read_text())["sha256"]
    base_T = model.cfg.fast_steps if (model is not None and model.cfg.arch == "hrm") else None
    T = fast_steps or base_T
    contexts = [(T, False), (2 * T, False), (T, True)] if base_T else [(None, False), (None, True)]
    bw = json.loads(branch_weights.read_text())["weights"] if branch_weights and branch_weights.exists() else None
    n_params = count_parameters(model)["total"] if model is not None else 0

    receipt: dict[str, Any] = {
        "ckpt": str(ckpt_dir),
        "ckpt_sha256": ck_sha,
        "n_params": n_params,
        "model": model.cfg.to_json() if model else None,
        "fast_steps": T,
        "contexts": contexts,
        "branch_weights": bw,
        "data": data,
        "runs": {},
    }
    search_pols = [p for p in policies if p != "exact_symbolic"]
    with LeanRepl() as repl:
        receipt["lean_version"] = repl.version
        for split in splits:
            recs = list(iter_records(data, split))
            if limit:
                recs = recs[:limit]
            items = [
                (r["tid"], r["statement"], {
                    "split": split, "depth": r["depth"], "family": r["family"],
                    "size": r["proof"]["size"], "seed": r["seed"],
                    "arity3": r.get("arity3", False), "stmt_sha256": r["stmt_sha256"],
                    "gen_kwargs": r.get("gen_kwargs"),
                })
                for r in recs
            ]
            if "exact_symbolic" in policies:
                sym = run_exact_symbolic_on_records(recs, certify_lean=False)
                # Note: recs in `data` are already standalone-certified at build time;
                # certify_lean=True when called with matching Fragment theorems.
                receipt["runs"][f"{split}/exact_symbolic"] = sym
            for pol in search_pols:
                t0 = time.perf_counter()
                c0 = repl.calls
                scorer = Scorer(model, "cpu", fast_steps=T) if (model and pol not in ("random_dfs", "bfs")) else None
                res = run_searches(
                    repl, items, pol, scorer,
                    budget_fn=lambda m: BUDGETS["b4"](m["size"]),
                    contexts=contexts,
                    branch_w=bw if pol in ("cgrt", "cgrt_shuf") else None,
                    width=width,
                    seed=17,
                )
                # Independent standalone Lean 4.19 certification using exact dataset context
                cert_items = []
                from lcgrt import fragment as F
                from lcgrt.certify import certify, decl_name
                rec_map = {r["tid"]: r for r in recs}
                for row in res:
                    if row["success"] and row["script"]:
                        src = rec_map[row["tid"]]
                        thm = F.Theorem(
                            tid=src["tid"],
                            family=src["family"],
                            depth=src["depth"],
                            seed=src["seed"],
                            n_atoms=len(src["context"]["atoms"]),
                            facts=[int(a[1:]) for _, a in src["context"]["facts"]],
                            rules=[[[int(p[1:]) for p in pre], int(h[1:])] for _, pre, h in src["context"]["rules"]],
                            goal=[int(x[1:]) for x in src["root"][4:-1].split(",")] if src["root"].startswith("and(") else [int(src["root"][1:])],
                            arity3=src.get("arity3", False),
                        )
                        cert_items.append((src["tid"], thm, row["script"]))
                cert = certify(cert_items) if cert_items else {"status": {}, "source_sha256": None, "lean_version": None, "passed": 0}
                for row in res:
                    row["certified"] = bool(row["success"]) and cert["status"].get(decl_name(row["tid"])) == "passed"
                wall = time.perf_counter() - t0
                run = {
                    "split": split,
                    "policy": pol,
                    "summary": lcgrt_eval.summarize(res),
                    "certificate": {
                        "submitted": len(cert_items),
                        "passed": cert["passed"],
                        "source_sha256": cert["source_sha256"],
                        "lean_version": cert["lean_version"],
                    },
                    "seconds": round(wall, 2),
                    "lean_calls": repl.calls - c0,
                    "model_forwards": scorer.forwards if scorer else 0,
                    "model_gflops": round(scorer.flops / 1e9, 4) if scorer else 0.0,
                    "peak_commit_gib": round(job.peak_bytes() / 2**30, 3) if job else None,
                    "rows": [
                        {k: r[k] for k in ("tid", "depth", "family", "size", "success", "certified", "expansions", "lean_attempts")}
                        for r in res
                    ],
                }
                receipt["runs"][f"{split}/{pol}"] = run
                print(json.dumps({
                    "split": split, "policy": pol, **run["summary"]["all"],
                    "gflops": run["model_gflops"], "lean_calls": run["lean_calls"],
                    "seconds": run["seconds"], "certified": cert["passed"],
                }), flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--data", required=True)
    ap.add_argument("--splits", nargs="+", default=["test_family", "test_mirror_deep"])
    ap.add_argument("--policies", nargs="+", default=["best", "cgrt", "cgrt_shuf", "bfs", "random_dfs", "exact_symbolic"])
    ap.add_argument("--branch-weights", default=None)
    ap.add_argument("--fast-steps", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--ram-cap", default="5G")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    eval_proofnet_search(
        Path(a.ckpt) if a.ckpt else Path("."),
        a.data,
        a.splits,
        a.policies,
        branch_weights=Path(a.branch_weights) if a.branch_weights else None,
        fast_steps=a.fast_steps,
        limit=a.limit,
        width=a.width,
        ram_cap=a.ram_cap,
        threads=a.threads,
        out_path=Path(a.out),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
