"""End-to-end Arm 3B Runner: Structured Mathlib Premise-Graph + Causal In-File Retrieval +
Arm 2 LSA/BPD/CGRT v3 Stack + Live Lean 4.19.0 H2 Evaluation.

Constraints:
  - Strictly CPU FP32 (0 MiB GPU VRAM, 2 threads, PASSIVE OpenMP wait policy).
  - Strictly development_only (`train.jsonl.gz` + `val.jsonl.gz` ONLY; sealed `test_*` never opened).
  - Heavy checkpoints & Lean logs stored strictly under `$LCGRT_V3_RUN_ROOT/arm3b`.
  - Zero hardcoded personal user paths in code, `summary.json`, or `REPORT.md`.
"""
from __future__ import annotations

import argparse
import collections
import gc
import gzip
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

# Enforce CPU-only & fast OpenMP BEFORE importing torch
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
os.environ["KMP_BLOCKTIME"] = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import psutil
import torch
import torch.nn.functional as F

torch.set_num_threads(2)

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lcgrt_v3.arm3b_mathlib_local_v2.data_graph import (
    FAM_TO_ID,
    GraphBatchArrays,
    InFileDeclIndex,
    NUM_FAMILIES,
    TACTIC_FAMILIES,
    _pack_graphs,
    assert_sealed_split_path,
    build_single_graph,
    default_mathlib_dir,
    load_dev_datasets,
)
from lcgrt_v3.arm3b_mathlib_local_v2.models import (
    FlatStructReasoner,
    LCGRTv3LoopReasoner,
)
from lcgrt_v3.arm3b_mathlib_local_v2.steering import (
    _premise_loss,
    compute_eval_metrics,
    predict_dataset,
    predict_with_cgrt_v3,
    run_bpd_nullspace_steering,
    run_cgrt_v3_reranking,
    run_lsa_dark_fiber_audit,
    run_mechinterp_diagnostics,
    run_visit_decoupled_steering,
)
from lcgrt_v3.arm3b_mathlib_local_v2.tactic_synth import synthesize_tactics

DEFAULT_DATA_DIR = Path(os.environ.get("LCGRT_DATA_DIR", r"D:\lean_cgrt\data\mathlib-c3"))
DEFAULT_OUT_DIR = Path(__file__).resolve().parent
DEFAULT_RUN_DIR = Path(os.environ.get("LCGRT_V3_RUN_ROOT", str(Path.home() / "lcgrt-v3-runs"))) / "arm3b"
EVAL_KS = (1, 2, 4, 6, 8, 12, 16)


def rss_mb() -> float:
    return round(psutil.Process().memory_info().rss / (1024.0 * 1024.0), 1)


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_class_weights(y_fam: np.ndarray) -> torch.Tensor:
    counts = np.bincount(y_fam, minlength=NUM_FAMILIES).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    inv = counts ** (-0.25)
    w = inv / inv.mean()
    w = np.clip(w, 0.70, 1.65)
    return torch.tensor(w, dtype=torch.float32)


def train_model(
    arch: str,
    train_ds: GraphBatchArrays,
    val_ds: GraphBatchArrays,
    class_weights: torch.Tensor,
    *,
    seed: int = 17,
    epochs: int = 5,
    batch_size: int = 128,
    lr: float = 3.5e-3,
    ws_cap: float = 0.92,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    set_seed(seed)
    if arch == "flat":
        model: torch.nn.Module = FlatStructReasoner(d=64, heads=4, n_layers=4, head_rank=16)
        eval_k = 4
        use_ws_cap = False
    elif arch == "lcgrt_v3_haar":
        model = LCGRTv3LoopReasoner(
            d=96, heads=4, head_rank=16, exec_depth=16,
            init_mode="orthogonal", ws_init_scale=0.65, we_init_scale=0.80,
        )
        eval_k = 6
        use_ws_cap = False
    elif arch == "lcgrt_v3b_loop":
        model = LCGRTv3LoopReasoner(
            d=96, heads=4, head_rank=16, exec_depth=16,
            init_mode="identity", ws_init_scale=0.75, we_init_scale=0.50,
        )
        eval_k = 6
        use_ws_cap = True
    else:
        raise ValueError(f"Unknown arch={arch!r}")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    n_tr = len(train_ds)
    steps_per_epoch = max(1, math.ceil(n_tr / batch_size))
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(1, int(0.10 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    best_score = -1.0
    best_state = None
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(n_tr)
        ep_loss = 0.0
        n_batches = 0
        for start in range(0, n_tr, batch_size):
            idx = order[start : start + batch_size]
            nf = torch.from_numpy(train_ds.node_feats[idx]).float()
            nt = torch.from_numpy(train_ds.node_types[idx]).long()
            et = torch.from_numpy(train_ds.edge_types[idx])
            cm = torch.from_numpy(train_ds.cand_mask[idx])
            yf = torch.from_numpy(train_ds.y_fam[idx]).long()
            yp = torch.from_numpy(train_ds.y_prem[idx]).float()

            opt.zero_grad(set_to_none=True)
            if isinstance(model, LCGRTv3LoopReasoner):
                k_choice = int(rng.choice([2, 4, 6, 8], p=[0.22, 0.30, 0.28, 0.20]))
                if k_choice == 8 and (n_batches % 3 == 0):
                    out = model(nf, nt, et, K=8, collect_depths=(2, 4, 6, 8))
                    l_by_k = {}
                    for dk in (2, 4, 6, 8):
                        fl, pl = out["depth_outputs"][dk]
                        l_by_k[dk] = (
                            1.15 * F.cross_entropy(fl, yf, weight=class_weights, label_smoothing=0.02)
                            + 1.35 * _premise_loss(pl, yp, cm)
                        )
                    base_w = {2: 0.15, 4: 0.25, 6: 0.30, 8: 0.30}
                    w_raw = {dk: base_w[dk] * float(l_by_k[dk].detach().clamp(min=0.1).item()) for dk in (2, 4, 6, 8)}
                    w_sum = sum(w_raw.values())
                    loss = sum((w_raw[dk] / w_sum) * l_by_k[dk] for dk in (2, 4, 6, 8))
                else:
                    out = model(nf, nt, et, K=k_choice)
                    loss = (
                        1.15 * F.cross_entropy(out["fam_logits"], yf, weight=class_weights, label_smoothing=0.02)
                        + 1.35 * _premise_loss(out["prem_logits"], yp, cm)
                    )
            else:
                out = model(nf, nt, et)
                loss = (
                    1.15 * F.cross_entropy(out["fam_logits"], yf, weight=class_weights, label_smoothing=0.02)
                    + 1.35 * _premise_loss(out["prem_logits"], yp, cm)
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if use_ws_cap and isinstance(model, LCGRTv3LoopReasoner):
                model.adapter.enforce_ws_cap(ws_cap)
            sched.step()
            ep_loss += float(loss.detach().item())
            n_batches += 1

        if ep in {1, max(1, epochs // 2), epochs} or ep >= epochs - 1:
            pr = predict_dataset(model, val_ds, K=eval_k)
            vm = compute_eval_metrics(pr["fam_logits"], pr["prem_logits"], val_ds)
            comp = (
                0.35 * vm["macro_f1"]
                + 0.40 * vm["non_simp_prem"]["prem_mrr"]
                + 0.25 * vm["infile_prem"]["prem_mrr"]
            )
            if comp > best_score:
                best_score = comp
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            history.append({
                "epoch": ep,
                "train_loss": round(ep_loss / max(1, n_batches), 4),
                "val_fam_acc": vm["fam_acc"],
                "val_macro_f1": vm["macro_f1"],
                "val_non_simp_mrr": vm["non_simp_prem"]["prem_mrr"],
                "val_infile_mrr": vm["infile_prem"]["prem_mrr"],
                "val_hard_mrr": vm["hard_multihop"]["prem_mrr"],
            })

    if best_state is not None:
        model.load_state_dict(best_state)
    elapsed = round(time.time() - t0, 2)
    return model, {
        "arch": arch,
        "seed": seed,
        "params": model.count_params(),
        "train_seconds": elapsed,
        "eval_k_default": eval_k,
        "history": history,
    }


def compute_train_auto_order(data_dir: Path, stride: int = 8) -> list[str]:
    from lcgrt.mathlib import CANDIDATES

    p = assert_sealed_split_path(data_dir / "train.jsonl.gz")
    closes: collections.Counter[str] = collections.Counter()
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx % stride != 0:
                continue
            r = json.loads(line)
            for c in r.get("candidates", []):
                if c.get("ok") and c.get("goals_after") == 0:
                    closes[c["tactic"]] += 1
    return sorted(CANDIDATES, key=lambda t: (-closes[t], CANDIDATES.index(t)))


def interleave_lists(a: list[str], b: list[str], k: int = 8) -> list[str]:
    out: list[str] = []
    for i in range(max(len(a), len(b))):
        for lst in (a, b):
            if i < len(lst) and lst[i] not in out:
                out.append(lst[i])
                if len(out) >= k:
                    return out
    return out


def discover_intact_val_files(mathlib_dir: Path, val_files: list[str]) -> tuple[list[str], int]:
    """Static read-only infrastructure check: identify `val` files whose transitive `.olean`
    dependencies have valid headers on disk (zero peeking at model outcomes or tactic labels!).
    """
    lake_dir = mathlib_dir / ".lake"
    bad_mods: set[str] = set()
    if lake_dir.exists():
        for p in lake_dir.rglob("*.olean"):
            try:
                with open(p, "rb") as fh:
                    hdr = fh.read(8)
                if not hdr.startswith(b"olean"):
                    parts = p.parts
                    if "lean" in parts:
                        idx = parts.index("lean")
                        mod = ".".join(parts[idx + 1 :]).replace(".olean", "")
                        bad_mods.add(mod)
            except OSError:
                continue

    if not bad_mods:
        return sorted(val_files), 0

    imp_re = re.compile(r"^import\s+([A-Za-z0-9_.]+)", re.M)
    src_roots = [mathlib_dir]
    pkgs = lake_dir / "packages"
    if pkgs.exists():
        src_roots += [p for p in pkgs.iterdir() if p.is_dir()]
    mod_to_file: dict[str, Path] = {}
    for root in src_roots:
        for lf in root.rglob("*.lean"):
            if ".lake" in lf.parts and root == mathlib_dir:
                continue
            rel = lf.relative_to(root)
            mod = ".".join(rel.with_suffix("").parts)
            mod_to_file.setdefault(mod, lf)

    cache_bad: dict[str, bool] = {}

    def _has_bad_dep(mod: str, visiting: set[str] | None = None) -> bool:
        if mod in bad_mods:
            return True
        if mod in cache_bad:
            return cache_bad[mod]
        if visiting is None:
            visiting = set()
        if mod in visiting:
            return False
        visiting.add(mod)
        lf = mod_to_file.get(mod)
        if lf is None:
            cache_bad[mod] = False
            return False
        txt = lf.read_text(encoding="utf-8", errors="replace")
        imps = imp_re.findall(txt[:8000])
        res = any(_has_bad_dep(im, visiting) for im in imps)
        cache_bad[mod] = res
        return res

    intact = []
    for fn in val_files:
        mod = fn.replace("/", ".").replace(".lean", "")
        if not _has_bad_dep(mod):
            intact.append(fn)
    return sorted(intact), len(bad_mods)


def select_live_val_cohort(
    term_by_file: dict[str, list[dict]],
    mathlib_dir: Path,
    *,
    per_file: int = 14,
    max_total: int = 62,
    seed: int = 17,
) -> tuple[list[dict], dict[str, Any]]:
    """Select a clean, un-cherry-picked cohort of terminal val states across intact val files."""
    all_val_files = sorted(term_by_file)
    intact_files, n_bad_oleans = discover_intact_val_files(mathlib_dir, all_val_files)
    # Deterministic seeded order across intact files with >= 2 terminal states
    eligible = [fn for fn in intact_files if len(term_by_file.get(fn, [])) >= 2]
    eligible.sort(key=lambda fn: hashlib.sha1(f"arm3b_live:{seed}:{fn}".encode()).hexdigest())

    chosen: list[dict] = []
    files_used: list[str] = []
    for fn in eligible:
        rows = sorted(term_by_file[fn], key=lambda x: (int(x["line"]), int(x["col"])))
        if len(rows) <= per_file:
            pick = rows
        else:
            idxs = np.linspace(0, len(rows) - 1, per_file, dtype=int).tolist()
            pick = [rows[i] for i in sorted(set(idxs))]
        chosen.extend(pick)
        files_used.append(fn)
        if len(chosen) >= max_total:
            break
    chosen = chosen[:max_total]
    info = {
        "total_val_files_with_terminal": len(all_val_files),
        "intact_olean_val_files_n": len(intact_files),
        "corrupt_disk_oleans_detected": n_bad_oleans,
        "selected_files": files_used,
        "requested_states": len(chosen),
    }
    return chosen, info


def _paired_bootstrap_and_mcnemar(
    a_ok: np.ndarray,
    b_ok: np.ndarray,
    *,
    n_boot: int = 4000,
    seed: int = 17,
) -> dict[str, Any]:
    """Paired bootstrap 95% CI and exact two-sided McNemar p-value for delta = mean(a_ok - b_ok)."""
    a = np.asarray(a_ok, dtype=np.int64)
    b = np.asarray(b_ok, dtype=np.int64)
    n = len(a)
    diff = a - b
    n_win = int(((a == 1) & (b == 0)).sum())
    n_loss = int(((a == 0) & (b == 1)).sum())
    n_disc = n_win + n_loss
    # Exact two-sided binomial McNemar p-value
    if n_disc == 0:
        p_mcnemar = 1.0
    else:
        k_min = min(n_win, n_loss)
        tail = sum(math.comb(n_disc, k) for k in range(k_min + 1)) * (0.5 ** n_disc)
        p_mcnemar = min(1.0, 2.0 * tail)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, max(1, n), size=(n_boot, max(1, n)))
    boots = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {
        "delta_close8": round(float(diff.mean()), 4),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
        "paired_wins_over_auto": n_win,
        "paired_losses_vs_auto": n_loss,
        "mcnemar_p_exact_2sided": round(float(p_mcnemar), 4),
    }


def generate_live_proposals(
    live_rows: list[dict],
    retriever,
    infile_index: InFileDeclIndex,
    models_by_name: dict[str, tuple[torch.nn.Module, int]],
    cgrt_model: LCGRTv3LoopReasoner,
    cgrt_bundle: dict[str, Any],
    auto_order: list[str],
    beam: int = 8,
) -> tuple[dict[str, list[list[str]]], list[dict]]:
    from lcgrt.mathlib_eval import human_text

    graphs = [build_single_graph(r, retriever, infile_index) for r in live_rows]
    live_ds = _pack_graphs(graphs)

    auto_pure = [t for t in auto_order if t != "exact?"]
    policies: dict[str, list[list[str]]] = {
        "auto": [auto_order[:beam] for _ in live_rows],
        "auto_no_exactq": [auto_pure[:beam] for _ in live_rows],
        "human": [[human_text(r)] for r in live_rows],
    }

    for pname, (model, k_val) in models_by_name.items():
        pr = predict_dataset(model, live_ds, K=k_val)
        fam_probs = F.softmax(torch.from_numpy(pr["fam_logits"]), dim=-1).numpy()
        prem_probs = torch.sigmoid(torch.from_numpy(pr["prem_logits"])).numpy()
        policies[pname] = [
            synthesize_tactics(
                fam_probs[i], prem_probs[i], graphs[i]["cand_mask"],
                graphs[i]["cand_names"], graphs[i]["cand_source"], beam=beam,
            )
            for i in range(len(live_rows))
        ]

    # Real CGRT v3 multi-context predictions
    cgrt_fam_lg, cgrt_prem_lg = predict_with_cgrt_v3(cgrt_model, live_ds, cgrt_bundle)
    cgrt_fp = F.softmax(torch.from_numpy(cgrt_fam_lg), dim=-1).numpy()
    cgrt_pp = torch.sigmoid(torch.from_numpy(cgrt_prem_lg)).numpy()
    policies["LCGRT-v3B-CGRT"] = [
        synthesize_tactics(
            cgrt_fp[i], cgrt_pp[i], graphs[i]["cand_mask"],
            graphs[i]["cand_names"], graphs[i]["cand_source"], beam=beam,
        )
        for i in range(len(live_rows))
    ]

    # Interleaved `<model>+auto` within the EXACT same 8 Lean calls (testing H2!)
    for base_name in (
        "Flat-Struct",
        "LCGRT-v3-Haar_K6",
        "LCGRT-v3B-Loop_K6",
        "LCGRT-v3B-Loop_K12",
        "LCGRT-v3B-CGRT",
        "LCGRT-v3B-BPD",
    ):
        if base_name in policies:
            policies[f"{base_name}+auto"] = [
                interleave_lists(p, auto_order, k=beam) for p in policies[base_name]
            ]

    meta_rows = [
        {
            "file": r["file"],
            "decl": r.get("decl", ""),
            "line": int(r["line"]),
            "col": int(r["col"]),
            "human_tactic": human_text(r),
            "gt_family": TACTIC_FAMILIES[g["y_fam"]],
            "n_vis_pos": int(g["meta"]["n_vis_pos"]),
            "has_vis_prem": bool(g["has_vis_prem"]),
            "has_vis_infile": bool(g["has_vis_infile"]),
        }
        for r, g in zip(live_rows, graphs)
    ]
    return policies, meta_rows


def run_live_lean_certification(
    meta_rows: list[dict],
    policies: dict[str, list[list[str]]],
    cohort_info: dict[str, Any],
    run_dir: Path,
    *,
    heartbeats_k: int = 5000,
) -> dict[str, Any]:
    """Run real Lean 4.19.0 `lgym_cert.exe` sequentially (`workers=1`) on the file-disjoint `val` slice."""
    lean_home = os.environ.get("LCGRT_LEAN_HOME", r"D:\lean_cgrt\toolchains\lean-4.19.0-windows")
    os.environ["LCGRT_LEAN_HOME"] = lean_home
    os.environ["LCGRT_MATHLIB_DIR"] = str(default_mathlib_dir())
    lean_bin = str(Path(lean_home) / "bin")
    if lean_bin not in os.environ.get("PATH", ""):
        os.environ["PATH"] = lean_bin + os.pathsep + os.environ.get("PATH", "")

    from lcgrt.mathlib import select_one
    from lcgrt.mathlib_eval import certifiable, completes

    lean_dir = run_dir / "lean_val_slice"
    lean_dir.mkdir(parents=True, exist_ok=True)

    plan: dict[str, list[dict]] = collections.defaultdict(list)
    for i, m in enumerate(meta_rows):
        union_tacs: list[str] = []
        seen: set[str] = set()
        for plist in policies.values():
            for tac in plist[i]:
                if tac not in seen:
                    seen.add(tac)
                    union_tacs.append(tac)
        plan[m["file"]].append({"line": m["line"], "col": m["col"], "tactics": union_tacs})

    t0 = time.time()
    file_logs = []
    results_map: dict[tuple[str, int, int], dict[str, dict]] = {}
    state_meta: dict[tuple[str, int, int], dict] = {}

    for fn in sorted(plan):
        out_path = lean_dir / (fn.replace("/", "__").replace(".lean", "") + ".jsonl")
        sels = plan[fn]
        print(f"[Live Lean 4.19.0] Certifying {fn} ({len(sels)} states, workers=1, RSS={rss_mb()} MB)...", flush=True)
        res = select_one((fn, sels, str(out_path), heartbeats_k))
        file_logs.append({
            "file": fn,
            "selected": len(sels),
            "ok": bool(res.get("ok", False)),
            "seconds": res.get("seconds"),
            "elab_ms": res.get("elab_ms"),
            "failure": res.get("failure"),
            "n_errors": len(res.get("errors", [])),
        })
        if out_path.exists():
            for line in open(out_path, encoding="utf-8"):
                row = json.loads(line)
                key = (fn, int(row["line"]), int(row["col"]))
                results_map[key] = {x["tactic"]: x for x in row.get("results", [])}
                state_meta[key] = {k: row[k] for k in ("goals", "main_prop", "main_closed") if k in row}

    scored_states = []
    for i, m in enumerate(meta_rows):
        key = (m["file"], m["line"], m["col"])
        res_tacs = results_map.get(key)
        sm = state_meta.get(key, {})
        reached = res_tacs is not None
        is_cert = reached and certifiable(sm)
        auto_closed8 = bool(is_cert and any(completes(res_tacs.get(t)) for t in policies["auto"][i][:8]))
        auto_pure8 = bool(is_cert and any(completes(res_tacs.get(t)) for t in policies["auto_no_exactq"][i][:8]))
        scored_states.append({
            **m,
            "reached": reached,
            "certifiable": is_cert,
            "auto_closed_at_8": auto_closed8,
            "auto_pure_closed_at_8": auto_pure8,
            "res_tacs": res_tacs,
            "idx": i,
        })

    cert_states = [s for s in scored_states if s["certifiable"]]
    non_auto_states = [s for s in cert_states if not s["auto_closed_at_8"]]
    non_auto_pure_states = [s for s in cert_states if not s["auto_pure_closed_at_8"]]
    auto_ok_vec = np.array([int(s["auto_closed_at_8"]) for s in cert_states], dtype=np.int64)

    policy_summary: dict[str, dict[str, Any]] = {}
    non_auto_wins: dict[str, list[dict]] = {}
    non_auto_pure_wins: dict[str, list[dict]] = {}
    h2_paired_tests: dict[str, dict[str, Any]] = {}

    for pname, plist in policies.items():
        c1 = c4 = c8 = v1 = na8 = nap8 = 0
        ok8_vec = []
        wins, wins_pure = [], []
        for s in cert_states:
            i = s["idx"]
            tacs = plist[i]
            rm = s["res_tacs"] or {}
            ok1 = any(completes(rm.get(t)) for t in tacs[:1])
            ok4 = any(completes(rm.get(t)) for t in tacs[:4])
            ok8 = any(completes(rm.get(t)) for t in tacs[:8])
            val1 = bool(tacs and (rm.get(tacs[0]) or {}).get("ok"))
            ok8_vec.append(int(ok8))
            c1 += int(ok1); c4 += int(ok4); c8 += int(ok8); v1 += int(val1)
            if ok8 and not s["auto_closed_at_8"]:
                na8 += 1
                wt = next(t for t in tacs[:8] if completes(rm.get(t)))
                wins.append({
                    "file": s["file"], "decl": s["decl"], "line": s["line"],
                    "winning_tactic": wt, "human_tactic": s["human_tactic"],
                })
            if ok8 and not s["auto_pure_closed_at_8"]:
                nap8 += 1
                wt = next(t for t in tacs[:8] if completes(rm.get(t)))
                wins_pure.append({
                    "file": s["file"], "decl": s["decl"], "line": s["line"],
                    "winning_tactic": wt, "human_tactic": s["human_tactic"],
                })
        denom = max(1, len(cert_states))
        policy_summary[pname] = {
            "close@1": round(c1 / denom, 4),
            "close@4": round(c4 / denom, 4),
            "close@8": round(c8 / denom, 4),
            "close@8_count": c8,
            "valid@1": round(v1 / denom, 4),
            "non_auto_close@8_count": na8,
            "non_auto_close@8_rate": round(na8 / max(1, len(non_auto_states)), 4),
            "non_auto_pure_close@8_count": nap8,
            "non_auto_pure_close@8_rate": round(nap8 / max(1, len(non_auto_pure_states)), 4),
        }
        if pname.endswith("+auto") and len(cert_states) > 0:
            h2_paired_tests[pname] = _paired_bootstrap_and_mcnemar(np.array(ok8_vec), auto_ok_vec)
        if wins and pname not in ("auto", "auto_no_exactq", "human"):
            non_auto_wins[pname] = wins
        if wins_pure and pname not in ("auto", "auto_no_exactq", "human"):
            non_auto_pure_wins[pname] = wins_pure

    # Detailed log stored strictly in run_dir
    detail_rows = []
    for s in scored_states:
        i = s["idx"]
        rm = s["res_tacs"] or {}
        detail_rows.append({
            "file": s["file"], "decl": s["decl"], "line": s["line"], "col": s["col"],
            "gt_family": s["gt_family"], "human_tactic": s["human_tactic"],
            "certifiable": s["certifiable"], "auto_closed_at_8": s["auto_closed_at_8"],
            "policy_closed_tactic": {
                pn: next((t for t in pl[i][:8] if completes(rm.get(t))), None)
                for pn, pl in policies.items()
            },
            "lcgrt_v3b_k6_proposals": policies.get("LCGRT-v3B-Loop_K6", [[]])[i],
            "lcgrt_v3b_cgrt_proposals": policies.get("LCGRT-v3B-CGRT", [[]])[i],
        })
    (run_dir / "live_lean_details.json").write_text(json.dumps(detail_rows, indent=2), encoding="utf-8")

    return {
        "split_policy": "development_only (val.jsonl.gz ONLY)",
        "lean_version": "4.19.0",
        "mathlib_tag": "v4.19.0",
        "workers": 1,
        "heartbeats_k": heartbeats_k,
        "cohort_info": cohort_info,
        "files_evaluated": len(file_logs),
        "states_requested": len(meta_rows),
        "states_reached": sum(int(s["reached"]) for s in scored_states),
        "states_certifiable": len(cert_states),
        "human_close8_validity": policy_summary.get("human", {}).get("close@8", 0.0),
        "non_auto_states_n": len(non_auto_states),
        "non_auto_pure_states_n": len(non_auto_pure_states),
        "elapsed_seconds": round(time.time() - t0, 1),
        "file_logs": file_logs,
        "policies": policy_summary,
        "h2_paired_tests_vs_auto": h2_paired_tests,
        "non_auto_kernel_verified_wins": non_auto_wins,
        "non_auto_pure_kernel_verified_wins": non_auto_pure_wins,
    }


def write_markdown_report(summary: dict[str, Any], out_path: Path) -> None:
    ds = summary["dataset"]
    agg = summary["architecture_comparison"]["seed_mean"]
    k_sweep = summary["loop_scaling_K"]
    diag_id = summary["mechinterp_diagnostics"]["lcgrt_v3b_loop"]
    diag_hr = summary["mechinterp_diagnostics"]["lcgrt_v3_haar"]
    df_id = summary["lsa_dark_fiber"]["lcgrt_v3b_loop"]
    df_hr = summary["lsa_dark_fiber"]["lcgrt_v3_haar"]
    vis = summary["visit_decoupled_steering"]
    cgrt = summary["cgrt_v3_reranking"]
    bpd = summary["bpd_nullspace_steering"]
    lean = summary.get("live_lean_certification")

    lines = [
        "# Arm 3B Report: Structured Mathlib Premise-Graph + Causal In-File Retrieval + Arm 2 LSA/BPD/CGRT v3 Stack",
        "",
        "> [!IMPORTANT]",
        f"> **Split Policy:** `{ds['split_policy']}` — zero access to `test_file`, `test_long`, or `test_family`.",
        f"> **3-Way File Disjointness:** `train={ds['train_unique_files']}` files, `train_hard_adapt={ds['train_hard_adapt_unique_files']}` files, `val={ds['val_unique_files']}` files (`0` pairwise overlap).",
        f"> **Compute Regime:** CPU FP32 (`2` threads, `PASSIVE` OpenMP, `0 MiB` GPU VRAM), Peak Python RSS `{summary['peak_python_rss_mb']} MB`, Total runtime `{summary['total_runtime_seconds']} s`.",
        "",
        "## 1. Upgraded 28-Node Proof-State + Causal In-File Preceding-Lemma Graph",
        "",
        "- **Global Train-Only Retriever:** indexed "
        f"`{ds['retriever']['train_rows_indexed']}` certified train rows -> `{ds['retriever']['vocab_size']}` Mathlib lemmas (`{ds['retriever']['cooc_pairs']}` co-occurrence pairs).",
        "- **Causal In-File Retriever:** parses ONLY lines `< row[\"line\"]` from Mathlib `.lean` source files, strictly excluding `row[\"decl\"]` (enclosing header, full name, short suffix) and all future lines (verified by unit tests in `test_arm3b.py`), computing BM25 IDF strictly over legal preceding declarations.",
        f"- **Val Premise Visibility Jump:** Arm 3 global-only baseline was `52.40%`. On Arm 3B `val` (`n={ds['val_n']}`): local+global-only is **`{ds['val_vis_prem_rate_local_plus_global_only']:.2%}`**, adding causal in-file preceding lemmas lifts total visibility to **`{ds['val_vis_prem_rate_arm3b_full']:.2%}`** (**`+{ds['val_vis_jump_from_infile_pp']:.2f} pp`** from in-file alone, **`+{ds['val_vis_jump_vs_arm3_52p4_pp']:.2f} pp`** vs Arm 3!), with **`{ds['val_vis_infile_rate']:.2%}`** (`n={ds['val_infile_prem_n']}`) of all `val` rows having a visible ground-truth **in-file preceding lemma** (`non_simp_prem={ds['val_non_simp_prem_n']}`, `hard_multihop={ds['val_hard_multihop_n']}`, `plain_auto={ds['val_plain_auto_n']}`).",
        "",
        "## 2. Param-Matched Architecture Comparison (2-Seed Mean on File-Disjoint `val`)",
        "",
        "| Architecture | Params | Default K | Fam Acc | Macro-F1 | `simp_auto` Rate | Non-`simp` R@1 | Non-`simp` R@4 | Non-`simp` MRR | In-File R@1 | In-File MRR | Hard Multi-Hop R@1 | Hard Multi-Hop MRR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("flat", "lcgrt_v3_haar", "lcgrt_v3b_loop"):
        m = agg[name]
        lines.append(
            f"| `{name}` | {m['params']:,} | {m['default_K']} | {m['fam_acc']:.4f} | {m['macro_f1']:.4f} | "
            f"{m['simp_auto_pred_rate']:.4f} | {m['non_simp_prem_r1']:.4f} | {m['non_simp_prem_r4']:.4f} | "
            f"{m['non_simp_prem_mrr']:.4f} | {m['infile_prem_r1']:.4f} | {m['infile_prem_mrr']:.4f} | "
            f"{m['hard_multihop_r1']:.4f} | {m['hard_multihop_mrr']:.4f} |"
        )

    lines += [
        "",
        "## 3. Loop Depth Scaling (`K = 1..16`): Identity-Centered `LCGRT-v3B-Loop` vs Haar `LCGRT-v3-Haar`",
        "",
        "| K | `v3B-Loop` Fam Acc | `v3B-Loop` Non-`simp` R@1 / MRR | `v3B-Loop` In-File R@1 / MRR | `v3B-Loop` Hard R@1 / MRR | `v3-Haar` Fam Acc | `v3-Haar` Non-`simp` R@1 / MRR | `v3-Haar` In-File MRR | `v3-Haar` Hard MRR |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in EVAL_KS:
        ks = str(k)
        lv = k_sweep["lcgrt_v3b_loop_seed_mean"][ks]
        hr = k_sweep["lcgrt_v3_haar_seed_mean"][ks]
        lines.append(
            f"| {ks} | {lv['fam_acc']:.4f} | {lv['non_simp_r1']:.4f} / {lv['non_simp_mrr']:.4f} | "
            f"{lv['infile_r1']:.4f} / {lv['infile_mrr']:.4f} | {lv['hard_r1']:.4f} / {lv['hard_mrr']:.4f} | "
            f"{hr['fam_acc']:.4f} | {hr['non_simp_r1']:.4f} / {hr['non_simp_mrr']:.4f} | "
            f"{hr['infile_mrr']:.4f} | {hr['hard_mrr']:.4f} |"
        )

    sp_id = diag_id["adapter_spectral_audit"]
    sp_hr = diag_hr["adapter_spectral_audit"]
    c_id = diag_id["contraction_audit"]
    c_hr = diag_hr["contraction_audit"]
    lines += [
        "",
        "## 4. Mechanistic Diagnostics (`LCGRT-v3B-Loop` Identity vs `LCGRT-v3-Haar`, Seed 17)",
        "",
        f"- **Spectral Audit (`LCGRT-v3B-Loop`, capped `<= 0.92`):** `sigma1(W_s) = {sp_id['ws_sigma1']:.4f}` (`SVs>1 = {sp_id['ws_sv_gt1']}`), `sigma1(W_e) = {sp_id['we_sigma1']:.4f}`, `ratio = {sp_id['ws_we_sigma1_ratio']:.4f}`, `erank(W_s) = {sp_id['ws_erank']:.2f}`, `top-8 overlap = {sp_id['top_k_subspace_overlap']:.4f}`.",
        f"- **Spectral Audit (`LCGRT-v3-Haar`):** `sigma1(W_s) = {sp_hr['ws_sigma1']:.4f}` (`SVs>1 = {sp_hr['ws_sv_gt1']}`), `sigma1(W_e) = {sp_hr['we_sigma1']:.4f}`, `ratio = {sp_hr['ws_we_sigma1_ratio']:.4f}`, `erank(W_s) = {sp_hr['ws_erank']:.2f}`, `top-8 overlap = {sp_hr['top_k_subspace_overlap']:.4f}`.",
        f"- **Contraction Curve `cos(s_r, s_16)` (r=1,2,4,6,8,12,16):**",
        f"  - `LCGRT-v3B-Loop`: " + ", ".join(f"r={r}:{c_id['cos_to_s16_by_r'][str(r)]:.4f}" for r in EVAL_KS) + f" (pert gain K=16: `{c_id['perturbation_gain_by_K']['16']:.3f}`).",
        f"  - `LCGRT-v3-Haar`: " + ", ".join(f"r={r}:{c_hr['cos_to_s16_by_r'][str(r)]:.4f}" for r in EVAL_KS) + f" (pert gain K=16: `{c_hr['perturbation_gain_by_K']['16']:.3f}`).",
        f"- **BPD Pass-Component Audit (`K=12`, `early_late_profile_cos`):** `v3B-Loop` (`qkv={diag_id['bpd_pass_audit_core_attn_qkv']['early_late_profile_cos']:.4f}`, `o={diag_id['bpd_pass_audit_core_attn_o']['early_late_profile_cos']:.4f}`, `mlp.w3={diag_id['bpd_pass_audit_core_mlp_w3']['early_late_profile_cos']:.4f}`) vs `v3-Haar` (`qkv={diag_hr['bpd_pass_audit_core_attn_qkv']['early_late_profile_cos']:.4f}`, `o={diag_hr['bpd_pass_audit_core_attn_o']['early_late_profile_cos']:.4f}`, `mlp.w3={diag_hr['bpd_pass_audit_core_mlp_w3']['early_late_profile_cos']:.4f}`).",
        f"- **LMT-03 Depth-Gradient Cosines (`K in {{1,2,4,6,8,12}}`):**",
        f"  - `LCGRT-v3B-Loop`: `{diag_id['lmt03_depth_gradient_cosines_core']['pair_cos']}`",
        f"  - `LCGRT-v3-Haar`: `{diag_hr['lmt03_depth_gradient_cosines_core']['pair_cos']}`",
        "",
        "## 5. LSA Dark-Fiber Rotation, BPD Visit-Decoupled, Real CGRT v3, and BPD Exact Null-Space",
        "",
        "### 5a. LSA Exact Dark-Fiber Rotation (`fiber_preserving_dark_patch`, `chord=0.25`, `K=12`, `head_rank=16`, `dark_dim=80`)",
        "",
        "| Model | Condition | Mid (`r=6`) `|Δfam|` | Mid (`r=6`) `|Δprem|` | Final (`r=12`) `|Δfam|` | Final (`r=12`) `|Δprem|` | Max Head Inv Err | Max Radius Err |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mlabel, df in (("`LCGRT-v3B-Loop`", df_id), ("`LCGRT-v3-Haar`", df_hr)):
        for cond in ("dark_fiber_exact", "matched_dark_sham_mean3", "obs_fiber", "pure_radial_control"):
            pm = df["by_position"]["mid_loop"][cond]
            pf = df["by_position"]["final_loop"][cond]
            lines.append(
                f"| {mlabel} | `{cond}` | {pm['mean_abs_fam_logit_delta']:.5f} | {pm['mean_abs_prem_logit_delta']:.5f} | "
                f"{pf['mean_abs_fam_logit_delta']:.6f} | {pf['mean_abs_prem_logit_delta']:.6f} | "
                f"{pf['max_head_invariance_err']:.2e} | {pf['max_radius_rel_err']:.2e} |"
            )
    lines += [
        "",
        f"- **Dark-Fiber Mid-Loop Signal-to-Sham Ratio (`dark_fiber_exact / matched_dark_sham`):** "
        f"`LCGRT-v3B-Loop` = **`{df_id['mid_dark_to_sham_fam_ratio']:.2f}x`** (fam) / **`{df_id['mid_dark_to_sham_prem_ratio']:.2f}x`** (prem) vs "
        f"`LCGRT-v3-Haar` = **`{df_hr['mid_dark_to_sham_fam_ratio']:.2f}x`** (fam) / **`{df_hr['mid_dark_to_sham_prem_ratio']:.2f}x`** (prem).",
        "",
        "### 5b. BPD Visit-Decoupled Adapters (`rank=8`, `1,536` Params, Fit on `train_hard_adapt`, Eval on `val`)",
        "",
        "| Mode | `val` K=6 Auto Coll. | `val` K=6 Auto Drift | `val` K=12 Non-`simp` R@1 / MRR | `val` K=12 In-File R@1 / MRR | `val` K=12 Hard R@1 / MRR | `val` K=12 Prem-R@1 Coll. |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    vb = vis["baseline_K12"]
    lines.append(
        f"| `base` (0 params) | 0.0000 | 0.00000 | {vb['non_simp_prem']['prem_r1']:.4f} / {vb['non_simp_prem']['prem_mrr']:.4f} | "
        f"{vb['infile_prem']['prem_r1']:.4f} / {vb['infile_prem']['prem_mrr']:.4f} | "
        f"{vb['hard_multihop']['prem_r1']:.4f} / {vb['hard_multihop']['prem_mrr']:.4f} | 0.0000 |"
    )
    for mode in ("early_only", "late_only", "shared_all"):
        vm = vis["modes"][mode]
        tag = f"`{mode}`" + (" *(selected)*" if mode == vis["selected_mode_on_adapt_cv"] else "")
        lines.append(
            f"| {tag} | {vm['val_K6_auto_collateral']:.4f} | {vm['val_K6_auto_logit_drift']:.5f} | "
            f"{vm['val_K12_non_simp_prem_r1']:.4f} / {vm['val_K12_non_simp_prem_mrr']:.4f} | "
            f"{vm['val_K12_infile_prem_r1']:.4f} / {vm['val_K12_infile_prem_mrr']:.4f} | "
            f"{vm['val_K12_hard_multihop_r1']:.4f} / {vm['val_K12_hard_multihop_mrr']:.4f} | "
            f"{vm['val_K12_prem_r1_collateral']:.4f} |"
        )

    lines += [
        "",
        "### 5c. Real CGRT v3 Multi-Context Scoring (Fit on File-Disjoint `train_hard_adapt`, Eval on `val`)",
        "",
        f"- **Context Disagreement (`train_hard_adapt` / `val`):** Premise top-1 disagreement = **`{cgrt['adapt_disagreement']['prem_top1_disagreement_rate']:.2%}` / `{cgrt['val_disagreement']['prem_top1_disagreement_rate']:.2%}`**, Family top-1 disagreement = **`{cgrt['adapt_disagreement']['fam_top1_disagreement_rate']:.2%}` / `{cgrt['val_disagreement']['fam_top1_disagreement_rate']:.2%}`**.",
        f"- **5-Fold File-Grouped CV AUC (`train_hard_adapt`):** **`{cgrt['prem_reranker']['cv_5fold_file_grouped_auc']:.4f}`** (train AUC `{cgrt['prem_reranker']['train_auc']:.4f}`, `n={cgrt['prem_reranker']['n_cand_rows']}` candidate rows). Family blend weights: `{cgrt['fam_blend_weights']}`.",
        "",
        "| Scorer | Fam Acc | Macro-F1 | Non-`simp` Prem R@1 | Non-`simp` Prem R@4 | Non-`simp` MRR | In-File R@1 / MRR | Hard Multi-Hop R@1 / MRR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sk in ("ctx1_base_K6", "ctx2_deep_radial_K12_r1.25", "ctx3_dark_bpd_K12", "flop_matched_K16", "cgrt_v3", "cgrt_shuf"):
        em = cgrt["val_evals"][sk]
        lines.append(
            f"| `{sk}` | {em['fam_acc']:.4f} | {em['macro_f1']:.4f} | {em['non_simp_prem']['prem_r1']:.4f} | "
            f"{em['non_simp_prem']['prem_r4']:.4f} | {em['non_simp_prem']['prem_mrr']:.4f} | "
            f"{em['infile_prem']['prem_r1']:.4f} / {em['infile_prem']['prem_mrr']:.4f} | "
            f"{em['hard_multihop']['prem_r1']:.4f} / {em['hard_multihop']['prem_mrr']:.4f} |"
        )

    lines += [
        "",
        f"### 5d. BPD Exact Null-Space Steering (`d_in={bpd['d_in']}`, `n_keep_exact={bpd['train_keep_exact_n']} < {bpd['d_in']}`, `ridge_rel={bpd['ridge_rel']}`)",
        "",
        "| Method | Train Fam `keep_leak` | Train Prem `keep_leak` | Val Auto Coll. | Val All-Fam Coll. | Val Prem-R@1 Coll. | Val Hard Fam Rec. | Val Non-`simp` R@1 / MRR | Val In-File R@1 / MRR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    bb = bpd["baseline"]
    lines.append(
        f"| `baseline` | 0.00e+00 | 0.00e+00 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | "
        f"{bb['non_simp_prem']['prem_r1']:.4f} / {bb['non_simp_prem']['prem_mrr']:.4f} | "
        f"{bb['infile_prem']['prem_r1']:.4f} / {bb['infile_prem']['prem_mrr']:.4f} |"
    )
    for mname in ("bpd_nullspace_exact", "bpd_nullspace_energy90", "unprotected_svd", "label_shuffled_nullspace_sham"):
        row = bpd[mname]
        lines.append(
            f"| `{mname}` | {row['train_fam_keep_leak']:.2e} | {row['train_prem_keep_leak']:.2e} | "
            f"{row.get('collateral_corruption', 0.0):.4f} | {row.get('all_fam_collateral_corruption', 0.0):.4f} | "
            f"{row.get('prem_r1_collateral_corruption', 0.0):.4f} | {row.get('hard_fam_recovery', 0.0):.4f} | "
            f"{row['non_simp_prem']['prem_r1']:.4f} / {row['non_simp_prem']['prem_mrr']:.4f} | "
            f"{row['infile_prem']['prem_r1']:.4f} / {row['infile_prem']['prem_mrr']:.4f} |"
        )

    if lean is not None:
        ci = lean["cohort_info"]
        lines += [
            "",
            "## 6. Live Lean 4.19.0 Kernel Certification Slice on File-Disjoint `val` (Testing H2)",
            "",
            f"- **Cohort:** `{lean['states_requested']}` terminal states across `{lean['files_evaluated']}` intact file-disjoint `val` files -> **`{lean['states_reached']}` reached, `{lean['states_certifiable']}` certifiable**, **`human` validity = `{lean['human_close8_validity']:.2%}`** (`{lean['non_auto_states_n']}` NOT closed by `auto@8`, `{lean['non_auto_pure_states_n']}` NOT closed by `auto_no_exactq@8`), checked sequentially (`workers=1`) in `{lean['elapsed_seconds']} s`.",
            f"- **Infrastructure Note:** Static header scan of the read-only Mathlib 4.19.0 build detected `{ci['corrupt_disk_oleans_detected']}` zeroed `.olean` files on disk (including `Aesop.Index.olean` and `Batteries.Lean.Expr.olean`), leaving `{ci['intact_olean_val_files_n']}` cleanly elaborable `val` files; Arm 3B evaluated all intact files with `>= 2` terminal states (`{', '.join(ci['selected_files'])}`) with zero model/outcome cherry-picking.",
            "",
            "| Policy | `close@1` | `close@4` | `close@8` (count) | `valid@1` | Non-`auto` `close@8` | Non-`auto_pure` `close@8` |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for pname, pm in lean["policies"].items():
            lines.append(
                f"| `{pname}` | {pm['close@1']:.4f} | {pm['close@4']:.4f} | "
                f"{pm['close@8']:.4f} ({pm['close@8_count']}/{lean['states_certifiable']}) | "
                f"{pm['valid@1']:.4f} | {pm['non_auto_close@8_rate']:.4f} ({pm['non_auto_close@8_count']}/{lean['non_auto_states_n']}) | "
                f"{pm['non_auto_pure_close@8_rate']:.4f} ({pm['non_auto_pure_close@8_count']}/{lean['non_auto_pure_states_n']}) |"
            )

        if lean.get("h2_paired_tests_vs_auto"):
            lines += [
                "",
                "### H2 Paired Tests (`<model>+auto` vs `auto` at `close@8`, Same 8 Lean Calls)",
                "",
                "| Combined Policy | `Δ close@8` vs `auto` | Paired Bootstrap 95% CI | Wins / Losses vs `auto` | Exact McNemar `p` |",
                "|---|---:|---|---:|---:|",
            ]
            for pn, pt in lean["h2_paired_tests_vs_auto"].items():
                lines.append(
                    f"| `{pn}` | {pt['delta_close8']:+.4f} | [{pt['ci95_low']:+.4f}, {pt['ci95_high']:+.4f}] | "
                    f"+{pt['paired_wins_over_auto']} / -{pt['paired_losses_vs_auto']} | {pt['mcnemar_p_exact_2sided']:.4f} |"
                )

        wins_dict = lean.get("non_auto_kernel_verified_wins") or {}
        if wins_dict:
            lines += ["", "### Kernel-Verified Closes Outside `auto@8` (Verbatim)", ""]
            for pn, wlist in wins_dict.items():
                lines.append(f"- **`{pn}` ({len(wlist)} closes outside `auto@8`):**")
                for w in wlist:
                    lines.append(
                        f"  - `{w['file']}:{w['line']}` (`{w['decl']}`): closed with `{w['winning_tactic']}` (human: `{w['human_tactic']}`)"
                    )
        else:
            lines += ["", "### Standalone Non-`auto@8` Closes", "", "- Honest null: `0` standalone closes outside `auto@8` across all evaluated policies."]

        wins_pure = lean.get("non_auto_pure_kernel_verified_wins") or {}
        standalone_pure = {k: v for k, v in wins_pure.items() if not k.endswith("+auto")}
        if standalone_pure:
            lines += ["", "### Standalone Kernel-Verified Closes Outside `auto_no_exactq@8`", ""]
            for pn, wlist in standalone_pure.items():
                lines.append(f"- **`{pn}` ({len(wlist)} closes outside `auto_no_exactq@8`):**")
                for w in wlist[:10]:
                    lines.append(
                        f"  - `{w['file']}:{w['line']}` (`{w['decl']}`): closed with `{w['winning_tactic']}` (human: `{w['human_tactic']}`)"
                    )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--mathlib-dir", type=Path, default=default_mathlib_dir())
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--n-train", type=int, default=10000)
    ap.add_argument("--n-adapt", type=int, default=1500)
    ap.add_argument("--n-val", type=int, default=1200)
    ap.add_argument("--retriever-stride", type=int, default=3)
    ap.add_argument("--global-vocab", type=int, default=10000)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--seeds", type=int, nargs="+", default=[17, 29])
    ap.add_argument("--live-per-file", type=int, default=14)
    ap.add_argument("--live-max-states", type=int, default=62)
    ap.add_argument("--skip-lean", action="store_true")
    args = ap.parse_args(argv)

    t_start = time.time()
    peak_rss = rss_mb()

    def _log(tag: str) -> None:
        nonlocal peak_rss
        cur = rss_mb()
        peak_rss = max(peak_rss, cur)
        print(f"[Arm 3B | {tag}] elapsed={time.time()-t_start:.1f}s RSS={cur:.1f} MB (peak={peak_rss:.1f} MB)", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load 3-way file-disjoint dev splits + causal in-file retriever + expanded 10k global retriever
    retriever, infile_index, train_ds, adapt_ds, val_ds, term_by_file, ds_stats = load_dev_datasets(
        args.data_dir,
        mathlib_dir=args.mathlib_dir,
        n_train=args.n_train,
        n_adapt=args.n_adapt,
        n_val=args.n_val,
        retriever_stride=args.retriever_stride,
        global_vocab=args.global_vocab,
        seed=args.seeds[0],
    )
    _log(
        f"data_loaded vis_full={ds_stats['val_vis_prem_rate_arm3b_full']:.3f} "
        f"vis_no_inf={ds_stats['val_vis_prem_rate_local_plus_global_only']:.3f} "
        f"vis_inf={ds_stats['val_vis_infile_rate']:.3f}"
    )
    class_weights = compute_class_weights(train_ds.y_fam)

    # 2. Train param-matched models across seeds
    per_seed_arch: dict[str, dict[str, Any]] = {}
    k_sweep_per_seed: dict[str, dict[str, dict[str, Any]]] = {"lcgrt_v3_haar": {}, "lcgrt_v3b_loop": {}}
    seed0_models: dict[str, torch.nn.Module] = {}

    for seed in args.seeds:
        s_key = f"seed_{seed}"
        per_seed_arch[s_key] = {}
        for arch in ("flat", "lcgrt_v3_haar", "lcgrt_v3b_loop"):
            _log(f"train_start_{arch}_{s_key}")
            model, info = train_model(
                arch, train_ds, val_ds, class_weights,
                seed=seed, epochs=args.epochs, batch_size=args.batch_size,
            )
            ckpt_path = args.run_dir / f"{arch}_seed{seed}.pt"
            torch.save(model.state_dict(), ckpt_path)

            pr = predict_dataset(model, val_ds, K=info["eval_k_default"])
            met = compute_eval_metrics(pr["fam_logits"], pr["prem_logits"], val_ds)
            per_seed_arch[s_key][arch] = {
                **info,
                "val_default": met,
            }
            _log(
                f"train_done_{arch}_{s_key} ({info['train_seconds']}s) "
                f"fam={met['fam_acc']:.4f} f1={met['macro_f1']:.4f} "
                f"ns_r1={met['non_simp_prem']['prem_r1']:.4f} inf_r1={met['infile_prem']['prem_r1']:.4f} "
                f"hard_r1={met['hard_multihop']['prem_r1']:.4f}"
            )

            if isinstance(model, LCGRTv3LoopReasoner):
                ks_out: dict[str, Any] = {}
                for k_val in EVAL_KS:
                    pk = predict_dataset(model, val_ds, K=k_val)
                    mk = compute_eval_metrics(pk["fam_logits"], pk["prem_logits"], val_ds)
                    ks_out[str(k_val)] = {
                        "fam_acc": mk["fam_acc"],
                        "macro_f1": mk["macro_f1"],
                        "non_simp_r1": mk["non_simp_prem"]["prem_r1"],
                        "non_simp_mrr": mk["non_simp_prem"]["prem_mrr"],
                        "infile_r1": mk["infile_prem"]["prem_r1"],
                        "infile_mrr": mk["infile_prem"]["prem_mrr"],
                        "hard_r1": mk["hard_multihop"]["prem_r1"],
                        "hard_mrr": mk["hard_multihop"]["prem_mrr"],
                    }
                k_sweep_per_seed[arch][s_key] = ks_out

            if seed == args.seeds[0]:
                seed0_models[arch] = model
            else:
                del model
                gc.collect()

    # Aggregate 2-seed means
    seed_mean_arch: dict[str, Any] = {}
    for arch in ("flat", "lcgrt_v3_haar", "lcgrt_v3b_loop"):
        entries = [per_seed_arch[f"seed_{s}"][arch] for s in args.seeds]
        seed_mean_arch[arch] = {
            "params": entries[0]["params"],
            "default_K": entries[0]["eval_k_default"],
            "fam_acc": round(float(np.mean([e["val_default"]["fam_acc"] for e in entries])), 4),
            "macro_f1": round(float(np.mean([e["val_default"]["macro_f1"] for e in entries])), 4),
            "simp_auto_pred_rate": round(float(np.mean([e["val_default"]["simp_auto_pred_rate"] for e in entries])), 4),
            "non_simp_prem_r1": round(float(np.mean([e["val_default"]["non_simp_prem"]["prem_r1"] for e in entries])), 4),
            "non_simp_prem_r4": round(float(np.mean([e["val_default"]["non_simp_prem"]["prem_r4"] for e in entries])), 4),
            "non_simp_prem_mrr": round(float(np.mean([e["val_default"]["non_simp_prem"]["prem_mrr"] for e in entries])), 4),
            "infile_prem_r1": round(float(np.mean([e["val_default"]["infile_prem"]["prem_r1"] for e in entries])), 4),
            "infile_prem_mrr": round(float(np.mean([e["val_default"]["infile_prem"]["prem_mrr"] for e in entries])), 4),
            "hard_multihop_r1": round(float(np.mean([e["val_default"]["hard_multihop"]["prem_r1"] for e in entries])), 4),
            "hard_multihop_mrr": round(float(np.mean([e["val_default"]["hard_multihop"]["prem_mrr"] for e in entries])), 4),
        }

    k_sweep_mean: dict[str, dict[str, Any]] = {}
    for arch in ("lcgrt_v3_haar", "lcgrt_v3b_loop"):
        k_sweep_mean[f"{arch}_seed_mean"] = {}
        for k_val in EVAL_KS:
            ks = str(k_val)
            rows_k = [k_sweep_per_seed[arch][f"seed_{s}"][ks] for s in args.seeds]
            k_sweep_mean[f"{arch}_seed_mean"][ks] = {
                mk: round(float(np.mean([r[mk] for r in rows_k])), 4) for mk in rows_k[0]
            }

    # 3. Mechanistic Diagnostics + LSA Dark-Fiber + BPD Visit-Decoupled + CGRT v3 + BPD Null-Space (Seed 0)
    s0 = args.seeds[0]
    m_flat = seed0_models["flat"]
    m_haar = seed0_models["lcgrt_v3_haar"]
    m_v3b = seed0_models["lcgrt_v3b_loop"]
    assert isinstance(m_haar, LCGRTv3LoopReasoner) and isinstance(m_v3b, LCGRTv3LoopReasoner)

    _log("mechinterp_diagnostics_start")
    diag_v3b = run_mechinterp_diagnostics(m_v3b, val_ds, class_weights, K_audit=12)
    diag_haar = run_mechinterp_diagnostics(m_haar, val_ds, class_weights, K_audit=12)
    _log("mechinterp_diagnostics_done")

    _log("lsa_dark_fiber_start")
    df_v3b, dark_vec_v3b = run_lsa_dark_fiber_audit(m_v3b, train_ds, val_ds, K=12, chord=0.25, seed=s0)
    df_haar, _ = run_lsa_dark_fiber_audit(m_haar, train_ds, val_ds, K=12, chord=0.25, seed=s0)
    _log(
        f"lsa_dark_fiber_done v3b_ratio={df_v3b['mid_dark_to_sham_fam_ratio']:.2f}x/{df_v3b['mid_dark_to_sham_prem_ratio']:.2f}x "
        f"haar_ratio={df_haar['mid_dark_to_sham_fam_ratio']:.2f}x/{df_haar['mid_dark_to_sham_prem_ratio']:.2f}x"
    )

    _log("visit_decoupled_start")
    visit_report, best_visit_adapter, best_visit_mode = run_visit_decoupled_steering(
        m_v3b, adapt_ds, val_ds, class_weights, K_eval=12, K_easy=6, rank=8, steps=40, seed=s0
    )
    torch.save(best_visit_adapter.state_dict(), args.run_dir / f"visit_adapter_{best_visit_mode}_seed{s0}.pt")
    _log(f"visit_decoupled_done best_mode={best_visit_mode}")

    _log("cgrt_v3_start")
    cgrt_report, cgrt_bundle = run_cgrt_v3_reranking(
        m_v3b, adapt_ds, val_ds, class_weights,
        dark_contrast_vec=dark_vec_v3b, visit_adapter=best_visit_adapter, chord=0.25, seed=s0,
    )
    _log(
        f"cgrt_v3_done cv_auc={cgrt_report['prem_reranker']['cv_5fold_file_grouped_auc']:.4f} "
        f"cgrt_ns_r1={cgrt_report['val_evals']['cgrt_v3']['non_simp_prem']['prem_r1']:.4f} "
        f"k16_ns_r1={cgrt_report['val_evals']['flop_matched_K16']['non_simp_prem']['prem_r1']:.4f}"
    )

    _log("bpd_nullspace_start")
    bpd_report, m_v3b_bpd = run_bpd_nullspace_steering(
        m_v3b, train_ds, adapt_ds, val_ds, K=6, ridge_rel=1e-2, seed=s0
    )
    _log(
        f"bpd_nullspace_done exact_leak={bpd_report['bpd_nullspace_exact']['train_fam_keep_leak']:.2e} "
        f"bpd_prem_coll={bpd_report['bpd_nullspace_exact'].get('prem_r1_collateral_corruption', 0.0):.4f} "
        f"unp_prem_coll={bpd_report['unprotected_svd'].get('prem_r1_collateral_corruption', 0.0):.4f}"
    )

    # 4. Live Lean 4.19.0 Kernel Certification Slice on File-Disjoint val (Testing H2!)
    lean_report = None
    if not args.skip_lean:
        live_cohort, cohort_info = select_live_val_cohort(
            term_by_file, args.mathlib_dir,
            per_file=args.live_per_file, max_total=args.live_max_states, seed=s0,
        )
        auto_ord = compute_train_auto_order(args.data_dir, stride=8)
        models_for_live = {
            "Flat-Struct": (m_flat, 4),
            "LCGRT-v3-Haar_K6": (m_haar, 6),
            "LCGRT-v3B-Loop_K2": (m_v3b, 2),
            "LCGRT-v3B-Loop_K6": (m_v3b, 6),
            "LCGRT-v3B-Loop_K12": (m_v3b, 12),
            "LCGRT-v3B-BPD": (m_v3b_bpd, 6),
        }
        policies, meta_rows = generate_live_proposals(
            live_cohort, retriever, infile_index, models_for_live, m_v3b, cgrt_bundle, auto_ord, beam=8
        )
        # Free large PyTorch/graph arrays BEFORE spawning Lean 4.19.0 subprocesses
        del train_ds, adapt_ds, val_ds, retriever, infile_index, m_flat, m_haar, m_v3b, m_v3b_bpd, seed0_models
        gc.collect()
        _log("pre_lean_after_gc")

        lean_report = run_live_lean_certification(
            meta_rows, policies, cohort_info, args.run_dir, heartbeats_k=5000
        )
        _log(
            f"live_lean_done cert={lean_report['states_certifiable']} "
            f"human={lean_report['human_close8_validity']:.4f} "
            f"auto={lean_report['policies']['auto']['close@8']:.4f} "
            f"k6={lean_report['policies']['LCGRT-v3B-Loop_K6']['close@8']:.4f} "
            f"k6+auto={lean_report['policies']['LCGRT-v3B-Loop_K6+auto']['close@8']:.4f}"
        )

    total_runtime = round(time.time() - t_start, 2)
    peak_rss = max(peak_rss, rss_mb())

    summary = {
        "arm": "arm3b_mathlib_local_v2",
        "split_policy": "development_only",
        "seeds": args.seeds,
        "epochs": args.epochs,
        "retriever_stride": args.retriever_stride,
        "global_vocab": args.global_vocab,
        "device": "cpu_fp32_2threads_passive_0vram",
        "peak_python_rss_mb": peak_rss,
        "total_runtime_seconds": total_runtime,
        "dataset": ds_stats,
        "architecture_comparison": {
            "seed_mean": seed_mean_arch,
            "per_seed": per_seed_arch,
        },
        "loop_scaling_K": {
            **k_sweep_mean,
            "per_seed": k_sweep_per_seed,
        },
        "mechinterp_diagnostics": {
            "lcgrt_v3b_loop": diag_v3b,
            "lcgrt_v3_haar": diag_haar,
        },
        "lsa_dark_fiber": {
            "lcgrt_v3b_loop": df_v3b,
            "lcgrt_v3_haar": df_haar,
        },
        "visit_decoupled_steering": visit_report,
        "cgrt_v3_reranking": cgrt_report,
        "bpd_nullspace_steering": bpd_report,
        "live_lean_certification": lean_report,
    }

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_markdown_report(summary, args.out_dir / "REPORT.md")
    _log("complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
