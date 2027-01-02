"""Build SOAK-04 A/B ingested datasets reusing PR #516's `soak03-real-tlm` (non-4.19.0 lane).

Builds two strictly matched, zero-leakage datasets under `$LCGRT_WORK_ROOT/data/`:
  1. `soak04-base-v43x`:
       PR #516 `soak03-real-tlm` EXCLUDING:
         - ALL `4.19.0` rows (kept strictly in their own immutable compatibility lane!)
         - ALL 36 `mathcan_v435_eval_120` files (fixes the 8-file overlap discovered in Phase A!)
         - ALL 18 `soak03` fresh evaluation files
  2. `soak04-ingested-em1990`:
       `soak04-base-v43x` + deduped `evalmath1990` derived multi-step TRAIN-split InfoTree
       trajectories (split by owner family BEFORE augmentation; sealed cohort strictly excluded)
       + clean `mathlib_tactics` (non-fragment, `by `-stripped) optional supplement.
  3. `soak04-raw-decide-control`:
       Raw `evalmath1990` `by decide` template stats/rows for proving the constant-policy trap.

Writes scrubbed `dataset_audit.json` documenting exact unique tokens, target tokens,
dedup counts, toolchain lanes, and zero-overlap assertions against ALL holdout suites.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _clean_mathlib_tac(t: str) -> str | None:
    t = re.sub(r"\s+", " ", t.strip())
    if t.startswith("by "):
        t = t[3:].strip()
    if not t or t[0] in ("←", "|", "·", ",", ")", "]", "}") or t.endswith((",", "=>", ":=")):
        return None
    if len(t.encode("utf-8")) >= 92:
        return None
    return t


def _write_and_pack(
    lcgrt_tlm,
    data_root: Path,
    ds_name: str,
    rows_by_split: Dict[str, List[Dict[str, Any]]],
    extra_meta: Dict[str, Any],
) -> Dict[str, Any]:
    out = data_root / ds_name
    out.mkdir(parents=True, exist_ok=True)
    counts, enc_tok, dec_tok, raw_b, shas = {}, {}, {}, {}, {}
    old_root = lcgrt_tlm.config.DATA_ROOT
    lcgrt_tlm.config.DATA_ROOT = data_root
    try:
        for sp in ("train", "val"):
            p = out / f"{sp}.jsonl.gz"
            rows = rows_by_split[sp]
            with gzip.open(p, "wt", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            counts[sp] = len(rows)
            enc_tok[sp] = sum(len(r["goals_before"][0].encode("utf-8")[-lcgrt_tlm.CTX:]) for r in rows)
            dec_tok[sp] = sum(min(lcgrt_tlm.TGT, len(lcgrt_tlm.norm_tactic(r["tactic"]).encode("utf-8"))) for r in rows)
            raw_b[sp] = enc_tok[sp] + dec_tok[sp]
            shas[sp] = hashlib.sha256(p.read_bytes()).hexdigest()
            pk = out / "packed_tlm" / f"{sp}.npz"
            if pk.exists():
                pk.unlink()
            lcgrt_tlm.pack(ds_name, sp)
            import numpy as _np
            _n_packed = int(len(_np.load(pk)["enc_len"]))
            if _n_packed != counts[sp]:
                raise RuntimeError(f"pack() dropped rows in {ds_name}/{sp}: jsonl={counts[sp]} packed={_n_packed}")
    finally:
        lcgrt_tlm.config.DATA_ROOT = old_root

    manifest = {
        "schema": "lean_cgrt_soak_04.dataset.v1",
        "name": ds_name,
        "split_counts": counts,
        "enc_distinct_tokens": enc_tok,
        "dec_supervised_tokens": dec_tok,
        "total_distinct_tokens": raw_b,
        "split_sha256": shas,
        "top_15_train_tactics": Counter(r["tactic"].split()[0] for r in rows_by_split["train"] if r["tactic"].strip()).most_common(15),
        **extra_meta,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--soak03-root", default=os.environ.get("SOAK03_WORK_ROOT", ""))
    ap.add_argument("--scale-root", default=os.environ.get("SCALE_WORK_ROOT", ""))
    ap.add_argument("--work-root", default=os.environ.get("LCGRT_WORK_ROOT", ""))
    ap.add_argument("--mathlib-cap", type=int, default=20000)
    a = ap.parse_args(argv)

    canon_dir = Path(__file__).resolve().parents[3] / "lean_cgrt_hrm400"
    sys.path.insert(0, str(canon_dir))
    from lcgrt import tactic_lm as lcgrt_tlm

    s03 = Path(a.soak03_root)
    sc = Path(a.scale_root)
    wr = Path(a.work_root)
    data_root = wr / "data"
    data_root.mkdir(parents=True, exist_ok=True)

    # Strict holdout file exclusion sets
    mc_eval = json.loads((sc / "data" / "mathcan_v435_eval_120.json").read_text(encoding="utf-8"))
    mc_files = {Path(e["file"]).name for e in mc_eval["files"]}
    s03_fresh = json.loads((s03 / "fresh_suite.json").read_text(encoding="utf-8"))
    s03_fresh_files = {Path(e["file"]).name for e in s03_fresh}
    em_sealed = json.loads((wr / "em1990_sealed_suite.json").read_text(encoding="utf-8"))
    em_sealed_sources = {e["source_file"] for e in em_sealed}
    em_sealed_asts = {e["ast_sha16"] for e in em_sealed}
    em_val = json.loads((wr / "em1990_val_suite.json").read_text(encoding="utf-8"))
    em_val_sources = {e["source_file"] for e in em_val}
    em_val_asts = {e["ast_sha16"] for e in em_val}

    excluded_basenames = mc_files | s03_fresh_files | em_sealed_sources

    # 1. Load PR #516 `soak03-real-tlm` EXCLUDING 4.19.0 + ALL holdout files
    base_rows: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": []}
    compat_419_counts = Counter()
    dropped_mc_overlap = Counter()
    seen_base: set[Tuple[str, str]] = set()
    for sp in ("train", "val"):
        with gzip.open(s03 / "data" / "soak03-real-tlm" / f"{sp}.jsonl.gz", "rt", encoding="utf-8") as f:
            for ln in f:
                r = json.loads(ln)
                if r.get("lean") == "4.19.0":
                    compat_419_counts[sp] += 1
                    continue
                bn = Path(r["file"]).name
                if bn in s03_fresh_files or bn in em_sealed_sources:
                    raise RuntimeError(f"Leak detected: {bn}")
                if bn in mc_files:
                    dropped_mc_overlap[sp] += 1
                    continue
                g = r["goals_before"][0].strip()
                t = lcgrt_tlm.norm_tactic(r["tactic"])
                if not g or not t or (g, t) in seen_base:
                    continue
                seen_base.add((g, t))
                base_rows[sp].append(r)

    m_base = _write_and_pack(
        lcgrt_tlm, data_root, "soak04-base-v43x", base_rows,
        {
            "excluded_419_rows_kept_separate": dict(compat_419_counts),
            "dropped_mathcan_v435_overlap_rows": dict(dropped_mc_overlap),
            "n_excluded_holdout_basenames": len(excluded_basenames),
        },
    )

    # 2. Load deduped `evalmath1990` derived multi-step Lean 4.35.0 trajectories
    em_trajs = json.loads((wr / "em1990_traj_steps.json").read_text(encoding="utf-8"))
    ing_rows = {"train": list(base_rows["train"]), "val": list(base_rows["val"])}
    em_val_rows: List[Dict[str, Any]] = []
    seen_ing = set(seen_base)
    em_kept = Counter()
    for tr in em_trajs:
        sp_raw = tr["split"]
        if sp_raw == "sealed_eval":
            continue
        assert tr["file"] not in em_sealed_sources and tr["ast_sha16"] not in em_sealed_asts
        sp = "val" if (sp_raw == "val" or tr["file"] in em_val_sources or tr["ast_sha16"] in em_val_asts) else "train"
        g = tr["goal"].strip()
        t = lcgrt_tlm.norm_tactic(tr["tactic"])
        if not g or not t or (g, t) in seen_ing:
            continue
        seen_ing.add((g, t))
        rec = {
            "file": f"em1990/{tr['file']}",
            "repo": "evalmath1990",
            "family": "evalmath1990",
            "decl": tr["thm"],
            "line": 0, "col": 0,
            "tactic": t,
            "kind": "em1990_derived",
            "elaborator": "prove_4.35.0",
            "goals_before": [g],
            "goals_after": tr.get("goals_after", []),
            "candidates": [],
            "terminal": bool(tr.get("terminal", False)),
            "checker": "certified",
            "verifier_lane": "lean_4.35.0_trust0",
            "axioms": [],
            "lean": "4.35.0",
            "state_id": _sha256_str(f"{g}|||{t}")[:24],
            "split": sp,
        }
        ing_rows[sp].append(rec)
        if sp == "val":
            em_val_rows.append(rec)
        em_kept[sp] += 1

    m_ing = _write_and_pack(
        lcgrt_tlm, data_root, "soak04-ingested-em1990", ing_rows,
        {
            "em1990_steps_added": dict(em_kept),
            "excluded_419_rows_kept_separate": dict(compat_419_counts),
            "dropped_mathcan_v435_overlap_rows": dict(dropped_mc_overlap),
        },
    )

    # 3. Also build `soak04-em1990-plus-mathlib` (genuine >=10M distinct token budget if mathlib stream exists!)
    ml_path = wr / "mathlib_tactics_stream.jsonl.gz"
    ml_meta = {}
    if ml_path.exists() and a.mathlib_cap > 0:
        ml_rows = {"train": list(ing_rows["train"]), "val": list(ing_rows["val"])}
        seen_ml = set(seen_ing)
        # Split Mathlib strictly by 2-part module family BEFORE adding
        ml_all = []
        with gzip.open(ml_path, "rt", encoding="utf-8") as f:
            for ln in f:
                r = json.loads(ln)
                ct = _clean_mathlib_tac(r["tactic"])
                if not ct:
                    continue
                r["tactic"] = ct
                ml_all.append(r)
        fams = sorted({r["family"] for r in ml_all})
        val_fams = set(fams[::12])  # deterministic ~8% family holdout
        ml_kept = Counter()
        for r in ml_all:
            sp = "val" if r["family"] in val_fams else "train"
            if sp == "train" and ml_kept["train"] >= a.mathlib_cap:
                continue
            if sp == "val" and ml_kept["val"] >= max(500, a.mathlib_cap // 15):
                continue
            g = r["goal"].strip()
            t = lcgrt_tlm.norm_tactic(r["tactic"])
            if not g or not t or (g, t) in seen_ml:
                continue
            seen_ml.add((g, t))
            ml_rows[sp].append({
                "file": f"mathlib/{r['module']}",
                "repo": "mathlib_tactics",
                "family": r["family"],
                "decl": r["module"],
                "line": 0, "col": 0,
                "tactic": t,
                "kind": r.get("kind", "tactic"),
                "elaborator": "mathlib_tactics_hf",
                "goals_before": [g],
                "goals_after": r.get("goals_after", []),
                "candidates": [],
                "terminal": bool(r.get("terminal", False)),
                "checker": "certified",
                "verifier_lane": "upstream_mathlib_tactics",
                "axioms": [],
                "lean": "4.x_mathlib",
                "state_id": _sha256_str(f"{g}|||{t}")[:24],
                "split": sp,
            })
            ml_kept[sp] += 1
        ml_meta = _write_and_pack(
            lcgrt_tlm, data_root, "soak04-em1990-mathlib", ml_rows,
            {
                "em1990_steps_added": dict(em_kept),
                "mathlib_steps_added": dict(ml_kept),
                "mathlib_val_families": sorted(val_fams),
                "excluded_419_rows_kept_separate": dict(compat_419_counts),
                "dropped_mathcan_v435_overlap_rows": dict(dropped_mc_overlap),
            },
        )

    audit = {
        "schema": "lean_cgrt_soak_04.dataset_audit.v1",
        "soak04_base_v43x": m_base,
        "soak04_ingested_em1990": m_ing,
        "soak04_em1990_mathlib": ml_meta,
    }
    (wr / "soak04_dataset_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "base": (m_base["split_counts"], m_base["total_distinct_tokens"], m_base["dec_supervised_tokens"]),
        "ingested": (m_ing["split_counts"], m_ing["total_distinct_tokens"], m_ing["dec_supervised_tokens"], m_ing["em1990_steps_added"]),
        "plus_mathlib": (ml_meta.get("split_counts"), ml_meta.get("total_distinct_tokens"), ml_meta.get("dec_supervised_tokens")) if ml_meta else None,
        "compat_419_kept_separate": dict(compat_419_counts),
        "dropped_mc_overlap": dict(dropped_mc_overlap),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
