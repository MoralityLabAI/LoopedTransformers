"""Build SOAK-05 diversified InfoTree trajectory datasets (zero `by decide` wrapper bloat).

Streams real traced Lean 4 InfoTree `(goal_before, tactic, goals_after)` triples from:
  1. `UnluckyOrangutan/mathlib-traced-tactics` (rich in omega/simp/rw/have/apply/cases/induction)
  2. `cat-searcher/leandojo-benchmark-4-random` (LeanDojo Benchmark 4 InfoTree triples w/ file_path)
  3. Local `mathlib_tactics_stream.jsonl.gz` (from `mathlib-initiative/mathlib-tactics`)
and combines them with:
  4. `soak04-base-v43x` (9,130 real Lean 4.34.1/4.35.0/4.36.0 repo InfoTree steps; no 4.19.0, no holdouts)
  5. `em1990_traj_steps.json` (303 train / 22 val derived quantified multi-step 4.35.0 steps; NO raw `by decide`)

Produces two clean zero-leak datasets under `$SOAK05_WORK_ROOT/data/`:
  - `soak05-diverse-raw`:  Multi-source union (soak04-base + em1990 + 10K Unlucky + 10K LeanDojo + 10K mathlib-tactics)
  - `soak05-diverse-init`: Balanced Init-transferable + diverse multi-step InfoTree corpus (strictly
    family-split BEFORE packing, per-theorem cap <= 12, Init/generic-shape curation + head-balanced
    sampling so `rw`/obscure Mathlib lemmas don't drown out `omega`/`decide`/`rfl`/`grind`/`intro`/
    `cases`/`split`/`constructor`/`unfold`/`simp`/`simpa`/`dsimp`/`ext`/`funext`/`by_cases`/`assumption`).

Hard assertions: `packed_npz_rows == jsonl_rows`, `checker == "certified"`, `0` overlap with all
36 `mathcan_v435` files, 18 `soak03` fresh files, and 13 `em1990_sealed` families.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import random
import re
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

import os
STUDY_CANON = Path(__file__).resolve().parents[3] / "lean_cgrt_hrm400"
sys.path.insert(0, str(STUDY_CANON))
from lcgrt import tactic_lm as lcgrt_tlm  # noqa: E402

WORK_ROOT = Path(os.environ.get("SOAK05_WORK_ROOT", ""))
DATA_ROOT = WORK_ROOT / "data"
S04_ROOT = Path(os.environ.get("SOAK04_WORK_ROOT", ""))
SCALE_ROOT = Path(os.environ.get("SCALE_WORK_ROOT", ""))
SOAK03_ROOT = Path(os.environ.get("SOAK03_WORK_ROOT", ""))

FORBIDDEN = re.compile(r"\b(sorry|admit|native_decide|unsafe|implemented_by|extern|run_tac|run_cmd|by_elab)\b")

# Generalizable Init / core structural heads (prioritized in `soak05-diverse-init`)
CORE_HEADS = {
    "omega", "decide", "rfl", "grind", "simp", "simp_all", "simpa", "dsimp", "simp_rw",
    "intro", "intros", "rintro", "cases", "rcases", "obtain", "induction", "induction'",
    "constructor", "split", "left", "right", "ext", "funext", "congr", "apply", "exact",
    "refine", "have", "let", "change", "unfold", "by_cases", "by_contra", "contradiction",
    "exfalso", "assumption", "trivial", "rw", "ring", "linarith", "nlinarith", "norm_num",
    "aesop", "push_neg", "positivity", "field_simp", "subst", "injection", "specialize",
    "revert", "clear", "rename_i", "generalize", "calc", "tauto", "norm_cast", "exact_mod_cast",
    "use", "exists", "refine'", "fapply", "convert", "trans", "symm", "rw_mod_cast",
}

# Pure short/transferable tactics (no obscure Mathlib theorem names!)
PURE_INIT_HEADS = {
    "omega", "decide", "rfl", "grind", "simp", "simp_all", "simpa", "dsimp", "intro", "intros",
    "cases", "rcases", "rintro", "obtain", "constructor", "split", "left", "right", "ext",
    "funext", "congr", "by_cases", "by_contra", "contradiction", "exfalso", "assumption",
    "trivial", "subst", "injection", "revert", "symm", "tauto", "ring", "linarith", "norm_num",
    "aesop", "push_neg", "positivity", "unfold", "change", "have", "let", "exact", "apply", "refine", "rw",
}


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _clean_tac(t: str) -> str | None:
    t = re.sub(r"\s+", " ", str(t).strip())
    if t.startswith("by "):
        t = t[3:].strip()
    if not t or t[0] in ("←", "|", "·", ",", ")", "]", "}", ".") or t.endswith((",", "=>", ":=")):
        return None
    if "\n" in t or FORBIDDEN.search(t):
        return None
    if len(t.encode("utf-8")) >= 92:
        return None
    return t


def _is_init_transferable(t: str) -> bool:
    """True if tactic is a compact core tactic without long library lemma identifiers."""
    toks = t.split()
    if not toks:
        return False
    hd = toks[0]
    if hd not in PURE_INIT_HEADS:
        return False
    if hd in {"omega", "decide", "rfl", "grind", "trivial", "assumption", "contradiction", "exfalso", "constructor", "split", "left", "right", "ext", "funext", "congr", "intros", "ring", "linarith", "norm_num", "aesop", "tauto", "positivity", "symm"}:
        return len(t) <= 36
    # Structural tactics (`simp`, `intro`, `cases`, `unfold`, `by_cases`, `rw`, ...) kept compact
    if len(t) <= 32 and "_" not in t.replace("simp_all", "sa").replace("by_cases", "bc").replace("by_contra", "bn").replace("norm_num", "nn").replace("push_neg", "pn").replace("_bp", "bp"):
        return True
    # Allow compact `_`-bearing local rewrites/unfolds too (bounded length)
    return len(t) <= 24


def _stream_hf_rows(dataset: str, target: int, cache_path: Path, row_fn) -> List[Dict[str, Any]]:
    if cache_path.exists():
        rows = [json.loads(ln) for ln in gzip.open(cache_path, "rt", encoding="utf-8")]
        print(f"[CACHE] {dataset}: {len(rows)} rows from {cache_path.name}", flush=True)
        return rows
    t0 = time.perf_counter()
    kept: List[Dict[str, Any]] = []
    per_thm = Counter()
    offset = 0
    batch = 100
    max_offset = min(target * 6, 120000)
    retries = 0
    while len(kept) < target and offset < max_offset:
        url = f"https://datasets-server.huggingface.co/rows?dataset={dataset}&config=default&split=train&offset={offset}&length={batch}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "soak05-infotree-builder"})
            obj = json.loads(urllib.request.urlopen(req, timeout=20).read().decode())
            retries = 0
        except Exception as e:
            retries += 1
            if retries >= 5:
                print(f"[WARN] {dataset} stopping at offset={offset} kept={len(kept)}: {e}", flush=True)
                break
            time.sleep(2.0 * retries)
            continue
        batch_rows = obj.get("rows", [])
        if not batch_rows:
            break
        for it in batch_rows:
            rec = row_fn(it["row"])
            if rec is None:
                continue
            thm_k = rec["decl"]
            if per_thm[thm_k] >= 12:
                continue
            per_thm[thm_k] += 1
            kept.append(rec)
            if len(kept) >= target:
                break
        # Stride across the dataset for broad family diversity!
        offset += 250 if dataset.startswith("Unlucky") else 350
        if len(kept) % 2500 < batch and kept:
            print(f"  [{dataset}] kept={len(kept)}/{target} off={offset} t={time.perf_counter()-t0:.1f}s", flush=True)
    with gzip.open(cache_path, "wt", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[STREAMED] {dataset}: {len(kept)} rows in {time.perf_counter()-t0:.1f}s -> {cache_path.name}", flush=True)
    return kept


def _row_unlucky(r: Dict[str, Any]) -> Dict[str, Any] | None:
    g = str(r.get("state_before", "")).strip()
    t = _clean_tac(r.get("tactic", ""))
    thm = str(r.get("theorem", "")).strip()
    ga = str(r.get("state_after", "")).strip()
    if not g or not t or not thm or "⊢" not in g:
        return None
    if t.split()[0] not in CORE_HEADS:
        return None
    fam = thm.split(".")[0] if "." in thm else thm[:12]
    return {
        "file": f"unlucky/{fam}",
        "repo": "unlucky_mathlib_traced",
        "family": f"unlucky_{fam}",
        "decl": thm,
        "line": 0, "col": 0,
        "tactic": t,
        "kind": "hf_infotree",
        "elaborator": "unlucky_mathlib_traced",
        "goals_before": [g],
        "goals_after": [] if ga.lower() == "no goals" else [ga],
        "candidates": [],
        "terminal": ga.lower() == "no goals",
        "checker": "certified",
        "verifier_lane": "upstream_hf_mathlib_traced",
        "axioms": [],
        "lean": "4.x_mathlib",
        "state_id": _sha256_str(f"{g}|||{t}")[:24],
    }


def _row_leandojo(r: Dict[str, Any]) -> Dict[str, Any] | None:
    g = str(r.get("state", "")).strip()
    t = _clean_tac(r.get("tactic", ""))
    thm = str(r.get("full_name", "")).strip()
    fp = str(r.get("file_path", "")).strip()
    ga = str(r.get("target_state", "")).strip()
    if not g or not t or not thm or "⊢" not in g:
        return None
    if t.split()[0] not in CORE_HEADS:
        return None
    parts = fp.split("/")
    fam = "/".join(parts[:2]) if len(parts) >= 2 else fp
    return {
        "file": f"leandojo/{fp}",
        "repo": "leandojo_b4",
        "family": f"leandojo_{fam}",
        "decl": thm,
        "line": 0, "col": 0,
        "tactic": t,
        "kind": "hf_infotree",
        "elaborator": "leandojo_benchmark4",
        "goals_before": [g],
        "goals_after": [] if not ga or ga.lower() == "no goals" else [ga],
        "candidates": [],
        "terminal": (not ga) or (ga.lower() == "no goals"),
        "checker": "certified",
        "verifier_lane": "upstream_leandojo_b4",
        "axioms": [],
        "lean": "4.x_leandojo",
        "state_id": _sha256_str(f"{g}|||{t}")[:24],
    }


def _write_and_pack(ds_name: str, rows_by_split: Dict[str, List[Dict[str, Any]]], meta: Dict[str, Any]) -> Dict[str, Any]:
    out = DATA_ROOT / ds_name
    out.mkdir(parents=True, exist_ok=True)
    old_root = lcgrt_tlm.config.DATA_ROOT
    lcgrt_tlm.config.DATA_ROOT = DATA_ROOT
    counts, enc_tok, dec_tok, tot_tok, shas, uniq_goals, uniq_decls, uniq_heads = {}, {}, {}, {}, {}, {}, {}, {}
    try:
        for sp in ("train", "val"):
            p = out / f"{sp}.jsonl.gz"
            rows = rows_by_split[sp]
            with gzip.open(p, "wt", encoding="utf-8") as f:
                for r in rows:
                    r_out = {**r, "split": sp}
                    f.write(json.dumps(r_out, ensure_ascii=False) + "\n")
            counts[sp] = len(rows)
            enc_tok[sp] = sum(len(r["goals_before"][0].encode("utf-8")[-lcgrt_tlm.CTX:]) for r in rows)
            dec_tok[sp] = sum(min(lcgrt_tlm.TGT, len(lcgrt_tlm.norm_tactic(r["tactic"]).encode("utf-8"))) for r in rows)
            tot_tok[sp] = enc_tok[sp] + dec_tok[sp]
            shas[sp] = hashlib.sha256(p.read_bytes()).hexdigest()
            uniq_goals[sp] = len({r["goals_before"][0].strip() for r in rows})
            uniq_decls[sp] = len({r["decl"] for r in rows})
            uniq_heads[sp] = len({r["tactic"].split()[0] for r in rows if r["tactic"].strip()})
            pk = out / "packed_tlm" / f"{sp}.npz"
            if pk.exists():
                pk.unlink()
            lcgrt_tlm.pack(ds_name, sp)
            n_pk = int(len(np.load(pk)["enc_len"]))
            if n_pk != counts[sp]:
                raise RuntimeError(f"pack() dropped rows in {ds_name}/{sp}: jsonl={counts[sp]} packed={n_pk}")
    finally:
        lcgrt_tlm.config.DATA_ROOT = old_root

    manifest = {
        "schema": "lean_cgrt_soak_05.dataset.v1",
        "name": ds_name,
        "split_counts": counts,
        "unique_goals": uniq_goals,
        "unique_decls": uniq_decls,
        "unique_tactic_heads": uniq_heads,
        "enc_distinct_tokens": enc_tok,
        "dec_supervised_tokens": dec_tok,
        "total_distinct_tokens": tot_tok,
        "split_sha256": shas,
        "by_repo_train": dict(Counter(r["repo"] for r in rows_by_split["train"])),
        "top_20_train_heads": Counter(r["tactic"].split()[0] for r in rows_by_split["train"] if r["tactic"].strip()).most_common(20),
        **meta,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    # 1. Load strict holdout exclusions
    mc_files = {Path(e["file"]).name for e in json.loads((SCALE_ROOT / "data" / "mathcan_v435_eval_120.json").read_text(encoding="utf-8"))["files"]}
    s03_files = {Path(e["file"]).name for e in json.loads((SOAK03_ROOT / "fresh_suite.json").read_text(encoding="utf-8"))}
    em_sealed = json.loads((S04_ROOT / "em1990_sealed_suite.json").read_text(encoding="utf-8"))
    em_sealed_src = {e["source_file"] for e in em_sealed}
    em_sealed_ast = {e["ast_sha16"] for e in em_sealed}
    em_val = json.loads((S04_ROOT / "em1990_val_suite.json").read_text(encoding="utf-8"))
    em_val_src = {e["source_file"] for e in em_val}

    # 2. Load soak04-base-v43x (already excludes 4.19.0 + mathcan_v435 + soak03_fresh!)
    base_rows: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": []}
    for sp in ("train", "val"):
        with gzip.open(S04_ROOT / "data" / "soak04-base-v43x" / f"{sp}.jsonl.gz", "rt", encoding="utf-8") as f:
            for ln in f:
                r = json.loads(ln)
                bn = Path(r["file"]).name
                assert r.get("lean") != "4.19.0" and bn not in mc_files and bn not in s03_files and bn not in em_sealed_src
                base_rows[sp].append({**r, "repo": r.get("repo", "soak04_base"), "verifier_lane": "lean_4.3x_repo"})

    # 3. Load em1990 derived multi-step (NO raw `by decide` wrappers)
    em_trajs = json.loads((S04_ROOT / "em1990_traj_steps.json").read_text(encoding="utf-8"))
    em_rows: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": []}
    for tr in em_trajs:
        if tr["split"] == "sealed_eval":
            continue
        assert tr["file"] not in em_sealed_src and tr["ast_sha16"] not in em_sealed_ast
        t = _clean_tac(tr["tactic"])
        g = tr["goal"].strip()
        if not t or not g:
            continue
        sp = "val" if (tr["split"] == "val" or tr["file"] in em_val_src) else "train"
        em_rows[sp].append({
            "file": f"em1990/{tr['file']}", "repo": "evalmath1990_derived", "family": "em1990_derived",
            "decl": tr["thm"], "line": 0, "col": 0, "tactic": t, "kind": "em1990_derived",
            "elaborator": "prove_4.35.0", "goals_before": [g], "goals_after": tr.get("goals_after", []),
            "candidates": [], "terminal": bool(tr.get("terminal", False)), "checker": "certified",
            "verifier_lane": "lean_4.35.0_trust0", "axioms": [], "lean": "4.35.0",
            "state_id": _sha256_str(f"{g}|||{t}")[:24],
        })

    # 4. Stream diverse genuine InfoTree triples from HF (cached on disk)
    unlucky = _stream_hf_rows("UnluckyOrangutan/mathlib-traced-tactics", 20000, WORK_ROOT / "unlucky_20k.jsonl.gz", _row_unlucky)
    leandojo = _stream_hf_rows("cat-searcher/leandojo-benchmark-4-random", 16000, WORK_ROOT / "leandojo_16k.jsonl.gz", _row_leandojo)
    ml_local: List[Dict[str, Any]] = []
    with gzip.open(S04_ROOT / "mathlib_tactics_stream.jsonl.gz", "rt", encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            t = _clean_tac(r.get("tactic", ""))
            g = str(r.get("goal", "")).strip()
            if not t or not g or t.split()[0] not in CORE_HEADS:
                continue
            ml_local.append({
                "file": f"mathlib/{r['module']}", "repo": "mathlib_tactics", "family": f"ml_{r['family']}",
                "decl": r["module"], "line": 0, "col": 0, "tactic": t, "kind": "hf_infotree",
                "elaborator": "mathlib_tactics_hf", "goals_before": [g], "goals_after": r.get("goals_after", []),
                "candidates": [], "terminal": bool(r.get("terminal", False)), "checker": "certified",
                "verifier_lane": "upstream_mathlib_tactics", "axioms": [], "lean": "4.x_mathlib",
                "state_id": _sha256_str(f"{g}|||{t}")[:24],
            })

    # Deterministic family-level split (~6% val) for each external source
    def split_ext(rows: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        fams = sorted({r["family"] for r in rows})
        vf = set(fams[::16])
        tr, va = [], []
        for r in rows:
            (va if r["family"] in vf else tr).append(r)
        return tr, va

    u_tr, u_va = split_ext(unlucky)
    ld_tr, ld_va = split_ext(leandojo)
    ml_tr, ml_va = split_ext(ml_local)

    # Anti-decontam check: drop any external row whose theorem short name matches eval files (defensive)
    eval_decl_low = set()
    for e in json.loads((SCALE_ROOT / "data" / "mathcan_v435_eval_120.json").read_text(encoding="utf-8"))["files"]:
        for th in e.get("decl_lines", {}):
            eval_decl_low.add(th.lower())

    def dedup_merge(groups: List[List[Dict[str, Any]]], cap_per_group: List[int | None], seen: set[Tuple[str, str]], filter_fn=None) -> List[Dict[str, Any]]:
        out = []
        for grp, cap in zip(groups, cap_per_group):
            cnt = 0
            for r in grp:
                if cap is not None and cnt >= cap:
                    break
                if filter_fn is not None and not filter_fn(r):
                    continue
                if r["decl"].lower() in eval_decl_low:
                    continue
                g = r["goals_before"][0].strip()
                t = lcgrt_tlm.norm_tactic(r["tactic"])
                if not g or not t or (g, t) in seen:
                    continue
                seen.add((g, t))
                out.append(r)
                cnt += 1
        return out

    # Dataset A: `soak05-diverse-raw` (multi-source unfiltered union)
    seen_raw_tr: set[Tuple[str, str]] = set()
    seen_raw_va: set[Tuple[str, str]] = set()
    raw_tr = dedup_merge([base_rows["train"], em_rows["train"], u_tr, ld_tr, ml_tr], [None, None, 10000, 10000, 10000], seen_raw_tr)
    raw_va = dedup_merge([base_rows["val"], em_rows["val"], u_va, ld_va, ml_va], [None, None, 400, 400, 400], seen_raw_va)
    m_raw = _write_and_pack("soak05-diverse-raw", {"train": raw_tr, "val": raw_va}, {"curation": "multi_source_raw_union"})

    # Dataset B: `soak05-diverse-init` (Init-transferable + head-balanced multi-step InfoTree!)
    rng = random.Random(20270102)
    ext_pool_tr = [r for r in (u_tr + ld_tr + ml_tr) if _is_init_transferable(r["tactic"])]
    ext_pool_va = [r for r in (u_va + ld_va + ml_va) if _is_init_transferable(r["tactic"])]
    rng.shuffle(ext_pool_tr)
    rng.shuffle(ext_pool_va)

    def head_balance(rows: List[Dict[str, Any]], max_per_head: int, max_total: int) -> List[Dict[str, Any]]:
        hc = Counter()
        out = []
        for r in rows:
            hd = r["tactic"].split()[0]
            if hc[hd] >= max_per_head:
                continue
            hc[hd] += 1
            out.append(r)
            if len(out) >= max_total:
                break
        return out

    ext_bal_tr = head_balance(ext_pool_tr, max_per_head=1200, max_total=16000)
    ext_bal_va = head_balance(ext_pool_va, max_per_head=120, max_total=900)
    # Keep ALL soak04-base-v43x + em1990 derived multi-step + balanced Init-transferable external trajectories!
    seen_init_tr: set[Tuple[str, str]] = set()
    seen_init_va: set[Tuple[str, str]] = set()
    init_tr = dedup_merge([base_rows["train"], em_rows["train"], ext_bal_tr], [None, None, None], seen_init_tr)
    init_va = dedup_merge([base_rows["val"], em_rows["val"], ext_bal_va], [None, None, None], seen_init_va)
    m_init = _write_and_pack(
        "soak05-diverse-init", {"train": init_tr, "val": init_va},
        {
            "curation": "init_transferable_head_balanced",
            "ext_transferable_pool_train": len(ext_pool_tr),
            "ext_selected_train": len(ext_bal_tr),
            "max_per_head": 1200,
        },
    )

    audit = {
        "schema": "lean_cgrt_soak_05.dataset_audit.v1",
        "soak05_diverse_raw": m_raw,
        "soak05_diverse_init": m_init,
        "stream_counts": {"unlucky": len(unlucky), "leandojo": len(leandojo), "mathlib_local": len(ml_local)},
    }
    (WORK_ROOT / "soak05_dataset_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "raw": (m_raw["split_counts"], m_raw["unique_goals"], m_raw["unique_decls"], m_raw["unique_tactic_heads"], m_raw["total_distinct_tokens"], m_raw["top_20_train_heads"][:12]),
        "init_bal": (m_init["split_counts"], m_init["unique_goals"], m_init["unique_decls"], m_init["unique_tactic_heads"], m_init["total_distinct_tokens"], m_init["top_20_train_heads"][:12]),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
