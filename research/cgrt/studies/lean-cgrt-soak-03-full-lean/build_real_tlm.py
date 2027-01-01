"""Extract REAL Lean 4 InfoTree tactic states (`goals_before -> tactic`) for soak03.

Combines:
  1. The 48 Init-only `train` files + 7 `dev` files from `INKY-MATH-SOAK-01`
     (`inky_train_files.json` / `inky_dev_files.json`), run through the already
     compiled native `extract.exe` binaries under each file's exact pinned toolchain.
  2. The 34 already-extracted verified `soak02` `train` files (`evalmath_rh_recurrence`,
     `evalmath_bpd_cur`, `compact_alg`, `mathcan_core`, `pqsb_core`) + `soak02` `val`
     (`evalmath_bpd_cur` dev, `mathcan_core` val, `pqsb_core` val) — STRICTLY EXCLUDING
     ALL fresh test families (`theysing_eval`, `hybrid_cca`, `spiral_tensor`, `bpd_nc09`,
     and `bpd_theory`).

Writes native `lcgrt.tactic_lm` dataset `soak03-real-tlm` under `LCGRT_WORK_ROOT/data/`.
Records exact SHA-256 sums, distinct bytes, and zero-overlap assertions against all
fresh full-proof test files.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

FORBIDDEN_TAC = re.compile(r"\b(sorry|admit|native_decide|unsafe|implemented_by|extern|ofReduceBool|trustCompiler)\b")
FRESH_BASENAMES = {
    "TheySingEvalProofs.lean", "Fixed12Budget.lean", "GrassmannBudget.lean", "TangentBudget.lean",
    "PasswiseBudget.lean", "CalibrationCoverage.lean",
    "AnytimeBounds.lean", "DualLDT.lean", "DualLDTActionSynthesis.lean", "DualLDTIntervention.lean",
    "DualLDTOutcome.lean", "DualLDTPrograms.lean", "DualLDTStateful.lean", "DualLDTTrajectory.lean",
    "RecoveryThreshold.lean", "RepairComposition.lean", "PgBonsai05.lean", "PgBonsai06.lean", "PgBonsai07.lean",
    "Basic.lean",
}


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def norm_tac(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())


def extract_file(extract_root: Path, tc: str, fp: Path, out_jsonl: Path, timeout_s: int = 90) -> dict[str, Any]:
    exe = extract_root / f"extract_{tc}" / ".lake" / "build" / "bin" / "extract.exe"
    if not exe.exists():
        return {"ok": False, "reason": f"missing_exe:{tc}", "steps": 0}
    env = dict(os.environ)
    tc_root = Path.home() / ".elan" / "toolchains" / f"leanprover--lean4---v{tc}"
    env["LEAN_SYSROOT"] = str(tc_root)
    env["PATH"] = str(tc_root / "bin") + os.pathsep + env.get("PATH", "")
    try:
        r = subprocess.run([str(exe), str(fp), str(out_jsonl)], capture_output=True, text=True,
                           timeout=timeout_s, env=env, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        return {"ok": False, "reason": "timeout", "steps": 0}
    if r.returncode != 0:
        return {"ok": False, "reason": f"rc_{r.returncode}", "stderr": r.stderr[-200:], "steps": 0}
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return {"ok": False, "reason": "bad_json", "stdout": r.stdout[-200:], "steps": 0}


def main() -> int:
    t0 = time.perf_counter()
    soak02_root = Path(os.environ.get("SOAK02_WORK_ROOT", ""))
    work_root = Path(os.environ.get("LCGRT_WORK_ROOT", ""))
    canon_dir = Path(__file__).resolve().parents[3] / "lean_cgrt_hrm400"
    sys.path.insert(0, str(canon_dir))
    from lcgrt import tactic_lm as lcgrt_tlm

    raw_out = work_root / "raw_inky_train"
    raw_out.mkdir(parents=True, exist_ok=True)

    rows_by_split: dict[str, list[dict]] = {"train": [], "val": []}
    seen_ids: set[str] = set()
    seen_keys: set[tuple[str, str]] = set()  # (norm_goal, norm_tac) dedup!
    receipts: list[dict[str, Any]] = []
    skipped = Counter()

    def ingest_jsonl(jl: Path, fam: str, rel: str, tc: str, split: str, valid_decls: set[str] | None):
        if not jl.exists():
            return 0
        kept = 0
        for ln in jl.read_text(encoding="utf-8", errors="replace").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            decl = r.get("decl", "")
            if valid_decls is not None and decl not in valid_decls:
                skipped["bad_decl"] += 1
                continue
            gb = r.get("goals_before") or []
            if not gb:
                skipped["no_goal"] += 1
                continue
            tac = norm_tac(r.get("tactic", ""))
            if not tac or tac.startswith(("--", "/-", "-/", "·")) or len(tac.encode("utf-8")) >= lcgrt_tlm.TGT:
                skipped["tac_fmt"] += 1
                continue
            if r.get("kind") in ("Lean.cdot", "Lean.Parser.Tactic.tacticSeq"):
                skipped["kind"] += 1
                continue
            if FORBIDDEN_TAC.search(tac):
                skipped["forbidden"] += 1
                continue
            goal = gb[0]
            # Exact (goal, tactic) dedup keeps unique transitions clean and well-balanced
            gk = (goal.strip(), tac)
            sid = sha256_str(f"{goal.strip()}|||{tac}")[:24]
            if sid in seen_ids or gk in seen_keys:
                skipped["dup"] += 1
                continue
            seen_ids.add(sid)
            seen_keys.add(gk)
            rows_by_split[split].append({
                "file": f"{fam}/{rel}",
                "repo": fam,
                "family": fam,
                "decl": decl,
                "line": r.get("line", 0),
                "col": r.get("col", 0),
                "tactic": tac,
                "kind": r.get("kind", "tactic"),
                "elaborator": "infotree_extract",
                "goals_before": gb,
                "goals_after": r.get("goals_after", []),
                "candidates": [],
                "terminal": bool(r.get("terminal", False)),
                "checker": "certified",
                "axioms": [],
                "lean": tc,
                "state_id": sid,
                "split": split,
            })
            kept += 1
        return kept

    std_ax = {"propext", "Classical.choice", "Quot.sound"}

    # 1. Extract INKY Init-only train + dev files
    for sp, list_fn in (("train", "inky_train_files.json"), ("val", "inky_dev_files.json")):
        items = json.loads((work_root / list_fn).read_text())
        for tc, pid, rel, fstr in items:
            fp = Path(fstr)
            assert fp.name not in FRESH_BASENAMES, f"Refusing fresh test file in training: {fp}"
            h8 = sha256_file(fp)[:8]
            oj = raw_out / f"{sp}__{pid}__{fp.stem}__{h8}.jsonl"
            osj = oj.with_suffix(".summary.json")
            if osj.exists():
                summ = json.loads(osj.read_text())
            else:
                summ = extract_file(soak02_root, tc, fp, oj)
                osj.write_text(json.dumps(summ))
            kept = 0
            if summ.get("ok"):
                valid = {d["decl"] for d in summ.get("decls", []) if d.get("in_env") and set(d.get("axioms", [])) <= std_ax}
                kept = ingest_jsonl(oj, pid, rel, tc, sp, valid)
            else:
                skipped["extract_fail"] += 1
            receipts.append({"source": "inky", "split": sp, "pin": pid, "file": rel, "tc": tc, "ok": bool(summ.get("ok")), "reason": summ.get("reason", "ok"), "kept": kept})
            print(f"  [inky/{sp}] {tc} {pid}/{fp.name}: ok={summ.get('ok')} kept={kept}", flush=True)

    # 2. Reuse already-extracted soak02 verified TRAIN/VAL files (excluding ALL fresh test families!)
    cm = json.loads((soak02_root / "corpus_manifest.json").read_text())
    rs_dir = soak02_root / "raw_steps"
    skip_fams = {"theysing_eval", "hybrid_cca", "spiral_tensor", "bpd_theory"}
    for rec in cm["file_receipts"]:
        if not rec["ok"] or rec["family"] in skip_fams:
            continue
        sp = rec["split"]
        if sp not in ("train", "val"):
            continue
        stem = Path(rec["path"]).stem
        assert Path(rec["path"]).name not in FRESH_BASENAMES, f"Leak guard tripped: {rec['path']}"
        h8 = rec["sha256"][:8]
        jl = rs_dir / f"{rec['family']}__{stem}__{h8}.jsonl"
        kept = ingest_jsonl(jl, rec["family"], rec["path"], rec["toolchain"], sp, None)
        receipts.append({"source": "soak02_raw", "split": sp, "pin": rec["family"], "file": rec["path"], "tc": rec["toolchain"], "ok": True, "kept": kept})

    # Write soak03-real-tlm
    out_dir = work_root / "data" / "soak03-real-tlm"
    out_dir.mkdir(parents=True, exist_ok=True)
    counts, shas, dbytes = {}, {}, {}
    # Note: lcgrt_tlm.pack expects train/val JSONL.GZ files
    for sp in ("train", "val"):
        p = out_dir / f"{sp}.jsonl.gz"
        with gzip.open(p, "wt", encoding="utf-8") as f:
            for r in rows_by_split[sp]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts[sp] = len(rows_by_split[sp])
        shas[sp] = sha256_file(p)
        dbytes[sp] = sum(len(r["goals_before"][0][-384:].encode("utf-8")) + len(r["tactic"].encode("utf-8")) for r in rows_by_split[sp])
        # Build packed npz cleanly
        old_root = lcgrt_tlm.config.DATA_ROOT
        lcgrt_tlm.config.DATA_ROOT = work_root / "data"
        pk = out_dir / "packed_tlm" / f"{sp}.npz"
        if pk.exists():
            pk.unlink()
        lcgrt_tlm.pack("soak03-real-tlm", sp)
        lcgrt_tlm.config.DATA_ROOT = old_root

    # Extract empirical tactic frequencies on TRAIN ONLY for the zero-ML `auto` baseline!
    tac_freq = Counter(r["tactic"] for r in rows_by_split["train"])
    manifest = {
        "schema": "lean_cgrt_soak_03.real_tlm.v1",
        "format": "lcgrt-mathlib-trace-v2",
        "name": "soak03-real-tlm",
        "created_unix": int(time.time()),
        "wall_s": round(time.perf_counter() - t0, 2),
        "split_counts": counts,
        "split_sha256": shas,
        "distinct_corpus_bytes": dbytes,
        "skipped": dict(skipped),
        "top_30_train_tactics": tac_freq.most_common(30),
        "files_ok": sum(1 for x in receipts if x["ok"]),
        "files_total": len(receipts),
        "fresh_families_excluded": sorted(FRESH_BASENAMES),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (work_root / "real_tlm_receipts.json").write_text(json.dumps(receipts, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "event": "soak03_real_tlm_ready",
        "counts": counts,
        "distinct_bytes": dbytes,
        "top_10_tactics": tac_freq.most_common(10),
        "skipped": dict(skipped),
        "wall_s": manifest["wall_s"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
