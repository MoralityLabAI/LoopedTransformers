"""Build the three aligned LEAN-CGRT-SOAK-02 dataset views from pinned Lean sources.

Strictly reuses the exact pinned repos / INKY-MATH-SOAK-01 corpus, verifies every
file with its pinned Lean 4 toolchain (rejecting sorry/admit/native_decide/custom
axioms), extracts real InfoTree tactic transitions via `ExtractSteps.lean`, lifts
real declaration dependency closures into standalone Lean-4.19-certified Horn
graphs via `lgym.exe` + `lcgrt.certify`, and constructs candidate-menu ranking
pools for `ppt_gym.core.PlasticProofTransformer`.

Never trains on historic sealed cohorts (`lcgrt-v1`/`lcgrt-mirror` test splits,
`bpd_lean_curriculum_v2/test*`, or any sealed cohort named in INKY-MATH-SOAK-01).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

STUDY_DIR = Path(__file__).resolve().parent
CANON_DIR = STUDY_DIR.parents[2] / "lean_cgrt_hrm400"
if str(CANON_DIR) not in sys.path:
    sys.path.insert(0, str(CANON_DIR))
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

from lcgrt import config as lcgrt_cfg  # noqa: E402
from lcgrt import dataset as lcgrt_ds  # noqa: E402
from lcgrt import fragment as F  # noqa: E402
from lcgrt import packed as lcgrt_packed  # noqa: E402
from lcgrt import tactic_lm as lcgrt_tlm  # noqa: E402
from lcgrt.certify import certify, decl_name  # noqa: E402
from lcgrt.extract import explore  # noqa: E402
from lcgrt.lean_repl import LeanRepl  # noqa: E402
from lean_extract_real import (  # noqa: E402
    STANDARD_AXIOMS,
    check_file_policy,
    file_sha256,
    lift_decl_dag_to_horn,
    parse_declarations,
    strip_comments,
    toolchain_bin,
    verify_standalone_lean,
)

# Forbidden path fragments (historic sealed / protected test cohorts)
SEALED_SUBSTRINGS = (
    "test_positives.lean",
    "test_negatives.lean",
    "test.jsonl",
    "sealed_confirm",
    "confirmation.jsonl",
    "test_mirror",
    "test_family",
    "test_depth",
)

# Default pinned sources matching INKY-MATH-SOAK-01 (can be overridden by --spec)
DEFAULT_SOURCE_FILES: list[dict[str, str]] = [
    # TheySing P1-P8 standalone arithmetic/combinatorial core (Lean 4.19.0)
    {
        "family": "theysing_eval",
        "repo": "MoralityLabAI/TheySing@5a2007fe",
        "path": str(STUDY_DIR / "TheySingEvalProofs.lean"),
        "toolchain": "4.19.0",
        "split_hint": "val",
    },
]

# Held-out theorem families (entire family withheld from train & val)
HELDOUT_FAMILIES_DEFAULT = {"bpd_theory", "spiral_tensor", "hybrid_cca"}

NEGATIVE_TACTIC_POOL = [
    "exact rfl", "omega", "simp", "decide", "rfl", "trivial", "contradiction",
    "assumption", "constructor", "intro h", "cases h", "left", "right",
    "exact Nat.zero_le _", "apply Nat.le_refl",
]


def _is_sealed(path: str) -> bool:
    low = path.replace("\\", "/").lower()
    return any(s in low for s in SEALED_SUBSTRINGS)


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _extract_tactic_steps_lean(
    lean_path: Path, version_tag: str, out_jsonl: Path, timeout: int = 120,
    work_root: Path | None = None,
) -> dict[str, Any]:
    """Invoke compiled `extract.exe` (or `lean --run ExtractSteps.lean` fallback)."""
    tbin = toolchain_bin(version_tag)
    env = dict(os.environ)
    env["PATH"] = str(tbin) + os.pathsep + env.get("PATH", "")
    v = version_tag.lstrip("v")
    root = work_root or lcgrt_cfg.WORK_ROOT
    exe = root / f"extract_{v}" / ".lake" / "build" / "bin" / "extract.exe"
    if exe.exists():
        cmd = [str(exe), str(lean_path), str(out_jsonl)]
    else:
        ex = STUDY_DIR / "ExtractSteps.lean"
        cmd = [str(tbin / "lean.exe"), "--run", str(ex), str(lean_path), str(out_jsonl)]
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    if out_jsonl.exists():
        out_jsonl.unlink()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout, env=env,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "reason": "timeout", "steps": 0, "decls": [], "errors": []}
    summary = None
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                summary = json.loads(line)
                break
            except json.JSONDecodeError:
                pass
    if summary is None:
        return {
            "ok": False, "reason": f"extractor_rc_{proc.returncode}",
            "stderr_tail": proc.stderr[-400:], "steps": 0, "decls": [], "errors": [],
        }
    return summary


def _discover_repo_lean_files(spec_path: Path | None) -> list[dict[str, str]]:
    """Load explicit source list from JSON spec (synced with INKY-MATH-SOAK-01)."""
    if spec_path is not None:
        data = json.loads(spec_path.read_text(encoding="utf-8"))
        return list(data["sources"])
    return list(DEFAULT_SOURCE_FILES)


def _split_for_family_and_decl(
    family: str, file_rel: str, decl: str, heldout_families: set[str], split_hint: str | None
) -> str:
    """Deterministic family- & file-level split (never mixes a file or closure across splits)."""
    if split_hint in ("train", "val", "test_family"):
        return split_hint
    if family in heldout_families:
        return "test_family"
    # Whole-file hash for val (~15% of non-heldout files)
    h = int(hashlib.sha1(f"{family}:{file_rel}".encode("utf-8")).hexdigest()[:8], 16)
    return "val" if (h % 7 == 0) else "train"


def build_all(
    spec_path: Path,
    work_root: Path,
    *,
    graph_variants_per_family: int = 80,
    mirror_variants_per_family: int = 36,
    seed: int = 20261231,
) -> dict[str, Any]:
    """Verify sources and build `soak02-tlm`, `soak02-graph`, and `soak02-ppt`."""
    t0 = time.perf_counter()
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    sources = spec["sources"]
    heldout_families = set(spec.get("heldout_families", sorted(HELDOUT_FAMILIES_DEFAULT)))
    missing_placeholders = spec.get("missing_or_unproved", [])

    # Guard against any sealed file leaking in
    for s in sources:
        if _is_sealed(s["path"]):
            raise ValueError(f"Refusing sealed/protected cohort file: {s['path']}")

    data_root = work_root / "data"
    tlm_dir = data_root / "soak02-tlm"
    graph_dir = data_root / "soak02-graph"
    ppt_dir = data_root / "soak02-ppt"
    for d in (tlm_dir, graph_dir, ppt_dir):
        d.mkdir(parents=True, exist_ok=True)
    raw_steps_dir = work_root / "raw_steps"
    raw_steps_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify & extract real Lean tactic steps per source file
    file_receipts = []
    tlm_rows_by_split: dict[str, list[dict]] = {"train": [], "val": [], "test_family": [], "test_long": []}
    ppt_rows_by_split: dict[str, list[dict]] = {"train": [], "val": [], "test_family": []}
    verified_decls_by_family: dict[str, list[dict]] = {}
    seen_state_ids: set[str] = set()
    rng = random.Random(seed)

    # Collect tactic vocabulary by family for hard negatives in PPT ranking
    all_tactics_by_split: dict[str, list[str]] = {"train": [], "val": [], "test_family": []}

    for idx_src, src in enumerate(sources, 1):
        p = Path(src["path"])
        fam = src["family"]
        tc = src["toolchain"]
        repo = src.get("repo", "local")
        split_hint = src.get("split_hint")
        if not p.exists():
            file_receipts.append({"path": p.name, "family": fam, "repo": repo, "ok": False, "reason": "missing_file"})
            continue
        raw_text = p.read_text(encoding="utf-8", errors="replace")
        ok_pol, why_pol = check_file_policy(raw_text)
        if not ok_pol:
            print(f"[{idx_src}/{len(sources)}] SKIP {fam}/{p.name}: {why_pol}", flush=True)
            file_receipts.append({"path": p.name, "family": fam, "repo": repo, "ok": False, "reason": why_pol})
            continue
        sha = file_sha256(p)
        step_file = raw_steps_dir / f"{fam}__{p.stem}__{sha[:8]}.jsonl"
        sum_file = step_file.with_suffix(".summary.json")
        if step_file.exists() and sum_file.exists():
            ex_sum = json.loads(sum_file.read_text(encoding="utf-8"))
        else:
            t_f = time.perf_counter()
            ex_sum = _extract_tactic_steps_lean(p, tc, step_file, timeout=90, work_root=work_root)
            sum_file.write_text(json.dumps(ex_sum) + "\n", encoding="utf-8")
            print(f"[{idx_src}/{len(sources)}] {fam}/{p.name} ({tc}) ok={ex_sum.get('ok')} steps={ex_sum.get('steps')} {time.perf_counter()-t_f:.1f}s", flush=True)
        decls_parsed = parse_declarations(raw_text)

        decl_status = {}
        for d in ex_sum.get("decls", []):
            ax = set(d.get("axioms", []))
            ok_d = bool(d.get("in_env")) and "sorryAx" not in ax and ax <= STANDARD_AXIOMS
            decl_status[d["decl"]] = {"certified": ok_d, "axioms": sorted(ax), "steps": d.get("steps", 0)}

        n_steps_kept = 0
        n_steps_dedup = 0
        file_ok = bool(ex_sum.get("ok")) and len(ex_sum.get("errors", [])) == 0
        split = _split_for_family_and_decl(fam, p.name, "", heldout_families, split_hint)
        if file_ok and step_file.exists():
            verified_decls_by_family.setdefault(fam, []).extend(
                [{**d, "file": p.name, "split": split, "repo": repo} for d in decls_parsed]
            )
            step_rows = [json.loads(ln) for ln in step_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            # Mark longest 15% of decls inside train split as test_long? Keep family/file clean first;
            # compute lengths only within non-heldout files for test_long.
            for r in step_rows:
                gb = r.get("goals_before", [])
                tac = lcgrt_tlm.norm_tactic(r.get("tactic", ""))
                if not gb or not tac or len(tac.encode("utf-8")) >= lcgrt_tlm.TGT:
                    continue
                if r.get("kind") in lcgrt_tlm.SKIP_KINDS:
                    continue
                ds = decl_status.get(r["decl"], {"certified": True, "axioms": []})
                if not ds["certified"]:
                    continue
                sid = _sha256_bytes("\n\n".join(gb).encode("utf-8"))[:24]
                if sid in seen_state_ids:
                    n_steps_dedup += 1
                    continue
                seen_state_ids.add(sid)
                row = {
                    "file": f"{fam}/{p.name}",
                    "repo": repo,
                    "family": fam,
                    "decl": r["decl"],
                    "line": r["line"],
                    "col": r["col"],
                    "tactic": tac,
                    "kind": r["kind"],
                    "elaborator": "InfoTree",
                    "goals_before": gb,
                    "goals_after": r.get("goals_after", []),
                    "candidates": [],
                    "terminal": bool(r.get("terminal", False)),
                    "checker": "certified",
                    "axioms": ds["axioms"],
                    "lean": tc,
                    "state_id": sid,
                    "split": split,
                }
                tlm_rows_by_split[split].append(row)
                all_tactics_by_split[split].append(tac)
                n_steps_kept += 1

        file_receipts.append({
            "path": f"{fam}/{p.name}",
            "repo": repo,
            "family": fam,
            "toolchain": tc,
            "sha256": sha,
            "ok": file_ok,
            "reason": "verified" if file_ok else ex_sum.get("reason", f"errors:{len(ex_sum.get('errors', []))}"),
            "split": split,
            "decls_parsed": len(decls_parsed),
            "steps_extracted": ex_sum.get("steps", 0),
            "steps_kept": n_steps_kept,
            "steps_dedup": n_steps_dedup,
            "errors": ex_sum.get("errors", [])[:3],
        })

    # Ingest curated positive/negative/alternative rows from EvalMath/bpd_lean_curriculum_v2 (train & dev ONLY!)
    bpd_cur = spec.get("bpd_curriculum_dir")
    if bpd_cur and Path(bpd_cur).exists():
        for sp_name, dst_sp in (("train", "train"), ("dev", "val")):
            jp = Path(bpd_cur) / f"{sp_name}.jsonl"
            if not jp.exists() or _is_sealed(str(jp)):
                continue
            for ln in jp.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                item = json.loads(ln)
                # Build PPT ranking item pairing verified positive / negative refutations
                goal_txt = str(item.get("statement") or item.get("goal") or item.get("prompt") or "")[:360]
                if not goal_txt:
                    continue
                tac_txt = str(item.get("tactic") or item.get("proof") or item.get("candidate") or "").strip()[:120]
                is_pos = item.get("label") in (1, True, "positive", "verified") or item.get("kind") == "positive"
                if tac_txt and is_pos:
                    negs = [t for t in NEGATIVE_TACTIC_POOL if t != tac_txt][:3]
                    cands = [tac_txt] + negs
                    labels = [1] + [0] * len(negs)
                    order = list(range(len(cands))); rng.shuffle(order)
                    ppt_rows_by_split[dst_sp].append({
                        "root": f"bpd_cur_{item.get('id', len(ppt_rows_by_split[dst_sp]))}",
                        "family": f"bpd_cur_{item.get('family', 'tactic')}",
                        "goal": goal_txt,
                        "candidates": [cands[i] for i in order],
                        "labels": [labels[i] for i in order],
                        "checks_remaining": 4,
                        "source": "bpd_lean_curriculum_v2",
                    })

    # Write `soak02-tlm` JSONL.gz + packed_tlm/*.npz
    tlm_counts: dict[str, int] = {}
    tlm_sha: dict[str, str] = {}
    tlm_distinct_bytes: dict[str, int] = {}
    for sp, rows in tlm_rows_by_split.items():
        if not rows:
            continue
        p_out = tlm_dir / f"{sp}.jsonl.gz"
        with gzip.open(p_out, "wt", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        tlm_counts[sp] = len(rows)
        tlm_sha[sp] = file_sha256(p_out)
        tlm_distinct_bytes[sp] = sum(len(r["goals_before"][0].encode("utf-8")) + len(r["tactic"].encode("utf-8")) for r in rows)
        lcgrt_tlm.pack("soak02-tlm", sp)

    # Also build `soak02-ppt` ranking pool from ALL extracted real Lean tactic transitions
    # (gold tactic + hard distractors from same split's vocabulary)
    for sp in ("train", "val", "test_family"):
        rows = tlm_rows_by_split.get(sp, [])
        pool = sorted(set(all_tactics_by_split.get(sp, []))) or NEGATIVE_TACTIC_POOL
        for r in rows:
            gold = r["tactic"]
            negs = []
            cands_pool = [t for t in pool if t != gold and len(t) <= 96]
            rng.shuffle(cands_pool)
            for cand in cands_pool:
                if cand not in negs:
                    negs.append(cand)
                if len(negs) >= 3:
                    break
            for cand in NEGATIVE_TACTIC_POOL:
                if len(negs) >= 4:
                    break
                if cand != gold and cand not in negs:
                    negs.append(cand)
            cands = [gold] + negs
            labels = [1] + [0] * len(negs)
            order = list(range(len(cands))); rng.shuffle(order)
            ppt_rows_by_split[sp].append({
                "root": f"{r['family']}::{r['decl']}::{r['line']}",
                "family": r["family"],
                "goal": r["goals_before"][0][-384:],
                "candidates": [cands[i] for i in order],
                "labels": [labels[i] for i in order],
                "checks_remaining": 4,
                "source": r["repo"],
                "terminal": r["terminal"],
            })
        out_p = ppt_dir / f"{sp}.jsonl"
        with out_p.open("w", encoding="utf-8") as f:
            for item in ppt_rows_by_split[sp]:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # 2. Lift real verified theorem dependency closures into standalone Lean 4.19 certified Horn graphs
    #    with family-disjoint splits + mirror/deep/equal_alt unsaturated eval holdout!
    graph_theorems: dict[str, list[F.Theorem]] = {
        "train": [], "val": [], "test_family": [], "test_mirror_deep": [],
    }
    taken_hashes: set[str] = set()
    # Dedup against prior lcgrt-v1/lcgrt-mirror if present
    for other in ("lcgrt-v1", "lcgrt-mirror"):
        od = data_root / other
        if od.exists():
            for pf in od.glob("plan*.jsonl"):
                for ln in pf.read_text().splitlines():
                    taken_hashes.add(json.loads(ln)["canonical_hash"])

    # Determine family -> split mapping strictly
    fam_split: dict[str, str] = {}
    for fam, dlist in sorted(verified_decls_by_family.items()):
        if fam in heldout_families:
            fam_split[fam] = "test_family"
        elif any(d.get("split") == "val" for d in dlist) and not any(d.get("split") == "train" for d in dlist):
            fam_split[fam] = "val"
        else:
            fam_split[fam] = "train"

    def add_thm(sp: str, thm: F.Theorem | None) -> bool:
        if thm is None or thm.n_atoms > 64 or len(thm.rules) + len(thm.facts) > 80:
            return False
        h = F.canonical_hash(thm)
        if h in taken_hashes:
            return False
        taken_hashes.add(h)
        graph_theorems[sp].append(thm)
        return True

    # Held-out splits FIRST so dedup always prioritizes held-out
    for fam, dlist in sorted(verified_decls_by_family.items()):
        sp = fam_split[fam]
        # Mirror-deep variants from held-out & val families (unsaturated eval cohort)
        if sp in ("test_family", "val"):
            kept = 0
            for i in range(mirror_variants_per_family * 3):
                if kept >= mirror_variants_per_family:
                    break
                thm = lift_decl_dag_to_horn(
                    dlist, fam, seed=70_000 + i,
                    mirror_p=0.65, deep_len=(5, 9), equal_alt_p=0.35,
                    tid=f"tmd_{fam}_{kept:04d}",
                )
                if add_thm("test_mirror_deep", thm):
                    kept += 1
        # Regular family split graphs (with equal-cost alternatives + dead/deep/cycle decoys)
        target_n = graph_variants_per_family if sp == "train" else max(24, graph_variants_per_family // 2)
        kept = 0
        for i in range(target_n * 3):
            if kept >= target_n:
                break
            thm = lift_decl_dag_to_horn(
                dlist, fam, seed=10_000 + i,
                mirror_p=0.35 if sp == "train" else 0.5,
                deep_len=(2, 4) if sp == "train" else (4, 7),
                equal_alt_p=0.35,
                tid=f"{sp}_{fam}_{kept:04d}",
            )
            if add_thm(sp, thm):
                kept += 1

    # Also explore & independently certify every lifted graph with Lean 4.19 lgym.exe + lcgrt.certify
    graph_totals: dict[str, dict] = {}
    graph_cert_hashes: dict[str, str] = {}
    with LeanRepl(timeout=60) as repl:
        lean_ver = repl.version
        for sp, thms in graph_theorems.items():
            if not thms:
                continue
            sp_dir = graph_dir / sp
            sp_dir.mkdir(parents=True, exist_ok=True)
            recs, cert_items, failures = [], [], 0
            for thm in thms:
                try:
                    rec = explore(repl, thm)
                except Exception:
                    failures += 1
                    continue
                rec["split"] = sp
                recs.append((rec, thm))
                cert_items.append((thm.tid, thm, rec["proof"]["script"]))
            receipt = certify(cert_items, timeout=300) if cert_items else {"status": {}, "passed": 0, "source_sha256": None, "lean_version": lean_ver}
            status = receipt.pop("status", {})
            shard_p = sp_dir / "shard_00000.jsonl.gz"
            with gzip.open(shard_p, "wt", encoding="utf-8") as f:
                passed = 0
                states = 0
                for r, _ in recs:
                    st = status.get(decl_name(r["tid"]), "missing")
                    r["certificate"] = {
                        "status": st,
                        "source_sha256": receipt["source_sha256"],
                        "lean_version": receipt["lean_version"],
                    }
                    if st == "passed":
                        passed += 1
                        states += len(r["path"])
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            (sp_dir / "shard_00000.cert.json").write_text(json.dumps(receipt, indent=1) + "\n")
            graph_totals[sp] = {"theorems": len(recs), "certified": passed, "states": states, "failures": failures}
            graph_cert_hashes[sp] = receipt.get("source_sha256") or ""
            # Pack for native lcgrt.train
            lcgrt_packed.pack("soak02-graph", sp)

    # Save manifests for all three views
    graph_manifest = {
        "format": "lcgrt-shards-v1",
        "name": "soak02-graph",
        "lean_version": lean_ver,
        "heldout_families": sorted(heldout_families),
        "family_splits": fam_split,
        "totals": graph_totals,
        "cert_source_sha256": graph_cert_hashes,
        "dedup": "canonical_hash across all splits and prior lcgrt-v1/lcgrt-mirror",
    }
    (graph_dir / "manifest.json").write_text(json.dumps(graph_manifest, indent=2) + "\n")

    tlm_manifest = {
        "format": "lcgrt-mathlib-trace-v2",
        "name": "soak02-tlm",
        "heldout_families": sorted(heldout_families),
        "split_counts": tlm_counts,
        "split_sha256": tlm_sha,
        "distinct_corpus_bytes": tlm_distinct_bytes,
    }
    (tlm_dir / "manifest.json").write_text(json.dumps(tlm_manifest, indent=2) + "\n")

    ppt_counts = {sp: len(v) for sp, v in ppt_rows_by_split.items()}
    ppt_bytes = {
        sp: sum(len(r["goal"].encode("utf-8")) + sum(len(c.encode("utf-8")) for c in r["candidates"]) for r in v)
        for sp, v in ppt_rows_by_split.items()
    }
    master_manifest = {
        "study": "LEAN-CGRT-SOAK-02",
        "created_unix": int(time.time()),
        "wall_s": round(time.perf_counter() - t0, 2),
        "spec_sha256": file_sha256(spec_path),
        "heldout_families": sorted(heldout_families),
        "family_splits": fam_split,
        "sealed_cohorts_excluded": list(SEALED_SUBSTRINGS),
        "missing_or_unproved_records": missing_placeholders,
        "file_receipts": file_receipts,
        "files_verified": sum(1 for r in file_receipts if r.get("ok")),
        "files_rejected_or_missing": sum(1 for r in file_receipts if not r.get("ok")),
        "views": {
            "soak02-tlm": tlm_manifest,
            "soak02-graph": graph_manifest,
            "soak02-ppt": {"counts": ppt_counts, "distinct_corpus_bytes": ppt_bytes},
        },
    }
    (work_root / "corpus_manifest.json").write_text(json.dumps(master_manifest, indent=2) + "\n")
    print(json.dumps({
        "event": "corpus_built",
        "files_verified": master_manifest["files_verified"],
        "files_rejected_or_missing": master_manifest["files_rejected_or_missing"],
        "tlm_counts": tlm_counts,
        "tlm_distinct_bytes": tlm_distinct_bytes,
        "graph_totals": graph_totals,
        "ppt_counts": ppt_counts,
        "wall_s": master_manifest["wall_s"],
    }, indent=2))
    return master_manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, help="JSON corpus spec listing pinned Lean files")
    ap.add_argument("--work-root", default=str(lcgrt_cfg.WORK_ROOT))
    ap.add_argument("--graph-variants-per-family", type=int, default=80)
    ap.add_argument("--mirror-variants-per-family", type=int, default=36)
    ap.add_argument("--seed", type=int, default=20261231)
    a = ap.parse_args(argv)
    if sys.platform == "win32":
        from lcgrt.ramcap import Job, parse_size
        job = Job(parse_size("5G"), priority="below_normal")
        job.assign_self()
    build_all(
        Path(a.spec), Path(a.work_root),
        graph_variants_per_family=a.graph_variants_per_family,
        mirror_variants_per_family=a.mirror_variants_per_family,
        seed=a.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
