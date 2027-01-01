"""Ingest the exact frozen INKY-MATH-SOAK-01 corpus read-only into native lcgrt & PPT views.

Reads ONLY from the frozen directory published by INKY-MATH-SOAK-01 (never modifies it):
  - corpus_manifest.json, pins_manifest.json, prime_hubs_audit.json, exclusion_ledger.json
  - split_registry.json (dependency-closure disjoint: train=1,526 / dev=98 / sealed_eval=173)
  - verified_theorems.jsonl (1,797 kernel-verified zero-sorry standard-axiom theorems)

Writes under `LCGRT_WORK_ROOT/data/`:
  - `soak02-shared-tlm`: native `lcgrt.tactic_lm` schema (`train`, `val`, `test_family`)
    where `val` = `dev` split and `test_family` = `sealed_eval` split (strictly untouched
    during training and checkpoint selection).
  - `soak02-shared-ppt`: native `ppt_gym.core` typed ranking pool (`train`, `val`,
    `test_family`) with gold tactic steps (`1`) and hard domain-matched failed /
    wrong-tactic distractors (`0`), plus distinct-byte accounting.
  - `shared_ingest_manifest.json`: exact SHA-256 links back to INKY-MATH-SOAK-01.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

STUDY_DIR = Path(__file__).resolve().parent
CANON_DIR = STUDY_DIR.parents[2] / "lean_cgrt_hrm400"
if str(CANON_DIR) not in sys.path:
    sys.path.insert(0, str(CANON_DIR))

from lcgrt import config as lcgrt_cfg  # noqa: E402
from lcgrt import tactic_lm as lcgrt_tlm  # noqa: E402

SPLIT_MAP = {"train": "train", "dev": "val", "sealed_eval": "test_family"}
FALLBACK_NEG_TACTICS = [
    "rfl", "omega", "simp", "decide", "trivial", "contradiction",
    "assumption", "constructor", "intro h", "cases h", "left", "right",
    "exact Nat.zero_le _", "apply Nat.le_refl", "exact h.symm",
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _norm_tac(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())


def ingest(shared_dir: Path, work_root: Path, seed: int = 20261231) -> dict[str, Any]:
    t0 = time.perf_counter()
    # Pin hashes of upstream frozen manifests
    upstream_pins = {}
    for fn in (
        "corpus_manifest.json",
        "pins_manifest.json",
        "prime_hubs_audit.json",
        "exclusion_ledger.json",
        "split_registry.json",
        "source_lean_verification_receipts.json",
        "verified_theorems.jsonl",
    ):
        p = shared_dir / fn
        if p.exists():
            upstream_pins[fn] = _sha256_file(p)

    split_reg = json.loads((shared_dir / "split_registry.json").read_text(encoding="utf-8"))
    mod_to_split = split_reg["module_to_split"]
    assert split_reg["zero_cross_split_cluster_overlap"] is True
    assert split_reg["zero_cross_split_module_overlap"] is True
    assert split_reg["zero_cross_split_statement_sha_overlap"] is True

    # Load all 1,797 kernel-verified theorems (strictly enforce kernel_verified & zero sorry)
    tlm_rows: dict[str, list[dict]] = {"train": [], "val": [], "test_family": []}
    tacs_by_domain_split: dict[tuple[str, str], list[str]] = defaultdict(list)
    seen_sids: set[str] = set()
    thm_counts: dict[str, Counter] = {"train": Counter(), "val": Counter(), "test_family": Counter()}
    skipped_unverified = 0
    skipped_non_tactic = 0
    skipped_dup = 0
    skipped_unmapped = 0

    for ln in (shared_dir / "verified_theorems.jsonl").read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        if not rec.get("kernel_verified"):
            skipped_unverified += 1
            continue
        mod_key = f"{rec['pin_id']}::{rec['rel_path']}"
        raw_sp = mod_to_split.get(mod_key)
        if raw_sp not in SPLIT_MAP:
            skipped_unmapped += 1
            continue
        sp = SPLIT_MAP[raw_sp]
        dom = rec["domain"]
        thm_counts[sp][dom] += 1
        steps = rec.get("tactic_steps") or []
        if not rec.get("is_tactic_proof") or not steps:
            skipped_non_tactic += 1
            continue
        sig = rec["signature"].strip()
        ctx_tail = (rec.get("context_prefix") or "")[-220:].strip()
        # Cumulative proof prefix (previous tactics in the same theorem) forms exact proof-state context
        prefix_tacs: list[str] = []
        for idx, st_raw in enumerate(steps):
            tac = _norm_tac(st_raw)
            if not tac or tac.startswith(("/-", "--", "-/", "*")) or len(tac.encode("utf-8")) >= lcgrt_tlm.TGT:
                prefix_tacs.append(tac)
                continue
            if re.search(r"\b(sorry|admit|native_decide)\b", tac):
                raise ValueError(f"Forbidden tactic in verified theorem {rec['theorem_uid']}: {tac}")
            prev = "; ".join(prefix_tacs[-3:])
            goal_str = f"[{dom}] {sig}" + (f"\n-- done: {prev}" if prev else "")
            if len(goal_str.encode("utf-8")) > lcgrt_tlm.CTX:
                # Keep tail (target conclusion + done tactics) just like lcgrt.tactic_lm.goal_bytes
                goal_str = goal_str.encode("utf-8")[-lcgrt_tlm.CTX:].decode("utf-8", errors="ignore")
            sid = _sha256_str(f"{rec['statement_sha256']}|{idx}|{prev}")[:24]
            if sid in seen_sids:
                skipped_dup += 1
                prefix_tacs.append(tac)
                continue
            seen_sids.add(sid)
            is_term = idx == len(steps) - 1
            row = {
                "file": mod_key,
                "repo": f"{rec.get('repo', '')}@{rec.get('commit_sha', '')[:12]}",
                "family": dom,
                "decl": rec["full_name"],
                "theorem_uid": rec["theorem_uid"],
                "statement_sha256": rec["statement_sha256"],
                "line": rec["start_line"] + idx,
                "col": 2,
                "tactic": tac,
                "kind": "tactic_step",
                "elaborator": "inky_math_soak_01_verified",
                "goals_before": [goal_str],
                "goals_after": ([] if is_term else [f"[{dom}] remaining_steps={len(steps) - idx - 1}"]),
                "candidates": [],
                "terminal": is_term,
                "checker": "certified",
                "axioms": rec.get("axioms_verified", []),
                "lean": rec.get("toolchain", ""),
                "state_id": sid,
                "split": sp,
            }
            tlm_rows[sp].append(row)
            tacs_by_domain_split[(dom, sp)].append(tac)
            prefix_tacs.append(tac)

    # Check zero statement_sha overlap across splits inside our extracted tactic steps
    shas_by_sp = {sp: {r["statement_sha256"] for r in rows} for sp, rows in tlm_rows.items()}
    assert not (shas_by_sp["train"] & shas_by_sp["val"]), "train/val statement_sha leak!"
    assert not (shas_by_sp["train"] & shas_by_sp["test_family"]), "train/test_family statement_sha leak!"
    assert not (shas_by_sp["val"] & shas_by_sp["test_family"]), "val/test_family statement_sha leak!"

    # Write `soak02-shared-tlm`
    data_root = work_root / "data"
    tlm_dir = data_root / "soak02-shared-tlm"
    tlm_dir.mkdir(parents=True, exist_ok=True)
    tlm_counts, tlm_sha, tlm_bytes = {}, {}, {}
    for sp, rows in tlm_rows.items():
        p = tlm_dir / f"{sp}.jsonl.gz"
        with gzip.open(p, "wt", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        tlm_counts[sp] = len(rows)
        tlm_sha[sp] = _sha256_file(p)
        tlm_bytes[sp] = sum(len(r["goals_before"][0].encode("utf-8")) + len(r["tactic"].encode("utf-8")) for r in rows)
        lcgrt_tlm.pack("soak02-shared-tlm", sp)

    (tlm_dir / "manifest.json").write_text(json.dumps({
        "format": "lcgrt-mathlib-trace-v2",
        "name": "soak02-shared-tlm",
        "source": "inky_math_soak_01_corpus/verified_theorems.jsonl",
        "split_counts": tlm_counts,
        "split_sha256": tlm_sha,
        "distinct_corpus_bytes": tlm_bytes,
        "zero_cross_split_statement_sha_overlap": True,
    }, indent=2) + "\n")

    # Write `soak02-shared-ppt`: domain-matched hard distractors (NO cross-split leakage)
    rng = random.Random(seed)
    ppt_dir = data_root / "soak02-shared-ppt"
    ppt_dir.mkdir(parents=True, exist_ok=True)
    ppt_counts, ppt_bytes = {}, {}
    for sp, rows in tlm_rows.items():
        out_rows = []
        for r in rows:
            dom = r["family"]
            gold = r["tactic"]
            # Hard negative pool from same domain & same split (zero cross-split peeking)
            dom_pool = list({t for t in tacs_by_domain_split[(dom, sp)] if t != gold and 0 < len(t) <= 96})
            # Prefer similar-length / same-head distractors for genuine discriminative signal
            gold_head = gold.split()[0] if gold.split() else ""
            same_head = [t for t in dom_pool if (t.split()[0] if t.split() else "") != gold_head]
            rng.shuffle(same_head)
            rng.shuffle(dom_pool)
            negs = []
            for cand in same_head + dom_pool + FALLBACK_NEG_TACTICS:
                if cand != gold and cand not in negs:
                    negs.append(cand)
                if len(negs) >= 4:
                    break
            cands = [gold] + negs
            labels = [1] + [0] * len(negs)
            perm = list(range(len(cands))); rng.shuffle(perm)
            out_rows.append({
                "root": r["theorem_uid"],
                "family": dom,
                "goal": r["goals_before"][0][-384:],
                "candidates": [cands[i] for i in perm],
                "labels": [labels[i] for i in perm],
                "checks_remaining": 4,
                "source": r["repo"],
                "terminal": r["terminal"],
            })
        out_p = ppt_dir / f"{sp}.jsonl"
        with out_p.open("w", encoding="utf-8") as f:
            for item in out_rows:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        ppt_counts[sp] = len(out_rows)
        ppt_bytes[sp] = sum(len(x["goal"].encode("utf-8")) + sum(len(c.encode("utf-8")) for c in x["candidates"]) for x in out_rows)

    manifest = {
        "schema": "lean_cgrt_soak_02.shared_ingest_manifest.v1",
        "created_unix": int(time.time()),
        "wall_s": round(time.perf_counter() - t0, 2),
        "upstream_corpus_sha256": upstream_pins,
        "theorem_counts_by_split_domain": {sp: dict(c) for sp, c in thm_counts.items()},
        "skipped": {
            "unverified": skipped_unverified,
            "non_tactic": skipped_non_tactic,
            "dup_state_id": skipped_dup,
            "unmapped_module": skipped_unmapped,
        },
        "zero_cross_split_statement_sha_overlap": True,
        "views": {
            "soak02-shared-tlm": {"counts": tlm_counts, "distinct_corpus_bytes": tlm_bytes, "sha256": tlm_sha},
            "soak02-shared-ppt": {"counts": ppt_counts, "distinct_corpus_bytes": ppt_bytes},
        },
    }
    (work_root / "shared_ingest_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({
        "event": "shared_ingested",
        "tlm_counts": tlm_counts,
        "tlm_bytes": tlm_bytes,
        "ppt_counts": ppt_counts,
        "skipped": manifest["skipped"],
        "thm_totals": {sp: sum(c.values()) for sp, c in thm_counts.items()},
        "wall_s": manifest["wall_s"],
    }, indent=2))
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shared-dir", default=os.environ.get("INKY_MATH_CORPUS_DIR", ""))
    ap.add_argument("--work-root", default=str(lcgrt_cfg.WORK_ROOT))
    ap.add_argument("--seed", type=int, default=20261231)
    a = ap.parse_args(argv)
    ingest(Path(a.shared_dir), Path(a.work_root), seed=a.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
