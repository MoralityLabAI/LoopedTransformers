"""GN-01: prepare paired, independently audited Lean tactic corpora.

This is an ingestion adapter, not a verifier. Never execute teacher text here.
The operator must obtain the audit digest through a trusted replay channel.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import shutil
import tempfile
from collections import Counter
from pathlib import Path

HEX64 = re.compile(r"[0-9a-f]{64}\Z")
HEX40 = re.compile(r"[0-9a-f]{40}\Z")
AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
PRESETS = ("tlm-flat-XS", "tlm-loop-XS", "tlm-hrm-XS", "tlm-trm-XS")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(obj):
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def read_bounded(path, cap=64 * 1024 * 1024):
    with Path(path).open("rb") as f:
        data = f.read(cap + 1)
    require(len(data) <= cap, "input exceeds pilot byte cap")
    return data


def sha_field(value):
    return isinstance(value, str) and HEX64.fullmatch(value) is not None


def pin(value):
    return isinstance(value, str) and HEX40.fullmatch(value) is not None


def tactic_eligible(text):
    # Existing tactic_lm.norm_tactic collapses whitespace; never change a replayed target.
    return isinstance(text, str) and 0 < len(text.encode()) < 96 and text == re.sub(r"\s+", " ", text).strip()


def check_continuation(c):
    require(c["status"] == "independently_replayed", "untrusted continuation status")
    require(sha_field(c["receipt_sha256"]), "missing proof receipt digest")
    require(isinstance(c["axioms"], list) and all(a in AXIOMS for a in c["axioms"]), "unexpected axiom")
    require(isinstance(c["goals_after"], list) and all(isinstance(x, str) and x for x in c["goals_after"]), "invalid successor goals")
    require(isinstance(c["tactic"], str), "invalid tactic")


def project(row, side, split):
    c = row[side]
    return {"kind": "GN01.checked_tactic", "checker": "certified", "split": split,
            "decl": row["root"], "family": row["family"], "state_id": row["id"],
            "theorem_sha256": row["theorem_sha256"], "goals_before": row["goals_before"],
            "goals_after": c["goals_after"], "tactic": c["tactic"], "axioms": c["axioms"],
            "receipt_sha256": c["receipt_sha256"], "terminal": not c["goals_after"]}


def prepare(rows_path, cohort_path, audit_path, expected_audit_sha, out, max_train=10000):
    require(0 < max_train <= 10000, "pilot train cap must be 1..10000")
    out = Path(out)
    require(not out.exists(), "output already exists; use a fresh immutable snapshot")
    raw = read_bounded(rows_path)
    frozen = read_bounded(cohort_path, 2 * 1024 * 1024)
    attestation = read_bounded(audit_path, 2 * 1024 * 1024)
    require(sha_field(expected_audit_sha) and digest(attestation) == expected_audit_sha, "audit pin mismatch")
    audit, cohort = json.loads(attestation), json.loads(frozen)
    require(audit["schema"] == "gn01.independent-audit.v1" and audit["status"] == "passed", "audit not admitted")
    require(audit["replay"] == "independent_whole_proof" and audit["rights_review"] == "approved", "audit scope incomplete")
    require(audit["rows_sha256"] == digest(raw) and audit["cohort_sha256"] == digest(frozen), "audit input mismatch")
    require(pin(audit["teacher_revision"]) and pin(audit["mathlib_commit"]), "immutable revisions required")
    require(isinstance(audit["teacher_model"], str) and bool(audit["teacher_model"].strip()), "teacher identity missing")
    require(audit["lean_version"] == "4.19.0", "requires the native TLM Lean version")
    for k in ("verifier_sha256", "rights_receipt_sha256", "lineage_audit_sha256"):
        require(sha_field(audit[k]), f"missing {k}")
    train, dev = cohort["train"], cohort["dev"]
    reserved = set(cohort["reserved_roots"])
    blocked_families = set(cohort["reserved_families"])
    require(isinstance(train, dict) and isinstance(dev, dict) and train and dev, "empty cohort")
    require(not (set(train) & set(dev) or (set(train) | set(dev)) & reserved), "root overlap")
    require(not (set(train.values()) & set(dev.values()) or (set(train.values()) | set(dev.values())) & blocked_families), "family overlap")
    seen_ids, theorem_splits, input_splits = set(), {}, {}
    selected, counts = {"train": [], "val": []}, Counter()
    for line in raw.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        root, rid, family = row["root"], row["id"], row["family"]
        require(isinstance(rid, str) and rid and rid not in seen_ids, "duplicate or invalid row id")
        seen_ids.add(rid)
        split = "train" if root in train else "val" if root in dev else None
        require(split is not None and family == (train if split == "train" else dev)[root], "unregistered root or family")
        theorem = row["theorem_sha256"]
        require(sha_field(theorem) and theorem_splits.setdefault(theorem, split) == split, "cross-split theorem collision")
        goals = row["goals_before"]
        require(isinstance(goals, list) and goals and all(isinstance(g, str) and g for g in goals), "invalid goals")
        check_continuation(row["reference"])
        if split == "train":
            check_continuation(row["teacher"])
        counts[f"{split}_input"] += 1
        if len(goals) != 1 or len(goals[0].encode()) > 384 or "…" in goals[0]:
            counts[f"{split}_context_excluded"] += 1
            continue
        if not tactic_eligible(row["reference"]["tactic"]) or (split == "train" and not tactic_eligible(row["teacher"]["tactic"])):
            counts[f"{split}_tactic_excluded"] += 1
            continue
        key = digest(goals[0].encode())
        require(input_splits.setdefault(key, split) == split, "cross-split visible-input collision")
        selected[split].append((key, row))
    # Deterministic, one visible input per split; never weight duplicate renderings.
    for split, items in selected.items():
        seen = set()
        unique = []
        for key, row in sorted(items, key=lambda pair: (pair[0], pair[1]["id"])):
            if key not in seen:
                unique.append(row)
                seen.add(key)
        selected[split] = unique[:max_train] if split == "train" else unique
    require(all(selected.values()), "no eligible rows in train or val")
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".gn01-", dir=out.parent))
    try:
        common = {"format": "gn01-paired-tlm-v1", "audit_sha256": expected_audit_sha,
                  "rows_sha256": digest(raw), "cohort_sha256": digest(frozen),
                  "teacher_model": audit["teacher_model"], "teacher_revision": audit["teacher_revision"],
                  "lean_version": audit["lean_version"], "mathlib_commit": audit["mathlib_commit"],
                  "split_counts": {s: len(rs) for s, rs in selected.items()},
                  "split_roots": {s: len({r['root'] for r in rs}) for s, rs in selected.items()},
                  "input_counts": dict(counts), "max_train": max_train,
                  "paired_different_tactics": sum(r["reference"]["tactic"] != r["teacher"]["tactic"] for r in selected["train"]),
                  "scope": "trusted operator attestation; no local Lean execution"}
        for side in ("reference", "teacher"):
            dest = stage / side
            dest.mkdir()
            hashes, byte_counts = {}, {}
            for split, rs in selected.items():
                choice = side if split == "train" else "reference"
                data = b"".join(json_bytes(project(r, choice, split)) for r in rs)
                packed = gzip.compress(data, mtime=0)
                (dest / f"{split}.jsonl.gz").write_bytes(packed)
                hashes[split] = digest(packed)
                byte_counts[split] = sum(len(r[choice]["tactic"].encode()) + 1 for r in rs)
            (dest / "manifest.json").write_bytes(json_bytes(common | {"name": f"{out.name}/{side}", "arm": side,
                                       "split_sha256": hashes, "target_bytes_with_eos": byte_counts}))
        (stage / "receipt.json").write_bytes(json_bytes(common))
        require(not out.exists(), "output appeared during build")
        stage.rename(out)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return common


def plan(root, name, steps=500):
    require(re.fullmatch(r"[A-Za-z0-9_-]+", name) is not None and steps > 0, "invalid run arguments")
    base = Path(root) / "data" / name
    manifests = {}
    for side in ("reference", "teacher"):
        path = base / side
        require(not (path / "packed_tlm").exists(), "stale or existing packed cache; fresh launch required")
        m = json.loads((path / "manifest.json").read_bytes())
        require(m["format"] == "gn01-paired-tlm-v1" and m["arm"] == side, "incorrect manifest")
        for split in ("train", "val"):
            require(digest((path / f"{split}.jsonl.gz").read_bytes()) == m["split_sha256"][split], "shard hash mismatch")
        manifests[side] = m
    a, b = manifests.values()
    for key in ("audit_sha256", "rows_sha256", "cohort_sha256", "teacher_revision", "split_counts"):
        require(a[key] == b[key], "paired manifest mismatch")
    require(a["split_sha256"]["val"] == b["split_sha256"]["val"], "validation mismatch")
    jobs = []
    for preset in PRESETS:
        for seed in (131, 149, 173):
            for side in ("reference", "teacher"):
                dest = Path(root) / "runs" / name / preset / str(seed) / side
                jobs.append(["python", "-m", "lcgrt.tactic_lm", "--data", f"{name}/{side}",
                             "--preset", preset, "--seed", str(seed), "--steps", str(steps),
                             "--warmup", "50", "--batch", "4", "--val-batch", "4", "--val-items", "128",
                             "--device", "cpu", "--threads", "2", "--eval-every", str(steps),
                             "--out", str(dest)])
    return {"work_root": str(Path(root).resolve()), "jobs": jobs, "scope": "plan only; no commands executed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    for arg in ("rows", "cohort", "audit", "out"):
        p.add_argument(f"--{arg}", type=Path, required=True)
    p.add_argument("--audit-sha256", required=True)
    p.add_argument("--max-train", type=int, default=10000)
    p = sub.add_parser("plan")
    p.add_argument("--work-root", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--steps", type=int, default=500)
    a = parser.parse_args()
    result = (prepare(a.rows, a.cohort, a.audit, a.audit_sha256, a.out, a.max_train)
              if a.command == "prepare" else plan(a.work_root, a.name, a.steps))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
