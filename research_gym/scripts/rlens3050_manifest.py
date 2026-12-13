"""Build experiments/lt_rlens_01/reproducibility_manifest.json with SHA-256 hashes of all shareable artifacts."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_out(repo_root: Path, *args: str) -> str:
    try:
        return subprocess.check_output(["git", "-C", str(repo_root), *args], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


def build_manifest(repo_root: Path, exp_dir: Path, out_path: Path) -> dict:
    code_files = sorted(
        list((repo_root / "research_gym" / "scripts").glob("rlens3050*.py"))
        + list((repo_root / "tests").glob("test_rlens3050*.py"))
    )
    artifact_files = sorted(
        p for p in exp_dir.rglob("*")
        if p.is_file() and p.resolve() != out_path.resolve()
    )

    code_entries = [
        {
            "path": p.relative_to(repo_root).as_posix(),
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
        for p in code_files
    ]
    artifact_entries = [
        {
            "path": p.relative_to(repo_root).as_posix(),
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
        for p in artifact_files
    ]

    env_fp_path = exp_dir / "environment_fingerprint.json"
    env_fp = json.loads(env_fp_path.read_text(encoding="utf-8")) if env_fp_path.exists() else {}

    evalmath_path = exp_dir / "evalmath_master_summary.json"
    evalmath_counts = {}
    if evalmath_path.exists():
        em = json.loads(evalmath_path.read_text(encoding="utf-8"))
        entries = em.get("entries", [])
        evalmath_counts = {
            "n_scored_dirs": em.get("n_scored", len(entries)),
            "n_pilots": sum(1 for r in entries if "preflight" in r),
            "n_fsi": sum(1 for r in entries if "fsi" in r),
            "n_authorized_confirmations": sum(
                1 for r in entries if r.get("preflight", {}).get("confirmation_authorized") is True
            ),
        }

    manifest = {
        "campaign_id": "LT-RLENS-01",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_branch": git_out(repo_root, "rev-parse", "--abbrev-ref", "HEAD"),
        "git_head_before_commit": git_out(repo_root, "rev-parse", "HEAD"),
        "pinned_starting_commit": "d5619e64ecd486ad704d5b11429ddd12e04438de",
        "hardware_constraint": "NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB VRAM) exclusively; no cloud or RTX 5080 used.",
        "sealed_eval_policy": "No sealed confirmation banks or historical held-out benchmarks (e.g. ARG-03-N) were opened. All causal results are unsealed development pilots.",
        "excluded_non_shareable": [
            "tmp/trained_ckpts/*.final.pt (local model weights)",
            "tmp/adapted_ckpts/*.final.pt (adapted SPC-04 weights)",
            "tmp/evalmath/ (external EvalMath repository clone)",
            "Raw Basil-1B generated text traces (excluded due to undeclared upstream SPDX license)",
        ],
        "environment_fingerprint": env_fp,
        "evalmath_summary": evalmath_counts,
        "code_files": code_entries,
        "artifact_count": len(artifact_entries),
        "artifact_total_bytes": sum(e["bytes"] for e in artifact_entries),
        "artifacts": artifact_entries,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--exp-dir", default="experiments/lt_rlens_01")
    ap.add_argument("--out", default="experiments/lt_rlens_01/reproducibility_manifest.json")
    args = ap.parse_args()
    m = build_manifest(Path(args.repo_root).resolve(), Path(args.exp_dir).resolve(), Path(args.out).resolve())
    print(f"Wrote {args.out}: {len(m['code_files'])} code files, {m['artifact_count']} artifacts ({m['artifact_total_bytes'] / (1024*1024):.2f} MiB)")


if __name__ == "__main__":
    main()
