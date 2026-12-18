"""Build experiments/lt_rlens_03/reproducibility_manifest.json with SHA-256 hashes of all shareable artifacts."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys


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


def collect_env_fingerprint() -> dict:
    fp = {
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
    }
    try:
        import torch
        import transformers
        fp["torch"] = torch.__version__
        fp["cuda_available"] = torch.cuda.is_available()
        fp["cuda_version"] = torch.version.cuda
        fp["transformers"] = transformers.__version__
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            fp["gpu_name"] = props.name
            fp["gpu_total_mib"] = round(props.total_memory / (1024 * 1024), 2)
    except Exception as exc:
        fp["torch_probe_error"] = str(exc)
    try:
        lean_v = subprocess.check_output(["E:\\elan\\bin\\lean.exe", "--version"], text=True, stderr=subprocess.DEVNULL).strip()
        fp["lean_version"] = lean_v
    except Exception:
        fp["lean_version"] = "not_found"
    return fp


def build_manifest(repo_root: Path, exp_dir: Path, out_path: Path) -> dict:
    code_files = sorted(set(
        list((repo_root / "research_gym" / "scripts").glob("rlens03*.py"))
        + list((repo_root / "research_gym" / "scripts").glob("rlens02*.py"))
        + list((repo_root / "research_gym" / "scripts").glob("rlens3050*.py"))
        + list((repo_root / "tests").glob("test_rlens03*.py"))
        + list((repo_root / "tests").glob("test_rlens02*.py"))
        + list((repo_root / "tests").glob("test_rlens3050*.py"))
    ))

    env_fp_path = exp_dir / "environment_fingerprint.json"
    env_fp = collect_env_fingerprint()
    env_fp_path.write_text(json.dumps(env_fp, indent=2, sort_keys=True) + "\n", encoding="utf-8")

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
            "n_seal_fresh_confirmation": sum(
                1 for r in entries if r.get("preflight", {}).get("verdict") == "SEAL_FRESH_CONFIRMATION"
            ),
        }

    lean_receipt_path = exp_dir / "lean" / "lean_compile_receipt.txt"
    lean_status = {
        "lean_file": "experiments/lt_rlens_03/lean/LT_RLENS_03.lean",
        "receipt_present": lean_receipt_path.exists(),
        "receipt_sha256": sha256_file(lean_receipt_path) if lean_receipt_path.exists() else None,
    }

    manifest = {
        "campaign_id": "LT-RLENS-03",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_branch": git_out(repo_root, "rev-parse", "--abbrev-ref", "HEAD"),
        "git_head_before_commit": git_out(repo_root, "rev-parse", "HEAD"),
        "parent_branch": "research/lt-rlens-02-3050",
        "pinned_starting_commit": "57e144e9eb198ea3cb339f3cf3d819bc6dd4b5ab",
        "hardware_constraint": "NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB VRAM, <= 3.3 GiB board target) exclusively; zero Colab compute units and zero RTX 5080 usage.",
        "sealed_eval_policy": "No sealed confirmation banks or historical held-out benchmarks (e.g. ARG-03-N) were opened. All empirical causal results are unsealed development pilots.",
        "excluded_non_shareable": [
            "Model checkpoint weights (*.safetensors, *.pt, *.bin) stored outside repo on E:\\Research_Engine and D:\\Research_Engine",
            "tmp/ (local EvalMath clone and symlinked checkpoints)",
            "Raw Basil-1B / Basil-1B-TSD generated text traces (excluded due to undeclared upstream SPDX license)",
        ],
        "environment_fingerprint": env_fp,
        "lean_verification": lean_status,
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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", default=".")
    ap.add_argument("--exp-dir", default="experiments/lt_rlens_03")
    ap.add_argument("--out", default="experiments/lt_rlens_03/reproducibility_manifest.json")
    args = ap.parse_args()
    m = build_manifest(Path(args.repo_root).resolve(), Path(args.exp_dir).resolve(), Path(args.out).resolve())
    print(f"Wrote {args.out}: {len(m['code_files'])} code files, {m['artifact_count']} artifacts ({m['artifact_total_bytes'] / (1024*1024):.2f} MiB)")


if __name__ == "__main__":
    main()
