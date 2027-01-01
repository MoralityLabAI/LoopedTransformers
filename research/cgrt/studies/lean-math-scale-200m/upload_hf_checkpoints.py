"""Upload >100 MB (and optional smaller) Track B checkpoints to Hugging Face Hub.

Reads token silently from `HF_TOKEN_FILE` (default `~/OneDrive/Desktop/hug.txt`; never prints
or commits credentials) and writes a scrubbed URI manifest JSON to Git study dir.
"""
from __future__ import annotations

import hashlib
import json
import sys
import os
from pathlib import Path
from huggingface_hub import HfApi

TOKEN_FILE = Path(os.environ.get("HF_TOKEN_FILE", str(Path.home() / "OneDrive" / "Desktop" / "hug.txt")))
RUNS_DIR = Path(r"D:\lean_math_scale_01\runs")
CORPUS_DIR = Path(r"D:\lean_math_scale_01\data\corpus_v1")
STUDY_DIR = Path(__file__).resolve().parent


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    repo_name = sys.argv[1] if len(sys.argv) > 1 else "lean-math-scale-200m"
    tok = TOKEN_FILE.read_text(encoding="utf-8").strip()
    api = HfApi(token=tok)
    user = api.whoami()["name"]
    repo_id = f"{user}/{repo_name}"
    api.create_repo(repo_id=repo_id, repo_type="model", private=False, exist_ok=True)
    print(f"Target HF repo: https://huggingface.co/{repo_id}", flush=True)

    uploaded = []
    # Upload tokenizer.json once
    tok_p = CORPUS_DIR / "tokenizer.json"
    if tok_p.exists():
        api.upload_file(path_or_fileobj=str(tok_p), path_in_repo="tokenizer.json", repo_id=repo_id, repo_type="model")
        uploaded.append({
            "artifact": "tokenizer.json",
            "bytes": tok_p.stat().st_size,
            "sha256": sha256_file(tok_p),
            "uri": f"https://huggingface.co/{repo_id}/resolve/main/tokenizer.json",
        })

    for d in sorted(RUNS_DIR.iterdir()):
        best = d / "best.pt"
        sm_p = d / "summary.json"
        if not best.exists() or not sm_p.exists():
            continue
        sm = json.loads(sm_p.read_text(encoding="utf-8"))
        remote_name = f"{d.name}/best.pt"
        print(f"Uploading {remote_name} ({best.stat().st_size / 1e6:.1f} MB) ...", flush=True)
        api.upload_file(path_or_fileobj=str(best), path_in_repo=remote_name, repo_id=repo_id, repo_type="model")
        api.upload_file(path_or_fileobj=str(sm_p), path_in_repo=f"{d.name}/summary.json", repo_id=repo_id, repo_type="model")
        uploaded.append({
            "run": d.name,
            "preset": sm["preset"],
            "n_params": sm["n_params"],
            "seen_tokens": sm["seen_tokens"],
            "best_val_bpb": sm["best_val_bpb"],
            "bytes": best.stat().st_size,
            "sha256": sha256_file(best),
            "uri": f"https://huggingface.co/{repo_id}/resolve/main/{remote_name}",
            "blob_uri": f"https://huggingface.co/{repo_id}/blob/main/{remote_name}",
        })

    manifest = {
        "schema": "lean_math_scale_01.hf_checkpoints.v1",
        "repo_id": repo_id,
        "repo_url": f"https://huggingface.co/{repo_id}",
        "artifacts": uploaded,
    }
    out = STUDY_DIR / "hf_checkpoints_manifest.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {out} with {len(uploaded)} artifacts.", flush=True)


if __name__ == "__main__":
    main()
