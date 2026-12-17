"""Download the public, pinned Basil checkpoint without adding weights to Git."""
from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
from pathlib import Path

REPO = "Rhine-AI/basil-1b"
REVISION = "4a6f256d268118832c62fa6e27aa2df9c3d3bd75"
WEIGHTS_SHA256 = "6de4d8a5f77c4c9dcd3ea210d21dc51c39626ec64b863f559763ff7ec31f0b92"
FILES = ("config.json", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json",
         "tokenizer/special_tokens_map.json", "tokenizer/chat_template.jinja", "model.safetensors")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    for name in FILES:
        target = args.destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            partial = target.with_suffix(target.suffix + ".partial")
            url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
            with urllib.request.urlopen(url, timeout=120) as source, partial.open("wb") as dest:
                shutil.copyfileobj(source, dest, 8*1024*1024)
            partial.replace(target)
        print(f"{name}: {target.stat().st_size} bytes", flush=True)
    actual = digest(args.destination / "model.safetensors")
    if actual != WEIGHTS_SHA256:
        raise RuntimeError(f"Checkpoint SHA-256 mismatch: {actual}")
    print("Checkpoint hash verified", flush=True)


if __name__ == "__main__":
    main()
