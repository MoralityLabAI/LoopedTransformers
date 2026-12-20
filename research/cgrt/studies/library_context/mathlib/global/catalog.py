"""Stream pinned Mathlib metadata in bounded batches, with no build or network."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
PIN = "56a005855ea17e0b0958f73ec801ae140b0a1679"


def scan(lean, mathlib, out, shard=None):
    if subprocess.check_output(["git", "-C", str(mathlib), "rev-parse", "HEAD"], text=True).strip() != PIN:
        raise ValueError("unexpected Mathlib revision")
    if "version 4.35.0," not in subprocess.check_output([str(lean), "--version"], text=True):
        raise ValueError("expected Lean 4.35.0")
    modules = [line.split()[2] for line in (mathlib/"Mathlib.lean").read_text(encoding="utf8").splitlines()
               if line.startswith("public import Mathlib.")]
    if len(modules) != 8624 or len(set(modules)) != len(modules):
        raise ValueError("incomplete umbrella imports")
    lib = mathlib/".lake/build/lib/lean"
    out.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(modules), 1536):
        if shard is not None and i // 1536 != shard:
            continue
        names = modules[i:i+1536]
        dest = out / f"part-{i:04}.jsonl.gz"
        if dest.exists():
            with gzip.open(dest, "rt", encoding="utf8") as f:
                if [json.loads(line)[0] for line in f] == names:
                    continue
            raise ValueError("existing catalog shard has wrong module order")
        manifest = dest.with_suffix(".txt")
        manifest.write_text("\n".join(names)+"\n", encoding="utf8")
        tmp = dest.with_suffix(".partial")
        cmd = [str(lean), "--run", str(HERE/"Catalog.lean"), str(lib), str(manifest)]
        seen = []
        with gzip.open(tmp, "wb", compresslevel=2) as out_file, subprocess.Popen(
                cmd, stdout=subprocess.PIPE) as p:
            for line in p.stdout:
                try:
                    seen.append(json.loads(line)[0])
                except Exception as exc:
                    raise ValueError(line[:500]) from exc
                out_file.write(line)
                if len(seen) % 384 == 0:
                    print("indexed", i + len(seen), flush=True)
            if p.wait() or seen != names:
                raise ValueError("incomplete extraction")
        tmp.replace(dest)
        print("sealed", i + len(seen), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("lean", "mathlib", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--shard", type=int, choices=range(6))
    args = parser.parse_args()
    scan(args.lean.resolve(), args.mathlib.resolve(), args.out.resolve(), args.shard)
