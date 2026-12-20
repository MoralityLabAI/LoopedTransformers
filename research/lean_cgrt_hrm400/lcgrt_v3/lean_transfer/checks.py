"""Rebuild decisions and compare all supplied evidence without requesting interactive model calls."""

import argparse
from pathlib import Path

from lcgrt_v3.lean_guidance.split import digest
from lcgrt_v3.lean_router.split import read

from . import (
    additional,
    assess,
    coverage,
    diagnostic,
    gate,
    overlap,
    prop_slice,
    retry,
    warm,
)


def examples(folder):
    files = diagnostic.audit(folder, check=True)
    cold = diagnostic.live(folder)
    lazy = diagnostic.live(folder, "lazy")
    if cold != lazy or cold not in files.values():
        raise ValueError("The live examples and the diagnostic have different sources")
    print("same live witness", digest(lazy))


def check(root, folder, gates=False):
    assess.run(root, folder, check=True)
    overlap.run(root, folder, check=True)
    gate.run(folder, check=True, verify_fsi=gates)
    if (
        read(folder / "coverage/summary.json")["tasks"]
        != read(folder / "freeze.json")["files"]["coverage/dev.json"]
    ):
        raise ValueError("Different coverage set")
    coverage.audit(root, folder, check=True)
    examples(folder)
    additional.run(folder, check=True)
    retry.run(folder, "check")
    prop_slice.run(folder, "check")
    warm.audit(folder)
    print("Replay passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--gates", action="store_true")
    check(**vars(parser.parse_args()))
