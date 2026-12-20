"""Extract evaluation mentions only after freezing ranks, packets and proof schedules."""

import argparse
from pathlib import Path

from lcgrt_v3.lean_router.split import read

from .assess import retrieval
from .data import reveal
from .plan import manifest


def extract(root, source, folder):
    if manifest(root, folder) != read(folder / "freeze.json"):
        raise ValueError("Changed trial")
    reveal(source, folder)
    report, _ = retrieval(folder)
    print(report["queries"], "queries")
    for part in ("all", "novel"):
        result = report[part]
        print(part, result["cases"], result["modules"], result["mentions"], flush=True)
        for policy, s in result["stats"].items():
            print(
                policy,
                s["top1"],
                s["top3"],
                s["complete"],
                round(s["mean_recall"], 4),
                round(s["module_top1"], 4),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for k in ("root", "source", "folder"):
        parser.add_argument(k, type=Path)
    extract(**vars(parser.parse_args()))
