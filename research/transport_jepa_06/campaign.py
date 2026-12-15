"""Run only after the frozen screen selection. One tier at a time."""

import argparse
import concurrent.futures
import json
import random
import subprocess
import sys
from pathlib import Path


def replicate(args):
    import torch

    import mixer as m

    device = torch.device("cpu")
    m.configure(device)
    selected = json.loads(args.selection.read_text())["selected"]
    for seed in range(801 + args.shard, 817, 4):
        arms = list(dict.fromkeys(["C1", "C2", selected]))
        random.Random(seed).shuffle(arms)
        panels = m.panels(seed, device)
        for arm in arms:
            path = args.out / f"{seed}-{arm}.json.gz"
            if path.exists():
                continue
            doc = m.fit(
                seed, arm, device, panels, m.calibration(), path.with_suffix(".pt")
            )
            m.save(path, doc)
            print(seed, arm, doc["rows"][-1]["seconds"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tier", choices=["replicate", "96", "288", "648"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--selection", type=Path, default=Path("evidence/summary.json"))
    parser.add_argument("--shard", type=int)
    args = parser.parse_args()
    if args.shard is not None:
        return replicate(args)
    args.out.mkdir(exist_ok=True, parents=True)
    if args.tier == "replicate":
        cmd = [sys.executable, "campaign.py", "replicate", str(args.out)]
    else:
        config = [
            d
            for d in json.loads(Path("transfer.json").read_text())
            if str(d["width"]) == args.tier
        ]
        assert len(config) == 1
        cfg = args.out / "config.json"
        cfg.write_text(json.dumps(config))
        cmd = [
            sys.executable,
            "transfer.py",
            "--config",
            str(cfg),
            "--workers",
            "4",
            "--out",
            str(args.out),
        ]

    def worker(i):
        with (args.out / f"worker{i}.log").open("a") as f:
            subprocess.run(
                [*cmd, "--selection", str(args.selection), "--shard", str(i)],
                stdout=f,
                check=True,
            )

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(worker, range(4)))


if __name__ == "__main__":
    main()
