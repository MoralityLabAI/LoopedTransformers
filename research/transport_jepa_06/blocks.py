"""Run four disjoint CPU shards, each with its own randomized fit blocks."""

import concurrent.futures
import subprocess
import sys
from pathlib import Path


def shard(i):
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True, parents=True)
    with (out / f"worker{i}.log").open("a") as f:
        subprocess.run(
            [
                sys.executable,
                "mixer.py",
                "--out",
                str(out),
                "--start",
                str(601 + i),
                "--stride",
                "4",
            ],
            stdout=f,
            check=True,
        )


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(shard, range(4)))
