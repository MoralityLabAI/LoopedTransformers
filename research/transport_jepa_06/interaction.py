"""Exploratory, independent 2x2 L2 interaction after the 117K screen."""

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, stdev

import analyse as a

ARMS = ("A1", "Al2", "C1", "Cl2")
STARTS = {0: 1101, 96: 1121, 288: 1141}


def order(i):
    # Williams design. Each ordered pair occurs once within a four-block group.
    offset = (i + i // 4) % 4
    return [ARMS[(k + offset) % 4] for k in (0, 1, 3, 2)]


def train(width, out, worker):
    import torch

    import mixer as m
    import transfer as t

    device = torch.device("cpu")
    m.configure(device)
    for i in range(worker, 12, 4):
        seed = STARTS[width] + i
        data = t.panel_set(seed) if width else m.panels(seed, device)
        for arm in order(i):
            path = out / f"{width}-{seed}-{arm}.json.gz"
            if path.exists():
                continue
            doc = (
                t.run(seed, width, arm, 300, device, out, data)
                if width
                else m.fit(
                    seed,
                    arm,
                    device,
                    data,
                    m.calibration(),
                    path.with_suffix(".pt"),
                    steps=150,
                )
            )
            m.save(path, doc)
            print(width, seed, arm, round(doc["rows"][-1]["seconds"], 3), flush=True)


def summary(docs, width):
    start = STARTS[width]
    seeds = range(start, start + 12)
    assert set(docs) == {(s, k) for s in seeds for k in ARMS}
    end = 300 if width else 150
    out = []
    for s in seeds:
        for field in ("initial", "train_stream"):
            assert len({docs[s, k][field] for k in ARMS}) == 1
        runs = {k: docs[s, k]["rows"][1:] for k in ARMS}
        for rows in runs.values():
            assert [r["step"] for r in rows] == list(range(end // 6, end + 1, end // 6))
        cap = min(v[-1]["seconds"] for v in runs.values())
        record = {"seed": s, "order": ",".join(order(s - start)), "seconds": cap}
        for k, rows in runs.items():
            available = [r for r in rows if r["seconds"] <= cap]
            record[k + "_step"] = available[-1]["step"] if available else 0
            record[k + "_fixed"] = a.score(rows[-1])
            record[k + "_time"] = a.score(available[-1]) if available else 0.0
        for suffix in ("fixed", "time"):
            for mode in ("A", "C"):
                record[mode + "_" + suffix] = (
                    record[mode + "l2_" + suffix] - record[mode + "1_" + suffix]
                )
            record["interaction_" + suffix] = (
                record["C_" + suffix] - record["A_" + suffix]
            )
        out.append(record)
    means = {k: mean(r[k] for r in out) for k in out[0] if k not in ("order", "seed")}
    for suffix in ("fixed", "time"):
        values = [r["interaction_" + suffix] for r in out]
        means["sd_" + suffix] = stdev(values)
        means["wins_" + suffix] = sum(x > 0 for x in values)
    return means, out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("width", type=int, choices=STARTS)
    parser.add_argument("out", type=Path)
    parser.add_argument("--worker", type=int)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.worker is not None:
        train(args.width, args.out, args.worker)
        return

    def run(i):
        with (args.out / f"worker{i}.log").open("a") as f:
            subprocess.run(
                [
                    sys.executable,
                    "interaction.py",
                    str(args.width),
                    str(args.out),
                    "--worker",
                    str(i),
                ],
                check=True,
                stdout=f,
            )

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run, range(4)))
    docs = a.read(args.out)
    means, rows = summary(docs, args.width)
    label = Path("evidence") / f"interaction-{args.width}"
    a.write(label.with_suffix(".json"), means)
    a.export_csv(label.with_suffix(".csv"), rows)
    a.bundle(docs, label.with_suffix(".jsonl.gz"))
    print(args.width, means["interaction_fixed"], means["interaction_time"])


if __name__ == "__main__":
    main()
