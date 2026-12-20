"""Post hoc CPU engineering diagnostic. Start at cached features, include learned encoding."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch

from lcgrt_v3.lean_focus.kernel import write
from lcgrt_v3.lean_router.split import read

from .exact import direct
from .train import SCALE, features, load
from .vector import COMMON, LIMIT, score_grid, winners


def anchors(t):
    values = (t.double() * SCALE).round().numpy()
    if not np.isfinite(values).all() or np.max(np.abs(values)) > LIMIT:
        raise ValueError("Grid overflow")
    return values.astype(np.int64)


@torch.inference_mode()
def run(root, verify=False, repeat=False):
    torch.set_num_threads(2)
    lib, dev, models = load(root)
    x, m, _, names = features(lib, dev)
    data = read(root / "stop" / "rows.json")
    net = models["bounded"]
    grid = anchors(net.inputs(x))
    scores = score_grid(grid)
    if len(data) != len(dev):
        raise ValueError("Different row count")
    for i, (r, row) in enumerate(zip(dev, data)):
        if (
            r["key"] != row["key"]
            or names[i] != row["names"]
            or grid[i, : len(names[i])].tolist() != row["anchors"]
        ):
            raise ValueError("Mismatched inputs")
        for j, v in enumerate(row["anchors"]):
            if direct(v) * COMMON != int(scores[i, j]):
                raise ValueError("Disagreement with exact scores")

    def fast(x, m):
        return winners(anchors(net.inputs(x)), m.numpy())[0]

    def float6(x, m):
        return net(x, m).argmax(-1).numpy()

    def loop(x, m):
        return models["loop"](x, m).argmax(-1).numpy()

    def linear(x, m):
        return models["linear"](x).squeeze(-1).masked_fill(~m, -1e4).argmax(-1).numpy()

    methods = {"direct": fast, "float6": float6, "loop": loop, "linear": linear}
    results = {}
    for bs in (1, 32):
        batches = list(zip(x.split(bs), m.split(bs)))

        # A different matrix size can change PyTorch rounding even with fixed weights.
        batch_grid = np.concatenate([anchors(net.inputs(u)) for u, _ in batches])
        diff = int(((grid != batch_grid) & m.numpy()[..., None]).sum())
        mismatches = {}
        for name, fn in methods.items():
            actual = np.concatenate([fn(*pair) for pair in batches])
            target = np.asarray([r["choice"][name] for r in data])
            mismatches[name] = int((actual != target).sum())
        stats = {"changed_grid_entries": diff, "changed_top": mismatches}
        results[str(bs)] = stats
        if verify:
            continue
        order = list(methods)
        timing = {k: [] for k in order}
        for it in range(8):
            i = it % len(order)
            for name in order[i:] + order[:i]:
                fn = methods[name]
                t = perf_counter_ns()
                for pair in batches:
                    fn(*pair)
                timing[name].append((perf_counter_ns() - t) / len(dev) / 1000)
        stats.update(microseconds_per_query=timing, median={k: median(v) for k, v in timing.items()})
        print(bs, stats["median"], diff, mismatches)
    out = root / "stop" / ("encoded-repeat.json" if repeat else "encoded-timing.json")
    if verify:
        saved = read(out)
        for k, items in results.items():
            for a, v in items.items():
                if saved[k][a] != v:
                    raise ValueError("Changed batch comparison")
        print("Exact vector crosscheck and batch comparisons passed")
    else:
        write(out, results)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--repeat", action="store_true")
    run(**vars(ap.parse_args()))
