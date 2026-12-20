"""Run the reusable proof obligations in parallel rows and reconcile order-dual paths."""

import asyncio
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from .emit import certificate
from .graph import bfs, moves, targets, valid
from .rank import features
from .sharp import append

LOCAL = tuple(p for p, vs in targets().items() if "laws" in vs)
MODES = ("bfs", "loop", "dual")


def dual(path):
    return [w.swapcase() for w in reversed(path)]


@torch.inference_mode()
def collect(model, mode):
    paths = {p: [p[0]] for p in LOCAL}
    active = dict.fromkeys(LOCAL)
    nodes = 0
    mirrored = 0
    if mode == "bfs":
        for u, v in LOCAL:
            paths[u, v], cost = bfs(u, v)
            nodes += cost
    elif mode in ("dual", "loop"):
        for _ in range(8):
            if not active:
                break
            pending = {}
            for u, v in list(active):
                path = paths[u, v]
                a = path[-1]
                opts = {w: r for w, r in moves(a, max(len(u), len(v)) + 1).items() if w not in path}
                nodes += 1
                if v in opts:
                    path.append(v)
                    del active[u, v]
                elif not opts:
                    del active[u, v]
                else:
                    pending[u, v] = opts
            if mode == "dual":
                for u, v in LOCAL:
                    other = paths[v.swapcase(), u.swapcase()]
                    if paths[u, v][-1] != v and other[-1] == u.swapcase():
                        paths[u, v] = dual(other)
                        mirrored += 1
                        active.pop((u, v), None)
                        pending.pop((u, v), None)
            if not pending:
                break
            width = max(map(len, pending.values()))
            mask = torch.zeros((len(pending), width), dtype=torch.bool)
            x = torch.zeros((*mask.shape, 26))
            for i, ((u, v), opts) in enumerate(pending.items()):
                a = paths[u, v][-1]
                x[i, : len(opts)] = torch.tensor([features(a, w, v, r) for w, r in opts.items()])
                mask[i, : len(opts)] = True
            ids = model(x, mask).argmax(-1).tolist()
            for (pair, opts), idx in zip(pending.items(), ids, strict=True):
                paths[pair].append(list(opts)[idx])
    else:
        raise ValueError("Unknown batch mode")
    return {
        "mode": mode,
        "nodes": nodes,
        "mirrored": mirrored,
        "routes": [[u, v, path] for (u, v), path in paths.items() if path[-1] == v],
    }


def validate(packet, mode):
    if mode not in MODES or packet["mode"] != mode:
        raise ValueError("Unexpected batch policy")
    out = {}
    for u, v, p in packet["routes"]:
        if (u, v) not in LOCAL or (u, v) in out or not valid(u, v, p):
            raise ValueError("Unverified reply")
        out[u, v] = p
    if len(out) != len(LOCAL) and mode != "loop":
        raise ValueError("Incomplete proof")
    return out


async def run(root):
    from .service import client

    recordings = {k: [] for k in MODES}
    last = {}
    async with client(root, batch=True) as ask:
        for i in range(10):
            for k in MODES[i % 3 :] + MODES[: i % 3]:
                t = perf_counter()
                packet = await ask(k)
                valid_routes = validate(packet, k)
                elapsed = perf_counter() - t
                if i:
                    if packet != last[k]:
                        raise ValueError("Unstable batch outputs")
                    recordings[k].append(elapsed)
                last[k] = packet
                if k == "dual":
                    selected = valid_routes
    for k in MODES:
        print(k, len(last[k]["routes"]), last[k]["nodes"], last[k]["mirrored"], median(recordings[k]))
    (root / "batch.json").write_text(json.dumps({"seconds": recordings, "packets": last}), encoding="utf8")
    out = root / "batch"
    out.mkdir(exist_ok=True)
    certificate(out, selected)
    append(out)


if __name__ == "__main__":
    asyncio.run(run(Path(sys.argv[1])))
