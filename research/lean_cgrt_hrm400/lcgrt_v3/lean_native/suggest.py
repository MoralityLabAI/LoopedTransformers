"""Turn mesh_dump diagnostics into numeric hints through a local MCP worker pair."""

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

from lcgrt_v3.lean_order.graph import Task, replay
from lcgrt_v3.lean_order.service import call, client

from .curate import curate, restore


async def suggest(session, group, budget=5, retry=256):
    paths = []
    for row in group:
        t = Task.read(row)
        ctx = curate(t, budget)
        bounded = await call(session, "prove", task=ctx.task, kind="single", budget=budget)
        if bounded["solved"]:
            path = restore(t, ctx, [(j, tuple(w)) for j, w in bounded["path"]])
        elif retry:
            r = await call(session, "resolve", task=t, limit=retry)
            if r["status"] != "proved":
                return None
            path = [(j, tuple(w)) for j, w in r["path"]]
        else:
            return None
        replay(t, path)
        paths.append(path)
    return json.dumps(paths, separators=(",", ":"))


def requests(lines):
    for line in lines:
        if line.startswith("MESH "):
            yield json.loads(line[5:])


def fill(source, paths):
    # Treat source as trusted Lean. Never insert model text, identifiers or tactics.
    entries = list(paths)
    if any(p is None or not re.fullmatch(r"[\[\]0-9,\-]+", p) for p in entries):
        raise ValueError("A goal is unresolved or invalid")
    it = iter(entries)

    def replace(m):
        hint = next(it, None)
        if hint is None:
            raise ValueError("Missing query")
        return f'{m[1]}mesh_path {m[2]} "{hint}"'

    result = re.sub(r"(?m)^([ \t]*)mesh_dump[ \t]+(.+[ \t]+\d+)[ \t]*$", replace, source)
    if next(it, None) is not None:
        raise ValueError("Unmatched query")
    return result


async def main(args):
    stream = sys.stdin if args.log == "-" else Path(args.log).read_text(encoding="utf8").splitlines()
    groups = list(requests(stream))
    if not groups:
        raise ValueError("No MESH lines found")
    async with client(args.weights) as session:
        paths = [await suggest(session, group, args.budget, args.retry) for group in groups]
    if args.fill:
        source, target = args.fill
        candidate = fill(source.read_text(encoding="utf8"), paths)
        with target.open("xb") as f:
            f.write(candidate.encode())
    else:
        for path in paths:
            print(json.dumps(path) if path is not None else "unknown")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("log", nargs="?", default="-")
    parser.add_argument("--budget", default=5, type=int)
    parser.add_argument(
        "--retry", default=256, type=int, help="Additional full-context allowance, 0 disables"
    )
    parser.add_argument(
        "--fill",
        nargs=2,
        type=Path,
        metavar=("SOURCE", "CANDIDATE"),
        help="Replace mesh_dump lines in trusted local source. Compile the new candidate in Lean.",
    )
    asyncio.run(main(parser.parse_args()))
