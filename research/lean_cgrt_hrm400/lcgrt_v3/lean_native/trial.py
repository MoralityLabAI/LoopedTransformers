"""Frozen descriptive replay. Python can generate candidates only. Score after Lean."""

import asyncio
import json
import sys
from pathlib import Path

from lcgrt_v3.lean_order.emit import HEAD, TAIL, digest, dump, save
from lcgrt_v3.lean_order.emit import theorem as abstract
from lcgrt_v3.lean_order.fit import Models
from lcgrt_v3.lean_order.graph import replay
from lcgrt_v3.lean_order.search import Search
from lcgrt_v3.lean_order.service import call, client, dispatch

from .curate import check, curate, restore
from .examples import controls, examples
from .library import library
from .source import FOOT, HEADER, parse, probe, theorem

BUDGET = 5
KINDS = ("first", "weak", "linear", "single", "double")
ARMS = [k + suffix for suffix in ("", "_filtered") for k in KINDS] + ["resolve"]
GOALS = library() + examples() + controls()
REFS = {g.name for g in library()}
FROZEN = {
    "Queries.lean": "c74ce54a90cb5588ba8c436047e2998ded224697471a23bebd141033e31edab8",
    "Queries.txt": "6049fb73c1fca8cbf0b52c75b07f62e95a0f5fa699440efd5c760bce53da898c",
    "weights.json": "7d0a2fbfa08c7c5909584987986fa9cc7a3c35ef3606d47ef7880902784024a9",
    "PLAN.md": "6fba54d1794111a39f2e722957218170471af0678ab5e9556162183d8ea84e77",
}


def query(root):
    root.mkdir(exist_ok=True, parents=True)
    save(root / "Queries.lean", probe(GOALS, REFS))


def panel(root, weights):
    query(root)
    for f in (
        root / "Queries.lean",
        root / "Queries.txt",
        weights / "weights.json",
        Path(__file__).with_name("PLAN.md"),
    ):
        if digest(f) != FROZEN[f.name]:
            raise ValueError(f"Frozen input changed {f.name}")
    return parse((root / "Queries.txt").read_text(encoding="utf8"), GOALS, REFS)


def certificates(tasks):
    body = []
    for group in tasks:
        for t in group:
            body.append(check(t, curate(t, BUDGET), BUDGET, len(body)))
    return (
        "import ContextBound\nopen Race.Native\nnamespace ContextTrial\n"
        + "\n".join(body)
        + "end ContextTrial\n"
    )


async def compare(session, tool, args, want):
    received = await call(session, tool, **args)
    if received != json.loads(json.dumps(want)):
        raise ValueError("Worker differs from direct replay")
    return received


async def run_leaf(t, models, session):
    ctx = curate(t, BUDGET)
    row = {"task": t, "ids": ctx.ids, "runs": {}}
    for name in ARMS:
        if name == "resolve":
            ans = dispatch(t, models, 256)
            if session is not None:
                ans = await compare(session, "resolve", {"task": t, "limit": 256}, ans)
            path = ans.get("path")
            if path is not None:
                path = tuple((j, tuple(w)) for j, w in path)
                replay(t, path)
            row["runs"][name] = {
                "path": path,
                "expanded": ans["expanded"],
                "route": ans["route"],
                "abstract_status": ans["status"],
            }
            continue
        kind, _, filtered = name.partition("_")
        sub = ctx.task if filtered else t
        result = Search(sub, models, kind).finish("alternate", BUDGET)
        path = result["path"]
        count = len(result["steps"])
        if kind == "single" and session is not None:
            script = HEAD + abstract(sub, path, 0) + TAIL if path is not None else None
            ans = await compare(
                session,
                "prove",
                {"task": sub, "kind": kind, "budget": BUDGET},
                {"path": path, "expanded": count, "solved": path is not None, "lean": script},
            )
            path = ans["path"]
        if path is not None:
            path = tuple((j, tuple(w)) for j, w in path)
            if filtered:
                path = restore(t, ctx, path)
            replay(t, path)
            if len(path) > count or count > BUDGET:
                raise ValueError("Path outside search budget")
        row["runs"][name] = {
            "path": path,
            "expanded": count,
            "branches": sum(s["raw"] for s in result["steps"]),
        }
    return row


async def run(root, weights, session):
    tasks = panel(root, weights)
    models = Models(weights)
    rows = []
    compiled = []
    for i, (g, group) in enumerate(zip(GOALS, tasks, strict=True)):
        leaves = [await run_leaf(t, models, session) for t in group]
        ids = {}
        proofs = {}
        for name in ARMS:
            paths = [leaf["runs"][name]["path"] for leaf in leaves]
            proofs[name] = None
            if all(p is not None for p in paths):
                key = json.dumps(paths)
                if key not in ids:
                    tag = f"proof{i}_{len(ids)}"
                    compiled.append(theorem(g, group, paths, tag, REFS))
                    ids[key] = tag
                proofs[name] = ids[key]
        rows.append({"case": i, "name": g.name, "proofs": proofs, "leaves": leaves})
    save(root / "routes.jsonl", dump(rows))
    save(root / "Proofs.lean", HEADER + "\n".join(compiled) + FOOT)
    save(root / "Masks.lean", certificates(tasks))
    print("Prepared", len(rows), "cases", sum(map(len, tasks)), "leaves", len(compiled), "certificates")


async def live(root, weights):
    async with client(weights) as session:
        await run(root, weights, session)


if __name__ == "__main__":
    mode = sys.argv[1]
    dest = Path(sys.argv[2])
    if mode == "query":
        query(dest)
    elif mode == "live":
        asyncio.run(live(dest, Path(sys.argv[3])))
    elif mode == "replay":
        asyncio.run(run(dest, Path(sys.argv[3]), None))
    else:
        raise SystemExit("Use query, live or replay")
