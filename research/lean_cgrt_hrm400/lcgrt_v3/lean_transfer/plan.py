"""Freeze all choices before opening reference mentions or requesting proof checks."""

import argparse
import asyncio
from pathlib import Path

import torch

from lcgrt_v3.lean_compose.batch import request
from lcgrt_v3.lean_compose.rules import Plan, propose
from lcgrt_v3.lean_compose.solve import combine
from lcgrt_v3.lean_guidance.split import digest, save
from lcgrt_v3.lean_mesh.policy import SAFE
from lcgrt_v3.lean_mesh.search import source_for
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.lean_router.actions import scripts
from lcgrt_v3.lean_router.collect import load
from lcgrt_v3.lean_router.model import inputs
from lcgrt_v3.lean_router.policy import Controller
from lcgrt_v3.lean_router.split import read
from lcgrt_v3.leandojo_gym.bridge import AntiCheatFilter

from .data import dump, query, read_lines
from .extend import prepare as expand
from .model import Experts
from .service import answer, client, fetch

LOCAL = ("lexical", "trm", "graph")
FILES = (
    "dev.json",
    "dev.mcp.jsonl",
    "panel.json",
    "panel.mcp.jsonl",
    "coverage/summary.json",
    "coverage/dev.json",
    "coverage/dev.mcp.jsonl",
    "split.json",
    "fit.jsonl",
    "queries.jsonl",
    "corpus.json",
    "weights/manifest.json",
    "orders.jsonl",
    "local.jsonl",
    "schedules.json",
    "jobs.jsonl",
)


def additions(packet):
    names = [r["name"] for r in packet]
    if not names:
        return []
    if not all(SAFE.fullmatch(n) and not AntiCheatFilter.violation(n) for n in names):
        raise ValueError("Bad local proposal")
    return [
        Plan("apply_local", (f"apply {names[0]} <;> assumption",), (names[0],)),
        Plan("simplify_local", (f"simp_all [{', '.join(names)}]",), tuple(names)),
    ]


def portfolio(p, external, choices, packets):
    rules = propose(p, external)
    menu = scripts(p, external)
    result = {}
    for mode in ("prior", "mesh"):
        order = choices[mode]
        result[mode] = combine([], menu, order)
        result["compose_" + mode] = combine(rules, menu, order)
    for mode, reply in packets.items():
        # Keep the frozen composition proposals and first mesh choice, then allocate free slots.
        base = result["compose_mesh"]
        keep = max(1, len(rules))
        result["local_" + mode] = combine([*base[:keep], *additions(reply["packet"])], menu, choices["mesh"])
    return result


def bundle(p, runs):
    unique = {}
    schedules = {}
    for name, plans in runs.items():
        ids = []
        for plan in plans:
            key = digest(source_for(p, plan.proof))
            unique.setdefault(key, plan)
            ids.append(key)
        if not 1 <= len(ids) <= 3 or len(ids) != len(set(ids)):
            raise ValueError("Invalid action budget")
        schedules[name] = ids
    plans = list(unique.values())
    job = request(p, plans)
    return (
        job,
        {"key": p.key, "source": digest(p.prefix), "scripts": list(unique), "schedules": schedules},
        plans,
    )


def scores(model, row):
    if "labels" in row:
        raise ValueError("References in inference inputs")
    orders = model.orders(row)
    return {"key": row["key"], "orders": {k: v[:3] for k, v in orders.items()}}


def manifest(root, folder):
    return {
        "files": {f: sha(folder / f) for f in FILES},
        "router": sha(root / "route/weights/models.json"),
        "source_commit": "9cd2a5e6",
        "primary": "Top-ranked local name is explicitly mentioned by the proof but absent from the header, on rows with four or more candidates and a nonempty such reference set. Compare graph vs trm.",
        "secondary": "Top-three recall, depth controls, matched three-attempt Lean replay. Unsealed development only.",
        "minimum_effect": 0.05,
        "module_unit": True,
        "independence_claimed": False,
    }


async def prepare(root, folder):
    torch.set_num_threads(2)
    controller = Controller(root / "route/weights")
    model = Experts(folder / "weights")
    if (
        sha(folder / "fit.jsonl") != model.meta["train"]
        or sha(folder / "dev.json") != read(folder / "split.json")["tasks"]
    ):
        raise ValueError("Wrong data")
    expand(folder)
    tasks = load(root, folder, "panel")
    if sha(folder / "queries.jsonl") != read(folder / "corpus.json")["queries"]["sha256"]:
        raise ValueError("Different development inputs")
    with (folder / "orders.jsonl").open("x", encoding="utf8", newline="\n") as out:
        for row in read_lines(folder / "queries.jsonl"):
            dump(out, scores(model, row))
    print("Rankings recorded", flush=True)
    rows = []
    async with client(folder) as session:
        with (folder / "local.jsonl").open("x", encoding="utf8", newline="\n") as f:
            for p, external in tasks:
                replies = {mode: await fetch(session, model, folder, p, mode) for mode in LOCAL}
                dump(f, replies)
                jobs = portfolio(p, external, controller.predict(*inputs(p, external)), replies)
                rows.append(bundle(p, jobs))
    with (folder / "jobs.jsonl").open("x", encoding="utf8", newline="\n") as f:
        for job, _, _ in rows:
            dump(f, job)
    save(folder / "schedules.json", [r for _, r, _ in rows])
    save(folder / "freeze.json", manifest(root, folder))
    print(
        "Frozen",
        len(rows),
        "proof contexts",
        sum(len(s) for _, _, s in rows),
        "distinct scripts",
        sha(folder / "freeze.json"),
    )


def verify(root, folder):
    torch.set_num_threads(2)
    if manifest(root, folder) != read(folder / "freeze.json"):
        raise ValueError("Changed trial")
    model = Experts(folder / "weights")
    if model.meta["train"] != sha(folder / "fit.jsonl"):
        raise ValueError("Wrong weights")
    split = read(folder / "split.json")
    if set(split["fit"]) & set(split["new"]) or set(split["prior"]) & set(split["new"]):
        raise ValueError("Module overlap")
    if not set(split["frontier"]) <= set(split["new"]):
        raise ValueError("Bad frontier")
    if not {r["module"] for r in read_lines(folder / "fit.jsonl")} <= set(split["fit"]):
        raise ValueError("Wrong training modules")
    for row, saved in zip(
        read_lines(folder / "queries.jsonl"), read_lines(folder / "orders.jsonl"), strict=True
    ):
        if row["module"] not in split["new"] or saved != scores(model, row):
            raise ValueError("Wrong ranking")
    controller = Controller(root / "route/weights")
    checksum = sha(folder / "weights/manifest.json")
    expand(folder, check=True)
    tasks = load(root, folder, "panel")
    if len(tasks) != len({p.module for p, _ in tasks}):
        raise ValueError("Duplicate proof module")
    rows = []
    for (p, external), replies, job, record in zip(
        tasks,
        read_lines(folder / "local.jsonl"),
        read_lines(folder / "jobs.jsonl"),
        read(folder / "schedules.json"),
        strict=True,
    ):
        if p.module not in split["new"] or (
            p.module in split["proof_parents"]
            and (
                p.module not in split["frontier"]
                or set(split["proof_parents"][p.module]) - set(split["prior"])
            )
        ):
            raise ValueError("Wrong proof module")
        if replies != {mode: answer(model, query(p), mode, checksum) for mode in LOCAL}:
            raise ValueError("Wrong MCP response")
        runs = portfolio(p, external, controller.predict(*inputs(p, external)), replies)
        new, meta, plans = bundle(p, runs)
        if new != job or meta != record:
            raise ValueError("Wrong job")
        rows.append((p, runs, plans))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    asyncio.run(prepare(**vars(parser.parse_args())))
