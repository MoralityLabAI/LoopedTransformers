"""Scope check for the frozen composition worker beyond the one-per-module trial."""

import argparse
import asyncio
import json
from dataclasses import asdict
from pathlib import Path

from lcgrt_v3.lean_compose.batch import request
from lcgrt_v3.lean_compose.rules import propose
from lcgrt_v3.lean_guidance.split import problems, save
from lcgrt_v3.lean_hybrid.corpus import dependency_map
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.lean_router.collect import load
from lcgrt_v3.lean_router.split import candidates, hierarchy, read

from .data import dump, read_lines
from .library import collect


def prepare(source, folder):
    meta = read(folder / "split.json")
    if meta["source"] != sha(source):
        raise ValueError("Wrong export")
    files = read(source)
    graph = hierarchy(dependency_map(files))
    sample = []
    for m in meta["new"]:
        sample.extend(t for t in candidates(m, files, graph[m], False) if len(t.prefix) <= 120000)
    if not set(problems(folder / "dev.json")) <= {t.key for t in sample}:
        raise ValueError("Lost a primary query")
    out = folder / "coverage"
    out.mkdir()
    save(out / "dev.json", [asdict(t) for t in sample])
    print(len(sample), len({p.module for p in sample}), len(problems(out / "dev.json")), flush=True)


def rebuild(root, folder, check=False):
    panel = load(root, folder / "coverage", "dev")
    primary = {p.key: (p, packet) for p, packet in load(root, folder, "dev")}
    jobs = []
    matches = []
    for p, packet in panel:
        if p.key in primary and primary[p.key] != (p, packet):
            raise ValueError("Overlapping packet changed")
        plans = propose(p, packet)
        if plans:
            matches.append(
                {
                    "key": p.key,
                    "module": p.module,
                    "name": p.name,
                    "workers": [plan.worker for plan in plans],
                    "primary": p.key in primary,
                }
            )
            if p.key not in primary:
                jobs.append(request(p, plans))
    report = {
        "queries": len(panel),
        "modules": len({p.module for p, _ in panel}),
        "matches": matches,
        "tasks": sha(folder / "coverage/dev.json"),
        "evidence": sha(folder / "coverage/dev.mcp.jsonl"),
    }
    dest = folder / "coverage"
    if check:
        if read(dest / "summary.json") != report or read_lines(dest / "jobs.jsonl") != jobs:
            raise ValueError("Changed coverage")
    else:
        save(dest / "summary.json", report)
        with (dest / "jobs.jsonl").open("x", encoding="utf8", newline="\n") as stream:
            for j in jobs:
                dump(stream, j)
    print("composition coverage", len(matches), len(panel), "supplementary jobs", len(jobs))
    return panel, jobs


def audit(root, folder, check=False):
    from lcgrt_v3.lean_compose.evaluate import standalone, validate
    from lcgrt_v3.lean_guidance.split import digest
    from lcgrt_v3.lean_mesh.search import source_for

    panel, jobs = rebuild(root, folder, True)
    dest = folder / "coverage"
    lookup = {p.key: (p, packet) for p, packet in panel}
    rows = []
    proofs = {}
    for j, r in zip(jobs, read_lines(dest / "trace.jsonl"), strict=True):
        key = j["key"].split("-")[0]
        p, packet = lookup[key]
        plans = propose(p, packet)
        results = validate(p, plans, r)
        for option, res in zip(plans, results, strict=True):
            if res["passed"]:
                source = source_for(p, option.proof)
                proofs[key + "-" + digest(source)[:12]] = source
        rows.append({"key": key, "name": p.name, "results": results})
    report = json.loads(json.dumps(rows))
    if check:
        if report != read(dest / "outcomes.json"):
            raise ValueError("Changed outcomes")
        if {f.stem: f.read_bytes() for f in (dest / "proofs").glob("*.lean")} != {
            n: s.encode() for n, s in proofs.items()
        }:
            raise ValueError("Changed program")
        if proofs:
            standalone(dest, proofs)
    else:
        save(dest / "outcomes.json", report)
        (dest / "proofs").mkdir()
        for k, s in proofs.items():
            (dest / "proofs" / (k + ".lean")).write_bytes(s.encode())
    print("verified supplementary scripts", len(proofs))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    for k in ("root", "source", "folder"):
        a.add_argument(k, type=Path)
    opt = a.parse_args()
    prepare(opt.source, opt.folder)
    asyncio.run(collect(opt.root, opt.folder / "coverage"))
    rebuild(opt.root, opt.folder)
