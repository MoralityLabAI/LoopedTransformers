"""Prepare new development queries without carrying their proofs into the inputs."""

import argparse
from dataclasses import asdict
from pathlib import Path

from lcgrt_v3.lean_guidance.split import digest, problems, save
from lcgrt_v3.lean_hybrid.corpus import dependency_map, path
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.lean_router.split import candidates, hierarchy, read


def partition(root, files):
    graph = hierarchy(dependency_map(files))
    prior = read(root / "route/split.json")
    old = set(prior["prior"]) | set(prior["eval_dependencies"])
    for deps in prior["eval_dependencies"].values():
        old.update(deps)
    if any(digest(files[path(m)]) != s for m, s in prior["inputs"].items()):
        raise ValueError("Earlier source changed")
    old.update(x["module"] for x in read(root / "route/imitation.json"))
    train = {r["module"] for r in read(root / "branch24/training.json")}
    if not train <= old or any(m not in graph or not set(graph[m]) <= old for m in train):
        raise ValueError("Unexpected training source")
    new = set(graph) - old
    frontier = {m for m in new if set(graph[m]) <= old}
    return graph, old, train, new, frontier


def build(root, source, out):
    files = read(source)
    graph, old, train, new, frontier = partition(root, files)
    selected = []
    for m in sorted(frontier, key=lambda m: digest("transfer-2026/" + m)):
        items = [p for p in candidates(m, files, graph[m], False) if len(p.prefix) <= 60000]
        if items:
            selected.append(min(items, key=lambda p: digest("transfer-proof/" + p.key)))
    selected = selected[:24]
    if len(selected) < 8:
        raise ValueError("Too few eligible modules")
    out.mkdir(exist_ok=False, parents=True)
    save(out / "dev.json", [asdict(p) for p in selected])
    if list(problems(out / "dev.json").values()) != selected:
        raise ValueError("Task roundtrip mismatch")
    save(
        out / "split.json",
        {
            "source": sha(source),
            "prior": sorted(old),
            "fit": sorted(train),
            "new": sorted(new),
            "frontier": sorted(frontier),
            "proof_parents": {p.module: graph[p.module] for p in selected},
            "tasks": sha(out / "dev.json"),
            "selection": "one per frontier module, up to four tactic blocks and 60000 prefix characters, capped at 24 by hash order",
        },
    )
    print(
        "modules",
        len(graph),
        len(old),
        len(train),
        len(new),
        len(frontier),
        "proofs",
        len(selected),
        "chars",
        sum(len(p.prefix) for p in selected),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    for k in ("root", "source", "out"):
        a.add_argument(k, type=Path)
    build(**vars(a.parse_args()))
