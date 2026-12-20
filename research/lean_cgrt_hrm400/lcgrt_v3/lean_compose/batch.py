"""Produce only nonempty, full-context Lean jobs on the unsealed development panel."""

import argparse
import json
from pathlib import Path

from lcgrt_v3.lean_mesh.search import source_for
from lcgrt_v3.lean_router.actions import bind, context, fix_scope
from lcgrt_v3.lean_router.collect import load

from .rules import propose


def request(p, plans):
    prefix = "import Mathlib\n" + context(p)
    bodies = []
    for plan in plans:
        src = source_for(p, list(plan.proof))
        if not src.startswith(prefix):
            raise ValueError("Bad context")
        bodies.append(src[len(prefix) :])
    return fix_scope(bind({"context": context(p), "attempts": bodies, "reduced": None}, p.key))


def prepare(root, folder, out, tag="dev"):
    tasks = load(root, folder, tag)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf8", newline="\n") as stream:
        for i, (p, packet) in enumerate(tasks):
            plans = propose(p, packet)
            if plans:
                print(i, p.name, *(x.worker for x in plans))
                print(json.dumps(request(p, plans), ensure_ascii=False), file=stream)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    for name in ("root", "folder", "out"):
        a.add_argument(name, type=Path)
    a.add_argument("--tag", choices=["train", "dev"], default="dev")
    prepare(**vars(a.parse_args()))
