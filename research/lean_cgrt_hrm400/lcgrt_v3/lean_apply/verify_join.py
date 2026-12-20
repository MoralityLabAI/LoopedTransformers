"""Recompute the MCP packet, plan and proof hashes for host-registered development inputs."""

import argparse
from pathlib import Path

from lcgrt_v3.lean_compose.evaluate import standalone, validate
from lcgrt_v3.lean_guidance.split import digest
from lcgrt_v3.lean_mesh.search import source_for
from lcgrt_v3.lean_router.split import read
from lcgrt_v3.lean_transfer.assess import document
from lcgrt_v3.lean_transfer.data import read_lines
from lcgrt_v3.lean_transfer.plan import bundle

from .parents import packet, propose
from .pointer import Ensemble
from .service import load


def verify(folder, out, custom=None, check=False, limit=3):
    registry, model = load(folder, custom)
    ensemble = Ensemble(folder)
    reports = []
    witnesses = {}
    seen = set()
    for rec, job, trace in zip(
        read(out / "received.json"),
        read_lines(out / "jobs.jsonl"),
        read_lines(out / "trace.jsonl"),
        strict=True,
    ):
        key = rec["packet"]["key"]
        if key in seen:
            raise ValueError("Repeated result")
        seen.add(key)
        p = registry[key]
        reply = {"key": key, **packet(p, model, limit)}
        runs = propose(p, reply, ensemble)
        expected, schedule, plans = bundle(p, {"joined": runs})
        if rec != {"packet": reply, "schedule": schedule} or job != expected:
            raise ValueError("Mismatch in packet, plan or source")
        results = validate(p, plans, trace)
        for item, plan in zip(results, plans, strict=True):
            if item["passed"]:
                src = source_for(p, plan.proof)
                witnesses[key + "-" + digest(src)[:12]] = src
        winners = [i + 1 for i, x in enumerate(results) if x["passed"]]
        print(p.name, winners)
        reports.append(
            {"key": key, "name": p.name, "module": p.module, "winners": winners, "programs": results}
        )
    if not reports:
        raise ValueError("Missing results")
    document(out / "proofs.json", reports, check)
    directory = out / "proofs"
    if check:
        if {f.stem: f.read_bytes() for f in directory.glob("*.lean")} != {
            k: v.encode() for k, v in witnesses.items()
        }:
            raise ValueError("Changed proof bytes")
        if witnesses:
            standalone(out, witnesses)
    else:
        directory.mkdir(exist_ok=False)
        for k, text in witnesses.items():
            (directory / (k + ".lean")).write_bytes(text.encode())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--custom", type=Path)
    ap.add_argument("--limit", type=int, choices=(1, 2, 3), default=3)
    ap.add_argument("--check", action="store_true")
    verify(**vars(ap.parse_args()))
