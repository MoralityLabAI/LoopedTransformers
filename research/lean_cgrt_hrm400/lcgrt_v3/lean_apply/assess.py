"""Verify the selections, scripts, isolated Lean results, and standalone proofs."""

import argparse
import json
from pathlib import Path

import torch

from lcgrt_v3.lean_compose.evaluate import replay, standalone, validate
from lcgrt_v3.lean_guidance.split import digest
from lcgrt_v3.lean_mesh.search import source_for
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.lean_router.split import read
from lcgrt_v3.lean_transfer.assess import aggregate, document
from lcgrt_v3.lean_transfer.data import read_lines
from lcgrt_v3.lean_transfer.model import Experts
from lcgrt_v3.lean_transfer.service import answer

from .data import rank
from .plan import jobs, score_all
from .pointer import Ensemble
from .readout import check_lock, evaluate, predictions


def validated(folder, rerun):
    check_lock(folder)
    records = read_lines(folder / "queries.jsonl")
    decisions = predictions(folder)
    if rerun:
        torch.set_num_threads(2)
        if decisions != score_all(Ensemble(folder), records):
            raise ValueError("Changed pointer predictions")
        directory = folder.parent / "transfer"
        model = Experts(directory / "weights")
        manifest = sha(directory / "weights/manifest.json")
        if manifest != read(folder / "data.json")["premises"]:
            raise ValueError("Different upstream worker")
        for r in records:
            reply = answer(model, r["row"], "hybrid", manifest, additional_only=True)
            if r["packet"] != reply or rank(r["row"], reply["packet"]) != r["score"]:
                raise ValueError("Changed context packet")
    for entry, schedule, job in zip(
        jobs(folder, records, decisions),
        read(folder / "schedules.json"),
        read_lines(folder / "jobs.jsonl"),
        strict=True,
    ):
        p, runs, (request, index, plans) = entry
        if schedule != index or job != request:
            raise ValueError("Changed trial")
        yield p, runs, plans, job


def assess(folder, check=False, rerun=False):
    document(folder / "arguments.json", evaluate(folder), True)
    panel = []
    proofs = {}
    for (p, runs, plans, job), trace in zip(
        validated(folder, rerun), read_lines(folder / "trace.jsonl"), strict=True
    ):
        if trace["error"]:
            if (
                trace["key"] != job["key"]
                or not trace["error"].startswith("error ")
                or trace["lean"] != "4.33.1"
                or trace["reduced"] is not False
                or trace["results"]
                or type(trace["context_ns"]) is not int
                or trace["context_ns"] < 0
            ):
                raise ValueError("Unverified context failure")
            scores = {name: {"winner": None, "attempts": []} for name in runs}
            outcomes = []
        else:
            outcomes = validate(p, plans, trace)
            table = {r["sha256"]: r for r in outcomes}
            scores = {name: replay(p, seq, table) for name, seq in runs.items()}
            for program, result in zip(plans, outcomes, strict=True):
                if result["passed"]:
                    src = source_for(p, program.proof)
                    proofs[p.key + "-" + digest(src)[:12]] = src
        panel.append(
            {
                "key": p.key,
                "module": p.module,
                "name": p.name,
                "error": trace["error"],
                "context_ns": trace["context_ns"],
                "programs": outcomes,
                "runs": scores,
            }
        )
    report = {
        "summary": aggregate(panel),
        "loaded": sum(not p["error"] for p in panel),
        "solved": sum(any(x["passed"] for x in p["programs"]) for p in panel),
        "scripts": sum(len(p["programs"]) for p in panel),
        "witnesses": len(proofs),
        "panel": panel,
    }
    document(folder / "proofs.json", report, check)
    out = folder / "proofs"
    if check:
        if {f.stem: f.read_bytes() for f in out.glob("*.lean")} != {k: s.encode() for k, s in proofs.items()}:
            raise ValueError("Changed proof files")
        if proofs:
            standalone(folder, proofs)
    else:
        out.mkdir(exist_ok=False)
        for k, src in proofs.items():
            (out / (k + ".lean")).write_bytes(src.encode())
    print(json.dumps({k: v for k, v in report.items() if k != "panel"}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--rerun", action="store_true")
    assess(**vars(ap.parse_args()))
