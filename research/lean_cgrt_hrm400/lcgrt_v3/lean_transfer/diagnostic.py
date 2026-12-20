"""Post-hoc binder specialization. Use every matching task in the fixed panel."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from lcgrt_v3.lean_compose.batch import request
from lcgrt_v3.lean_compose.evaluate import validate
from lcgrt_v3.lean_guidance.split import digest, problems, save
from lcgrt_v3.lean_mesh.search import source_for
from lcgrt_v3.lean_mesh.service import custom_problem
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.lean_router.ledger import AXIOMS
from lcgrt_v3.lean_router.split import read

from .data import dump, query, read_lines
from .model import Experts
from .service import answer
from .specialize import propose


def tasks(folder):
    model = Experts(folder / "weights")
    model_id = sha(folder / "weights/manifest.json")
    for p in problems(folder / "panel.json").values():
        reply = answer(model, query(p), "hybrid", model_id, additional_only=True)
        plans = propose(p, reply["packet"])
        if plans:
            yield p, reply, plans


def prepare(folder):
    dest = folder / "specialize"
    dest.mkdir(exist_ok=False)
    with (dest / "jobs.jsonl").open("x", encoding="utf8", newline="\n") as f:
        for p, _, plans in tasks(folder):
            print(p.key, p.name, len(plans))
            dump(f, request(p, plans))


def audit(folder, check=False):
    dest = folder / "specialize"
    outcomes = []
    files = {}
    for (p, reply, plans), job, trace in zip(
        tasks(folder), read_lines(dest / "jobs.jsonl"), read_lines(dest / "trace.jsonl"), strict=True
    ):
        if request(p, plans) != job:
            raise ValueError("Wrong application job")
        results = validate(p, plans, trace)
        outcomes.append({"key": p.key, "name": p.name, "packet": reply, "results": results})
        for item, plan in zip(results, plans, strict=True):
            if item["passed"]:
                code = source_for(p, plan.proof)
                files[p.key + "-" + digest(code)[:12]] = code
    if check:
        if read(dest / "results.json") != json.loads(json.dumps(outcomes)):
            raise ValueError("Wrong outcomes")
        if {p.stem: p.read_bytes() for p in (dest / "proofs").glob("*.lean")} != {
            k: v.encode() for k, v in files.items()
        }:
            raise ValueError("Changed proof source")
    else:
        save(dest / "results.json", outcomes)
        (dest / "proofs").mkdir()
        for name, code in files.items():
            (dest / "proofs" / (name + ".lean")).write_bytes(code.encode())
    print("diagnostic", len(outcomes), "cases", len(files), "compiled proofs")
    return files


def live(folder, tag="live"):
    p = custom_problem(folder / "Bound.lean.in")
    rec = read(folder / tag / "result.json")
    if tag == "lazy" and (rec["external"] is not None or rec["mathlib_s"] != 0 or not rec["local_first"]):
        raise ValueError("Unexpected external request")
    model = Experts(folder / "weights")
    reply = answer(model, query(p), "hybrid", sha(folder / "weights/manifest.json"), additional_only=True)
    if (
        rec["source"] != digest(p.prefix)
        or rec["local"] != reply
        or rec["mode"] != "hybrid"
        or not rec["additional_only"]
        or not rec["specialize"]
    ):
        raise ValueError("Changed live worker")
    plan = propose(p, reply["packet"])[0]
    if rec["schedule"][0] != json.loads(json.dumps(asdict(plan))):
        raise ValueError("Mismatched local application")
    (trial,) = rec["trials"]
    cert = trial["certificate"]
    code = source_for(p, plan.proof)
    if (
        not rec["accepted"]
        or not trial["accepted"]
        or not cert["passed"]
        or set(cert["axioms"]) - AXIOMS
        or cert["source_sha256"] != digest(code)
        or trial["proof"] != list(plan.proof)
        or (folder / tag / "proof.lean").read_bytes() != code.encode()
    ):
        raise ValueError("Bad live certificate")
    return code


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("folder", type=Path)
    a.add_argument("mode", choices=("prepare", "score", "check"))
    args = a.parse_args()
    if args.mode == "prepare":
        prepare(args.folder)
    else:
        audit(args.folder, check=args.mode == "check")
