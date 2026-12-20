"""Reconstruct every program, validate its compiler receipt and replay a fixed budget."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from lcgrt_v3.lean_guidance.split import digest, save
from lcgrt_v3.lean_mesh.search import source_for
from lcgrt_v3.lean_mesh.service import custom_problem
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.lean_router import ledger
from lcgrt_v3.lean_router.actions import scripts
from lcgrt_v3.lean_router.collect import load
from lcgrt_v3.lean_router.model import inputs
from lcgrt_v3.lean_router.policy import BUDGET, Controller, generate
from lcgrt_v3.lean_router.split import read

from .batch import request
from .rules import propose
from .solve import combine


def validate(p, plans, receipt):
    row = request(p, plans)
    if (
        not plans
        or receipt.get("key") != row["key"]
        or receipt["lean"] != "4.33.1"
        or receipt["reduced"] is not False
        or receipt["error"] != ""
        or type(receipt["context_ns"]) is not int
        or receipt["context_ns"] < 0
    ):
        raise ValueError("Unmatched or failed Lean context")
    results = []
    for plan, (msg, ns) in zip(plans, receipt["results"], strict=True):
        if type(ns) is not int or ns < 0:
            raise ValueError("Bad time")
        axioms = ledger.axiom_check(p.name, msg)
        results.append(
            {
                **asdict(plan),
                "ns": ns,
                "axioms": axioms,
                "passed": axioms is not None,
                "sha256": digest(source_for(p, list(plan.proof))),
            }
        )
    return results


def replay(p, schedule, lookup):
    attempts = []
    if len(schedule) > BUDGET:
        raise ValueError("Too many attempts")
    for plan in schedule:
        key = digest(source_for(p, list(plan.proof)))
        result = lookup[key]
        attempts.append({"worker": plan.worker, "sha256": key, "ns": result["ns"]})
        if result["passed"]:
            return {"attempts": attempts, "winner": plan.worker}
    return {"attempts": attempts, "winner": None}


def totals(panel, name):
    pairs = [r["runs"][name] for r in panel]
    return {
        "solved_at_k": [
            sum(bool(x["winner"]) and len(x["attempts"]) <= k for x in pairs) for k in range(1, BUDGET + 1)
        ],
        "modules_solved": len({r["module"] for r in panel if r["runs"][name]["winner"]}),
        "attempts": sum(len(x["attempts"]) for x in pairs),
        "recorded_ns": sum(t["ns"] for x in pairs for t in x["attempts"]),
        "winners": dict(Counter(x["winner"] for x in pairs if x["winner"])),
    }


def score(root, folder, directory, tag):
    tasks = load(root, folder, tag)
    receipts = iter(ledger.lines(directory / (tag + ".trace.jsonl")))
    if tag == "dev":
        orders = generate(folder, folder / "weights")
        if orders != read(folder / "predictions.json"):
            raise ValueError("Router replay changed")
        base = ledger.patched(folder, tag, ledger.lines(folder / "trace2.jsonl"))
        if len(base) != len(tasks):
            raise ValueError("Missing baseline")
        original = read(folder / "dev.ledger.json")
        if len(original) != len(tasks):
            raise ValueError("Unpaired baseline")
    panel = []
    proofs = {}
    for i, (p, packet) in enumerate(tasks):
        if p.key in proofs:
            raise ValueError("Duplicate key")
        plans = propose(p, packet)
        extra = validate(p, plans, next(receipts, {})) if plans else []
        lookup = {r["sha256"]: r for r in extra}
        runs = {"rules": replay(p, plans, lookup)}
        solved = next((plan for plan, r in zip(plans, extra, strict=True) if r["passed"]), None)
        if solved:
            proofs[p.key] = source_for(p, list(solved.proof))
        if tag == "dev":
            row = ledger.verify(p, packet, base[i], tag)
            if original[i] != row or (row["reduced"] and not row["context_error"]):
                raise ValueError("Changed context or baseline")
            if row["context_error"] and plans:
                raise ValueError("Inconsistent context success")
            lookup.update({r["sha256"]: r for r in row["results"].values()})
            menu = scripts(p, packet)
            ranked = orders["orders"][p.key]
            variants = {"": [], "+rules": plans}
            for mode in ("mesh", "prior", "linear", "single_mesh", "fixed"):
                for suffix, items in variants.items():
                    schedule = combine(items, menu, ranked[mode]) if not row["context_error"] else []
                    runs[mode + suffix] = replay(p, schedule, lookup)
            for label, subset in (
                ("none", []),
                ("first", packet[:1]),
                ("three", packet[:3]),
                ("names", [{"name": r["name"]} for r in packet]),
            ):
                partial = propose(p, subset)
                if any(plan not in plans for plan in partial):
                    raise ValueError("Unobserved ablation")
                schedule = combine(partial, menu, ranked["mesh"]) if not row["context_error"] else []
                runs["mesh+rules_" + label] = replay(p, schedule, lookup)
        panel.append(
            {
                "key": p.key,
                "name": p.name,
                "module": p.module,
                "source": digest(p.prefix),
                "new": extra,
                "runs": runs,
            }
        )
    if next(receipts, None) is not None or len({r["key"] for r in panel}) != len(panel):
        raise ValueError("Surplus results or duplicate targets")
    summary = {
        "statements": len(panel),
        "modules": len({r["module"] for r in panel}),
        "triggers": sum(bool(r["new"]) for r in panel),
        "new_scripts": sum(len(r["new"]) for r in panel),
        "new_accepted": sum(x["passed"] for r in panel for x in r["new"]),
        "policies": {policy: totals(panel, policy) for policy in panel[0]["runs"]},
    }
    if tag == "dev":
        summary["context_failures"] = sum(bool(r["context_error"]) for r in original)
        summary["paired_changes"] = {
            name: [
                r["key"]
                for r in panel
                if (bool(r["runs"]["mesh"]["winner"]), bool(r["runs"]["mesh+rules"]["winner"])) == pair
            ]
            for name, pair in (("gained", (False, True)), ("lost", (True, False)))
        }
    return {"summary": summary, "panel": panel}, proofs


def standalone(directory, proofs):
    records = ledger.lines(directory / "standalone.jsonl")
    by_name = {r["file"]: r for r in records}
    if len(records) != len(proofs) or set(by_name) != {key + ".lean" for key in proofs}:
        raise ValueError("Incomplete standalone set")
    for key, source in proofs.items():
        record = by_name[key + ".lean"]
        name = source.strip().split("#print axioms ")[-1]
        if record["sha256"] != digest(source) or ledger.axiom_check(name, record["report"]) is None:
            raise ValueError("Wrong standalone proof")


def check_live(folder, directory):
    """Bind the supplied live example to its menu, program bytes and certificate."""
    p = custom_problem(directory / "Difference.lean.in")
    record = read(directory / "live" / "result.json")
    packet = record["packet"]
    weights = folder / "weights"
    order = Controller(weights).predict(*inputs(p, packet))["mesh"]
    plans = combine(propose(p, packet), scripts(p, packet), order)
    source = source_for(p, list(plans[0].proof))
    (trial,) = record["trials"]
    cert = trial["certificate"]
    if (
        p.name != record["name"]
        or record["prefix"] != digest(p.prefix)
        or record["router"] != sha(weights / "models.json")
        or order != record["fallback"]
        or record["scheduled"] != json.loads(json.dumps([asdict(x) for x in plans]))
        or trial["worker"] != plans[0].worker
        or trial["proof"] != list(plans[0].proof)
        or not (trial["accepted"] and cert["passed"] and record["accepted"])
        or set(cert["axioms"]) - ledger.AXIOMS
        or digest(source) != cert["source_sha256"]
        or (directory / "live" / "proof.lean").read_bytes() != source.encode()
    ):
        raise ValueError("Changed live demonstration")


def run(root, folder, directory, check=False):
    if check:
        from .gate import pairs

        pairs(directory, True)
        check_live(folder, directory)
    for tag in ("dev", "train"):
        result, proofs = score(root, folder, directory, tag)
        report = directory / (tag + ".json")
        out = directory / (tag + ".proofs")
        if check:
            if read(report) != json.loads(json.dumps(result)):
                raise ValueError("Saved summary changed")
            if {p.stem: p.read_bytes() for p in out.glob("*.lean")} != {
                k: s.encode() for k, s in proofs.items()
            }:
                raise ValueError("Witnesses changed")
            if tag == "dev":
                standalone(directory, proofs)
        else:
            out.mkdir(exist_ok=False)
            save(report, result)
            for k, s in proofs.items():
                (out / (k + ".lean")).write_bytes(s.encode())
        print(tag, result["summary"]["policies"]["rules"])
        if tag == "dev":
            print("combined", result["summary"]["policies"]["mesh+rules"], flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    for name in ("root", "folder", "directory"):
        a.add_argument(name, type=Path)
    a.add_argument("--check", action="store_true")
    run(**vars(a.parse_args()))
