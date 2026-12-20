"""Drop local hints from already accepted parent applications and recheck identical contexts."""

import argparse
from pathlib import Path

from lcgrt_v3.lean_compose.batch import request
from lcgrt_v3.lean_compose.evaluate import validate
from lcgrt_v3.lean_compose.rules import Plan
from lcgrt_v3.lean_guidance.split import problems
from lcgrt_v3.lean_router.split import read
from lcgrt_v3.lean_transfer.assess import document
from lcgrt_v3.lean_transfer.data import dump, query, read_lines

from .parents import ancestors


def variants(parent, hints):
    if len(hints) != 2:
        raise ValueError("Expected the two original supporting hints")
    for tag, group in (("both", hints), ("first", hints[:1]), ("second", hints[1:]), ("neither", [])):
        support = " [" + ", ".join(group) + "]" if group else ""
        script = f"apply {parent} <;> first | rfl | assumption | solve_by_elim{support} | (intros; solve_by_elim{support})"
        yield Plan(tag, (script,), (parent, *group))


def jobs(folder):
    panel = problems(folder / "panel.json")
    for result, rec in zip(
        read(folder / "join/proofs.json"), read(folder / "join/received.json"), strict=True
    ):
        p = panel[result["key"]]
        if rec["packet"]["key"] != p.key:
            raise ValueError("Unpaired receipt")
        packet = rec["packet"]["packet"]
        for row in result["programs"]:
            if row["worker"] != "join" or not row["passed"]:
                continue
            if packet[0]["source"] != "parent":
                raise ValueError("Missing outer rule")
            parent = packet[0]["name"]
            hints = [x["name"] for x in packet if x["source"] == "local"]
            if parent not in {x["name"] for x in ancestors(p)} or not set(hints) <= {
                x["name"] for x in query(p)["candidates"]
            }:
                raise ValueError("Unknown premise")
            plans = list(variants(parent, hints))
            if list(plans[0].proof) != row["proof"] or list(plans[0].premises) != row["premises"]:
                raise ValueError("Changed parent application")
            yield p, plans, request(p, plans)


def run(folder, score=False, check=False):
    out = folder / "ablation"
    if not (score or check):
        out.mkdir(exist_ok=False)
        with (out / "jobs.jsonl").open("x", encoding="utf8", newline="\n") as stream:
            for p, plans, job in jobs(folder):
                dump(stream, job)
                print(p.name, plans[0].premises)
        return
    records = []
    for (p, plans, job), saved, trace in zip(
        jobs(folder), read_lines(out / "jobs.jsonl"), read_lines(out / "trace.jsonl"), strict=True
    ):
        if saved != job:
            raise ValueError("Changed ablation job")
        rows = validate(p, plans, trace)
        print(p.name, [x["worker"] for x in rows if x["passed"]])
        records.append({"key": p.key, "name": p.name, "programs": rows})
    document(out / "results.json", records, check)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--check", action="store_true")
    run(**vars(ap.parse_args()))
