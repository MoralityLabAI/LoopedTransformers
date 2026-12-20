"""Secondary check of failed contexts. Preserve every scheduled program and its explicit names."""

import argparse
from dataclasses import replace
from pathlib import Path

from lcgrt_v3.lean_guidance.split import digest, problems
from lcgrt_v3.lean_hybrid.recover import sliced
from lcgrt_v3.lean_router.actions import bind, context, fix_scope
from lcgrt_v3.lean_router.ledger import axiom_check

from .assess import document
from .data import dump, read_lines


def reduce(p, job):
    if job["key"] != bind(job, p.key)["key"] or job["reduced"] is not None:
        raise ValueError("Invalid initial context")
    # Append the original attempts for the liveness pass only. Their names protect local hints.
    extra = "\n" + "\n".join(job["attempts"]) + "\n"
    q, removed = sliced(replace(p, prefix=p.prefix.rstrip() + extra))
    if not q.prefix.endswith(extra):
        raise ValueError("Unexpected slicing boundary")
    q = replace(q, prefix=q.prefix[: -len(extra)] + "\n")
    if q.header != p.header or not removed:
        raise ValueError("No valid reduction")
    before = context(p)
    if not before.startswith(job["context"]):
        raise ValueError("Context prefix changed")
    modifier = before[len(job["context"]) :]
    source = context(q)
    if not source.endswith(modifier):
        raise ValueError("Lost declaration modifier")
    changed = bind({**job, "context": source.removesuffix(modifier)}, p.key)
    if fix_scope(changed) != changed or job["attempts"] != changed["attempts"]:
        raise ValueError("Changed attempt")
    return changed, {
        "key": p.key,
        "header": digest(p.header),
        "removed": removed,
        "old_bytes": len(before.encode()),
        "new_bytes": len(source.encode()),
    }


def run(folder, mode):
    tasks = problems(folder / "panel.json")
    entries = []
    for p, job, rec in zip(
        tasks.values(), read_lines(folder / "jobs.jsonl"), read_lines(folder / "trace.jsonl"), strict=True
    ):
        if rec["key"] != job["key"]:
            raise ValueError("Mismatched panel")
        if rec["error"]:
            j, info = reduce(p, job)
            entries.append((p, j, info))
    if mode == "prepare":
        with (folder / "retry.jsonl").open("x", encoding="utf8", newline="\n") as stream:
            for _, job, details in entries:
                dump(stream, job)
                print(details["key"], len(details["removed"]), details["old_bytes"], details["new_bytes"])
        return
    logs = []
    for (p, j, info), job, rec in zip(
        entries, read_lines(folder / "retry.jsonl"), read_lines(folder / "retry.trace.jsonl"), strict=True
    ):
        if j != job or j["key"] != rec["key"] or rec["lean"] != "4.33.1" or rec["reduced"] is not False:
            raise ValueError("Wrong secondary receipt")
        hits = []
        if rec["error"]:
            if rec["results"] or not rec["error"].startswith("error "):
                raise ValueError("Unexpected context error")
        else:
            for body, (msg, _) in zip(job["attempts"], rec["results"], strict=True):
                if axiom_check(p.name, msg) is not None:
                    hits.append(digest("import Mathlib\n" + job["context"] + body))
        logs.append({**info, "error": rec["error"], "checked": len(rec["results"]), "hits": hits})
        print(p.name.split(".")[-1], len(rec["results"]), len(hits), rec["error"][:120])
    document(folder / "retry.json", logs, mode == "check")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("folder", type=Path)
    a.add_argument("mode", choices=("prepare", "score", "check"))
    run(**vars(a.parse_args()))
