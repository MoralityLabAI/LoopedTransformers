"""Diagnostic only. Drop unused earlier Prop-valued definitions from failed lemma slices."""

import argparse
import re
from pathlib import Path

from lcgrt_v3.lean_guidance.split import digest, problems
from lcgrt_v3.lean_router.actions import bind
from lcgrt_v3.lean_router.ledger import axiom_check

from .assess import document
from .data import dump, read_lines

NAME = re.compile(r"^def ([A-Za-z_][\w']*)\s")
TOKEN = re.compile(r"[\w']+")


def reduce_props(job, key):
    if job["key"] != bind(job, key)["key"]:
        raise ValueError("Wrong parent")
    lines = job["context"].splitlines(keepends=True)
    used = set(TOKEN.findall("\n".join(job["attempts"])))
    removed = []
    cut = len(lines)
    for i in reversed(range(len(lines))):
        if not lines[i].strip() or lines[i][0].isspace():
            continue
        block = "".join(lines[i:cut])
        m = NAME.match(lines[i])
        if (
            m
            and m[1] not in used
            and re.search(r":\s*Prop\s*:=", block)
            and (not i or not lines[i - 1].startswith(("@[", "include", "omit")))
        ):
            removed.append(m[1])
            lines[i:cut] = ["\n"] * (cut - i)
        else:
            used.update(TOKEN.findall(block))
        cut = i
    return bind({**job, "context": "".join(lines)}, key), removed


def run(folder, mode):
    tasks = problems(folder / "panel.json")
    jobs = []
    for job, rec in zip(
        read_lines(folder / "retry.jsonl"), read_lines(folder / "retry.trace.jsonl"), strict=True
    ):
        if rec["key"] != job["key"]:
            raise ValueError("Unpaired diagnostic")
        if rec["error"]:
            key = job["key"].split("-")[0]
            revised, removed = reduce_props(job, key)
            jobs.append((tasks[key], revised, removed))
    if mode == "prepare":
        with (folder / "props.jsonl").open("x", encoding="utf8", newline="\n") as stream:
            for p, j, removed in jobs:
                dump(stream, j)
                print(p.key, len(removed), removed[:8])
        return
    logs = []
    proofs = {}
    for (p, expected, removed), job, resp in zip(
        jobs, read_lines(folder / "props.jsonl"), read_lines(folder / "props.trace.jsonl"), strict=True
    ):
        if (
            expected != job
            or job["key"] != resp["key"]
            or resp["lean"] != "4.33.1"
            or resp["reduced"] is not False
        ):
            raise ValueError("Mismatched retry")
        hits = []
        if resp["error"]:
            if not resp["error"].startswith("error ") or resp["results"]:
                raise ValueError("Context failed")
        else:
            for body, (msg, _) in zip(job["attempts"], resp["results"], strict=True):
                if axiom_check(p.name, msg) is not None:
                    code = "import Mathlib\n" + job["context"] + body
                    hits.append(digest(code))
                    proofs[p.key + "-" + hits[-1][:12]] = code
        logs.append(
            {
                "key": p.key,
                "removed": removed,
                "error": resp["error"],
                "attempts": len(resp["results"]),
                "hits": hits,
            }
        )
        print(p.key, len(resp["results"]), len(hits), resp["error"][:90])
    document(folder / "props.json", logs, mode == "check")
    dest = folder / "props.proofs"
    if mode == "check":
        if {p.stem: p.read_bytes() for p in dest.glob("*.lean")} != {
            k: v.encode() for k, v in proofs.items()
        }:
            raise ValueError("Changed secondary proof")
    elif proofs:
        dest.mkdir()
        for key, source in proofs.items():
            (dest / (key + ".lean")).write_bytes(source.encode())


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("folder", type=Path)
    a.add_argument("mode", choices=("prepare", "score", "check"))
    run(**vars(a.parse_args()))
