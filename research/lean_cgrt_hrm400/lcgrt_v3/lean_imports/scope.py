"""Remove one-command modifiers together with their deleted declarations in a secondary slice."""

import argparse
import re
from pathlib import Path

from lcgrt_v3.lean_compose.evaluate import standalone
from lcgrt_v3.lean_guidance.split import digest
from lcgrt_v3.lean_router.actions import bind
from lcgrt_v3.lean_router.ledger import axiom_check
from lcgrt_v3.lean_router.split import read
from lcgrt_v3.lean_transfer.assess import document
from lcgrt_v3.lean_transfer.data import dump, read_lines

MODIFIER = re.compile(r"^(?:variable|omit|include|open|set_option|attribute)\s+.*\bin\s*$")


def prune(key, full, thin):
    if (
        any(bind(j, key) != j or j["reduced"] is not None for j in (full, thin))
        or full["attempts"] != thin["attempts"]
    ):
        raise ValueError("Unexpected context or actions")
    a = full["context"].splitlines(keepends=True)
    b = thin["context"].splitlines(keepends=True)
    if len(a) != len(b) or any(y.strip() and x != y for x, y in zip(a, b, strict=True)):
        raise ValueError("Not a line-preserving slice")
    removed = []
    for i in reversed(range(len(b) - 1)):
        if not MODIFIER.fullmatch(b[i].rstrip()):
            continue
        j = i + 1
        while j < len(a) and not a[j].strip():
            j += 1
        if j == len(a) or b[j].strip():
            continue
        if (
            not re.match(r"^(?:def|lemma|theorem|private |protected |noncomputable |@\[)", a[j])
            and j + 1 not in removed
        ):
            raise ValueError("Unexpected removed command")
        b[i] = "\n"
        removed.append(i + 1)
    return bind({**thin, "context": "".join(b)}, key), sorted(removed)


def updates(folder):
    for t, full, thin in zip(
        read(folder / "panel.json"),
        read_lines(folder / "director/jobs.jsonl"),
        read_lines(folder / "slice/jobs.jsonl"),
        strict=True,
    ):
        job, removed = prune(t["key"], full, thin)
        if removed:
            yield t, job, removed


def prepare(folder):
    out = folder / "scope"
    out.mkdir(exist_ok=False)
    with (out / "jobs.jsonl").open("x", encoding="utf8", newline="\n") as stream:
        for t, job, removed in updates(folder):
            print(t["key"], len(removed))
            dump(stream, job)


def score(folder, check=False):
    out = folder / "scope"
    cases = []
    sources = {}
    for (t, job, removed), sent, trace in zip(
        updates(folder), read_lines(out / "jobs.jsonl"), read_lines(out / "trace.jsonl"), strict=True
    ):
        if (
            job != sent
            or trace["key"] != job["key"]
            or trace["reduced"] is not False
            or trace["lean"] != "4.33.1"
        ):
            raise ValueError("Changed scoped trial")
        hits = []
        if trace["error"]:
            if trace["results"] or not trace["error"].startswith("error "):
                raise ValueError("Unverified context error")
        else:
            for i, (body, (message, ns)) in enumerate(zip(job["attempts"], trace["results"], strict=True)):
                if axiom_check(t["name"], message) is not None:
                    src = "import Mathlib\n" + job["context"] + body
                    hits.append((len(src), digest(src), i, src))
        if hits:
            _, key, _, src = min(hits)
            sources[t["key"] + "-" + key[:12]] = src
        cases.append(
            {
                "key": t["key"],
                "name": t["name"],
                "deleted_modifiers": removed,
                "error": trace["error"],
                "ns": trace["context_ns"],
                "accepted": [h[2] for h in hits],
                "witness": min(hits)[1] if hits else None,
            }
        )
    document(out / "results.json", cases, check)
    dest = out / "proofs"
    if check:
        if {p.stem: p.read_bytes() for p in dest.glob("*.lean")} != {
            k: v.encode() for k, v in sources.items()
        }:
            raise ValueError("Wrong scoped witnesses")
        if sources:
            standalone(out, sources)
    else:
        dest.mkdir(exist_ok=False)
        for k, src in sources.items():
            (dest / (k + ".lean")).write_bytes(src.encode())
    print("rechecked", len(cases), "loaded", sum(not r["error"] for r in cases), "proofs", len(sources))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("phase", choices=("prepare", "score", "check"))
    args = ap.parse_args()
    if args.phase == "prepare":
        prepare(args.folder)
    else:
        score(args.folder, args.phase == "check")
