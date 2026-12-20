"""Resolve simple imported declarations at execution time. Keep the original trial immutable."""

import argparse
import re
from dataclasses import replace
from pathlib import Path

from lcgrt_v3.lean_compose.evaluate import standalone, validate
from lcgrt_v3.lean_guidance.split import problems
from lcgrt_v3.lean_mesh.policy import SAFE
from lcgrt_v3.lean_mesh.search import source_for
from lcgrt_v3.lean_router.actions import bind, context
from lcgrt_v3.lean_router.split import read
from lcgrt_v3.lean_transfer.assess import document
from lcgrt_v3.lean_transfer.data import PARENT, dump, read_lines
from lcgrt_v3.lean_transfer.plan import bundle
from lcgrt_v3.leandojo_gym.bridge import AntiCheatFilter

from .policy import strategy


def resolve(p, name):
    """Best effort for simple top-level namespaces in trusted, inlined parent sources."""
    if not SAFE.fullmatch(name) or AntiCheatFilter.violation(name):
        raise ValueError("Invalid premise")
    if name.startswith("_root_."):
        return name
    decl = re.compile(
        r"^(?:noncomputable\s+)?(?:theorem|lemma)\s+" + re.escape(name) + r"(?=\s)", re.MULTILINE
    )
    matches = [(region, m.start()) for region in PARENT.split(context(p))[:-1] for m in decl.finditer(region)]
    if len(matches) != 1:
        return name
    region, end = matches[0]
    stack = []
    for line in region[:end].splitlines():
        text = line.partition("--")[0].strip()
        if not re.match(r"^(?:namespace|(?:(?:noncomputable|public|private)\s+)?section|end)\b", text):
            continue
        m = re.fullmatch(
            r"(namespace|(?:(?:noncomputable|public|private)\s+)?section|end)(?:\s+(\S+))?", text
        )
        if not m:
            return name
        kind, label = m.groups()
        if label and not SAFE.fullmatch(label):
            return name
        if kind == "end":
            if not stack or (label and label != stack[-1][1]):
                return name
            stack.pop()
        elif kind == "namespace" and not label:
            return name
        else:
            stack.append((kind, label))
    namespaces = [v for k, v in stack if k == "namespace"]
    candidate = ".".join(["_root_", *namespaces, name])
    if not namespaces or len(candidate) > 512 or AntiCheatFilter.violation(candidate):
        return name
    return candidate


def runtime(p, reply):
    plans = strategy(p, reply)
    packet = reply["packet"]
    if not packet or packet[0]["source"] != "parent":
        return plans
    short = packet[0]["name"]
    full = resolve(p, short)
    if full == short:
        return plans
    # Replace only the rule position, never a target binder or a substring.
    token = re.compile(
        r"(\bapply |\bsimpa using |\bsolve_by_elim \[|\bsimp_all \[)" + re.escape(short) + r"(?=[ ,\]])"
    )
    bound = []
    for plan in plans:
        proof = tuple(token.sub(lambda m: m[1] + full, tactic) for tactic in plan.proof)
        if any(len(s) > 2500 or AntiCheatFilter.violation(s) for s in proof):
            return plans
        bound.append(replace(plan, proof=proof))
    return bound


def failures(folder):
    for p, rec, sched, base, trace, saved in zip(
        problems(folder / "panel.json").values(),
        read_lines(folder / "packets.jsonl"),
        read(folder / "director/schedules.json"),
        read_lines(folder / "director/jobs.jsonl"),
        read_lines(folder / "trace.jsonl"),
        read(folder / "proofs.json")["panel"],
        strict=True,
    ):
        if (
            not p.key == rec["key"] == sched["key"] == saved["key"]
            or bind(base, p.key) != base
            or trace["key"] != base["key"]
        ):
            raise ValueError("Unpaired diagnostic")
        if trace["error"] or saved["runs"]["mesh"]["winner"]:
            continue
        idx = sched["scripts"].index(sched["schedules"]["mesh"][1])
        reply = rec["evidence"]["mesh"]
        top = reply["packet"][0]
        message = trace["results"][idx][0]
        if top["source"] != "parent" or not message.startswith(
            "error Unknown identifier " + chr(96) + top["name"] + chr(96)
        ):
            continue
        plans = runtime(p, reply)
        if plans[1] == strategy(p, reply)[1]:
            raise ValueError("Unresolved parent")
        job, _, _ = bundle(p, {"mesh": plans})
        yield p, job, plans


def prepare(folder):
    out = folder / "qualified"
    cases = list(failures(folder))
    out.mkdir(exist_ok=False)
    with (out / "jobs.jsonl").open("x", encoding="utf8", newline="\n") as f:
        for p, job, plans in cases:
            print(p.key, plans[1].proof[0])
            dump(f, job)


def score(folder, check=False):
    out = folder / "qualified"
    results, sources = [], {}
    for (p, job, plans), sent, trace in zip(
        failures(folder), read_lines(out / "jobs.jsonl"), read_lines(out / "trace.jsonl"), strict=True
    ):
        if job != sent:
            raise ValueError("Altered follow-up")
        rows = validate(p, plans, trace)
        winner = next((r for r in rows if r["passed"]), None)
        if winner:
            sources[p.key + "-" + winner["sha256"][:12]] = source_for(p, winner["proof"])
        results.append({"key": p.key, "name": p.name, "results": rows, "winner": winner and winner["worker"]})
        print(p.key, results[-1]["winner"], trace["results"][1][0][:180])
    document(out / "results.json", results, check)
    dest = out / "proofs"
    if check:
        if {p.stem: p.read_bytes() for p in dest.glob("*.lean")} != {
            k: v.encode() for k, v in sources.items()
        }:
            raise ValueError("Wrong follow-up witness")
        if sources:
            standalone(out, sources)
    else:
        dest.mkdir(exist_ok=False)
        for k, src in sources.items():
            (dest / (k + ".lean")).write_bytes(src.encode())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("phase", choices=("prepare", "score", "check"))
    args = ap.parse_args()
    if args.phase == "prepare":
        prepare(args.folder)
    else:
        score(args.folder, args.phase == "check")
