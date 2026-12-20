"""Run a Lean formation check before any learner sees the composed statements."""

import argparse
import re
from pathlib import Path

from lcgrt_v3.lean_focus.kernel import Kernel, digest, encode, write
from lcgrt_v3.lean_focus.retrieval import validate
from lcgrt_v3.lean_router.split import read

from .mine import generate, safe


def source(t, proof):
    header = t["header"]
    if digest(header)[:16] != t["key"] or not safe(header.replace("taskWitness", "zz")):
        raise ValueError("Untrusted goal")
    lvls = sorted(set(re.findall(r"\b(?:Sort|Type)\s+([a-zA-Z][a-zA-Z_0-9']*)\b", header)))
    us = "universe " + " ".join(lvls) + "\n" if lvls else ""
    name = "join_" + t["key"]
    return (
        "section\n"
        + us
        + "set_option autoImplicit false in\n"
        + "theorem "
        + name
        + " "
        + header
        + " := by\n  "
        + proof.replace("\n", "\n  ")
        + "\n\n#print axioms "
        + name
        + "\nend\n"
    )


def attempt(k, src):
    k.proc.stdin.write(encode(src) + "\n")
    k.proc.stdin.flush()
    return k.read()


def ordered(pool):
    groups = {}
    for row in sorted(pool, key=lambda x: x["key"]):
        groups.setdefault(row["module"], []).append(row)
    for turn in range(3):
        for m in sorted(groups, key=lambda m: digest("join:" + m)):
            if turn < len(groups[m]):
                yield groups[m][turn]


def check(r):
    if (
        len(r["targets"]) != 3
        or len(r["errors"]) != 1
        or not r["errors"][0].startswith("unsolved goals\ncase w")
    ):
        return False
    for g in r["targets"]:
        validate(g)
    return all("?w" in g["target"] for g in r["targets"][1:])


def run(root):
    out = root / "join"
    pool = read(out / "pool.json")
    if list(generate(root / "printable.jsonl")) != pool:
        raise ValueError("Pool not from approved input")
    seen = set()
    accepted = []
    with Kernel() as k, (out / "screen.jsonl").open("xb") as f:
        for i, t in enumerate(ordered(pool)):
            if t["module"] in seen:
                continue
            src = source(t, "refine ⟨?w, ?left, ?right⟩\nrecordTargets")
            r = attempt(k, src)
            ok = check(r)
            f.write(
                (encode({"key": t["key"], "source": digest(src), "formed": ok, "result": r}) + "\n").encode()
            )
            f.flush()
            if ok:
                seen.add(t["module"])
                accepted.append(
                    {"key": t["key"], "module": t["module"], "header": t["header"], "goals": r["targets"]}
                )
            if i % 100 == 0:
                print("screen", i, len(accepted))
            if len(accepted) >= 400:
                break
    write(out / "tasks.json", accepted)
    print("eligible", len(accepted))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    run(**vars(ap.parse_args()))
