"""Retry load failures with a conservative slice of the preceding source."""

import argparse
import json
import re
from dataclasses import asdict, replace
from pathlib import Path

from lcgrt_v3.lean_guidance.mine import config
from lcgrt_v3.lean_guidance.split import digest, save
from lcgrt_v3.lean_guidance.trial import root_state
from lcgrt_v3.leandojo_gym import LeanDojoPantographGym

from .corpus import load

LEMMA = re.compile(
    r"^(?:@\[[^\]]+\]\s*)?(?:(?:private|protected|noncomputable|local)\s+)*(?:theorem|lemma)\s+([\w'.]+)"
)
IDENT = re.compile(r"\b[\w']+")
BOUNDARY = re.compile(r"^(?:@\[/?.*|[a-zA-Z_]|/-|--|#)")


def sliced(p):
    """Remove only preceding theorem blocks with no later explicit name use.
    This can change simp availability. All retained text is re-elaborated.
    """
    lines = p.prefix.splitlines()
    used = set(IDENT.findall(p.header))
    cut = p.line - 1
    removed = []
    for i in range(cut - 1, -1, -1):
        if not BOUNDARY.match(lines[i]):
            continue
        match = LEMMA.match(lines[i])
        if match and match[1].split(".")[-1] not in used and (not i or not lines[i - 1].startswith("@[")):
            removed.append({"line": i + 1, "end": cut, "name": match[1]})
            lines[i:cut] = [""] * (cut - i)
        else:
            used.update(IDENT.findall("\n".join(lines[i:cut])))
        cut = i
    new = replace(p, prefix="\n".join(lines) + "\n")
    if new.header != p.header or new.prefix.splitlines()[p.line - 1 :] != p.prefix.splitlines()[p.line - 1 :]:
        raise ValueError("Changed target")
    return new, removed


def prepare(panel):
    original = load(panel)
    initial = json.loads((panel / "roots.json").read_bytes())
    if [r["key"] for r in initial] != list(original):
        raise ValueError("Incomplete preflight")
    tasks = {}
    for rec in initial:
        p = original[rec["key"]]
        if rec["prefix"] != digest(p.prefix):
            raise ValueError("Prefix mismatch")
        q, removed = sliced(p) if "error" in rec else (p, [])
        tasks[p.key] = (q, removed)
    return tasks


def run(panel):
    tasks = prepare(panel)
    results = []
    with LeanDojoPantographGym(config()) as gym:
        gym.ping()
        for p, removed in tasks.values():
            if not removed:
                continue
            row = {"key": p.key, "prefix": digest(p.prefix), "removed": removed}
            try:
                goal = root_state(gym, p)
                row.update(
                    root=goal.state_hash,
                    target=goal.goals[0].target,
                    variables=goal.goals[0].variables,
                    n_goals=goal.n_goals,
                )
            except (RuntimeError, ValueError, TimeoutError) as err:
                row.update(error=str(err)[:350])
            print(p.key, len(removed), "loaded" if "root" in row else row["error"][:120], flush=True)
            results.append(row)
    save(panel / "retried.json", results)
    final = [asdict(p) for p, _ in tasks.values()]
    save(panel / "search.json", final)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", type=Path)
    run(parser.parse_args().panel)
