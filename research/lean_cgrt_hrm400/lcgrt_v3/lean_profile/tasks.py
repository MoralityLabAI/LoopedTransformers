"""One-shot, strictly typed translation tasks for the local proof planner."""

import json
import re
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter

INSTRUCTION = (
    "You route a query to a verified Lean worker. Return exactly one request line. "
    "For smallest carrier attaining the maximum orbit use M n. For equality use E n followed by "
    "two lists of signed decimal integers separated by |. Positive k is closure at strength k, "
    "negative -k is interior there, and 0 is complement. Strength 1 is finest, n is coarsest. "
    "Write composition in mathematical order with the operator applied first at the RIGHT. "
    "An empty list is the identity. Translate exactly, do not simplify. "
    "Example: with three levels, first coarse closure then complement versus finest interior "
    "gives E 3 0 3 | -1. No commentary."
)
TASKS = [
    (
        "What is the smallest underlying set that can realize a full one-set orbit with four comparable topologies?",
        [4],
    ),
    (
        "With five levels, compare coarsest interior after finest closure after coarsest interior after finest closure with coarsest interior after finest closure.",
        [5, [-5, 1, -5, 1], [-5, 1]],
    ),
    (
        "There are 27 nested topologies. How many points are necessary and sufficient for one subset to attain the orbit bound?",
        [27],
    ),
    (
        "At seven levels, is the complement of the level 3 closure of the complement always the level 3 interior?",
        [7, [0, 3, 0], [-3]],
    ),
    (
        "In a chain of six, compare level 2 interior then level 5 closure in time order with the reverse order.",
        [6, [5, -2], [-2, 5]],
    ),
    (
        "For twelve comparable topologies, is applying first the finest closure, then the coarsest interior, then complement equivalent to just complement?",
        [12, [0, -12, 1], [0]],
    ),
    (
        "What is the least number of points realizing the largest orbit for one hundred nested topologies?",
        [100],
    ),
    (
        "Use 8 levels. In composition order test C8 I5 C3 I6 against C8 I6. Here C means closure and I means interior.",
        [8, [8, -5, 3, -6], [8, -6]],
    ),
]


def parse(raw):
    if not isinstance(raw, str) or len(raw) > 1024:
        return None
    m = re.fullmatch(r"M\s+([1-9][0-9]{0,5})", raw.strip())
    if m:
        return [int(m[1])]
    m = re.fullmatch(r"E\s+([1-9][0-9]{0,5})((?:\s+[+-]?[0-9]{1,6})*)\s*\|([^|\n]*)", raw.strip())
    if not m:
        return None
    if any(not re.fullmatch(r"[+-]?[0-9]{1,6}", token) for z in m.groups()[1:] for token in z.split()):
        return None
    n = int(m[1])
    try:
        a, b = [list(map(int, z.split())) for z in m.groups()[1:]]
    except ValueError:
        return None
    if max(len(a), len(b)) > 48 or any(abs(x) > n for x in a + b):
        return None
    return [n, a, b]


def prompts(q):
    return [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": q}]


def protocol():
    return sha256(
        Path(__file__).with_name("PLAN.md").read_bytes() + json.dumps([INSTRUCTION, TASKS]).encode()
    ).hexdigest()


def run(root, exe, model):
    from lcgrt_v3.lean_mesh.director import local_model

    t = perf_counter()
    with (
        (root / "director.jsonl").open("x", encoding="utf8") as out,
        local_model(exe, model, root / "director.log") as generate,
    ):
        startup = perf_counter() - t
        for q, expected in TASKS:
            start = perf_counter()
            r = generate(prompts(q))
            elapsed = perf_counter() - start
            reply = r["choices"][0]["message"]["content"]
            parsed = parse(reply)
            row = {
                "model": model.name,
                "startup": startup,
                "seconds": elapsed,
                "protocol": protocol(),
                "prompt": prompts(q),
                "usage": r["usage"],
                "reply": reply,
                "parsed": parsed,
                "matched": parsed == expected,
            }
            print(json.dumps(row), file=out, flush=True)
            print(repr(reply), row["matched"], round(elapsed, 2), flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
