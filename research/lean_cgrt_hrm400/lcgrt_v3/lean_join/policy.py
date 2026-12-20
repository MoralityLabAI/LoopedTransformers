"""Constrained proof actions, ablations and a bounded optional model ballot."""

import re
from time import perf_counter

from lcgrt_v3.lean_focus.kernel import digest, encode
from lcgrt_v3.lean_focus.search import Branch
from lcgrt_v3.lean_mesh.policy import SAFE
from lcgrt_v3.lean_router.ledger import axiom_check

from .index import variables
from .learn import LIMIT, POLICIES
from .screen import source
from .service import compact

ALL = (*POLICIES, "portfolio", "director")
CONTRASTS = [("mesh", k) for k in POLICIES if k != "mesh"] + [("director", "portfolio"), ("director", "mesh")]
EXPERTS = ("mesh", "joint", "loop", "single")


def portfolio(plans):
    options = []
    for rank in range(2):
        for k in EXPERTS:
            for p in plans[k][rank : rank + 1]:
                if p not in options:
                    options.append(p)
    return options


def messages(t, plans):
    options = portfolio(plans)
    return [
        {
            "role": "system",
            "content": "You are choosing Lean Mathlib proof workers. Each numbered pair is a proof plan for an existential conjunction. Lean will infer ONE shared witness from the left and right declarations in that order. Choose the pair most likely to establish both goals for the SAME witness with the available assumptions. Return only the zero-based number of the best pair, no explanation.",
        },
        {
            "role": "user",
            "content": encode(
                {"statement": t["header"], "choices": [[i, p[0][0], p[1][0]] for i, p in enumerate(options)]}
            ),
        },
    ]


def decide(t, plans, generate):
    prompt = messages(t, plans)
    ts = perf_counter()
    r = generate(prompt)
    return {
        "key": t["key"],
        "prompt": digest(prompt),
        "raw": r["choices"][0]["message"].get("content") or "",
        "usage": r["usage"],
        "seconds": perf_counter() - ts,
    }


def choice(t, plans, ballot):
    if ballot["key"] != t["key"] or ballot["prompt"] != digest(messages(t, plans)):
        raise ValueError("Different controller input")
    n = ballot["raw"].strip()
    return int(n) if re.fullmatch("[0-7]", n) and int(n) < len(portfolio(plans)) else None


def select(t, plans, mode, ballot):
    if mode not in ALL:
        raise ValueError("Bad policy")
    if mode in ("portfolio", "director"):
        options = portfolio(plans)
        if mode == "director":
            idx = choice(t, plans, ballot)
            if idx is not None:
                options.insert(0, options.pop(idx))
        return compact(options)
    return plans["mesh" if mode in ("generic", "implicit") else mode]


def proof(t, pair, mode):
    local = set(variables(t["header"].split(" : ∃ taskWitness,", 1)[0]))
    for name, args in pair:
        if not SAFE.fullmatch(name) or not all(a.isidentifier() for a in args):
            raise ValueError("Unsafe proof action")
    if mode == "generic":
        return (
            "solve_by_elim only [Exists.intro, And.intro, " + ", ".join("_root_." + p[0] for p in pair) + "]"
        )

    def term(item):
        name, args = item
        return (
            "(_root_."
            + name
            + "".join(" " + (a if a in local and mode != "implicit" else "_") for a in args)
            + ")"
        )

    return "exact ⟨_, " + term(pair[0]) + ", " + term(pair[1]) + "⟩"


def script(t, pair, mode):
    return source(t, proof(t, pair, mode))


def verdict(t, r):
    if r["errors"]:
        return False
    if (
        r["targets"]
        or len(r["reports"]) != 1
        or axiom_check("_root_.join_" + t["key"], r["reports"][0]) is None
    ):
        raise ValueError("Invalid proof receipt")
    return True


def run(t, plans, mode, ballot, execute):
    """The small exact history domain records only attempted scripts. A failed pair cannot eliminate a premise."""
    selected = select(t, plans, mode, ballot)
    texts = [script(t, p, mode) for p in selected]
    table = {digest(src): src for src in texts}
    if not table:
        return {"calls": [], "success": None, "work_ns": 0}
    state = Branch.create((), 0, list(table), [])
    trace = []
    total = 0
    success = None
    while (step := state.best()) is not None:
        _, _, sid = step
        receipt = execute(table[sid])
        if type(receipt["ns"]) != int or receipt["ns"] < 0:
            raise ValueError("Invalid compiler time")
        trace.append(sid)
        total += receipt["ns"]
        if verdict(t, receipt):
            success = sid
            break
        state.consume((sid,), {"path": [sid], "status": "failed"})
    if len(trace) > LIMIT:
        raise ValueError("Exceeded compiler cap")
    return {"calls": trace, "success": success, "work_ns": total}
