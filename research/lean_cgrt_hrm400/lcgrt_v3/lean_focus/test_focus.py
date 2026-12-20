"""Shape ranking, state isolation, MCP validation and receipt replay regressions."""

import asyncio
from copy import deepcopy

import pytest

from lcgrt_v3.lean_mesh.policy import size

from .kernel import digest, outcome, source
from .panel import panel
from .retrieval import check_reply, similarity, validate
from .search import Branch, run
from .trial import verify_one

TASK = panel()[0]
GOALS = [{"target": t, "shape": [t, "%"], "facts": []} for t in ("Root", "Child", "Different")]


def packet(g, mode, names):
    data = [{"name": n, "source": "math"} for n in names]
    return {"query": digest(g), "mode": mode, "packet": data, "bytes": size(data)}


def test_input():
    assert len(panel()) == 24
    for x in panel():
        assert " := by" not in x["header"]
        assert "recordTargets" not in source(x, ("IsClosed.union",))
    with pytest.raises(ValueError):
        source(TASK, ["a; sorry"])
    with pytest.raises(ValueError):
        source({**TASK, "header": "True"}, [])


def test_evidence():
    validate(GOALS[0])
    good = packet(GOALS[0], "hybrid", ["rule"])
    assert check_reply(GOALS[0], "hybrid", good, {"rule"}) == ["rule"]
    for wrong in (
        packet(GOALS[0], "hybrid", ["other"]),
        {**good, "bytes": 1},
        {**good, "mode": "loop"},
        packet(GOALS[1], "hybrid", ["rule"]),
        packet(GOALS[0], "hybrid", ["rule", "rule"]),
    ):
        with pytest.raises(ValueError):
            check_reply(GOALS[0], "hybrid", wrong, {"rule"})
    for bad in ({"target": "T"}, {"shape": "A", "facts": [], "target": ""}, {**GOALS[0], "shape": [[1], 1]}):
        with pytest.raises(ValueError):
            validate(bad)


def test_goal_similarity():
    goal = ["Continuous", ["comp", "%", "%"]]
    assert similarity(["Continuous", ["comp", "$0", "$1"]], goal) > similarity(["Continuous", "$0"], goal)
    assert similarity(["Continuous", "$0"], goal) > similarity(["Continuous", ["unrelated", "$0"]], goal)


def test_branch_isolation():
    a = Branch.create((), 0, ["a", "b"], GOALS[:1])
    b = Branch.create(("a",), 1, ["a", "b"], GOALS[:1])
    receipt = {"path": ["a"], "status": "open"}
    a.consume(("a",), receipt)
    assert a.best()[2] == "b" and b.best()[2] == "a"
    with pytest.raises(ValueError):
        a.consume(("a",), receipt)
    with pytest.raises(ValueError):
        b.consume(("a",), receipt)


def attempt(t, path):
    r = {"errors": [], "reports": [], "ns": 3, "targets": []}
    if tuple(path) == ("firstRule", "nextRule"):
        r["reports"] = ["'focus_" + t["key"] + "' depends on axioms: [propext]"]
    elif len(path) < 2:
        r["targets"] = [GOALS[len(path)]]
        r["errors"] = ["unsolved goals\nmore"]
    else:
        r["errors"] = ["Tactic failed"]
    return {
        "result": r,
        "path": list(path),
        "status": outcome(t, r),
        "source": digest(source(t, path, True)),
        "seconds": 0.0,
    }


def test_fail_closed():
    r = {
        "ns": 0,
        "errors": [],
        "targets": [],
        "reports": ["'focus_" + TASK["key"] + "' depends on axioms: [sorryAx]"],
    }
    with pytest.raises(ValueError):
        outcome(TASK, r)
    r.update(errors=["unknown identifier"], targets=GOALS[:1])
    assert outcome(TASK, r) == "failed"


@pytest.mark.parametrize("mode,expected", [("live", True), ("fixed", False), ("donor", False)])
def test_goal_intervention(mode, expected):
    allowed = {"firstRule", "nextRule", "wrong"}

    async def fetch(g, m):
        return packet(g, m, [["firstRule", "nextRule", "wrong"][GOALS.index(g)]])

    r = asyncio.run(run(TASK, mode, GOALS[2], attempt, fetch, allowed))
    assert bool(r["witness"]) == expected
    assert len(r["queries"]) == (1 if mode == "fixed" else 2)
    assert bool(asyncio.run(verify_one(TASK, mode, GOALS[2], r, allowed, None))) == expected
    tampered = deepcopy(r)
    tampered["traces"][-1]["source"] = "0" * 64
    with pytest.raises(ValueError):
        asyncio.run(verify_one(TASK, mode, GOALS[2], tampered, allowed, None))
