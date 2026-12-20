"""Small in-memory checks of policy boundaries, isolation and controller escalation."""

import asyncio
from types import SimpleNamespace

import pytest

from lcgrt_v3.lean_mesh.context import Problem
from lcgrt_v3.lean_mesh.director import local_model
from lcgrt_v3.lean_mesh.policy import size
from lcgrt_v3.lean_transfer.data import query

from . import solve
from .data import rows, select
from .director import alternatives, vote
from .measure import score_one
from .plan import run
from .policy import MODES, curate, merge, parent_query, strategy
from .project import compare, minimize


def example():
    text = """import Mathlib
section RouterParent0
lemma imported (x : Nat) (h : x = 1) : x = 1 := h
lemma spare (b : Nat) : b = b := rfl
lemma dropped (b : Nat) : b = b := rfl
lemma other (b : Nat) : b = b := rfl
end RouterParent0
lemma earlier (x : Nat) (h : x = 1) : x = 1 := h
theorem current (x : Nat) (h : x = 1) : x = 1 := by"""
    return Problem(
        "k",
        "Desingularization.Example",
        "current",
        9,
        "Desingularization/Example.lean",
        "",
        text,
        ("Mathlib",),
    )


class FakeExpert:
    def orders(self, row, only):
        assert only == "hybrid"
        order = [x["name"] for x in row["candidates"]]
        return {"trm": order, "graph": order}


def records(p):
    return {"key": p.key, "mode": "all", "evidence": curate(p, (FakeExpert(), FakeExpert()))}


def test_selection_excludes_indirect_dependency():
    a, b, c = (SimpleNamespace(key=k, module=k) for k in "abc")
    graph = {"a": [], "b": ["a"], "c": []}
    assert select([(0, b), (1, a), (2, c)], graph) == [b, c]
    assert select([(1, b), (0, a), (2, c)], graph) == [a, c]


def test_source_scope_and_labels():
    graph = {"Desingularization.Main": ["Desingularization.Parent"]}
    pre = "import Mathlib\n" + "".join(f"lemma h{i} (x : Nat) : x = x := rfl\n" for i in range(5))

    def inputs(rhs):
        files = {
            "Desingularization/Parent.lean": pre,
            "Desingularization/Main.lean": "import Desingularization.Parent\nlemma h1 (y : Nat) : y = y := rfl\n"
            "lemma testGoal (z : Nat) : z = z := " + rhs + "\n",
        }
        rec, t, body = list(rows(files, graph, list(graph), False))[-1]
        assert t.prefix_code.endswith(":= by") and body == rhs
        assert {x["name"] for x in rec["candidates"]} == {"h0", "h2", "h3", "h4"}
        return rec

    assert inputs("h2 z") == inputs("by rfl")


def test_projection_preserves_programs():
    p = example()
    initial = records(p)
    reduced = {**initial, "evidence": {k: minimize(p, v) for k, v in initial["evidence"].items()}}
    sizes = compare(p, initial, reduced)
    assert sizes["mesh"][0] > sizes["mesh"][1]
    assert all(a >= b for a, b in sizes.values())
    assert "signature" not in reduced["evidence"]["mesh"]["packet"][1]
    assert "signature" in reduced["evidence"]["mesh"]["packet"][0]
    assert minimize(p, reduced["evidence"]["mesh"]) == reduced["evidence"]["mesh"]


def test_timeout_keeps_last_attempt(monkeypatch):
    p = example()
    tried = []

    def attempt(gym, p, state, plan, report):
        tried.append(plan.worker)

    def timeout(messages):
        raise TimeoutError("unavailable")

    async def retrieve():
        return {"key": p.key, "mode": "mesh", "evidence": records(p)["evidence"]["mesh"]}

    monkeypatch.setattr(solve, "try_plan", attempt)
    record = {"mode": "mesh"}
    assert asyncio.run(solve.dispatch(None, p, None, record, retrieve, timeout)) is None
    assert record["controller"]["error"] == "TimeoutError" and tried == ["basic", "apply", "finish"]


def test_nomination_membership():
    order = merge({"trm": list("abcdef"), "graph": list("fedcba")})
    assert order == list("cbadef")
    with pytest.raises(ValueError):
        merge({"trm": ["a", "b"], "graph": ["a", "c"]})


def test_context_and_budget():
    p = example()
    assert len(query(p)["candidates"]) == 1 and len(parent_query(p)["candidates"]) == 4
    record = records(p)
    for mode, reply in record["evidence"].items():
        assert size(reply["packet"]) == reply["evidence_bytes"] <= 800
        assert len(reply["packet"]) <= 2
        if mode == "local":
            assert all(x["source"] == "local" for x in reply["packet"])
        if mode == "mesh":
            assert [x["source"] for x in reply["packet"]] == ["parent", "local"]
    assert all(len(v) == 3 for v in run(p, record)[0].values())


def test_unverified_input_fails():
    p = example()
    packet = records(p)["evidence"]["mesh"]
    packet["packet"][0]["name"] = "not_registered"
    packet["evidence_bytes"] = size(packet["packet"])
    with pytest.raises(ValueError, match="Unknown"):
        strategy(p, packet)
    packet["evidence_bytes"] += 1
    with pytest.raises(ValueError, match="budget"):
        strategy(p, packet)


def generate(messages):
    return {"choices": [{"message": {"content": "sorry\n#eval 1\nexact earlier x h\nomega"}}], "usage": {}}


def test_restricted_director():
    p = example()
    packets = records(p)
    ballot = vote(generate, p, packets["evidence"]["mesh"]["packet"])
    assert ballot["choices"] == ["exact earlier x h", "omega"]
    runs, (job, schedules, plans) = alternatives(p, packets, ballot)
    assert runs["mesh"][:2] == runs["cascade"][:2]
    assert runs["cascade"][-1].proof == ("exact earlier x h",)
    assert len(job["attempts"]) == len(plans) == len(schedules["scripts"])
    assert all(len(s) == 3 for s in schedules["schedules"].values())
    assert set(runs) == set(MODES) | {"cascade", "director"}
    ballot["choices"] = ["admit"]
    with pytest.raises(ValueError):
        alternatives(p, packets, ballot)


def test_receipt_binding_and_empty_context():
    p = example()
    runs, (job, _, plans) = run(p, records(p))
    trace = {
        "key": job["key"],
        "lean": "4.33.1",
        "reduced": False,
        "error": "error failed",
        "results": [],
        "context_ns": 3,
    }
    results, scores = score_one(p, runs, plans, job, trace)
    assert results == [] and all(not s["winner"] for s in scores.values())
    with pytest.raises(ValueError):
        score_one(p, runs, plans, job, {**trace, "key": "different"})
    with pytest.raises(ValueError):
        score_one(
            p,
            runs,
            plans,
            job,
            {**trace, "error": "", "results": [["'current' depends on axioms: [sorryAx]", 1]] * len(plans)},
        )


@pytest.mark.parametrize("layers", [True, -1, 1.5, 1000])
def test_invalid_gpu_layers(layers):
    with pytest.raises(ValueError, match="layer"), local_model(None, None, None, gpu_layers=layers):
        pytest.fail("Unexpected server startup")


@pytest.mark.parametrize("stop", [1, 2, 3])
def test_lazy_dispatch(monkeypatch, stop):
    p = example()
    calls = []
    steps = []

    def attempt(gym, p, state, plan, report):
        steps.append(plan.worker)
        return "witness" if len(steps) == stop else None

    async def retrieve():
        calls.append("context")
        return {"key": p.key, "mode": "mesh", "evidence": records(p)["evidence"]["mesh"]}

    def controller(messages):
        calls.append("controller")
        return generate(messages)

    monkeypatch.setattr(solve, "try_plan", attempt)
    report = {"mode": "mesh"}
    assert asyncio.run(solve.dispatch(None, p, None, report, retrieve, controller)) == "witness"
    assert calls == ["context", "controller"][: stop - 1]
    assert steps == ["basic", "apply", "director"][:stop]
