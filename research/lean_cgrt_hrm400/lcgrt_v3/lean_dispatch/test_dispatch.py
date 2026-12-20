import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from ..lean_reprove.search import Ledger
from .audit import compare, ledger_for
from .learn import greedy
from .programs import LANES, context, evaluate, telemetry
from .scheduler import features, tokens
from .solve import decode, play, script


def orders():
    return {
        k: [("simp", "A"), ("apply", "A"), ("apply", "B"), ("back", "C"), ("apply", "D"), ("apply", "E")]
        for k in ("router", "shape", "dual", "linear", "loop")
    }


def test_distinct_and_scoped():
    o = orders()
    o["loop"].insert(0, ("apply", "not_available"))
    assert context(o, "clean") == []
    assert [n for _, n in context(o, "guide")] == ["A", "B", "C", "D"]
    assert [n for _, n in context(o, "derive")] == ["A", "B", "D", "E"]
    assert context(o, "bridge") == context(o, "derive")


def test_observations_are_local():
    g = [["Eq", "Nat", "?", "?"], []]
    a = features(g, orders())
    base = tokens(a, [])
    seen = tokens(a, [["clean", 0, 1, 1000]])
    np.testing.assert_array_equal(base[1:], seen[1:])
    assert seen[0, len(LANES)] == 1
    assert not np.array_equal(base[0], seen[0])


@pytest.mark.parametrize(
    "history",
    [
        [["ext", 0, 1, 1], ["ext", 0, 1, 1]],
        [["unknown", 0, 1, 0]],
        [["clean", 0, 2, 0]],
        [["loop", 1, 0, 0]],
        [["loop", 0, 13, 0]],
        [["guide", 0, 1, -1]],
        [["split", False, 1, 0]],
    ],
)
def test_bad_history(history):
    with pytest.raises(ValueError):
        tokens(np.zeros(2, np.float32), history)


@pytest.mark.parametrize(
    "reply",
    [
        {"route": "shell", "context": []},
        {"route": "clean", "context": [["hint", "A"]]},
        {"route": "point", "context": [["hint", "A"]] * 2},
        {"route": "guide", "context": [["apply", "A"]]},
        {"route": "bridge", "context": [["hint", str(i)] for i in range(5)]},
        {"route": "logic", "context": []},
    ],
)
def test_invalid_plan(reply):
    with pytest.raises(ValueError):
        decode(reply, [["logic", 0, 1, 0]])


def test_greedy_is_marginal():
    records = [{k: {"beats": 90, "winner": None} for k in LANES} for _ in range(3)]
    for i in [0, 1]:
        records[i]["loop"].update(winner=[1], beats=10)
        records[i]["auto"].update(winner=[1], beats=11)
    records[2]["ext"]["winner"] = [1]
    assert greedy(records)[:2] == ["loop", "ext"]


P = {"origin": "O", "target": "T"}
INIT = {"status": "open", "goals": [["G", []]], "ns": 4, "beats": 20}


def test_feedback_and_stopping():
    paths = []

    def check(p, requests):
        paths.extend(requests)
        return [
            {
                (): INIT,
                (("ext", "dispatch"),): {"status": "failed", "beats": 1, "ns": 3},
                (("auto", "dispatch"),): {"status": "solved", "beats": 11, "ns": 21, "axioms": []},
            }[r]
            for r in requests
        ]

    async def choose(origin, goal, policy, history):
        assert origin == "O" and goal == ["G", []] and policy == "dual"
        assert history in ([], [["ext", 0, 1, 1]])
        return {"route": "auto" if history else "ext", "context": []}

    ledger = Ledger(P, check)
    result = asyncio.run(play(ledger, "dual", remote=(choose, None)))
    assert result["routes"] == ["ext", "auto"]
    assert result["beats"] == 32 and result["checks"] == len(paths) == 3
    assert result["ns"] == 28 and result["winner"] == (("auto", "dispatch"),)
    assert telemetry(ledger, paths)["beats"] == 32


def test_initial_success():
    ledger = Ledger(P, lambda p, v: [{"status": "solved", "beats": 4, "ns": 5, "axioms": []}])
    trial = asyncio.run(play(ledger, "single"))
    assert trial["winner"] == [] and trial["checks"] == 1 and trial["routes"] == []


def test_repeated_choice_rejected():
    def check(p, requests):
        return [INIT for _ in requests]

    def same(*args):
        return {"route": "auto", "context": []}

    with pytest.raises(ValueError):
        asyncio.run(play(Ledger(P, check), "dual", SimpleNamespace(dispatch=same)))


def test_congruence_guard():
    p = {**P, "target": "T.congr_simp"}

    def blocked(p, requests):
        return [{"status": "blocked", "collision": True, "moduleLoaded": False, "ns": 4, "beats": 1}]

    result = asyncio.run(evaluate(p, blocked, None, True))
    assert result["programs"] == {}
    with pytest.raises(ValueError):
        asyncio.run(evaluate(P, blocked, None, True))


def test_tampered_ledger():
    record = {"name": "T", "origin": "O", "checked": [([], INIT)]}
    ledger_for(P, record)
    record["checked"].append(([], INIT))
    with pytest.raises(ValueError):
        ledger_for(P, record)
    record["checked"] = [([], dict(INIT, status="solved", axioms=["invalid"]))]
    with pytest.raises(ValueError):
        ledger_for(P, record)


def test_compare_cases_and_module_delta():
    rows = [
        {"name": str(i), "origin": "o", "x": {"solved": i == 0}, "y": {"solved": i == 1}} for i in range(3)
    ]
    assert compare(rows, "x", "y") == {"up": ["0"], "down": ["1"], "module_delta": {}}


def test_custom_data_only():
    with pytest.raises(ValueError):
        script("A\n#check Nat", [])
    assert "example : A := proofOfA" in script("A", [("clean", "dispatch")])
