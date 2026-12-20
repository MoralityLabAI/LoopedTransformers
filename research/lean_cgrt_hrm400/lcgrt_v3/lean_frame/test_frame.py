import json
from copy import deepcopy
from itertools import product

import pytest

from lcgrt_v3.lean_order.decide import exhaust
from lcgrt_v3.lean_order.graph import Task, replay

from .engine import invariant, run, script, teach
from .finite import check_small, extract
from .matrices import matrix_script
from .problems import problem
from .service import answer
from .seven import question


class Stable:
    def rank(self, t, raw, d, kind):
        return [0.0] * len(raw)


class Schedule:
    def __init__(self, tape):
        self.tape = iter(tape)

    def choose(self, kind, x):
        assert len(x) == 2 and all(len(z) == 26 for z in x)
        return next(self.tape)


def test_directional_passes():
    for i in range(24):
        t = problem(8100 + i, 2, 3, i % 2)
        expected = exhaust(t, 256)["status"]
        for mode in ("forward", "backward", "narrow", "alternate", "area"):
            r = run(t, Stable(), mode, 256)
            assert r["status"] == expected
            if r["status"] == "proved":
                assert replay(t, r["path"])
            else:
                assert invariant(t.dual() if r["side"] else t, r["basis"])
                assert check_small(t, extract(t, r))
            assert script(t, json.loads(json.dumps(r)), 0).endswith("0\n")


def test_teacher_grid_matches_every_schedule():
    for i in range(12):
        t = problem(8170 + i, 2, 3, i % 2)
        cert, _, xy = teach(t, Stable(), 4)
        trials = [run(t, Stable(), "double", 4, Schedule(seq)) for seq in product((0, 1), repeat=4)]
        solved = [r for r in trials if r["status"] != "unknown"]
        if not solved:
            assert cert is None and xy is None
        else:
            assert sum(xy) == min(r["expanded"] for r in solved)
            assert {cert["status"]} == {r["status"] for r in solved}


def test_seven():
    t, _ = question()
    assert len(t.facts) == 19
    r = run(t, Stable(), "alternate", 64)
    assert r["status"] == "refuted"
    m = extract(t, r)
    assert m["points"] == 7 and check_small(t, m)
    assert extract(t, r, 6) is None
    assert "Table.refute" in matrix_script(t, m, 0)
    changed = deepcopy(m)
    changed["neighbors"][0][1] = 0
    assert not check_small(t, changed)
    changed = deepcopy(m)
    changed["sets"][1] |= 1
    assert not check_small(t, changed)
    with pytest.raises(ValueError):
        matrix_script(t, changed, 0)


def test_no_unchecked_decisions():
    t = Task.read([1, 0, [1], 1, [-1], [[0, [], 1, []]]])
    miss = answer(t, Stable(), None, 0, "narrow")
    assert miss["search"]["status"] == "unknown"
    assert miss["lean"] is None and miss["matrix"] is None and miss["matrix_lean"] is None
    for side, rule in (("forward", "direct"), ("backward", "reverse")):
        ans = answer(t, Stable(), None, 32, side)
        assert "Frame." + rule in ans["lean"]
        assert "Table.refute" in ans["matrix_lean"]
        assert check_small(t, ans["matrix"])
    for b in (-1, True, 300):
        with pytest.raises(ValueError):
            run(t, Stable(), "narrow", b)
    with pytest.raises(ValueError):
        script(t, {"status": "refuted", "side": 0, "basis": [(0, (1,))]}, 1)
    with pytest.raises(ValueError):
        script(t, {"status": "refuted", "side": 0, "basis": [(0, ("bad",))]}, 1)


def test_degenerate_cases():
    t = Task.read([1, 0, [], 0, [], []])
    assert run(t, Stable(), "narrow", 0)["path"] == ()
    impossible = Task.read([1, 0, [], 1, [], []])
    a = answer(impossible, Stable(), None, 2, "forward")
    assert a["matrix"]["points"] == 1
    assert a["matrix"]["levels"] == []
    assert check_small(impossible, a["matrix"])
