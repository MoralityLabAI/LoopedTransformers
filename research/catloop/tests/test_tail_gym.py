"""CATLOOP tail exact-verifier regression tests."""

import itertools

import pytest

from research.catloop import tail_gym as g


@pytest.mark.parametrize("split", list(g.WIDTH))
def test_gold_and_controls(split):
    tasks = g.make_tasks(split, 24)
    assert len({t["root_id"] for t in tasks}) == 24
    for task in tasks:
        answer = g.oracle(task)
        assert g.verify(task, answer)["passed"]
        assert not g.verify(task, g.near_miss(task, answer))["passed"]
        assert not g.verify(task, {"claimed_passed": True})["passed"]


def test_split_and_tamper():
    rows = [t for split in g.WIDTH for t in g.make_tasks(split, 48)]
    assert len({t["root_id"] for t in rows}) == len(rows)
    task = rows[0]
    answer = g.oracle(task)
    task["split"] = "test"
    assert not g.verify(task, answer)["passed"]


def test_parity_synergy():
    p = {"width": 4, "visible": 1, "masks": [2, 4], "costs": [1, 1],
         "goals": [6], "weights": [1], "budget": 2}
    assert g.span_score(p, [0]) == g.enumerated_score(p, [0]) == 8
    assert g.span_score(p, [1]) == g.enumerated_score(p, [1]) == 8
    assert g.choose_goal(p, g.enumerated_score) == {"selected": [0, 1], "weighted_correct": 16, "cost": 2}


def test_depth_bound_exhaustive_small():
    for task in g.make_tasks("train", 24):
        if task["family"] != "depth_boundary":
            continue
        p = dict(task["problem"], cap=4)
        brute = 4
        for depth in range(1, 5):
            if any(g.replay_depth(p, list(w)) for w in itertools.product(range(4), repeat=depth)):
                brute = depth - 1
                break
        assert g.depth_bound(p) == g.depth_witness(p)["safe_through"] == brute


def test_external_replies_unattested():
    task = g.make_tasks("train", 1)[0]
    records = g.score_responses([task], [{"root_id": task["root_id"], "proposal": g.oracle(task)}])
    assert records[0]["verification"]["passed"]
    assert records[0]["origin"] == "external_unattested"
    assert records[0]["training_ready"] is False


def test_bad_response_custody():
    task = g.make_tasks("train", 1)[0]
    with pytest.raises(ValueError):
        g.score_responses([task], [{"root_id": "other", "proposal": {}}])
