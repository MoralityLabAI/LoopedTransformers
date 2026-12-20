"""Exact finite cross-checks and a deterministic stress sample for the fast identity API."""

import json
import random
from itertools import product
from pathlib import Path

import pytest

from .api import certificate, evaluate, identity, minimum, profile
from .enumerate_space import frame, orbit_limit, traverse
from .ground import compare, read
from .service import reply, reviewed
from .tasks import TASKS, parse


def test_formal_proof():
    src = Path(__file__).with_name("LeanProfile.lean").read_text(encoding="utf8")
    assert "IsLeast (sizes n) (3*n^2+2*n+2)" in src
    assert "∀ (Y : Type) (E : Chain Y)" in src
    assert src.count("#print axioms") == 9
    for token in ("sorry", "admit", "native_decide", "\naxiom ", "unsafe ", "extern "):
        assert token not in src


@pytest.mark.parametrize(("n", "count", "points"), [(1, 14, 7), (2, 126, 18), (3, 1394, 35), (4, 17098, 58)])
def test_actual_orbit(n, count, points):
    assert minimum(n) == points
    assert traverse(n)["images"] == count == orbit_limit(n)


def test_short_words():
    n = 2
    model = frame(n)
    all_words = [w for k in range(4) for w in product(range(-2, 3), repeat=k)]
    values = [evaluate(model, w) for w in all_words]
    reasons = set()
    for i, u in enumerate(all_words):
        for j, v in enumerate(all_words):
            packet = identity(n, u, v)
            assert packet["equal"] == (values[i] == values[j])
            if packet["equal"]:
                continue
            reasons.add(packet["difference"])
            verify_frame(n, u, v, packet)
    assert reasons == {"interior peak", "closure peak", "complement", "left", "right"}


def verify_frame(n, u, v, packet):
    f = packet["frame"]
    assert 1 <= f["size"] <= 3
    for k in range(1, n + 1):
        pairs = {(i, i) for i in range(f["size"])}
        pairs.update((i, j) for i, j, m in f["edges"] if m <= k)
        assert all((i, z) in pairs for i, j in pairs for y, z in pairs if j == y)
    assert [evaluate(f, w) for w in [u, v]] == packet["outputs"]
    assert packet["outputs"][0] != packet["outputs"][1]


def test_longer_sample():
    rng = random.Random(2049)
    for n in range(1, 7):
        m = frame(n)
        for _ in range(160):
            u, v = [[rng.randint(-n, n) for _ in range(rng.randrange(1, 33))] for _ in range(2)]
            for w in (v, u + [0, 0], [0, 0] + u):
                answer = identity(n, u, w)
                assert answer["equal"] == (evaluate(m, u) == evaluate(m, w))
                if not answer["equal"]:
                    verify_frame(n, u, w, answer)


def test_large_strength():
    n = 10**25
    assert identity(n, [n, -2, 1, -3], [n, -3])["equal"]
    assert identity(n, [-n, -n], [-n])["equal"]
    assert not identity(n, [n], [-n])["equal"]
    assert profile([0, -n, 1, 0]) == profile([n, -1])
    assert minimum(n) == 3 * n * n + 2 * n + 2


def test_generation():
    assert "D.certify" in certificate([3, [0, 1, 0], [-1]])
    assert "refute 3" in certificate([3, [1], [2]])
    assert "IsLeast (sizes 27) 2243" in certificate([27])
    assert "minimum" in reply([4])["result"]
    assert json.loads(json.dumps(reply([3, [1], [2]]))) == reply([3, [1], [2]])


@pytest.mark.parametrize(
    "q",
    [[], [0], [True], [3, [1], [False]], [1, [-2], []], [3, [1] * 49, []], [1, ["by decide"], []], [10**6]],
)
def test_refuse_invalid(q):
    with pytest.raises(ValueError):
        reply(q)


def test_review():
    q = TASKS[4][0]
    assert reviewed(q, "E 6 5 -2 | -2 5")["answer"]["result"]["equal"] is False
    for question, proposal in [(q, "E 6 2 5 | 5 2"), (q, "E 6"), ("What is the bound?", "M 6")]:
        assert reviewed(question, proposal)["answer"] is None


def test_parser():
    for q, t in TASKS:
        assert read(q)[0] == t
        assert compare(q, t)["status"] == "agree"
    assert (
        compare(
            "With six levels, compare level 2 interior then level 5 closure with the reverse order.",
            [6, [2, 5], [5, 2]],
        )["status"]
        == "disagree"
    )
    for q in ["M 3 and more", "m 1", "M -1", "E 3 0 | 4", "E 2 1 | 1 | 1", "E 4 1 | 2a"]:
        assert parse(q) is None
    for q in [
        "At 4 levels, compare level 2 closure before or after level 1 interior with identity",
        "At 3 levels, compare foo with complement",
        "At 4 levels, compare C5 with C3",
        "With five levels, compare C3 then C4 after C1 with C3",
        "At seven levels, compare C1 with the level 8 interior",
    ]:
        assert read(q) is None
