"""Incremental search and compact planner contracts."""

import asyncio

import pytest

from lcgrt_v3.lean_mesh.policy import size

from .agenda import approve, guided, messages, parse, promote
from .controller import load_task
from .kernel import digest
from .stream import execute, select
from .test_focus import GOALS, TASK, attempt, packet


def test_stop_after_one_name_per_call():
    async def fetch(g, m, i):
        names = ["firstRule", "unused"] if g == GOALS[0] else ["nextRule"]
        return select(packet(g, m, names), i)

    r = asyncio.run(execute(TASK, "live", None, attempt, fetch, {"firstRule", "nextRule", "unused"}))
    assert r["winner"] == ["firstRule", "nextRule"]
    assert len(r["requests"]) == 2
    assert all(len(q["result"]["item"]["packet"]) == 1 for q in r["requests"])


def test_denied_cursor():
    async def fetch(g, m, i):
        return {**select(packet(g, m, ["firstRule"]), i), "i": 99}

    with pytest.raises(ValueError):
        asyncio.run(execute(TASK, "live", None, attempt, fetch, {"firstRule"}))
    for i in (-1, 4, True):
        with pytest.raises(ValueError):
            select({}, i)


def test_empty_or_oversize_consumes_no_action():
    for names in ([], ["r" * 199, "short"]):

        async def fetch(g, m, i, names=names):
            return select(packet(g, m, names), i)

        r = asyncio.run(execute(TASK, "live", None, attempt, fetch, set(names)))
        assert not r["winner"] and len(r["traces"]) == 1 and len(r["requests"]) == 1


def test_priority_preserves_set_and_bytes():
    r = packet(GOALS[0], "hybrid", ["one", "two", "three"])
    reduced = promote(r, ["three", "unregistered"])
    assert [a["name"] for a in reduced["packet"]] == ["three", "one", "two"]
    assert r["packet"][0]["name"] == "one"
    assert r["bytes"] == size(reduced["packet"])
    assert parse("apply one\nthree\nthree\n#eval 1\nexam; skip") == ["one", "three", "three"]


def test_suggestions_must_come_from_the_live_packet():
    count = []

    async def ask(g, lanes):
        assert not lanes
        return packet(g, "hybrid", ["bad", "firstRule"] if g == GOALS[0] else ["nextRule", "firstRule"])

    def decide(t, r):
        count.append(1)
        return {
            "key": t["key"],
            "prompt": digest(messages(t, r)),
            "raw": "firstRule\nnotRegistered",
            "priority": ["firstRule", "notRegistered"],
        }

    result = asyncio.run(guided(TASK, ask, attempt, {"bad", "firstRule", "nextRule"}, decide))
    assert result["search"]["witness"] and len(count) == 1
    assert result["search"]["traces"][-1]["path"] == ["firstRule", "nextRule"]
    v = result["decision"]
    with pytest.raises(ValueError):
        approve(TASK, result["received"][0], {**v, "priority": ["other"]})


def test_bad_user_header(tmp_path):
    path = tmp_path / "signature.in"
    for body in ["", ": True := by trivial", "(x : Nat)\n: x = x", "#print axioms X"]:
        path.write_text(body, encoding="utf8")
        with pytest.raises(ValueError):
            load_task(path)
    path.write_text("(x : Nat) : x = x", encoding="utf8")
    assert load_task(path)["key"] == digest("(x : Nat) : x = x")[:12]
