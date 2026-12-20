import asyncio
from itertools import product

import pytest

from lcgrt_v3.lean_order.graph import Task

from . import suggest as bridge
from .curate import curate, restore
from .library import Goal
from .source import parse, theorem
from .suggest import fill, requests, suggest


def fixture():
    return Task.read([1, 0, [1], 2, [1], [[0, [], 3, []], [0, [], 1, []], [1, [], 2, []], [2, [], 0, []]]])


def test_all_short_walks():
    # Exhaust all directed graphs on three vertices without self edges. An arc
    # survives exactly when some walk at that budget can use its index.
    arcs = [(x, (), y, ()) for x, y in product(range(3), repeat=2) if x != y]
    for mask in range(1 << len(arcs)):
        facts = tuple(e for i, e in enumerate(arcs) if mask >> i & 1)
        for dst in (0, 2):
            t = Task(1, 0, (), dst, (), facts)
            paths = [(0, ())]
            used = set()
            for budget in range(6):
                for end, path in paths:
                    if end == dst:
                        used.update(path)
                assert set(curate(t, budget).ids) == used
                paths = [(y, p + (i,)) for a, p in paths for i, (x, _, y, _) in enumerate(facts) if a == x]


def test_restore():
    t = fixture()
    ctx = curate(t, 2)
    assert ctx.ids == (1, 2)
    assert restore(t, ctx, [(0, (1,)), (1, (1,))]) == ((1, (1,)), (2, (1,)))
    with pytest.raises(ValueError):
        restore(t, ctx, [(1, (1,)), (0, (1,))])
    with pytest.raises(ValueError):
        restore(t, ctx, [(-1, (1,))])
    with pytest.raises(ValueError):
        curate(t, True)


def test_parser_fails_closed():
    g = Goal("foo", "", "plain X", "x ≤ y")
    lines = "MATCH NativeTrial.spec0 foo reused=false\nMESH [[1,0,[],1,[],[]]]\n"
    assert parse(lines, [g], {"foo"})[0][0].dst == 1
    for s in (lines.replace("foo", "bar"), lines + "extra", lines.replace("MESH", ""), ""):
        with pytest.raises(ValueError):
            parse(s, [g], {"foo"})
    with pytest.raises(ValueError):
        theorem(g, [fixture()], [[(False, ())]], "prop", set())
    with pytest.raises(ValueError):
        theorem(g, [], [], "prop\nexample", set())


def test_fill():
    text = "  mesh_dump (spaces X) 1\n  mesh_dump sys 2\n"
    assert fill(text, ["[[]]", "[]"]) == '  mesh_path (spaces X) 1 "[[]]"\n  mesh_path sys 2 "[]"\n'
    for paths in (["[]", None], ["exact h", "[]"], ["[]"], ["[]"] * 3):
        with pytest.raises(ValueError):
            fill(text, paths)
    assert list(requests(["ignored", "MESH []"])) == [[]]


def test_suggestion(monkeypatch):
    responses = []

    async def mock(session, tool, **kwargs):
        expected, answer = responses.pop(0)
        assert tool == expected
        return answer

    monkeypatch.setattr(bridge, "call", mock)
    responses.append(("prove", {"solved": True, "path": [[0, [1]], [1, [1]]]}))
    assert asyncio.run(suggest(None, [fixture()], budget=2)) == "[[[1,[1]],[2,[1]]]]"
    responses.extend([("prove", {"solved": False}), ("resolve", {"status": "refuted"})])
    assert asyncio.run(suggest(None, [fixture()])) is None
    responses.extend(
        [("prove", {"solved": False}), ("resolve", {"status": "proved", "path": [[1, [1]], [2, [1]]]})]
    )
    assert asyncio.run(suggest(None, [fixture()])) == "[[[1,[1]],[2,[1]]]]"
    responses.append(("prove", {"solved": True, "path": [[0, []]]}))
    with pytest.raises(ValueError):
        asyncio.run(suggest(None, [fixture()]))
    assert not responses
