"""Imported rules should resolve in a sibling namespace, with the evidence unchanged."""

from dataclasses import replace

import pytest

from .policy import strategy
from .qualify import resolve, runtime
from .test_imports import example, records


def nested(start="namespace Outer.Inner\nsection\nnamespace Sub", extra=""):
    p = example()
    code = p.prefix.replace("lemma other", start + "\nlemma other").replace(
        "end RouterParent0", extra + "end Sub\nend\nend Outer.Inner\nend RouterParent0"
    )
    return replace(p, prefix=code, line=len(code.splitlines()))


def test_runtime_resolves_only_parent_names():
    p = nested()
    req = records(p)["evidence"]
    reply = req["mesh"]
    name = reply["packet"][0]["name"]
    assert name == "other"
    qualified = "_root_.Outer.Inner.Sub.other"
    assert resolve(p, name) == qualified
    assert resolve(p, "earlier") == "earlier"
    assert resolve(p, "imported") == "imported"
    plans = runtime(p, reply)
    old = strategy(p, reply)
    assert old[0] == plans[0]
    for a, b in zip(old[1:], plans[1:], strict=True):
        assert b.proof[0].replace(qualified, "other") == a.proof[0]
        assert qualified in b.proof[0] and a.premises == b.premises
    assert runtime(p, req["local"]) == strategy(p, req["local"])


def test_scope_ambiguity():
    assert resolve(nested(extra="lemma other : True := trivial\n"), "other") == "other"
    assert resolve(nested("namespace A\nend B"), "other") == "other"
    assert resolve(nested("namespace «nontrivial name»"), "other") == "other"
    assert resolve(nested("namespace A\nsection S\nend S\nnamespace B"), "other") == "_root_.A.B.other"
    with pytest.raises(ValueError):
        resolve(nested(), "other; sorry")
