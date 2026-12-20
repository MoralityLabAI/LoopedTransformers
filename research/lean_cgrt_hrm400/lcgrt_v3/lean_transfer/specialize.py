"""Exploratory use of a ranked local theorem with the target's explicit arguments."""

import re

from lcgrt_v3.lean_compose.rules import Plan
from lcgrt_v3.lean_mesh.policy import SAFE
from lcgrt_v3.leandojo_gym.bridge import AntiCheatFilter

from .data import query

IDENT = re.compile(r"[^\W\d][\w']*")


def binders(text):
    """Read only top-level explicit binder groups before the result colon."""
    text = " ".join(text.split())
    close = {"(": ")", "{": "}", "[": "]"}
    stack = []
    result = []
    start = 0
    for i, c in enumerate(text):
        if c == ":" and not stack:
            return result
        if c in close:
            if not stack:
                start = i
            stack.append(close[c])
        elif c in close.values():
            if not stack or c != stack.pop():
                return []
            if not stack and c == ")":
                names, sep, typ = text[start + 1 : i].partition(":")
                if not sep or not names.strip():
                    return []
                for name in names.split():
                    if not IDENT.fullmatch(name) or name == "_" or AntiCheatFilter.violation(name):
                        return []
                    result.append((name, typ.strip()))
    return []


def propose(p, packet):
    candidates = {r["name"]: r for r in query(p)["candidates"]}
    params = binders(p.header.split(p.name, 1)[-1])
    if not params or len(params) > 12 or len(dict(params)) != len(params):
        return []
    plans = []
    for c in packet:
        name = c["name"]
        item = candidates.get(name)
        if not item or not SAFE.fullmatch(name) or item["kind"] not in ("lemma", "theorem"):
            continue
        if not c.get("signature") or item["signature"] != c["signature"]:
            continue
        args = binders(c["signature"])
        # An earlier theorem may return a function. Try the remaining parameters too.
        if not args or any(a not in params for a in args) or len(args) != len(dict(args)):
            continue
        other = [v for v in params if v not in args]
        if len(other) > 2:
            continue
        for bind in [args + other, args] if other else [args]:
            tactic = f"simpa using {name} " + " ".join(n for n, _ in bind)
            if len(tactic) <= 500 and not AntiCheatFilter.violation(tactic):
                plans.append(Plan("specialize_local", (tactic,), (name,)))
    return plans[:2]
