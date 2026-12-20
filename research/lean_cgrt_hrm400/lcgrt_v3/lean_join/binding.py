"""Follow-up on a frozen pair list. Recover Lean primes and numeric subscripts in local names."""

import re

from lcgrt_v3.lean_hybrid.retrieve import rows

from .index import variables
from .mine import split


def binders(text):
    # Apply the same outer-binder grammar as before, using noncolliding placeholders.
    sent = "tmpJoinCode"
    while sent in text:
        sent += "z"

    def escape(m):
        return sent + str(ord(m[0])) + "x"

    cleaned = re.sub("['₀-₉]", escape, text)

    def restore(v):
        return re.sub(sent + r"(\d+)x", lambda m: chr(int(m[1])), v)

    return [restore(v) for v in variables(cleaned) if re.match(r"^[^\W\d]", v)]


def registry(root):
    return {n: binders((split(sig) or ("",))[0]) for n, _, sig in rows(root / "printable.jsonl")}


def term(t, name, allowed):
    if name not in allowed:
        raise ValueError("Unregistered declaration")
    local = set(binders(t["header"].split("∃", 1)[0]))
    return "(_root_." + name + "".join(" " + (a if a in local else "_") for a in allowed[name]) + ")"


def prove(t, pair, allowed):
    left, right = pair
    return "exact ⟨_, " + term(t, left[0], allowed) + ", " + term(t, right[0], allowed) + "⟩"
