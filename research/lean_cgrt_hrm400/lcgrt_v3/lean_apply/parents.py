"""Exploratory, bounded join of a parent-module rule and local premises."""

import re
from collections import Counter

from lcgrt_v3.lean_compose.rules import Plan
from lcgrt_v3.lean_hybrid.pack import pack
from lcgrt_v3.lean_router.actions import context
from lcgrt_v3.lean_transfer.data import PARENT, heads, query
from lcgrt_v3.lean_transfer.model import short
from lcgrt_v3.lean_transfer.service import requested
from lcgrt_v3.lean_transfer.specialize import binders

from .corpus import MAX_ARGS, target_args
from .data import inputs
from .plan import combine


def ancestors(p):
    regions = PARENT.split(context(p))
    taken = {r["name"] for r in query(p)["candidates"]}
    out = []
    for part in reversed(regions[:-1]):
        for item in heads(part, p.name):
            if item["name"] not in taken and item["kind"] in ("lemma", "theorem"):
                taken.add(item["name"])
                out.append(item)
    return out


def parent_order(p):
    row = {**query(p), "candidates": ancestors(p)}
    if not row["candidates"]:
        return []
    _, _, scores = short(row)

    # Prefer conclusions that repeat the relevant operators, including after projection.
    def pattern(text):
        return Counter(re.findall(r"[\w']{3,}|[+∪∩⊆=≤∈≥-]", text))

    def result(text):
        groups = 0
        for i, c in enumerate(text):
            if c in "([{":
                groups += 1
            elif c in ")]}":
                groups -= 1
            elif c == ":" and groups == 0:
                return text[:i], text[i + 1 :]
        return "", text

    goal = pattern(result(p.header.split(p.name, 1)[-1].removesuffix(":= by"))[1])

    def priority(i):
        args, conclusion = result(row["candidates"][i]["signature"])
        out = pattern(conclusion)
        shared = out & goal
        match = sum(shared.values()) / max(1, sum(out.values()))
        # Penalize circular rules whose premise has the same operator pattern.
        circular = (pattern(args) & shared) == shared
        mismatch = conclusion.strip().startswith("∃") and "∃" not in p.header
        transport = "∈" in goal and "⊆" in out and any(out[k] >= 2 for k in shared if len(k) > 2)
        return (
            scores[i]
            - 0.3 / (i + 1)
            + 1.2 * match
            + 0.4 * sum(shared.values())
            - 0.6 * circular
            - 3 * mismatch
            + 2 * transport
        )

    order = sorted(range(len(scores)), key=lambda i: -priority(i))
    return [row["candidates"][i] for i in order]


def packet(p, model, limit=3):
    if type(limit) is not int or not 1 <= limit <= 3:
        raise ValueError("Expected a hint limit between one and three")
    row = query(p)
    parents = parent_order(p)
    local = {c["name"]: c for c in row["candidates"] if c["kind"] in ("lemma", "theorem")}
    order = requested(row, model.orders(row, only="hybrid"), "hybrid", True) if local else []
    support = [local[n] for n in order if n in local]

    def entries(data, src):
        return [{"name": c["name"], "signature": c["signature"], "source": src} for c in data]

    return pack(
        entries(parents[:1], "parent") + entries(support, "local") + entries(parents[1:], "parent"),
        800,
        limit,
    )


def propose(p, reply, model):
    items = reply["packet"]
    row = query(p)
    known = {
        (src, c["name"]): c
        for src, group in (("parent", ancestors(p)), ("local", row["candidates"]))
        for c in group
    }
    for r in items:
        c = known.get((r["source"], r["name"]))
        if (
            not c
            or c["kind"] not in ("lemma", "theorem")
            or r.get("signature", c["signature"]) != c["signature"]
        ):
            raise ValueError("Unrecognized supporting theorem")
    hints = [r["name"] for r in items if r["source"] == "local"]
    support = " [" + ", ".join(hints) + "]" if hints else ""
    trials = []
    for r in items:
        if r["source"] != "parent":
            continue
        n = r["name"]
        trials.append(
            Plan(
                "join",
                (
                    f"apply {n} <;> first | rfl | assumption | solve_by_elim{support} | (intros; solve_by_elim{support})",
                ),
                (n, *hints),
            )
        )
        slots = binders(r.get("signature", ""))
        if 1 <= len(slots) <= MAX_ARGS and 1 <= len(target_args(row)) <= 12:
            prediction = model.predict([inputs(row, r)])[0]
            for mode in ("graph", "greedy"):
                primary = prediction[mode]
                more = [a for a, _ in target_args(row) if a not in primary]
                if len(more) <= 2:
                    trials.append(
                        Plan("supply_parent", ("simpa using " + n + " " + " ".join(primary + more),), (n,))
                    )
    if re.search(r"\bBddBelow\b", p.header):
        trials.insert(
            0, Plan("lower_bound", ("refine ⟨0, ?_⟩; intros; solve_by_elim [And.left, And.right]",))
        )
    return combine(trials, [Plan("basic", ("rfl",))])
