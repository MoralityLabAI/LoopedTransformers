"""Shared bounded proof policy for local, parent and paired rule packets."""

from lcgrt_v3.lean_apply.corpus import target_args
from lcgrt_v3.lean_apply.data import inputs
from lcgrt_v3.lean_apply.parents import ancestors, parent_order
from lcgrt_v3.lean_apply.pointer import greedy
from lcgrt_v3.lean_compose.rules import Plan
from lcgrt_v3.lean_hybrid.pack import pack
from lcgrt_v3.lean_mesh.policy import size
from lcgrt_v3.lean_transfer.data import query
from lcgrt_v3.lean_transfer.service import requested, shortlist
from lcgrt_v3.lean_transfer.specialize import binders
from lcgrt_v3.leandojo_gym.bridge import AntiCheatFilter

BUDGET = 800
LIMIT = 2
MODES = ("empty", "local", "prior", "trm", "graph", "mesh", "parent")
RANKERS = ("lexical", "linear", "single", "trm", "graph", "mesh")


def parent_query(p):
    return {**query(p), "candidates": ancestors(p)}


def merge(orders):
    return shortlist(orders["trm"], orders["graph"])


def local_choices(p, expert):
    row = query(p)
    if not row["candidates"]:
        return []
    order = requested(row, expert.orders(row, only="hybrid"), "hybrid", True)
    by_name = {x["name"]: x for x in row["candidates"] if x["kind"] in ("lemma", "theorem")}
    return [by_name[n] for n in order if n in by_name]


def data(item, source):
    return {"name": item["name"], "signature": item["signature"], "source": source}


def curate(p, models):
    local, imports = models
    support = [data(x, "local") for x in local_choices(p, local)]
    row = parent_query(p)
    index = {r["name"]: r for r in row["candidates"]}
    prior = parent_order(p)
    orders = imports.orders(row, only="hybrid")
    orders["mesh"] = merge(orders)
    orders["prior"] = [x["name"] for x in prior]
    packets = {}
    for mode in MODES:
        if mode in ("empty", "local"):
            entries = [] if mode == "empty" else support[:LIMIT]
        else:
            order = orders["mesh" if mode == "parent" else mode]
            entries = [data(index[n], "parent") for n in order[:1]]
            if mode != "parent":
                entries += support[:1]
        packets[mode] = pack(entries, BUDGET, LIMIT)
    return packets


def support_suffix(names):
    return " [" + ", ".join(names) + "]" if names else ""


def strategy(p, reply):
    """Give each packet the same three script slots, with reflexivity first."""
    row = query(p)
    pool = {
        (s, c["name"]): c
        for s, items in (("parent", ancestors(p)), ("local", row["candidates"]))
        for c in items
        if c["kind"] in ("lemma", "theorem")
    }
    packet = reply["packet"]
    names = [x["name"] for x in packet]
    if (
        len(names) > LIMIT
        or len(names) != len(set(names))
        or size(packet) != reply["evidence_bytes"]
        or size(packet) > BUDGET
    ):
        raise ValueError("Invalid packet budget")
    for x in packet:
        c = pool.get((x["source"], x["name"]))
        if not c or x.get("signature", c["signature"]) != c["signature"]:
            raise ValueError("Unknown rule or modified signature")
    top = names[0] if names else ""
    first = Plan("basic", ("first | rfl | assumption",))
    tail = support_suffix(names[1:])
    if top:
        second = Plan(
            "apply",
            (
                f"apply {top} <;> first | rfl | assumption | solve_by_elim{tail} | (intros; solve_by_elim{tail})",
            ),
            tuple(names),
        )
    else:
        second = Plan("apply", ("solve_by_elim",))
    # The explicit argument candidate and the two general tactics share one final branch.
    branches = []
    if top and binders(packet[0].get("signature", "")) and target_args(row):
        seq = greedy(inputs(row, packet[0]))
        extra = [a for a, _ in target_args(row) if a not in seq]
        if len(extra) <= 2 and len(seq) <= 8:
            branches.append("simpa using " + top + " " + " ".join(seq + extra))
    if names:
        branches.append("solve_by_elim" + support_suffix(names))
    branches.append("simp_all" + support_suffix(names))
    third = Plan(
        "finish", ("first | " + " | ".join(branches) if len(branches) > 1 else branches[0],), tuple(names)
    )
    if any(
        AntiCheatFilter.violation(s) or len(s) > 2500 for plan in (first, second, third) for s in plan.proof
    ):
        raise ValueError("Bad tactic")
    return [first, second, third]
