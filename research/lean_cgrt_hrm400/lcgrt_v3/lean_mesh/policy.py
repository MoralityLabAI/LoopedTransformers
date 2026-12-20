"""Typed premise refinement, budgeted evidence and next-step proposals."""

import json
import math
import re
from dataclasses import dataclass

import numpy as np
import torch

from lcgrt_v3.arm3c_twingold_v4.tactic_synth_v4 import synthesize_multistep_tactics
from lcgrt_v3.leandojo_gym.bridge import AntiCheatFilter

from .context import dag, make_graph
from .models import POLICIES

SAFE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_']*(?:\.[a-zA-Z_][a-zA-Z0-9_']*)*")


@dataclass(frozen=True)
class Evidence:
    """Powerset lattice. Worker requests join, host eligibility constraints meet."""

    slots: frozenset[int]

    def __and__(self, other):
        return Evidence(self.slots & other.slots)

    def __or__(self, other):
        return Evidence(self.slots | other.slots)


def admissible(graph):
    pool = Evidence(frozenset(graph["entries"]))
    valid = Evidence(
        frozenset(
            i
            for i, n in enumerate(graph["cand_names"])
            if SAFE.fullmatch(n) and not AntiCheatFilter.violation(n)
        )
    )
    typed = Evidence(
        frozenset(
            i
            for i in pool.slots
            if graph["cand_source"][i] in (dag.CAND_SRC_HYP, dag.CAND_SRC_INFILE, dag.CAND_SRC_CROSS)
        )
    )
    return pool & valid & typed & Evidence(frozenset(map(int, np.flatnonzero(graph["cand_mask"]))))


def pack(graph, order, byte_limit):
    """UTF-8 budget over the complete serialized evidence array including delimiters."""
    packet = []
    for i in order:
        entry = {"slot": int(i), **graph["entries"][i]}
        proposal = [*packet, entry]
        if size(proposal) <= byte_limit:
            packet = proposal
    return packet


def compact(graph, mode, family, premise, uses, limit):
    # Hypotheses are already in the controller prompt. Do not spend the budget
    # repeating them or the full module path on every declaration.
    legal = admissible(graph)
    local = Evidence(frozenset(i for i in legal.slots if graph["cand_source"][i] == dag.CAND_SRC_INFILE))
    lexical = sorted((legal & local).slots, key=lambda i: (-graph["node_feats"][i, 4], i))
    order = lexical
    if mode == "mesh_compact":
        neural = rank(graph, family, premise, uses, "mesh_ldt")
        learned = {i: 1 / (3 + j) for j, i in enumerate(neural)}
        overlap = {i: 1 / (3 + j) for j, i in enumerate(lexical)}
        order = sorted(lexical, key=lambda i: (-(overlap[i] + learned.get(i, 0)), i))
    entries = {}
    for i in order:
        e = graph["entries"][i]
        signature = e["signature"]
        if len(signature) > 88:
            signature = signature[:43] + " … " + signature[-42:]
        entries[i] = {**e, "signature": signature, "source": "line " + e["source"].rsplit(":", 1)[-1]}
    return pack({"entries": entries}, order, limit)


def size(rows):
    return len(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode())


def rank(graph, family, premise, uses, mode):
    legal = admissible(graph)
    if not mode.endswith("_ldt"):
        return sorted(legal.slots, key=lambda i: (-premise[i], i))
    # A worker may nominate a premise for any likely family. A nomination never
    # grants a new symbol or proves that an excluded candidate is impossible.
    families = np.argsort(-family, kind="stable")[:3]
    proposed = Evidence(frozenset())
    priority = {}
    for f in families:
        values = premise + np.log(np.maximum(uses[:, f], 1e-6)) * 0.5
        top = sorted(legal.slots, key=lambda i: (-values[i], i))[:6]
        proposed = proposed | Evidence(frozenset(top))
        for i in top:
            priority[i] = max(priority.get(i, -math.inf), float(values[i] + math.log(max(1e-6, family[f]))))
    for i in legal.slots:
        if graph["cand_is_def"][i] and graph["node_feats"][i, 7]:
            proposed = proposed | Evidence(frozenset([i]))
            priority[i] = max(priority.get(i, -math.inf), float(premise[i] + 1))
    return sorted((proposed & legal).slots, key=lambda i: (-priority[i], i))


@torch.inference_mode()
def advise(model, problem, target, variables, history, mode="mesh_ldt", byte_limit=1200, beam=12):
    if mode not in POLICIES or not 2 <= byte_limit <= 16384 or not 1 <= beam <= 48:
        raise ValueError("Invalid policy, packet budget or beam")
    g = make_graph(problem, target, variables, history)
    fam, prem, use, gate = model(
        torch.from_numpy(g["node_feats"][None]), torch.from_numpy(g["cand_mask"][None]), mode
    )
    family = fam[0].softmax(-1).numpy()
    premise = prem[0].numpy()
    order = rank(g, family, premise, None if use is None else use[0].softmax(-1).numpy(), mode)
    if mode.endswith("_compact"):
        packet = compact(
            g, mode, family, premise, None if use is None else use[0].softmax(-1).numpy(), byte_limit
        )
        order = [i for i in order if g["cand_source"][i] == dag.CAND_SRC_INFILE]
    else:
        packet = pack(g, order, byte_limit)
    mask = np.zeros_like(g["cand_mask"])
    scores = np.zeros_like(premise)
    for j, e in enumerate(packet):
        i = e["slot"]
        mask[i] = True
        scores[i] = 1 / (1 + 0.22 * j)
    proposals = synthesize_multistep_tactics(
        family, scores, mask, g["cand_names"], g["cand_source"], g["cand_is_def"], goal_target=target, beam=48
    )
    # Offer a small common collection of simplifications with curated definitions.
    defs = [e["name"] for e in packet if g["cand_is_def"][e["slot"]] and e["name"] in target]
    candidates = dict(proposals)
    if defs:
        terms = ", ".join(defs[:3])
        candidates[f"simp [{terms}]"] = 0.52
        candidates[f"ext <;> simp [{terms}]"] = 1.35
    for i, tac in enumerate(("rfl", "simp", "assumption", "constructor", "intro", "ext", "omega")):
        candidates[tac] = min(candidates.get(tac, math.inf), 1.48 + 0.066 * i)
    clean = [
        {"tactic": t, "cost": round(float(c), 5)}
        for t, c in sorted(candidates.items(), key=lambda x: x[1])
        if not AntiCheatFilter.violation(t)
    ][:beam]
    return {
        "policy": mode,
        "packet": packet,
        "evidence_bytes": size(packet),
        "pool_count": len(g["entries"]),
        "eligible_count": len(order),
        "router_dense_trm": gate[0].tolist() if gate is not None else None,
        "family": dict(zip(dag.TACTIC_FAMILIES, family.tolist())),
        "proposals": clean,
    }
