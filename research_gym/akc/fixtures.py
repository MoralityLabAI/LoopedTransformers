"""Paired, semantic-world-disjoint fixtures. Model inputs contain public task fields only."""
from __future__ import annotations

import hashlib
import itertools
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

from research.lite_braille_fresco.lbf20f_csp import Case, generate
from research_gym.envs.coupled_storyworld import CoupledStoryworldEnv, StoryState
from research_gym.ink_fp_audit_01.core import roots

REG_DIR = Path(__file__).resolve().parents[2] / "experiments" / "akc_v1"
STORY = CoupledStoryworldEnv()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def registration():
    return json.loads((REG_DIR / "registration.json").read_bytes())


@dataclass(frozen=True)
class World:
    family: str
    root: str
    problem: dict
    twin: dict
    composition: bool
    rare: bool


def make_world(family, seed):
    rng = random.Random(seed)
    if family == "boolean_repair":
        # Six-bit CAIRN-MESH fixture in DataGoblin at 1482f261 (cairn_mesh_bench).
        start, clause, forbidden = rng.randrange(64), rng.randrange(1, 8), rng.randrange(4)
        parity = rng.randrange(2)
        p = dict(start=start, clause=clause, forbidden=forbidden, parity=parity)
        twin = dict(p, parity=1-parity)
        identity = (start, clause, forbidden)
        held = forbidden == 3 and bool(clause & 4)
        rare = start % 8 == 7
    elif family == "pointer_chase":
        row = roots(seed, 1)[0]
        table = [int(v) for v in re.findall(r"\d+->(\d+)", row["prompt"])]
        start, hops = map(int, re.search(r"Start at (\d+).*exactly (\d+) times", row["prompt"]).groups())
        p = dict(table=table, start=start, hops=hops)
        twin = dict(p, hops=hops-1)
        identity = table
        held = start >= 6 and table[0] >= 6
        rare = start == 0
    elif family == "storyworld":
        state = [rng.randint(-3, 3), rng.randrange(5), rng.randrange(5), rng.randrange(5)]
        p = dict(state=state, horizon=rng.randrange(2, 6), rival="model")
        twin = dict(p, rival="frozen")
        identity = state
        held = state[0] >= 1 and state[1] >= 3
        rare = state[0] == -2 and state[1] >= 2
    elif family == "boundary_factor":
        # Project full witnesses of an LBF-20F CSP onto one conditioned boundary coordinate.
        c = generate("akc", 4, 3, seed)[seed % 3]
        node, readout = rng.sample(range(4), 2)
        value = rng.randrange(4)
        p = dict(domains=c.domains, edges=c.edges, node=node, readout=readout, value=value)
        twin = dict(p, value=(value+1) % 4)
        identity = (c.domains, c.edges)
        held = node == 0 and readout == 2
        rare = value == 3 and readout == 2
    else:
        raise ValueError(f"unknown fixture {family}")
    return World(family, digest([family, identity]), p, twin, held, rare)


def split_worlds(spec):
    result = {}
    for index, family in enumerate(spec["families"]):
        parts = {k: [] for k in spec["cases_per_family"]}
        seen = set()
        for offset in range(200000):
            world = make_world(family, spec["fixture_seed"] + 1000000*index + offset)
            if world.root in seen:
                continue
            seen.add(world.root)
            ordinary = [k for k in parts if k != "composition"]
            part = "composition" if world.composition else ordinary[int(world.root[:8], 16) % len(ordinary)]
            if len(parts[part]) < spec["cases_per_family"][part]:
                parts[part].append(world)
            if all(len(v) == spec["cases_per_family"][k] for k, v in parts.items()):
                break
        else:
            raise ValueError(f"insufficient distinct {family} worlds")
        result[family] = parts
    return result


def manifest(worlds):
    return {family: {part: [dict(root=w.root, pair=digest([w.problem, w.twin])) for w in rows]
                     for part, rows in parts.items()} for family, parts in worlds.items()}


def oracle(family, p):
    if family == "boolean_repair":
        def valid(mask):
            return (mask.bit_count() % 2 == p["parity"] and mask & p["clause"]
                    and (mask >> p["forbidden"]) & 3 != 3)
        return min(filter(valid, range(64)), key=lambda m: ((p["start"] ^ m).bit_count(), m))
    if family == "pointer_chase":
        node = p["start"]
        for _ in range(p["hops"]):
            node = p["table"][node]
        return node
    if family == "storyworld":
        return int(STORY.reachable(StoryState(*p["state"]), p["horizon"], p["rival"])[0])
    if family != "boundary_factor":
        raise ValueError(family)
    case = Case("akc", family, 4, p["domains"], p["edges"])
    support = 0
    for w in itertools.product(range(4), repeat=4):
        if w[p["node"]] == p["value"] and case.valid(w):
            support |= 1 << w[p["readout"]]
    return support


def bits(n, width):
    return [(n >> i) & 1 for i in range(width)]


def onehot(n, width):
    return [int(n == i) for i in range(width)]


def features(family, p):
    if family == "boolean_repair":
        return bits(p["start"], 6) + bits(p["clause"], 3) + onehot(p["forbidden"], 4) + [p["parity"]]
    if family == "pointer_chase":
        return [v for i in p["table"] for v in onehot(i, 11)] + onehot(p["start"], 11) + onehot(p["hops"], 9)
    if family == "storyworld":
        t, e, h, s = p["state"]
        return [t/3, e/4, h/4, s/5, p["horizon"]/5, int(p["rival"] == "model")]
    if family != "boundary_factor":
        raise ValueError(family)
    relations = {(i, j): rows for i, j, rows in p["edges"]}
    masks = list(p["domains"])
    for edge in itertools.combinations(range(4), 2):
        masks.extend(relations.get(edge, [15]*4))
    return [b for m in masks for b in bits(m, 4)] + sum((onehot(p[k], 4) for k in ("node", "readout", "value")), [])


if __name__ == "__main__":
    print(digest(manifest(split_worlds(registration()))))
