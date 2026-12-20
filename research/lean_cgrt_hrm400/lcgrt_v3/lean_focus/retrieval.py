"""Rank eligible theorem applications from live Lean goal and hypothesis sketches."""

import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from lcgrt_v3.lean_guidance.library import admitted
from lcgrt_v3.lean_hybrid.fit import Retriever
from lcgrt_v3.lean_hybrid.pack import pack
from lcgrt_v3.lean_mesh.policy import SAFE, Evidence, size
from lcgrt_v3.lean_mesh.train import sha
from lcgrt_v3.leandojo_gym.bridge import AntiCheatFilter

from .kernel import digest, encode

LIMIT = 12
BUDGET = 800
RANKERS = ("loop", "shape", "hybrid")


def dependencies(root):
    return {
        f: sha(root / f)
        for f in (
            "printable.jsonl",
            "branch24/training.json",
            "branch24/split.json",
            "typed/workers.json",
            "typed/workers.pt",
            "focus/shapes.jsonl",
        )
    }


def head(x):
    return x[0] if isinstance(x, list) else x


def valid(x, depth=0):
    if depth > 4:
        return False
    if isinstance(x, str):
        return 0 < len(x) <= 512
    return (
        isinstance(x, list)
        and 1 < len(x) <= 6
        and isinstance(x[0], str)
        and valid(x[0], depth)
        and all(valid(y, depth + 1) for y in x[1:])
    )


def validate(goal):
    if (
        not isinstance(goal, dict)
        or set(goal) != {"shape", "target", "facts"}
        or not isinstance(goal["target"], str)
        or not 1 <= len(goal["target"]) <= 4096
        or len(encode(goal)) > 64000
        or not valid(goal["shape"])
        or not isinstance(goal["facts"], list)
        or len(goal["facts"]) > 96
        or not all(valid(x) for x in goal["facts"])
    ):
        raise ValueError("Invalid goal snapshot")


def similarity(rule, goal):
    a, b = head(rule), head(goal)
    if a.startswith("$") or a == "*" or b in ("*", "?"):
        return 0.0
    if a != b:
        return -2.5
    if isinstance(rule, str) or isinstance(goal, str):
        return 0.85
    children = sum(similarity(x, y) for x, y in zip(rule[:0:-1], goal[:0:-1]))
    return 1.0 + 0.45 * children


def rank_shape(signature, goal):
    conclusion, args = signature
    facts = {head(f) for f in goal["facts"]}
    matched = sum(head(a) in facts for a in args)
    # Direct overlap and a small preference for premises that resemble available facts.
    return (
        similarity(conclusion, goal["shape"])
        + 0.16 * min(3, matched)
        - 0.065 * len(args)
        - 0.19 * sum(head(a) == "forall" for a in args)
    )


@lru_cache(maxsize=2)
def registry(path):
    names = {}
    with Path(path).open(encoding="utf8") as f:
        for line in f:
            n, (module, _) = json.loads(line)
            if admitted(n, module) and len(n) <= 200:
                if n in names:
                    raise ValueError("Duplicate theorem")
                names[n] = module
    return names


class Expert:
    def __init__(self, root):
        self.trm = Retriever(root / "branch24", root / "printable.jsonl", root / "typed")
        self.lib = self.trm.lib
        self.lookup = self.lib.lookup
        self.by_head = defaultdict(list)
        self.rules = {}
        with (root / "focus/shapes.jsonl").open(encoding="utf8") as stream:
            for line in stream:
                name, module, sig = json.loads(line)
                i = self.lookup.get(name)
                if i is None:
                    continue
                if i in self.rules or self.lib.sources[i] != module:
                    raise ValueError("Changed structural library")
                self.rules[i] = sig
                self.by_head[head(sig[0])].append(i)
        if len(self.rules) != len(self.lookup):
            raise ValueError("Missing types")
        self.eligible = Evidence(frozenset(i for i, n in enumerate(self.lib.names) if len(n) <= 200))

    def rank(self, goal, mode):
        validate(goal)
        if mode not in RANKERS:
            raise ValueError("Unknown expert")
        loop = []
        if mode != "shape":
            variables = [("", head(f)) for f in goal["facts"]]
            loop = self.trm.rankings("", goal["target"], variables)["loop"]
        if mode == "loop":
            return [i for i in loop if i in self.eligible.slots]
        pool = self.by_head.get(head(goal["shape"]), [])
        shape = {i: rank_shape(self.rules[i], goal) for i in pool}
        direct = sorted(pool, key=lambda i: (-shape[i], len(self.lib.names[i]), self.lib.names[i]))[:96]
        nominations = Evidence(frozenset(loop)) | Evidence(frozenset(direct))
        feasible = nominations & self.eligible
        # Mismatched heads still reach Lean through the learned channel. Syntactic
        # agreement is a ranking feature only. Definitional equality is richer.
        prior = {i: 0.78 / math.sqrt(k + 1) for k, i in enumerate(loop)}

        def key(i):
            score = shape.get(i, -1.25) + prior.get(i, 0.0)
            return -score, len(self.lib.names[i]), self.lib.names[i]

        return sorted(feasible.slots, key=key)

    def context(self, goal, mode):
        order = self.rank(goal, mode)
        items = [{"name": self.lib.names[i], "source": "math"} for i in order]
        result = pack(items, BUDGET, LIMIT, style="names")
        return {
            "query": digest(goal),
            "mode": mode,
            "packet": result["packet"],
            "bytes": result["evidence_bytes"],
        }


def check_reply(goal, mode, reply, allowed):
    validate(goal)
    if (
        mode not in RANKERS
        or not isinstance(reply, dict)
        or set(reply) != {"query", "mode", "packet", "bytes"}
        or reply["query"] != digest(goal)
        or reply["mode"] != mode
        or type(reply["bytes"]) != int
    ):
        raise ValueError("Unbound MCP receipt")
    packet = reply["packet"]
    if (
        not isinstance(packet, list)
        or size(packet) != reply["bytes"]
        or size(packet) > BUDGET
        or len(packet) > LIMIT
    ):
        raise ValueError("Invalid context budget")
    names = []
    for p in packet:
        if (
            not isinstance(p, dict)
            or set(p) != {"name", "source"}
            or p["source"] != "math"
            or not isinstance(p["name"], str)
            or p["name"] not in allowed
            or not SAFE.fullmatch(p["name"])
            or AntiCheatFilter.violation(p["name"])
            or p["name"] in names
        ):
            raise ValueError("Unregistered rule")
        names.append(p["name"])
    return names
