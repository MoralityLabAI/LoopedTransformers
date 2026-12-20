"""Feature extraction and portable dispatch. No proof labels are loaded here."""

from collections import Counter
from functools import lru_cache

import numpy as np

from ..lean_reprove.host import digest, line
from ..lean_reprove.index import parse
from ..lean_reprove.portable import dense, norm, softmax
from ..lean_reprove.search import require
from ..lean_reprove.service import Adviser
from .programs import GUIDED, LANES, context, read

KINDS = ("single", "dual")
DEPTH = 6
WIDTH = 16


def features(goal, order):
    q = parse("", "", goal)
    h = q.result[0]
    classes = (
        "Eq",
        "Iff",
        "LE.le",
        "LT.lt",
        "And",
        "Or",
        "Exists",
        "Membership.mem",
        "Not",
        "?",
        "Filter.Eventually",
    )
    flags = (
        "Set",
        "Filter",
        "Finset",
        "Prod",
        "Function",
        "Subgroup",
        "WithTop",
        "WithBot",
        "Order",
        "TopologicalSpace",
        "Nat",
        "HMul",
        "HAdd",
        "OfNat",
        "IsOpen",
        "Continuous",
    )
    toks = {s.split(".")[0] for s in q.syms}
    f = [float(h == kind) for kind in classes] + [float(tag in toks) for tag in flags]
    f.extend(
        [
            min(2, q.size / 40),
            min(2, q.params / 3),
            len(q.syms) / 20,
            len(q.syms & q.args) / 8,
            len(q.heads & q.syms) / 5,
            float(h in q.heads),
            float(not q.params),
            float("∀" in line(goal[0])),
            float("λ" in line(goal[0])),
        ]
    )
    # Vote agreement, not worker scores, travels into the dispatch network.
    voters = ("shape", "linear", "loop", "dual", "router")
    first = [order[k][0] for k in voters if order[k]]
    freq = Counter(a[1] for a in first)
    f.extend([max(freq.values(), default=0) / 5, len(order["shape"]) / 26, len(context(order, "derive")) / 4])
    for k in voters:
        top = order[k][:4]
        f.extend(
            [
                sum(a[0] == "apply" for a in top) / 4,
                len(set(top) & set(order["loop"][:4])) / 4,
                float(bool(top) and top[0] == order["loop"][0]),
            ]
        )
    return np.asarray(f, np.float32)


def observe(lane, result):
    return [lane, result["open"], result["checks"], result["beats"]]


def tokens(x, history):
    n = len(LANES)
    flags = np.zeros((n, 4), np.float32)
    for lane, opened, checks, beats in history:
        require(lane in LANES and all(type(a) is int for a in (opened, checks, beats)))
        require(0 <= opened <= checks <= (12 if lane == "loop" else 1) and 0 <= beats < 10**12)
        i = LANES.index(lane)
        require(flags[i, 0] == 0)
        flags[i] = [1, opened / max(1, checks), min(beats / 1000000, 3), checks / 12]
    return np.column_stack((np.eye(n, dtype=np.float32), flags, np.broadcast_to(x, (n, len(x)))))


def portable(m, x, dual):
    anchor = dense(m, x, "encode")

    def step(x):
        h = norm(x)
        q, k, v = np.split(dense(m, h, "qkv"), 3, axis=-1)
        r = h + dense(m, softmax((q @ k.T) * np.float32(0.25)) @ v, "mix")
        return norm(r + dense(m, np.tanh(dense(m, r, "expand")), "shrink"))

    y = z = np.zeros_like(anchor)
    for _ in range(DEPTH // 3):
        if dual:
            for _ in range(2):
                z = step(anchor + y + z)
            y = step(y + z)
        else:
            for _ in range(3):
                y = step(anchor + y)
    return dense(m, y, "score")[:, 0]


class Scheduler:
    def __init__(self, root):
        self.agent = Adviser(root, "mesh")
        self.config = read(root / "scheduler.json")
        require(self.config["archive"] == digest(root / "scheduler.npz"))
        require(self.config["base"] == digest(root / "portable.json"))
        require(self.config["lanes"] == list(LANES))
        with np.load(root / "scheduler.npz", allow_pickle=False) as z:
            self.weights = {
                k: {a.split("/", 1)[1]: z[a] for a in z.files if a.startswith(k + "/")} for k in KINDS
            }
        self.features = lru_cache(maxsize=256)(self._features)

    def _features(self, origin, key):
        import json

        order = self.agent.order(origin, key)
        return features(json.loads(key), order), order

    def dispatch(self, origin, goal, policy, history):
        require(len(history) < len(LANES) and (origin == "custom" or origin in self.agent.index.scopes))
        key = line(goal)
        require(len(key.encode()) <= 60000)
        x, order = self.features(None if origin == "custom" else origin, key)
        a = tokens(x, history)
        tried = {r[0] for r in history}
        if policy == "static":
            lane = next(l for l in self.config["greedy"] if l not in tried)
        else:
            require(policy in KINDS)
            s = portable(self.weights[policy], a, policy == "dual")
            require(np.isfinite(s).all())
            lane = max((l for l in LANES if l not in tried), key=lambda l: s[LANES.index(l)])
        hints = context(order, lane) if lane in GUIDED else []
        return {"route": lane, "context": [list(v) for v in hints]}
