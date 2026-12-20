"""Signed-word decision, short counterexamples and Lean instantiations.

Levels increase from fine to coarse. Scripts read from right to left. Use a
positive integer for closure, a negative integer for interior and zero for complement.
"""

import argparse
import json
from pathlib import Path


def validate(n, *words):
    if type(n) is not int or n <= 0:
        raise ValueError("Use a positive number of topologies")
    for w in words:
        if not isinstance(w, (list, tuple)) or any(type(x) is not int or abs(x) > n for x in w):
            raise ValueError("Invalid word or level")


def minimum(n):
    validate(n)
    return 3 * n * n + 2 * n + 2


def normal(script):
    flip = False
    ops = []
    for x in reversed(script):
        if x == 0:
            flip = not flip
        else:
            ops.append(-x if flip else x)
    return flip, tuple(reversed(ops))


def stairs(w):
    """Record the strongest unblocked closure at each change of interior threshold."""
    stop = 0
    records = [(1, 0)]
    for k in w:
        if k < 0:
            stop = max(stop, -k)
        elif k > records[-1][1]:
            if stop + 1 == records[-1][0]:
                records.pop()
            records.append((stop + 1, k))
    return tuple(records)


def profile(w):
    flip, ops = normal(w)
    return flip, max((0, *(-t for t in ops))), stairs(ops), stairs(reversed(ops))


def first_split(a, b):
    i = j = 0
    while True:
        if a[i][1] != b[j][1]:
            return max(a[i][0], b[j][0]), 1 + min(a[i][1], b[j][1])
        if i + 1 == len(a) and j + 1 == len(b):
            raise ValueError("Profiles coincide")
        if j + 1 == len(b) or i + 1 < len(a) and a[i + 1][0] < b[j + 1][0]:
            i += 1
        elif i + 1 == len(a) or b[j + 1][0] < a[i + 1][0]:
            j += 1
        else:
            i += 1
            j += 1


def evaluate(frame, w):
    """Direct set action from the reflexive rows, without moving complement."""
    s = frame["start"]
    for k in reversed(w):
        full = (1 << frame["size"]) - 1
        if k == 0:
            s ^= full
            continue
        adj = [1 << i for i in range(frame["size"])]
        for i, j, threshold in frame["edges"]:
            if abs(k) >= threshold:
                adj[i] |= 1 << j
        if k > 0:
            s = sum(1 << i for i, r in enumerate(adj) if r & s)
        else:
            s = sum(1 << i for i, r in enumerate(adj) if r & ~s == 0)
    return s


def identity(n, u, v):
    validate(n, u, v)
    a, b = profile(u), profile(v)
    if a == b:
        return {"equal": True, "profile": [a[0], a[1], *[list(map(list, steps)) for steps in a[2:]]]}
    if a[0] != b[0]:
        reason = "complement"
        size, start, edges = 1, 0, []
    elif a[1] != b[1]:
        reason = "interior peak"
        size, start, edges = 2, 1, [[0, 1, 1 + min(a[1], b[1])]]
    elif a[2][-1][1] != b[2][-1][1]:
        reason = "closure peak"
        size, start, edges = 2, 2, [[0, 1, 1 + min(a[2][-1][1], b[2][-1][1])]]
    elif a[3] != b[3]:
        reason = "right"
        i, j = first_split(a[3], b[3])
        size, start, edges = 2, 1, [[0, 1, i], [1, 0, j]]
    else:
        reason = "left"
        i, j = first_split(a[2], b[2])
        size, start, edges = 3, 4, [[0, 1, i], [0, 2, j]]
    frame = {"size": size, "start": start, "edges": edges}
    if any(not 1 <= k <= n for _, _, k in edges):
        raise ArithmeticError("Out-of-range counterexample edge")
    out = [evaluate(frame, w) for w in (u, v)]
    if out[0] == out[1]:
        raise ArithmeticError("Failed direct counterexample check")
    return {"equal": False, "difference": reason, "frame": frame, "outputs": out}


def fmt(w):
    return (
        "["
        + ", ".join("none" if x == 0 else f"some ({'true' if x > 0 else 'false'}, {abs(x)})" for x in w)
        + "]"
    )


def certificate(request, index=0):
    """Compile only validated integers into a fixed Lean theorem schema."""
    if type(index) is not int or index < 0 or not isinstance(request, list) or len(request) not in (1, 3):
        raise ValueError("Bad certificate request")
    n, *words = request
    validate(n, *words)
    name = f"answer{index}"
    if not words:
        claim = f"IsLeast (sizes {n}) {minimum(n)}"
        proof = f"minimum {n} (by decide)"
    else:
        x, y = map(fmt, words)
        if identity(n, *words)["equal"]:
            claim = f"∀ (X : Type) (D : Chain X) (s : Set X),\n    D.act s {x} = D.act s {y}"
            proof = "fun _ D s => D.certify s (by decide)"
        else:
            act = f"(Model.space {n}).act (Model.start {n})"
            claim = f"{act} {x} ≠\n    {act} {y}"
            h = "(by unfold Bounded; exact ⟨by decide,by decide⟩)"
            proof = f"refute {n} {h} {h} (by decide)"
    return f"theorem {name} : {claim} :=\n  {proof}\n#print axioms {name}\n"


def compile_requests(requests, prefix=None):
    if prefix is None:
        prefix = Path(__file__).with_name("LeanProfile.lean").read_text(encoding="utf8")
    header = "namespace Race.Replies\nset_option maxRecDepth 8192\nset_option maxHeartbeats 4000000\n"
    return (
        prefix.rstrip()
        + "\n\n"
        + header
        + "\n".join(certificate(q, i) for i, q in enumerate(requests))
        + "end Race.Replies\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("request", help="JSON [n] or [n, left, right]")
    p.add_argument("--proof", type=Path)
    args = p.parse_args()
    q = json.loads(args.request)
    text = certificate(q)
    print(json.dumps(minimum(*q) if len(q) == 1 else identity(*q)))
    print(text)
    if args.proof:
        with args.proof.open("xb") as f:
            f.write(compile_requests([q]).encode())
