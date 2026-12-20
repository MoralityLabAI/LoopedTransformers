"""Exact forward saturation with a certificate of closure, or a resource-limited unknown."""

import argparse
import json
from pathlib import Path

from .algebra import lean_query, query
from .emit import HEAD, TAIL, theorem, word
from .graph import Task, branches, fits, join, minimal, source


def term(i, w):
    return f"({word(w)},{i})"


def rejection(t, basis, index=0):
    if type(index) is not int or index < 0:
        raise ValueError("Expected theorem index")
    facts = "[" + ",".join(f"({term(x, u)},{term(y, v)})" for x, u, y, v in t.facts) + "]"
    inv = "[" + ",".join(term(i, w) for i, w in basis) + "]"
    a = term(t.src, t.start)
    b = term(t.dst, t.end)
    return (
        f"theorem negative{index} : ¬ Valid (Block.facts {facts}) {a} {b} :=\n"
        f"  Block.reject _ {inv} _ _ (by decide)\n#print axioms negative{index}\n"
    )


def exhaust(task, limit=256, index=0):
    t = Task.read(task)
    if type(limit) is not int or not 0 <= limit <= 4096:
        raise ValueError("Invalid expansion limit")
    todo = [source(t)]
    goal = source(t.dual())
    for i, node in enumerate(todo):
        if fits(node, goal):
            path = join(node, goal)
            return {"status": "proved", "path": path, "expanded": i, "body": theorem(t, path, index)}
        if i >= limit or len(node.word) > 128:
            return {"status": "unknown", "expanded": i, "body": None}
        raw = list(branches(t, node))
        todo.extend(raw[j] for j in minimal(raw, todo))
    basis = [(node.x, node.word) for node in todo]
    return {
        "status": "refuted",
        "expanded": len(todo),
        "invariant": basis,
        "body": rejection(t, basis, index),
    }


def document(body):
    return HEAD.replace("import LeanOrder", "import LeanExhaust") + body + TAIL if body else None


def solve(request, limit=256):
    if not isinstance(request, list) or len(request) not in (3, 6):
        raise ValueError("Expected a signed query or a conditional inequality")
    if len(request) == 3:
        return {**query(*request), "lean": HEAD + lean_query(*request) + TAIL}
    answer = exhaust(request, limit)
    body = answer.pop("body")
    return {**answer, "lean": document(body)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("request", help="JSON [n,left,right] or [n,x,word,y,word,[[x,u,y,v],...]]")
    p.add_argument("--limit", type=int, default=256)
    p.add_argument("--proof", type=Path)
    args = p.parse_args()
    answer = solve(json.loads(args.request), args.limit)
    proof = answer.pop("lean")
    print(json.dumps(answer))
    if proof and args.proof:
        with args.proof.open("xb") as h:
            h.write(proof.encode())
    elif proof:
        print(proof)
