"""Typed library snapshots, indexed candidate expansion and the Lean boundary."""
from __future__ import annotations

import json
import os
import random
import sqlite3
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCHEMA = """
CREATE TABLE roots(root INTEGER PRIMARY KEY, split TEXT CHECK(split IN ('train','dev')),
                   query TEXT NOT NULL);
CREATE TABLE cards(scope INTEGER, rev INTEGER, id INTEGER, head TEXT, body TEXT NOT NULL,
                   need INTEGER, need_rev INTEGER, PRIMARY KEY(scope,rev,id));
CREATE INDEX by_conclusion ON cards(scope,rev,head,id);
"""
# A missing dependency cannot form a packet. A stale explicit reference can
# be retrieved for auditing, but must fail the independent Lean check.
LOOKUP = """
SELECT t.body, t.need, b.body
FROM cards AS t JOIN cards AS b
  ON b.scope=t.scope AND b.rev=t.need_rev AND b.id=t.need
WHERE t.scope=? AND t.rev=? AND t.head=?
"""
PREFILTER = """
AND b.rev=t.rev
AND json_extract(t.body,'$.left') IN (SELECT value FROM json_each(?4))
AND json_extract(b.body,'$.left') IN (SELECT value FROM json_each(?4))
AND json_extract(b.body,'$.right') IN (SELECT value FROM json_each(?4))
"""


def encode(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def edge(a, b, strict):
    return dict(src=a, dst=b, strict=strict)


def compose(left, right):
    return edge(left["src"], right["dst"], left["strict"] or right["strict"])


def generate(root):
    """Random order, fresh names and no teacher fields in the source database."""
    rng = random.Random(300000 + root)
    start, end, *mid = rng.sample(range(100), 14)
    ids = rng.sample(range(100, 1000), 12)
    strict = rng.choice([True, False])
    good = None if rng.random() < 0.2 else rng.randrange(5)
    # Hide answerability in the fact count. Every query carries 13 facts.
    double_gap = rng.choice([i for i in range(5) if i != good]) if good is not None else None
    query = dict(scope=root, rev=2, goal=edge(start, end, strict),
                 facts=[], window=512, reserve=64)
    cards = []
    for i in range(6):
        z, u = mid[2*i:2*i+2]
        bits = rng.randrange(1, 8) if strict else 0
        a = edge(start, z, bool(bits & 1))
        b = edge(z, u, bool(bits & 2))
        c = edge(u, end, bool(bits & 4))
        rev = 1 if i == 5 else 2
        bridge = dict(scope=root, rev=rev, key=ids[2*i], left=b, right=c, head=compose(b, c))
        top = dict(scope=root, rev=2, key=ids[2*i+1], left=a, right=bridge["head"],
                   head=query["goal"], needs=bridge["key"], needRev=rev)
        cards.extend([bridge, top])
        active = [a, b, c]
        if i != good and i != 5:
            active.pop(rng.randrange(3))
        if i == double_gap:
            active.pop(rng.randrange(2))
        query["facts"].extend(active)
    rng.shuffle(cards)
    rng.shuffle(query["facts"])
    return dict(root=root, split="train" if root < 192 else "dev", query=query, cards=cards)


def populate(db, sources):
    """A source is one independent scope, including all revisions of its cards."""
    db.executescript(SCHEMA)
    with db:
        for src in sources:
            root, q = src["root"], src["query"]
            if type(root) is not int or q["scope"] != root:
                raise ValueError("query outside root scope")
            db.execute("INSERT INTO roots VALUES(?,?,?)", (root, src["split"], encode(q)))
            for c in src["cards"]:
                if c["scope"] != root:
                    raise ValueError("cross-root declaration")
                db.execute("INSERT INTO cards VALUES(?,?,?,?,?,?,?)",
                           (root, c["rev"], c["key"], encode(c["head"]), encode(c),
                            c.get("needs"), c.get("needRev")))


def lookup(db, query, *, prefilter=False):
    params = (query["scope"], query["rev"], encode(query["goal"]))
    sql = LOOKUP
    if prefilter:
        sql += PREFILTER
        params += (encode(query["facts"]),)
    rows = db.execute(sql + " ORDER BY t.id", params)
    return dict(query=query, packets=[
        dict(top=json.loads(top), needs=need, bridge=json.loads(bridge))
        for top, need, bridge in rows])


def lean_check(requests, mode="admit"):
    """Only data crosses stdin. Never synthesize Lean source from the database."""
    if mode not in ("admit", "teach"):
        raise ValueError(mode)
    lean = os.environ.get("LEAN", "lean")
    version = subprocess.check_output([lean, "--version"], text=True, timeout=30)
    if "version 4.19.0," not in version:
        raise RuntimeError("use Lean 4.19.0")
    run = subprocess.run([lean, "--run", str(HERE / "Guard.lean"), mode],
                         input="".join(encode(r) + "\n" for r in requests),
                         text=True, encoding="utf-8", capture_output=True, timeout=120)
    if run.returncode:
        raise RuntimeError((run.stderr or run.stdout)[-1500:])
    results = [json.loads(line) for line in run.stdout.splitlines()]
    for req, checks in zip(requests, results, strict=True):
        for p, check in zip(req["packets"], checks, strict=True):
            if (check["key"] != p["top"]["key"] or type(check["admit"]) is not bool
                    or (mode == "teach") != ("closes" in check)):
                raise ValueError("inconsistent verifier output")
            if check["admit"]:
                if len(check["context"].encode("utf-8")) != check["bytes"]:
                    raise ValueError("rendering changed in transit")
            elif check["context"] or check.get("closes"):
                raise ValueError("inadmissible packet escaped")
    return results


def eligible(req, checks):
    return [p for p, c in zip(req["packets"], checks, strict=True) if c["admit"]]


def leaves(packet):
    return [packet["top"]["left"], packet["bridge"]["left"], packet["bridge"]["right"]]


def symbolic(q, packets, method):
    """Index first, direct match, or full closure. Stable ties use the card key."""
    for p in sorted(packets, key=lambda p: p["top"]["key"]):
        required = {"indexed": [], "direct": leaves(p)[:1], "closure": leaves(p)}[method]
        if all(e in q["facts"] for e in required):
            return p["top"]["key"]
    return None
