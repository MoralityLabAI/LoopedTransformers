"""Rank every eligible name from the pinned catalog, then plan exact Lean replay."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import numpy as np

from cohort import COUNT, HERE, PINS, digest, public
from index import SELECT, PIN, encode, read, instantiate, symbolic_scores

METHODS = ("count", "result", "ldt", "scaffold")
CATALOG = "e06b19d5c39900a6f10a4ef2575b8b973bd211be8b3a5fe617e4998a3ee25a79"


def database(base):
    db = sqlite3.connect((base/"global.sqlite").resolve().as_uri()+"?mode=ro", uri=True)
    db.execute("PRAGMA cache_size=-120000")
    if db.execute("SELECT pin,content_id FROM meta").fetchall() != [(PIN, CATALOG)]:
        raise ValueError("wrong catalog")
    return db


def tables(base):
    for name, pin in PINS.items():
        if digest(base/name) != pin:
            raise ValueError("changed reference file " + name)
    old = json.loads((base/"scores.json").read_text())
    result = {}
    for n in range(1, 9):
        rows = [symbolic_scores(n, prefer_result=False), symbolic_scores(n),
                old["ldt"][str(n)], old["scaffold"][str(n)]]
        result[n] = np.asarray(rows, dtype=np.float64)
    return result


class Bucket:
    """Intern repeated templates per slot. Slot equality is identical to index.agreement."""
    def __init__(self, db, u, n):
        self.names, self.modules = [], []
        self.terms = [{} for _ in range(n+1)]
        ids = []
        for name, module, template in db.execute(SELECT, (u, n)):
            self.names.append(name)
            self.modules.append(module)
            slots = json.loads(template)
            if len(slots) != n+1:
                raise ValueError("bad telescope")
            ids.append([d.setdefault(tuple(slot), len(d)) for d, slot in zip(self.terms, slots)])
        self.ids = np.asarray(ids, dtype=np.int32).T
        self.lookup = {name: i for i, name in enumerate(self.names)}

    def masks(self, q):
        result = np.zeros(len(self.names), dtype=np.uint16)
        for i, d in enumerate(self.terms):
            choices = np.fromiter((instantiate(t, q["args"]) == q["facts"][i] for t in d),
                                  dtype=np.uint16, count=len(d))
            result |= choices[self.ids[i]] << i
        return result

    def orders(self, q, caller, scores):
        masks = self.masks(q)
        ids = np.arange(len(masks), dtype="<i4")
        ids = ids[ids != self.lookup.get(caller, -1)]
        # SQLite returned ascending names. Stable sort retains that final tie-break.
        return [ids[np.argsort(-row[masks[ids]], kind="stable")] for row in scores]


def fingerprint(order):
    return hashlib.sha256(order.astype("<i4", copy=False).tobytes()).hexdigest()


def search(base, out):
    if digest(out/"sites.jsonl") != (HERE/"sites.sha256").read_text().strip():
        raise ValueError("proof sites changed")
    sites = list(read(out/"sites.jsonl"))
    if len(sites) != COUNT:
        raise ValueError("missing sites")
    scores = tables(base)
    db = database(base)
    groups = defaultdict(list)
    for i, s in enumerate(sites):
        groups[s["universes"], len(s["args"])].append(i)
    needed, plans, receipts = set(), {}, {}
    for (u, n), indices in sorted(groups.items()):
        bucket = Bucket(db, u, n)
        for i in indices:
            s = sites[i]
            orders = bucket.orders(public(s), s["caller"], scores[n])
            receipts[i] = dict(caller=s["caller"], size=len(orders[0]),
                               hashes=[fingerprint(o) for o in orders])
            # The label is consulted only after the complete orders are fixed.
            goal = bucket.lookup[s["label"]]
            prefixes = []
            for order in orders:
                stop = int(np.flatnonzero(order == goal).item())+1
                prefix = order[:stop]
                prefixes.append([bucket.names[k] for k in prefix])
                needed.update(bucket.modules[k] for k in prefix)
            plans[i] = dict(caller=s["caller"], source=s["source"], position=s["position"],
                            orders=prefixes)
    db.close()
    for name, contents in (("orders", receipts), ("plan", plans)):
        with (out/f"{name}.jsonl").open("w", encoding="utf8", newline="\n") as f:
            for i in range(COUNT):
                f.write(encode(contents[i])+"\n")
    (out/"required.txt").write_text("\n".join(sorted(needed))+"\n", encoding="utf8")
    print(len(needed), "modules needed for replay", sum(r["size"] for r in receipts.values()), "pairs")


if __name__ == "__main__":
    search(*map(Path, sys.argv[1:]))
