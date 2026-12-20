"""Build an unrestricted SQLite catalog and materialize the global slot matches."""
from __future__ import annotations

from array import array
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

from catalog import PIN

ARMS = ("ldt", "scaffold")
METHODS = ("symbolic", *ARMS)


def symbolic_scores(arity, *, prefer_result=True):
    """Rank by agreement count, then result agreement (slot zero), then name."""
    if not 1 <= arity <= 8:
        raise ValueError("unsupported theorem arity")
    return [2 * mask.bit_count() + int(prefer_result and (mask & 1))
            for mask in range(1 << (arity + 1))]


def ordered(names, masks, scores, reverse=False):
    indices = range(len(names)-1, -1, -1) if reverse else range(len(names))
    return sorted(indices, key=lambda i: (-scores[masks[i]], names[i]))


def symbolic_lookup(db, query, *, exclude_self=None, prefer_result=True):
    """Yield all compatible names in priority order. Lean decides applicability."""
    n = len(query["args"])
    scores = symbolic_scores(n, prefer_result=prefer_result)
    rows = db.execute(SELECT, (query["universes"], n))
    ranked = [(scores[agreement(query, json.loads(template))], name)
              for name, _, template in rows if name != exclude_self]
    for _, name in sorted(ranked, key=lambda item: (-item[0], item[1])):
        yield name


def digest_order(names, order):
    return hashlib.sha256(encode([names[k] for k in order]).encode()).hexdigest()


FAMILIES = {"Mathlib.Data.List": "train", "Mathlib.Data.Set": "train", "Mathlib.Order": "train",
            "Mathlib.Data.Finset": "dev", "Mathlib.Data.Multiset": "dev", "Mathlib.Data.Fintype": "dev"}
DDL = """
CREATE TABLE modules(name TEXT PRIMARY KEY, theorems INTEGER) WITHOUT ROWID;
CREATE TABLE cards(u INTEGER, arity INTEGER, name TEXT, module TEXT, template TEXT,
                   PRIMARY KEY(u,arity,name)) WITHOUT ROWID;
CREATE TRIGGER same_type BEFORE UPDATE ON cards WHEN OLD.template != NEW.template
BEGIN SELECT RAISE(ABORT,'inconsistent duplicate telescope'); END;
CREATE TABLE sites(id INTEGER PRIMARY KEY, u INTEGER, arity INTEGER, query TEXT, exclude_self TEXT,
                   split TEXT, masks BLOB, candidates INTEGER, modules INTEGER);
CREATE TABLE meta(pin TEXT, content_id TEXT);
"""
# Neither query requires a candidate module, namespace or originating family.
SELECT = "SELECT name,module,template FROM cards WHERE u=? AND arity=? ORDER BY name"
NAMES = "SELECT name FROM cards WHERE u=? AND arity=? AND name!=? ORDER BY name"


def encode(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def read(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def instantiate(slot, args):
    """Instantiate a shallow telescope expression, including an applied bound variable."""
    head, *tail = slot
    if head.startswith("@"):
        prefix = args[int(head[1:])]
    else:
        prefix = [head]
    return prefix + [args[int(t[1:])][0] if t.startswith("@") else t for t in tail]


def agreement(query, slots):
    if len(slots) != len(query["facts"]):
        raise ValueError("wrong arity")
    mask = 0
    for i, (slot, observed) in enumerate(zip(slots, query["facts"])):
        if instantiate(slot, query["args"]) == observed:
            mask |= 1 << i
    return mask


def build_catalog(db, path):
    db.executescript(DDL)
    content = hashlib.sha256()
    for part in sorted(path.glob("part-*.jsonl.gz")):
        with gzip.open(part, "rt", encoding="utf8") as f, db:
            for line in f:
                content.update(line.encode())
                name, count, rows = json.loads(line)
                db.execute("INSERT INTO modules VALUES (?,?)", (name, count))
                # Lean can generate the same named equation in multiple modules.
                db.executemany("INSERT INTO cards VALUES (?,?,?,?,?) ON CONFLICT(u,arity,name) "
                               "DO UPDATE SET template=excluded.template",
                               ((u, len(s)-1, n, name, encode(s)) for n, u, s in rows))
    total, public = db.execute("SELECT count(*),sum(theorems) FROM modules").fetchone()
    if total != 8624:
        raise ValueError("expected all 8624 modules")
    db.execute("INSERT INTO meta VALUES (?,?)", (PIN, content.hexdigest()))
    return dict(modules=total, public=public, indexed=db.execute("SELECT count(*) FROM cards").fetchone()[0],
                catalog_sha256=content.hexdigest())


def vector(db, idx):
    u, arity, caller, blob, size = db.execute(
        "SELECT u,arity,exclude_self,masks,candidates FROM sites WHERE id=?", (idx,)).fetchone()
    names = [r[0] for r in db.execute(NAMES, (u, arity, caller))]
    masks = array("H")
    masks.frombytes(blob)
    if sys.byteorder == "big":
        masks.byteswap()
    if len(names) != len(masks) or len(names) != size or not names:
        raise ValueError("incomplete global candidate vector")
    return arity, names, masks


def build_sites(db, sites):
    seen = set()
    for idx, site in enumerate(sites):
        if site["caller"] in seen:
            raise ValueError("duplicate proof")
        seen.add(site["caller"])
        q = {k: site[k] for k in ("facts", "args", "universes")}
        arity = len(q["args"])
        if arity + 1 != len(q["facts"]) or not 1 <= arity <= 8:
            raise ValueError("invalid query")
        split = FAMILIES[site["source"].rsplit(".", 1)[0]]
        # The source name is used solely to exclude the calling theorem itself.
        masks, modules = array("H"), set()
        for name, module, template in db.execute(SELECT, (q["universes"], arity)):
            if name == site["caller"]:
                continue
            masks.append(agreement(q, json.loads(template)))
            modules.add(module)
        if sys.byteorder == "big":
            masks.byteswap()
        db.execute("INSERT INTO sites VALUES (?,?,?,?,?,?,?,?,?)",
                   (idx, q["universes"], arity, encode(q), site["caller"], split,
                    masks.tobytes(), len(masks), len(modules)))
    db.commit()


def build(root):
    output = root/"global.sqlite"
    if output.exists():
        raise FileExistsError(output)
    db = sqlite3.connect(output)
    try:
        result = build_catalog(db, root/"catalog")
        build_sites(db, read(root/"sites.jsonl"))
        for row in db.execute("""SELECT split,count(*),sum(candidates),min(candidates),max(candidates),
                                 min(modules),max(modules) FROM sites GROUP BY split"""):
            result[row[0]] = dict(zip(("n", "pairs", "min", "max", "min_modules", "max_modules"), row[1:]))
        if result["train"]["n"] != 117 or result["dev"]["n"] != 147:
            raise ValueError("wrong cohort")
        (root/"index.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
        print(result)
    finally:
        db.close()


if __name__ == "__main__":
    import argparse
    from itertools import islice

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--query", type=Path, help="rank a signature query using an existing index")
    parser.add_argument("--limit", type=int, default=10, help="names to display after ranking")
    args = parser.parse_args()
    if args.query is None:
        build(args.root)
    else:
        if args.limit < 1:
            parser.error("limit must be positive")
        query = json.loads(args.query.read_text(encoding="utf8"))
        uri = (args.root/"global.sqlite").resolve().as_uri() + "?mode=ro"
        db = sqlite3.connect(uri, uri=True)
        try:
            names = symbolic_lookup(db, query, exclude_self=query.get("caller"))
            print(encode({"candidates": list(islice(names, args.limit))}))
        finally:
            db.close()
