"""Offline Mathlib application retrieval with a separate kernel judgment stream."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3
import statistics
import sys
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from library import encode
from pipeline import write, write_rows

PIN = "56a005855ea17e0b0958f73ec801ae140b0a1679"
FAMILIES = {"Mathlib.Data.List": "train", "Mathlib.Data.Set": "train", "Mathlib.Order": "train",
            "Mathlib.Data.Finset": "dev", "Mathlib.Data.Multiset": "dev", "Mathlib.Data.Fintype": "dev"}
ARMS = ("ldt", "scaffold")
METHODS = ("exact", "signature", *ARMS)
SCHEMA = """
CREATE TABLE sites(caller TEXT PRIMARY KEY, source TEXT, scope TEXT, u INTEGER, arity INTEGER,
                   facts TEXT, position INTEGER, split TEXT);
CREATE TABLE catalog(scope TEXT, u INTEGER, arity INTEGER, name TEXT,
                     PRIMARY KEY(scope,u,arity,name)) WITHOUT ROWID;
CREATE TABLE slots(caller TEXT, name TEXT, required TEXT, bytes INTEGER,
                   PRIMARY KEY(caller,name)) WITHOUT ROWID;
CREATE TABLE metadata(revision TEXT, receipts_sha256 TEXT);
"""
LOOKUP = """
SELECT d.name,s.required,s.bytes FROM sites q
JOIN catalog d ON d.scope=q.scope AND d.u=q.u AND d.arity=q.arity
JOIN slots s ON s.caller=q.caller AND s.name=d.name
WHERE q.caller=? ORDER BY d.name
"""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def populate(db, data):
    """Store query-conditioned obligations, never the original name or validity labels."""
    db.executescript(SCHEMA)
    allowed = set((HERE / "modules.txt").read_text().splitlines())
    judgments, buckets, witnesses = {}, {}, set()
    with db:
        db.execute("INSERT INTO metadata VALUES (?,?)", (PIN, digest(data)))
        for r in read_rows(data):
            q = r["query"]
            source, scope, caller = q["module"], q["scope"], q["caller"]
            family = source.rsplit(".", 1)[0]
            if (source not in allowed or scope not in allowed or source == scope
                    or family != scope.rsplit(".", 1)[0]):
                raise ValueError("unexpected module scope")
            arity = len(q["facts"]) - 1
            bucket = (scope, q["universes"], arity)
            names = sorted(c["name"] for c in r["candidates"])
            if not (1 <= arity <= 8 and 2 <= len(names) <= 32 and len(set(names)) == len(names)):
                raise ValueError("invalid bucket")
            if buckets.setdefault(bucket, names) != names:
                raise ValueError("inconsistent declaration set within scope")
            db.execute("INSERT INTO sites VALUES(?,?,?,?,?,?,?,?)",
                       (caller, source, *bucket, encode(q["facts"]), q["position"], FAMILIES[family]))
            gold = {}
            for c in r["candidates"]:
                if (type(c["valid"]) is not bool or len(c["requires"]) != arity + 1
                        or not 0 < c["bytes"] <= 3584):
                    raise ValueError("invalid candidate")
                db.execute("INSERT OR IGNORE INTO catalog VALUES (?,?,?,?)", (*bucket, c["name"]))
                db.execute("INSERT INTO slots VALUES (?,?,?,?)",
                           (caller, c["name"], encode(c["requires"]), c["bytes"]))
                gold[c["name"]] = c["valid"]
            if not gold.get(r["witness"]) or r["witness"] in witnesses:
                raise ValueError("missing or repeated original theorem")
            witnesses.add(r["witness"])
            judgments[caller] = gold
    return judgments


def inputs(db, caller):
    """Rankers see slot equality and incidence. Names are tie breakers only."""
    row = db.execute("SELECT facts,scope,u,arity FROM sites WHERE caller=?", (caller,)).fetchone()
    if not row:
        raise KeyError(caller)
    facts, *bucket = row
    count = db.execute("SELECT COUNT(*) FROM catalog WHERE scope=? AND u=? AND arity=?",
                       bucket).fetchone()[0]
    goal = "application"
    query = dict(facts=list(enumerate(json.loads(facts))), goal=goal)
    packets = [dict(top=dict(key=name, head=goal), obligations=list(enumerate(json.loads(req))))
               for name, req, _ in db.execute(LOOKUP, (caller,))]
    if len(packets) != count or count == 0:
        raise ValueError("incomplete candidate set")
    return query, packets


def order(method, q, ps, model=None):
    if method == "exact":
        return sorted(p["top"]["key"] for p in ps)
    if method == "signature":
        def by_mismatch(p):
            return sum(t not in q["facts"] for t in p["obligations"]), p["top"]["key"]
        return [p["top"]["key"] for p in sorted(ps, key=by_mismatch)]
    from rankers import predict
    # All tasks have at least one answer. Take the complete order, without an abstention cutoff.
    _, scores = predict(model, method, q, ps)
    return [name for name, _ in scores]


def first_valid(names, gold):
    if len(names) != len(gold) or set(names) != gold.keys():
        raise ValueError("ranker changed the search space")
    return next(i for i, n in enumerate(names, 1) if gold[n])


def evaluate(db, models, gold):
    rows = []
    for caller, source, scope in db.execute(
            "SELECT caller,source,scope FROM sites WHERE split='dev' ORDER BY caller"):
        start = perf_counter_ns()
        q, ps = inputs(db, caller)
        row = dict(caller=caller, source=source, scope=scope, sql_ns=perf_counter_ns()-start,
                   orders={}, rank_ns={}, ranks={}, reverse_ranks={}, changed={})
        for m in METHODS:
            model = models.get(m)
            t = perf_counter_ns()
            names = order(m, q, ps, model)
            row["rank_ns"][m] = perf_counter_ns() - t
            rev = order(m, q, list(reversed(ps)), model)
            row["orders"][m] = names
            row["ranks"][m] = first_valid(names, gold[caller])
            row["reverse_ranks"][m] = first_valid(rev, gold[caller])
            row["changed"][m] = names[0] != rev[0]
        rows.append(row)
    return rows


def paired(out, rows, arm):
    cases, groups = [], defaultdict(list)
    for r in rows:
        hit = int(r["ranks"][arm] == 1)
        base = int(r["ranks"]["signature"] == 1)
        cases.append(dict(case_id=r["caller"], root_id=r["scope"], candidate_correct=hit,
                          control_correct=base))
        groups[r["scope"]].append((hit-base, hit-int(r["reverse_ranks"][arm] == 1)))
    pilot = []
    for key, group in sorted(groups.items()):
        delta, sham = zip(*group)
        pilot.append(dict(unit_id=key, paired_effect=f"{sum(delta)}/{len(group)}",
                          sham_effects=[f"{sum(sham)}/{len(group)}"]))
    spec = json.loads((HERE / f"{arm}.json").read_text())
    write_rows(out / f"{arm}.jsonl", cases)
    write(out / f"{arm}.pilot.json", dict(
        schema_version=1, experiment_id=spec["experiment_id"], independent_unit="candidate module",
        alpha=spec["alpha"], scientific_min_effect=spec["minimum_effect"], target_effect="0.10",
        measurement_resolution=f"1/{len(rows)}", sham_quantile="0.95", sham_confidence="0.95",
        planned_comparisons=2, confirm_units_planned=256, pilot_from_development_only=True,
        heldout_sealed=False, units_independent=False, pilot=pilot))


def metrics(rows):
    result = {}
    for m in METHODS:
        ranks = [r["ranks"][m] for r in rows]
        result[m] = dict(top1=ranks.count(1), top3=sum(k <= 3 for k in ranks),
                         mrr=statistics.mean(1/k for k in ranks), checks=sum(ranks),
                         changes=sum(r["changed"][m] for r in rows),
                         median_rank_us=statistics.median(r["rank_ns"][m] for r in rows)/1000)
    return result


def train(data, out):
    import torch
    from rankers import fit, new_model
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    db = sqlite3.connect(out / "mathlib.sqlite")
    gold = populate(db, data)
    training = []
    for (caller,) in db.execute("SELECT caller FROM sites WHERE split='train' ORDER BY caller"):
        q, ps = inputs(db, caller)
        training.append((q, ps, [gold[caller][p["top"]["key"]] for p in ps]))
    if not training or len(gold) == len(training):
        raise ValueError("need both training and development families")
    models, losses = {}, {}
    for arm in ARMS:
        model, losses[arm] = fit(arm, training)
        path = out / f"{arm}.pt"
        torch.save(model.state_dict(), path)
        models[arm] = new_model(arm)
        models[arm].load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        models[arm].eval()
        print(arm, "last train loss", losses[arm][-1], flush=True)
    rows = evaluate(db, models, gold)
    write_rows(out / "dev.jsonl", rows)
    write_rows(out / "orders.jsonl", (dict(caller=r["caller"], orders=[r["orders"][m] for m in METHODS])
                                      for r in rows))
    for arm in ARMS:
        paired(out, rows, arm)
    families = sorted({r["scope"].rsplit(".", 1)[0] for r in rows})
    report = dict(revision=PIN, torch=torch.__version__, receipts_sha256=digest(data),
                  modules_sha256=digest(HERE / "modules.txt"), train=len(training), dev=len(rows),
                  clusters=len(set(r["scope"] for r in rows)), metrics=metrics(rows),
                  candidates=sum(len(g) for g in gold.values()),
                  dev_candidates=sum(len(gold[r["caller"]]) for r in rows),
                  sql_median_us=statistics.median(r["sql_ns"] for r in rows)/1000,
                  by_family={f: metrics([r for r in rows if r["scope"].startswith(f+".")])
                             for f in families})
    db.close()
    write(out / "loss.json", losses)
    write(out / "summary.json", report)
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    train(args.data, args.output)
