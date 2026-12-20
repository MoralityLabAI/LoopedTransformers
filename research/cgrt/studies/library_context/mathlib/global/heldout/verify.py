"""Audit every held-out search order, replay trace and packet, then score by caller."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean
import sys

from cohort import COUNT, HERE, digest, public, select
from search import METHODS, Bucket, database, fingerprint, tables
from index import encode, read
from audit import check_packet, keyed


def check_prefix(names, order, commitment, plan, label):
    if fingerprint(order) != commitment:
        raise ValueError("complete candidate order changed")
    if not plan or plan[-1] != label or plan != [names[k] for k in order[:len(plan)]]:
        raise ValueError("verification omitted or reordered a candidate")


def check(base, out):
    sites = list(read(out/"sites.jsonl"))
    modules = (HERE/"modules.txt").read_text().splitlines()
    if digest(out/"sites.jsonl") != (HERE/"sites.sha256").read_text().strip():
        raise ValueError("cohort hash mismatch")
    if sites != select(read(out/"pool.jsonl"), list(read(base/"sites.jsonl")), modules):
        raise ValueError("sampling differs from original cohort")
    plans = keyed(out/"plan.jsonl", "caller")
    receipts = keyed(out/"orders.jsonl", "caller")
    answers = keyed(out/"replay.jsonl", "caller")
    if not (plans.keys() == answers.keys() == receipts.keys() == {s["caller"] for s in sites}):
        raise ValueError("incomplete cohort")
    scores, db = tables(base), database(base)
    groups = defaultdict(list)
    for s in sites:
        groups[s["universes"], len(s["args"])].append(s)
    rows = []
    for (u, n), group in sorted(groups.items()):
        bucket = Bucket(db, u, n)
        for s in group:
            caller = s["caller"]
            commitment, plan = receipts[caller], plans[caller]
            if plan["source"] != s["source"] or plan["position"] != s["position"]:
                raise ValueError("wrong source site")
            orders = bucket.orders(public(s), caller, scores[n])
            results = answers[caller]["results"]
            if sorted(t["arm"] for t in results) != list(range(len(METHODS))):
                raise ValueError("missing or duplicate method")
            if (len(orders[0]) != commitment["size"] or len(plan["orders"]) != len(METHODS)
                    or len(commitment["hashes"]) != len(METHODS)):
                raise ValueError("changed search space")
            row = dict(caller=caller, source=s["source"], candidates=len(orders[0]))
            for j, m in enumerate(METHODS):
                prefix = plan["orders"][j]
                check_prefix(bucket.names, orders[j], commitment["hashes"][j], prefix, s["label"])
                r = next(t for t in results if t["arm"] == j)
                check_packet(db, s, bucket.names, orders[j][:len(prefix)], r)
                row[m] = r["checks"]
                row[m+"_original"] = len(prefix)
                row[m+"_ns"] = r["check_ns"]
            rows.append(row)
    db.close()
    if len(rows) != COUNT:
        raise ValueError("case count mismatch")
    return sorted(rows, key=lambda r: r["caller"])


def stats(rows, m):
    v = [r[m] for r in rows]
    return dict(n=len(v), first=v.count(1), top3=sum(x <= 3 for x in v), checks=sum(v),
                worst=max(v), mrr=mean(1/x for x in v),
                original_first=sum(r[m+"_original"] == 1 for r in rows),
                alternate=sum(r[m+"_original"] > r[m] for r in rows),
                kernel_ms=sum(r[m+"_ns"] for r in rows)/1e6)


def score(rows, out):
    fields = ["caller", "source", "candidates", *METHODS, *(m+"_original" for m in METHODS)]
    with (out/"ranks.tsv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore", delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    report = dict(pairs=sum(r["candidates"] for r in rows), modules=len({r["source"] for r in rows}),
                  methods={m: stats(rows, m) for m in METHODS}, paired={})
    for m in METHODS:
        if m == "result":
            continue
        cases = [dict(case_id=r["caller"], root_id=r["source"], candidate_correct=int(r["result"] == 1),
                      control_correct=int(r[m] == 1)) for r in rows]
        with (out/f"{m}.jsonl").open("w", encoding="utf8", newline="\n") as f:
            for c in cases:
                f.write(encode(c)+"\n")
        deltas = [r[m]-r["result"] for r in rows]
        report["paired"][m] = dict(first_wins=sum(r["result"] == 1 < r[m] for r in rows),
            first_losses=sum(r[m] == 1 < r["result"] for r in rows),
            fewer=sum(d > 0 for d in deltas), more=sum(d < 0 for d in deltas),
            checks_saved=sum(deltas), largest_saving=max(deltas),
            net_without_largest=sum(deltas)-max(deltas))
    (out/"results.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    return report


if __name__ == "__main__":
    base, out = map(Path, sys.argv[1:])
    print(json.dumps(score(check(base, out), out), indent=2))
