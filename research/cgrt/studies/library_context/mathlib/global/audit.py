"""Check the complete ranking commitments, verification prefixes and returned contexts."""
from __future__ import annotations

from collections import defaultdict
import csv
import json
from pathlib import Path
import sqlite3
import statistics
import sys

from index import (ARMS, METHODS, PIN, digest_order, encode, instantiate, ordered, read, vector)


def keyed(path, key):
    rows = list(read(path))
    result = {r[key]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError("duplicate " + key)
    return result


def summary(rows, method):
    ranks = [r[method] for r in rows]
    original = [r[method+"_original"] for r in rows]
    return dict(n=len(rows), first=ranks.count(1), top3=sum(k <= 3 for k in ranks),
                checks=sum(ranks), worst=max(ranks), mrr=statistics.mean(1/k for k in ranks),
                original_first=original.count(1), original_checks=sum(original),
                earlier_alternatives=sum(k < j for k, j in zip(ranks, original)),
                tie_changes=sum(r[method+"_tie"] for r in rows),
                median_sort_us=statistics.median(r[method+"_sort"] for r in rows)/1000,
                median_kernel_us=statistics.median(r[method+"_kernel"] for r in rows)/1000)


def paired(root, rows, method):
    cases, clusters = [], defaultdict(list)
    for r in rows:
        hit, base = int(r[method] == 1), int(r["symbolic"] == 1)
        cases.append(dict(case_id=r["caller"], root_id=r["source"], candidate_correct=hit,
                          control_correct=base))
        clusters[r["source"]].append(hit-base)
    pilot = [dict(unit_id=k, paired_effect=f"{sum(v)}/{len(v)}", sham_effects=[0])
             for k, v in sorted(clusters.items())]
    (root/f"{method}.jsonl").write_text("".join(encode(c)+"\n" for c in cases), encoding="utf8")
    spec = json.loads(Path(__file__).with_name(method+".json").read_text())
    plan = dict(schema_version=1, experiment_id=spec["experiment_id"], independent_unit="caller module",
                alpha=spec["alpha"], scientific_min_effect=spec["minimum_effect"], target_effect="0.10",
                measurement_resolution=f"1/{len(rows)}", sham_quantile="0.95", sham_confidence="0.95",
                planned_comparisons=2, confirm_units_planned=256, pilot_from_development_only=True,
                heldout_sealed=False, units_independent=False, pilot=pilot)
    (root/f"{method}.pilot.json").write_text(encode(plan)+"\n", encoding="utf8")


def check_packet(db, site, names, order, result):
    k, packet = result["checks"], result["packet"]
    if not (0 < k <= len(order)) or packet["name"] != names[order[k-1]]:
        raise ValueError("winner disagrees with rank")
    q = {key: site[key] for key in ("args", "facts", "universes")}
    if packet["query"] != q or len(encode(packet).encode("utf8")) + 512 > 4096:
        raise ValueError("query or context bound mismatch")
    template = db.execute("SELECT template FROM cards WHERE u=? AND arity=? AND name=?",
                          (q["universes"], len(q["args"]), packet["name"])).fetchone()[0]
    if packet["requires"] != [instantiate(s, q["args"]) for s in json.loads(template)]:
        raise ValueError("catalog and kernel disagree about obligations")


def audit(root):
    sites = list(read(root/"sites.jsonl"))
    frozen = keyed(root/"frozen.jsonl", "idx")
    plans = keyed(root/"plan.jsonl", "caller")
    replay = keyed(root/"replay.jsonl", "caller")
    tables = json.loads((root/"scores.json").read_text())
    db = sqlite3.connect((root/"global.sqlite").resolve().as_uri()+"?mode=ro", uri=True)
    db.execute("PRAGMA cache_size=-100000")
    pin, digest = db.execute("SELECT pin,content_id FROM meta").fetchone()
    if pin != PIN or digest != json.loads((root/"index.json").read_text())["catalog_sha256"]:
        raise ValueError("catalog changed")
    ids = {i for i, in db.execute("SELECT id FROM sites WHERE split='dev'")}
    if (ids != frozen.keys() or len(ids) != 147 or plans.keys() != replay.keys()
            or plans.keys() != {sites[i]["caller"] for i in ids}):
        raise ValueError("incomplete cohort")
    rows = []
    result_tie_prefixes = 0
    for idx, r in sorted(frozen.items()):
        s = sites[idx]
        caller = s["caller"]
        record = plans[caller]
        arity, names, masks = vector(db, idx)
        if r["size"] != len(names) or caller in names:
            raise ValueError("changed search space or self retrieval")
        outputs = replay[caller]["results"]
        if sorted(o["arm"] for o in outputs) != [0, 1, 2]:
            raise ValueError("incomplete methods")
        row = dict(caller=caller, source=s["source"], candidates=len(names))
        for arm, method in enumerate(METHODS):
            scores = tables[method][str(arity)]
            order = ordered(names, masks, scores)
            rev = ordered(names, masks, scores, reverse=True)
            if (rev != order or r["sham"][method] != names[order[0]]
                    or digest_order(names, order) != r["digests"][method]):
                raise ValueError("model order or sham changed")
            prefix = record["orders"][arm]
            if prefix != [names[i] for i in order[:len(prefix)]] or prefix[-1] != s["label"]:
                raise ValueError("verification skipped a candidate")
            if method == "ldt":
                # Exploratory follow-up, evaluated after inspecting the fitted table.
                tie = [k.bit_count() + 0.5 * (k & 1) for k in range(2**(arity+1))]
                alt = ordered(names, masks, tie)
                result_tie_prefixes += prefix == [names[i] for i in alt[:len(prefix)]]
            result = next(o for o in outputs if o["arm"] == arm)
            check_packet(db, s, names, order[:len(prefix)], result)
            row[method] = result["checks"]
            row[method+"_original"] = len(prefix)
            row[method+"_tie"] = int(r["tie_change"][method])
            row[method+"_sort"] = r["ranking_ns"][method]
            row[method+"_kernel"] = result["check_ns"]
        rows.append(row)
    db.close()
    for m in ARMS:
        paired(root, rows, m)
    fields = ["caller", "source", "candidates", *METHODS, *(m+"_original" for m in METHODS)]
    with (root/"ranks.tsv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore", delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    families = sorted({r["source"].rsplit(".", 1)[0] for r in rows})
    report = dict(metrics={m: summary(rows, m) for m in METHODS},
                  exploratory_result_tie_prefixes=result_tie_prefixes,
                  clusters=len({r["source"] for r in rows}),
                  families={f: {m: summary([r for r in rows if r["source"].startswith(f+".")], m)
                                for m in METHODS} for f in families})
    for m in ARMS:
        savings = [r["symbolic"]-r[m] for r in rows]
        report["metrics"][m]["largest_saving"] = max(savings)
        report["metrics"][m]["net_without_best"] = sum(savings)-max(savings)
    (root/"report.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    print(json.dumps(report["metrics"], indent=2))


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
