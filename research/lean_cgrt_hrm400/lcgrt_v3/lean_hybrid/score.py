"""Post-fit reference diagnostics. The ranker is evaluated before labels are read."""

import argparse
from collections import Counter
from pathlib import Path

from lcgrt_v3.lean_guidance.split import digest, problems, save
from lcgrt_v3.lean_guidance.trial import freeze
from lcgrt_v3.lean_mesh.audit import check, read
from lcgrt_v3.lean_mesh.context import rs

from .corpus import clean_actions, labels, load
from .fit import POLICIES, Retriever
from .pack import pack
from .service import artifacts, entries


def queries(folder):
    return {"previous": problems(folder / "fresh/queries.json"), "new": load(folder / "branch24")}


def retrieve(folder, out):
    out.mkdir(parents=True, exist_ok=True)
    groups = queries(folder)
    freeze(
        out / "manifest.json",
        {
            "artifacts": artifacts(folder),
            "limit": 10,
            "budget": 1500,
            "inputs": {k: digest(p.header) for tasks in groups.values() for k, p in tasks.items()},
        },
    )
    model = Retriever(folder / "branch24", folder / "printable.jsonl", folder / "typed")
    packets = []
    for group, tasks in groups.items():
        for key, p in tasks.items():
            rankings = model.rankings(p.name, p.header)
            for mode in POLICIES:
                candidates = entries(model.lib, rankings[mode])
                chosen = pack(candidates, 1500, 10)
                greedy = pack(candidates, 1500, 10, "greedy")
                packets.append(
                    dict(
                        group=group,
                        key=key,
                        mode=mode,
                        items=candidates,
                        ranking=[e["name"] for e in candidates],
                        **chosen,
                        greedy=greedy,
                    )
                )
    freeze(out / "predictions.json", packets)
    print("Frozen", len(packets), "predictions", flush=True)


def extract_labels(folder, sources, out):
    from .retrieve import rows

    if not (out / "predictions.json").exists():
        raise ValueError("Run retrieval first")
    allowed = {name for name, _, _ in rows(folder / "printable.jsonl")}
    hashes = read(folder / "branch24/split.json")["source_hashes"]
    src = read(sources)
    result = {}
    for tasks in queries(folder).values():
        for key, p in tasks.items():
            check(digest(src[p.path]) == hashes[p.path], "Different source")
            matches = [
                t for t in rs.extract_tactic_theorems_from_source(p.path, src[p.path]) if t.task_id == key
            ]
            check(
                len(matches) == 1 and matches[0].prefix_code.rstrip().endswith(p.header.rstrip()),
                "Source boundary",
            )
            text = clean_actions(matches[0].ground_truth_tactics)
            result[key] = labels(text, allowed)
    save(out / "references.json", result)


def aggregate(folder, out):
    refs = read(out / "references.json")
    outputs = read(out / "predictions.json")
    inputs = queries(folder)
    check(
        [(r["group"], r["key"], r["mode"]) for r in outputs]
        == [(group, k, mode) for group, tasks in inputs.items() for k in tasks for mode in POLICIES],
        "Unpaired policies",
    )
    check(set(refs) == {k for tasks in inputs.values() for k in tasks}, "Mismatched references")
    counts = {group: {mode: Counter() for mode in POLICIES} for group in inputs}
    allocation = {group: {mode: Counter() for mode in POLICIES} for group in inputs}
    for row in outputs:
        group, mode = row["group"], row["mode"]
        gold = set(refs[row["key"]])
        for field, style in ((row, "lattice"), (row["greedy"], "greedy")):
            replay = pack(row["items"], 1500, 10, style)
            check(all(field[k] == v for k, v in replay.items()), "Mismatched packing")
            allocation[group][mode].update(
                {
                    style + "_bytes": field["evidence_bytes"],
                    style + "_types": len(field["projection"]["upgraded"]),
                    style + "_value": field["projection"]["value"],
                    style + "_typed_hits": sum(
                        e["name"] in gold and "signature" in e for e in field["packet"]
                    ),
                }
            )
        actual = [e["name"] for e in row["packet"]]
        check(
            row["ranking"] == [e["name"] for e in row["items"]] and len(set(actual)) == len(actual),
            "Changed order",
        )
        check(row["projection"]["value"] >= row["greedy"]["projection"]["value"], "Inferior to greedy")
        scored = set(actual) & gold
        counts[group][mode].update(
            tasks=1,
            eligible=int(bool(gold)),
            references=len(gold),
            hits=len(scored),
            hit_tasks=int(bool(scored)),
            hit_at_1=len(set(actual[:1]) & gold),
            hit_at_3=len(set(actual[:3]) & gold),
            candidate_hits=len(set(row["ranking"]) & gold),
            names=len(actual),
            printed_types=len(row["projection"]["upgraded"]),
            typed_hits=sum(e["name"] in gold and "signature" in e for e in row["packet"]),
            greedy_types=len(row["greedy"]["projection"]["upgraded"]),
            preferred=int(row["projection"]["value"] > row["greedy"]["projection"]["value"]),
            packed_bytes=row["evidence_bytes"],
        )
    for group, by_policy in counts.items():
        for policy, c in by_policy.items():
            print(
                group,
                policy,
                c["hits"],
                "/",
                c["references"],
                "on",
                c["hit_tasks"],
                "tasks",
                c["printed_types"],
                "types",
            )
    freeze(out / "coverage.json", counts)
    freeze(out / "allocation.json", allocation)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--sources", type=Path)
    args = parser.parse_args()
    if not (args.out / "predictions.json").exists():
        retrieve(args.folder, args.out)
    if args.sources:
        extract_labels(args.folder, args.sources, args.out)
    if (args.out / "references.json").exists():
        aggregate(args.folder, args.out)
