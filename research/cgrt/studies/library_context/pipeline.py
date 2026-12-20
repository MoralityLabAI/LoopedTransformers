"""Build a development dataset, train the rankers and replay a bounded lookup."""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

from library import HERE, eligible, encode, generate, lean_check, lookup, populate, symbolic

ARMS = ("ldt", "cgrt", "scaffold")
CONTROLS = ("indexed", "direct", "closure")


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(encode(row) + "\n")


def pair(rows, arm, out, control="closure"):
    spec = json.loads((HERE / f"{arm}.json").read_text())
    cases, pilot = [], []
    for r in rows:
        score = r["correct"]
        root = str(r["root"])
        cases.append(dict(root_id=root, case_id=root, candidate_correct=int(score[arm]),
                          control_correct=int(score[control])))
        pilot.append(dict(unit_id=root, paired_effect=int(score[arm]) - int(score[control]),
                          sham_effects=[int(r["sham_correct"][arm]) - int(score[arm])]))
    write_rows(out / f"{arm}.jsonl", cases)
    write(out / f"{arm}.pilot.json", dict(
        schema_version=1, experiment_id=spec["experiment_id"], independent_unit="generated library",
        alpha=spec["alpha"], scientific_min_effect=spec["minimum_effect"], target_effect="0.10",
        measurement_resolution=f"1/{len(rows)}", sham_quantile="0.95", sham_confidence="0.95",
        planned_comparisons=spec["planned_comparisons"], confirm_units_planned=256,
        pilot_from_development_only=True, heldout_sealed=False, units_independent=True, pilot=pilot))


def evaluate(req, checks, models):
    from rankers import predict
    q = req["query"]
    ps = eligible(req, checks)
    choices = {m: symbolic(q, ps, m) for m in CONTROLS}
    rankings, sham = {}, {}
    for arm, model in models.items():
        choices[arm], rankings[arm] = predict(model, arm, q, ps)
        sham[arm], _ = predict(model, arm, q, list(reversed(ps)))
    valid = {c["key"] for c in checks if c["closes"]}
    size = {c["key"]: c["bytes"] for c in checks if c["admit"]}

    def score(key):
        return key in valid if valid else key is None

    return dict(root=q["scope"], valid=sorted(valid), selections=choices,
                correct={m: score(k) for m, k in choices.items()}, ranking=rankings,
                bytes={m: size[k] if k is not None else 0 for m, k in choices.items()},
                sham=sham, sham_correct={m: score(k) for m, k in sham.items()})


def train(out, source, followup=False):
    import torch
    from rankers import fit
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    arms = ("cgrt", "scaffold") if followup else ("ldt", "cgrt")
    if source:
        sources = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    else:
        start = 256 if followup else 192
        sources = [generate(i) for i in [*range(192), *range(start, start + 64)]]
    write_rows(out / "source.jsonl", sources)
    db = sqlite3.connect(out / "library.sqlite")
    populate(db, sources)
    splits, requests = [], []
    for split, query in db.execute("SELECT split,query FROM roots ORDER BY root"):
        splits.append(split)
        requests.append(lookup(db, json.loads(query)))
    reduced = [lookup(db, req["query"], prefilter=True) for req in requests]
    db.close()
    if set(splits) != {"train", "dev"}:
        raise ValueError("expected train and dev libraries")
    checked = lean_check(requests, "teach")
    smaller = lean_check(reduced, "teach")
    for before, after in zip(checked, smaller, strict=True):
        if [c for c in before if c["closes"]] != [c for c in after if c["closes"]]:
            raise RuntimeError("SQL prefilter changed verified proof set")
    training, development, labels = [], [], []
    for split, req, checks in zip(splits, requests, checked, strict=True):
        q = req["query"]
        labels.append(dict(root=q["scope"], split=split, decisions=checks))
        if split == "train":
            training.append((q, eligible(req, checks), [c["closes"] for c in checks if c["admit"]]))
        else:
            development.append((req, checks))
    write_rows(out / "labels.jsonl", labels)
    models, losses = {}, {}
    for arm in arms:
        models[arm], losses[arm] = fit(arm, training)
        torch.save(models[arm].state_dict(), out / f"{arm}.pt")
        print(arm, "last train loss", losses[arm][-1], flush=True)
    rows = [evaluate(req, checks, models) for req, checks in development]
    write_rows(out / "dev.jsonl", rows)
    if followup:
        pair(rows, "scaffold", out, "cgrt")
    else:
        for arm in arms:
            pair(rows, arm, out)
    counts = {}
    for m in CONTROLS + arms:
        counts[m] = dict(correct=sum(r["correct"][m] for r in rows),
                         proofs=sum(r["correct"][m] and bool(r["valid"]) for r in rows),
                         abstained=sum(r["selections"][m] is None for r in rows),
                         bytes=sum(r["bytes"][m] for r in rows))
        if m in ARMS:
            counts[m]["order_changes"] = sum(r["sham"][m] != r["selections"][m] for r in rows)
    report = dict(train=len(training), dev=len(rows), solvable=sum(bool(r["valid"]) for r in rows),
                  packets=sum(map(len, checked)),
                  sql_dev_before=sum(len(c) for c, s in zip(checked, splits) if s == "dev"),
                  sql_dev_after=sum(len(c) for c, s in zip(smaller, splits) if s == "dev"),
                  rejected=sum(not c["admit"] for group in checked for c in group),
                  counts=counts, torch=torch.__version__,
                  parameters={a: sum(p.numel() for p in m.parameters()) for a, m in models.items()},
                  source_sha256=hashlib.sha256((out / "source.jsonl").read_bytes()).hexdigest())
    write(out / "loss.json", losses)
    write(out / "summary.json", report)
    print(json.dumps(report, indent=2))


def retrieve(out, q, method):
    """Only return the exact string checked by Lean. No label files are read."""
    db = sqlite3.connect((out / "library.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    req = lookup(db, q, prefilter=method == "closure")
    db.close()
    if method == "closure":
        verified = lean_check([req], "teach")[0]
        return next(({"status": "verified", **c} for c in verified if c["closes"]),
                    {"status": "abstain"})
    checks = lean_check([req])[0]
    ps = eligible(req, checks)
    if method in ARMS and ps:
        import torch
        from rankers import new_model, predict
        torch.set_num_threads(1)
        model = new_model(method)
        model.load_state_dict(torch.load(out / f"{method}.pt", weights_only=True, map_location="cpu"))
        key, _ = predict(model.eval(), method, q, ps)
    elif ps:
        key = symbolic(q, ps, method)
    else:
        key = None
    if key is None:
        return {"status": "abstain"}
    packet = next(p for p in ps if p["top"]["key"] == key)
    # Recheck only the chosen packet in proof mode. Never substitute the oracle's pick.
    result = lean_check([dict(query=q, packets=[packet])], "teach")[0][0]
    if not result["admit"] or not result["closes"]:
        return {"status": "unverified", "key": key}
    return {"status": "verified", **result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    build = sub.add_parser("train")
    build.add_argument("out", type=Path)
    build.add_argument("--source", type=Path)
    build.add_argument("--followup", action="store_true")
    ask = sub.add_parser("lookup")
    ask.add_argument("out", type=Path)
    ask.add_argument("query", type=Path)
    ask.add_argument("--method", choices=CONTROLS + ARMS, default="closure")
    args = parser.parse_args()
    if args.action == "train":
        train(args.out, args.source, args.followup)
    else:
        print(encode(retrieve(args.out, json.loads(args.query.read_text(encoding="utf-8")), args.method)))


if __name__ == "__main__":
    main()
