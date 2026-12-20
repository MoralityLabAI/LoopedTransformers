"""Development replay, paired reference hits, independent equation audits and CPU microbenchmark."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
from research_gym.scripts.evalmath_fsi_gate import score

from lcgrt_v3.lean_focus.kernel import digest, encode, write
from lcgrt_v3.lean_focus.trial import same

from .exact import CAP, adaptive, audit, dense, exact_top
from .train import features, load, quantize

PAIRS = [("certified", k) for k in ("first", "linear", "loop", "one", "float6")]


def compare(out, rows, verify):
    for a, b in PAIRS:
        name = a + "-vs-" + b
        dest = out / "evidence" / name
        if not verify:
            dest.mkdir(parents=True, exist_ok=False)
        scope = {
            "schema_version": 1,
            "experiment_id": "lean-stop-" + name,
            "target_population": "Unsealed Lean training-pool statements with premise references, grouped by module",
            "evaluation_mode": "sampled",
            "alpha": "0.05",
            "minimum_effect": "0.05",
            "planned_comparisons": len(PAIRS),
            "hypothesis_preregistered": False,
            "sealed_readout": False,
            "clusters_independent": False,
            "exchangeable_pair_labels": False,
        }
        same(dest / "scope.json", scope, verify)
        pairs = [
            {
                "case_id": digest(r["key"]),
                "root_id": r["module"],
                "candidate_correct": int(r["hit"][a]),
                "control_correct": int(r["hit"][b]),
            }
            for r in rows
        ]
        data = "".join(encode(p) + "\n" for p in pairs).encode()
        p = dest / "pairs.jsonl"
        if not verify:
            with p.open("xb") as f:
                f.write(data)
        if p.read_bytes() != data:
            raise ValueError("Different pairs")
        report = score(p, dest / "scope.json")
        same(dest / "report.json", report, verify)
        print(name, report["candidate_only"], report["baseline_only"], report["verdict"])


def timed(batches):
    methods = {
        "dense16": dense,
        "dense6": lambda r: dense(r, 6),
        "adaptive": adaptive,
        "direct": exact_top,
        "one": lambda r: dense(r, 1),
    }
    data = {k: [] for k in methods}
    order = list(methods)
    for fn in methods.values():
        for rows in batches[:10]:
            fn(rows)
    for i in range(len(order)):
        for name in order[i:] + order[:i]:
            fn = methods[name]
            t = perf_counter_ns()
            for rows in batches:
                fn(rows)
            data[name].append((perf_counter_ns() - t) / len(batches) / 1e6)
    return {"ms_per_row": data, "median": {k: median(v) for k, v in data.items()}}


@torch.inference_mode()
def evaluate(root, verify=False):
    torch.set_num_threads(2)
    lib, dev, workers = load(root)
    print("loaded", len(dev))
    x, m, _y, names = features(lib, dev)
    model = workers["bounded"]
    scores = {
        "linear": workers["linear"](x).squeeze(-1).masked_fill(~m, -1e4),
        "loop": workers["loop"](x, m),
        "float6": model(x, m),
    }
    anchors = quantize(model.inputs(x))
    rows = []
    for i, (r, ns) in enumerate(zip(dev, names)):
        a = anchors[i][: len(ns)]
        trace = adaptive(a)
        top = audit(a, trace)
        choice = {k: int(v[i].argmax()) for k, v in scores.items()}
        choice.update(
            first=0,
            one=dense(a, 1),
            six=dense(a, 6),
            dense16=dense(a),
            direct=top[0],
            certified=trace["winner"],
        )
        refs = [j for j, n in enumerate(ns) if n in r["references"]]
        rows.append(
            {
                "key": r["key"],
                "module": r["module"],
                "names": ns,
                "anchors": a,
                "positive": refs,
                "choice": choice,
                "hit": {k: j in refs for k, j in choice.items()},
                "top": top,
                "trace": trace,
            }
        )
    out = root / "stop"
    same(out / "rows.json", rows, verify)
    totals = {
        "rows": len(rows),
        "modules": len({r["module"] for r in rows}),
        "recalled": sum(bool(r["positive"]) for r in rows),
        "hits": {k: sum(r["hit"][k] for r in rows) for k in rows[0]["choice"]},
        "disagreements_with_direct": {
            k: sum(r["choice"][k] not in r["top"] for r in rows if r["choice"][k] is not None)
            for k in rows[0]["choice"]
        },
        "updates": sum(r["trace"]["updates"] for r in rows),
        "candidates": sum(len(ns) for ns in names),
        "cap": CAP,
        "budget": CAP * sum(len(ns) for ns in names),
        "ties": sum(len(r["top"]) > 1 for r in rows),
        "abstentions": sum(r["choice"]["certified"] is None for r in rows),
        "depth": dict(sorted(Counter(str(r["trace"]["rounds"]) for r in rows).items())),
    }
    print(encode(totals))
    same(out / "summary.json", totals, verify)
    compare(out, rows, verify)
    if not verify:
        stats = timed([r["anchors"] for r in rows])
        print(stats["median"])
        write(out / "timing.json", stats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--verify", action="store_true")
    evaluate(**vars(ap.parse_args()))


if __name__ == "__main__":
    main()
