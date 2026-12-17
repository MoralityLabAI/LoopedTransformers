"""Strict SLT-15 receipt verification using only the Python standard library.

python independent_integrity.py --radius /path/main.json --stress /path/stress.json --out /path/audit.json
Either input can be supplied alone. Each input must contain the full frozen seed schedule.
"""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

CAPS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6]
ARMS = ["cap05", "cap10", "cap20", "cap30", "cap40", "cap60", "sgd", "adaptive"]
COUNTS = Counter()


def check(ok, label):
    if not ok:
        raise AssertionError(label)
    COUNTS["assertions"] += 1


def near(a, b, label):
    check(math.isfinite(a) and math.isfinite(b) and abs(a - b) <= 1e-12, label)


def walk(graph, start, depth=12):
    vertices = [start]
    for _ in range(depth):
        vertices.append(graph[vertices[-1]])
    return vertices


def mean(xs):
    return math.fsum(xs) / len(xs)


def graphs(run, expected_counts, permutations, batch_count):
    seen = set()

    def add(graph):
        check(
            len(graph) == 10 and all(type(x) is int and 0 <= x < 10 for x in graph),
            "graph domain",
        )
        key = tuple(graph)
        check(key not in seen, "within-seed tuple custody")
        seen.add(key)

    def pair(row, training=False):
        check(type(row["s"]) is int and 0 <= row["s"] < 10, "start domain")
        path = walk(row["g"], row["s"])
        changed = walk(row["c"], row["s"])
        diff = [i for i in range(10) if row["g"][i] != row["c"][i]]
        check(
            len(diff) == 1 and diff[0] in path[:-1] and changed[-1] != path[-1],
            "causal edit",
        )
        check(5 <= len(set(path[:-1])) < 10, "path family")
        check(row["stratum"] == min(2, len(set(path[:-1])) - 5), "stratum")
        if training:
            check(
                diff[0] in path[:8] and path[8] != changed[8],
                "depth-eight training edit",
            )
        else:
            diff = [i for i in range(10) if row["g"][i] != row["h"][i]]
            check(
                len(diff) == 1
                and diff[0] not in path[:-1]
                and walk(row["h"], row["s"])[-1] == path[-1],
                "sham",
            )
        for key in ("g", "c") if training else ("g", "c", "h"):
            add(row[key])

    check(set(run["sets"]) == set(expected_counts), "eval family set")
    for family, counts in expected_counts.items():
        rows = run["sets"][family]
        check(len(rows) == sum(counts), "eval root count")
        check(
            Counter(r["stratum"] for r in rows) == dict(enumerate(counts)),
            "eval strata count",
        )
        for row in rows:
            pair(row)
            if family in permutations:
                check(sorted(row["g"]) == list(range(10)), "permutation source")
        COUNTS["eval_graph_variants"] += 3 * len(rows)
    check(len(run["initial_graphs"]) == run["age"] * 32, "initial training graph count")
    for graph in run["initial_graphs"]:
        add(graph)
    check(len(run["batches"]) == batch_count, "batch count")
    for t, batch in enumerate(run["batches"]):
        check(len(batch) == 16, "batch size")
        check(
            Counter(r["stratum"] for r in batch)
            == {i: 5 + int(i == t % 3) for i in range(3)},
            "training strata",
        )
        for row in batch:
            pair(row, True)
    COUNTS["training_graphs"] += len(run["initial_graphs"]) + 32 * batch_count


def observation(family, obs, run):
    rows = run["sets"][family]
    n = len(rows)
    preds = obs["pred"]
    check(
        type(preds) is str
        and len(preds) == 2 * n
        and all(c in "0123456789" for c in preds),
        "prediction domain and cardinality",
    )
    labels = [walk(row[key], row["s"])[-1] for key in ("g", "c") for row in rows]
    hits = [int(pred) == label for pred, label in zip(preds, labels)]
    near(obs["original"], sum(hits[:n]) / n, "original accuracy")
    near(obs["edited"], sum(hits[n:]) / n, "edited accuracy")
    near(
        obs["pair"],
        sum(hits[i] and hits[n + i] for i in range(n)) / n,
        "joint accuracy",
    )
    COUNTS["predictions"] += len(preds)


def independent_action(name, peak, candidates):
    if name in ARMS[:6]:
        return ARMS.index(name) + 1
    if name == "sgd":
        return 7
    if min(peak) < 0.75:
        return 5
    slacks = [
        min(
            candidate[k]["pair"] - peak[i] + 0.05
            for i, k in enumerate(["select", "guard"])
        )
        for candidate in candidates[:7]
    ]
    if slacks[0] < -1e-12:
        return slacks.index(max(slacks))
    for i, value in enumerate(slacks):
        if value < -1e-12:
            return i - 1
    return 6


def main_check(receipt):
    check(
        [r["seed"] for r in receipt["runs"]] == list(range(221, 233)),
        "complete ordered main seed set",
    )
    finals = {a: [] for a in ARMS}
    for run in receipt["runs"]:
        check(
            run["age"] == [44, 52, 60, 68][(run["seed"] - 221) % 4]
            and run["steps"] == 24,
            "main age and steps",
        )
        graphs(
            run,
            {
                "select": [16] * 3,
                "guard": [16] * 3,
                "audit_random": [16] * 3,
                "audit_permutation": [16] * 3,
                "readout": [48] * 3,
                "transfer": [24] * 3,
            },
            {"audit_permutation", "transfer"},
            24,
        )
        check(
            set(run["baseline"]) == {"readout", "transfer"}
            and set(run["arms"]) == set(ARMS),
            "arm/baseline completeness",
        )
        for family, obs in run["baseline"].items():
            observation(family, obs, run)
        initial_anchor = None
        for name, arm in run["arms"].items():
            check(
                len(arm["history"]) == len(arm["trajectory"]) == 24,
                "history and trajectory lengths",
            )
            peak = [0.0, 0.0]
            last_anchor = None
            for t, h in enumerate(arm["history"]):
                check(h["step"] == t + 1, "step sequence")
                check(
                    math.isfinite(h["raw_norm"])
                    and h["raw_norm"] >= 0
                    and math.isfinite(h["loss"]),
                    "finite optimizer records",
                )
                check(
                    h["radii"]
                    == [min(x, h["raw_norm"]) for x in CAPS] + [h["raw_norm"]],
                    "actual radius grid",
                )
                check(len(h["anchors"]) == 8, "candidate count")
                for candidate in h["anchors"]:
                    check(set(candidate) == {"select", "guard"}, "anchor names")
                    for family, obs in candidate.items():
                        observation(family, obs, run)
                if last_anchor is not None:
                    check(h["anchors"][0] == last_anchor, "adopted-state continuity")
                if t == 0:
                    if initial_anchor is None:
                        initial_anchor = h["anchors"][0]
                    check(
                        h["anchors"][0] == initial_anchor,
                        "shared initial anchor predictions",
                    )
                peak = [
                    max(peak[i], h["anchors"][0][k]["pair"])
                    for i, k in enumerate(["select", "guard"])
                ]
                check(
                    h["peak"] == peak and h["active"] == (min(peak) >= 0.75),
                    "running peak and activation",
                )
                j = independent_action(name, peak, h["anchors"])
                check(
                    h["choice"] == j and h["update_norm"] == h["radii"][j],
                    "independent policy decision",
                )
                last_anchor = h["anchors"][j]
                peak = [
                    max(peak[i], last_anchor[k]["pair"])
                    for i, k in enumerate(["select", "guard"])
                ]
                if name in ["cap20", "adaptive"]:
                    check(len(h["audit"]) == 8, "audit count")
                    for candidate in h["audit"]:
                        check(
                            set(candidate) == {"audit_random", "audit_permutation"},
                            "audit names",
                        )
                        for family, obs in candidate.items():
                            observation(family, obs, run)
                else:
                    check(h["audit"] is None, "extra audit allocation")
                COUNTS["optimizer_decisions"] += 1
                COUNTS["candidate_states"] += 8
            for snapshot in arm["trajectory"]:
                check(set(snapshot) == {"readout", "transfer"}, "trajectory families")
                for family, obs in snapshot.items():
                    observation(family, obs, run)
            finals[name].append(arm["trajectory"][-1]["readout"]["pair"])
    for name, values in finals.items():
        near(
            mean(values),
            receipt["summary"]["arms"][name]["readout"]["final"],
            "arm final mean",
        )
    deltas = [a - b for a, b in zip(finals["adaptive"], finals["cap20"])]
    check(deltas == receipt["summary"]["primary_by_seed"], "paired seed deltas")
    near(mean(deltas), receipt["summary"]["primary_delta"], "primary mean")
    return {
        "primary_delta": mean(deltas),
        "final_readout": {a: mean(v) for a, v in finals.items()},
    }


def stress_check(receipt):
    check(
        [r["seed"] for r in receipt["runs"]] == list(range(234, 242)),
        "complete stress seed set",
    )
    grid = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0]
    check(receipt["summary"]["grid"] == grid, "stress radius grid")
    for run in receipt["runs"]:
        check(run["age"] == [52, 60, 68, 76][(run["seed"] - 234) % 4], "stress age")
        graphs(
            run,
            {"random_mapping": [24] * 3, "permutation": [24] * 3},
            {"permutation"},
            25,
        )
        check(
            [p["step"] for p in run["probes"]] == list(range(0, 25, 4)),
            "complete probe schedule",
        )
        for probe in run["probes"]:
            check(probe["age"] == run["age"] + probe["step"], "probe age")
            check(set(probe["scores"]) == {"descent", "random"}, "directions")
            check(
                probe["scores"]["descent"][0] == probe["scores"]["random"][0],
                "common zero-radius state",
            )
            for direction in probe["scores"].values():
                check(len(direction) == len(grid), "complete forced grid")
                for row in direction:
                    check(
                        set(row) == {"random_mapping", "permutation"}, "probe families"
                    )
                    for family, obs in row.items():
                        observation(family, obs, run)
                    COUNTS["probe_states"] += 1
    return {
        "seeds": len(receipt["runs"]),
        "probe_checkpoints": sum(len(r["probes"]) for r in receipt["runs"]),
    }


def run_all(paths, output):
    result = {}
    checks = [
        (
            "radius",
            main_check,
            "e7c354ad124bc67b1389ee7860775ea96f042b93e29fe1d32369cdf9a5a64887",
        ),
        (
            "boundary_probe",
            stress_check,
            "edaadb53b1f83ecd0aa94baca16d93db02e225fbe01f1dfa793122f0b632f835",
        ),
    ]
    for name, checker, expected_source in checks:
        if paths[name] is None:
            continue
        COUNTS.clear()
        path = paths[name]
        receipt = json.loads(path.read_text())
        check(receipt["source_sha256"] == expected_source, "pinned source hash")
        summary = checker(receipt)
        result[name] = {
            "status": "passed",
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "counts": dict(COUNTS),
            "summary": summary,
        }
    result["scope"] = (
        "Completeness, oracle-label metrics, within-seed graph custody, recorded-state continuity, and optimizer-choice replay. Receipt checks do not independently recompute gradients or authenticate execution."
    )
    with output.open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radius", type=Path)
    parser.add_argument("--stress", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.radius is None and args.stress is None:
        parser.error("supply --radius, --stress, or both")
    if args.out.exists():
        parser.error("fresh output path required")
    run_all({"radius": args.radius, "boundary_probe": args.stress}, args.out)
