"""Standard-library receipt reconstruction, matching and selection."""

import argparse
import csv
import gzip
import json
import math
from fractions import Fraction
from pathlib import Path
from statistics import mean, stdev

PENALTIES = [
    "l2",
    "random",
    "cache",
    "sketch",
    "layer",
    "loop",
    "early",
    "decay",
    "noise",
    "cov",
    "spectrum",
]
FACT = [x + y for x in "ABCDEP" for y in "123"]
SCREEN = (
    FACT
    + ["C" + k for k in PENALTIES]
    + ["Csplit", "Ploop", "Psketch", "Pdecay", "Pcombo"]
)
PRIMARY = ["C1", "C2", "Cnoise"]
CANDIDATES = ["C2"] + ["C" + k for k in PENALTIES if k != "noise"]


def write(path, obj):
    path.write_bytes(
        (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    )


def unpack(mask):
    return [(x >> i) & 1 for x in bytes.fromhex(mask) for i in range(8)]


def rate(mask):
    if isinstance(mask, dict):
        assert len(mask) == 6 and all(len(x) == 16 for x in mask.values())
        mask = "".join(mask.values())
    # Hex digits for one 64-case task, the six-task macro or 512 mixer cases.
    assert len(mask) in (16, 96, 128)
    return sum(x.bit_count() for x in bytes.fromhex(mask)) / (4 * len(mask))


def score(row, key="native", panel="dev"):
    data = row[panel]
    mask = data[key] if isinstance(data, dict) else data
    assert isinstance(mask, dict) or len(mask) == 128
    return rate(mask)


def time_pair(a, b, mid):
    cap = min(a[mid]["seconds"], b[mid]["seconds"])

    def latest(rows):
        k = max(
            (k for k, r in rows.items() if k > 1 and r["seconds"] <= cap), default=0
        )
        return k, score(rows[k]) if k else 0.0

    ka, va = latest(a)
    kb, vb = latest(b)
    return {"equal_s": cap, "k_arm": ka, "k_ref": kb, "equal_gain": va - vb}


def pair_rows(data, arms, seeds, mid, ref="C1"):
    records = []
    for seed in seeds:
        fits = [data[seed, a] for a in arms]
        for key in ("train_stream", "initial"):
            assert len({d[key] for d in fits}) == 1
        base = {r["step"]: r for r in data[seed, ref]["rows"]}
        for doc in fits:
            rows = {r["step"]: r for r in doc["rows"]}
            assert list(rows) == [1, *range(mid // 6, mid * 2 + 1, mid // 6)]
            assert len(rows) == len(doc["rows"]) == 13
            assert all(math.isfinite(r["seconds"]) for r in rows.values())
            assert all(
                x["seconds"] < y["seconds"]
                for x, y in zip(doc["rows"], doc["rows"][1:])
            )
            hits = [
                k for k, r in rows.items() if k > 1 and score(r, panel="cal") >= 0.5
            ]
            stop = min(hits or [mid * 2])
            records.append(
                {
                    "seed": seed,
                    "arm": doc["arm"],
                    "mid": score(rows[mid]),
                    "gain": score(rows[mid]) - score(base[mid]),
                    "end": score(rows[mid * 2]),
                    "event": int(bool(hits)),
                    "capped_step": stop,
                    "capped_s": rows[stop]["seconds"],
                    "seconds": rows[2 * mid]["seconds"],
                    "mid_s": rows[mid]["seconds"],
                    "final_gain": score(rows[2 * mid]) - score(base[2 * mid]),
                    **time_pair(rows, base, mid),
                }
            )
    return records


def summarize(records):
    out = {}
    for a in sorted({r["arm"] for r in records}):
        arm = [r for r in records if r["arm"] == a]
        vals = {k: mean(r[k] for r in arm) for k in arm[0] if k not in ("seed", "arm")}
        out[a] = {
            **vals,
            "n": len(arm),
            "hits": sum(r["event"] for r in arm),
            "sd": stdev(r["gain"] for r in arm) if len(arm) > 1 else None,
            "wins": sum(r["gain"] > 0 for r in arm),
            "time_wins": sum(r["equal_gain"] > 0 for r in arm),
        }
    return out


def choose(table, arms):
    ref = table["C2"]["gain"]
    for a in arms:
        x = table[a]
        x["retained"] = x["gain"] / ref if ref > 0 else None
        x["overhead"] = x["seconds"] / table["C1"]["seconds"] - 1
        x["pass_target"] = (
            ref > 0
            and x["retained"] >= 0.8
            and x["overhead"] < 0.1
            and x["equal_gain"] > 0
        )
    passing = [a for a in arms if table[a]["pass_target"]]
    if passing:
        return min(passing, key=lambda a: (table[a]["seconds"], a))
    return min(arms, key=lambda a: (-table[a]["equal_gain"], a))


def match(data, seeds, arm):
    out = []
    for seed in seeds:
        choices = []
        for a in data[seed, arm]["rows"][1:]:
            for b in data[seed, "C1"]["rows"][1:]:
                x, y = score(a, panel="cal"), score(b, panel="cal")
                if 0.3 <= min(x, y) <= max(x, y) <= 0.85 and abs(x - y) <= 0.05:
                    choices.append(
                        (
                            abs(x - y),
                            abs(x - 0.5) + abs(y - 0.5),
                            a["step"],
                            b["step"],
                            a,
                            b,
                        )
                    )
        if not choices:
            continue
        gap, _, ka, kb, a, b = min(choices)

        def diff(k, a=a, b=b):
            return score(a, k) - score(b, k)

        out.append(
            {
                "seed": seed,
                "arm_step": ka,
                "base_step": kb,
                "cal_gap": gap,
                "interaction": diff("correct") - diff("wrong"),
                "sham": diff("wrong2") - diff("wrong"),
                **{
                    label: {
                        k: score(r, k)
                        for k in (
                            "native",
                            "correct",
                            "wrong",
                            "wrong2",
                            "independent",
                            "zero",
                        )
                    }
                    for label, r in [("arm", a), ("base", b)]
                },
            }
        )
    return out


def primary(data, folder):
    pilot = []
    with (folder / "cases.jsonl").open("w", newline="") as f:
        for s in range(601, 661):
            xs = [unpack(data[s, a]["rows"][6]["dev"]["native"]) for a in PRIMARY]
            for i, (b, c) in enumerate(zip(xs[0], xs[1], strict=True)):
                case = {
                    "case_id": f"{s}-{i // 8}-{i % 8}",
                    "root_id": str(s),
                    "candidate_correct": c,
                    "control_correct": b,
                }
                f.write(json.dumps(case, separators=(",", ":")) + "\n")
            b, c, n = map(sum, xs)
            pilot.append(
                {
                    "unit_id": str(s),
                    "paired_effect": str(Fraction(c - b, 512)),
                    "sham_effects": [str(Fraction(n - b, 512))],
                }
            )
    write(
        folder / "preflight.json",
        {
            "schema_version": 1,
            "experiment_id": "TJ06-C2-C1-150",
            "independent_unit": "paired fit seed including disjoint development panels",
            "alpha": "0.05",
            "scientific_min_effect": "0.10",
            "target_effect": "0.20",
            "measurement_resolution": "1/512",
            "sham_quantile": "0.95",
            "sham_confidence": "0.95",
            "planned_comparisons": 1,
            "confirm_units_planned": 64,
            "pilot_from_development_only": True,
            "heldout_sealed": False,
            "units_independent": True,
            "pilot": pilot,
        },
    )


def export_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def read(folder):
    if folder.is_dir():
        docs = [
            json.loads(gzip.decompress(p.read_bytes()))
            for p in sorted(folder.glob("*.json.gz"))
        ]
    else:
        with gzip.open(folder) as f:
            docs = [json.loads(line) for line in f]
    data = {(d["seed"], d["arm"]): d for d in docs}
    assert len(data) == len(docs)
    return data


def bundle(data, path):
    raw = b"".join(
        (json.dumps(d, separators=(",", ":"), allow_nan=False) + "\n").encode()
        for _, d in sorted(data.items())
    )
    path.write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))


def mixer(data, folder, screen_only):
    seeds = range(601, 613)
    rows = pair_rows(data, SCREEN, seeds, 150)
    screen = summarize(rows)
    selected = choose(screen, CANDIDATES)
    for s in seeds:
        assert [r["weights"] for r in data[s, "Ccache"]["rows"]] == [
            r["weights"] for r in data[s, "C2"]["rows"]
        ]
    result = {"screen": screen, "selected": selected}
    if not screen_only:
        assert len(data) == 552
        paired = pair_rows(data, PRIMARY, range(601, 661), 150)
        result.update(
            primary=summarize(paired), matches=match(data, range(601, 661), "C2")
        )
        primary(data, folder)
        export_csv(folder / "primary.csv", paired)
        export_csv(folder / "screen.csv", rows)
        bundle(data, folder / "mixer.jsonl.gz")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--screen-only", action="store_true")
    args = parser.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    result = mixer(read(args.source), args.folder, args.screen_only)
    write(args.folder / "summary.json", result)
    print(result["selected"])


if __name__ == "__main__":
    main()
