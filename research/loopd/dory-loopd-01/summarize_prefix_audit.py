"""Audit the 12 forced-prefix conditions without treating them as independent roots."""
import argparse
import json
import math
from pathlib import Path

ARMS = (
    "serial_auto", "serial_explicit", "serial_then_w2", "serial_then_w4",
    "serial_w4_poison", "chunk_then_serial", "chunk_then_w4", "chunk_noop_w4",
    "rollback_serial", "rollback_w4", "cold_then_serial", "cold_then_w4",
)


def summarize(rows):
    if tuple(row["arm"] for row in rows) != ARMS:
        raise ValueError("missing, extra, duplicated or reordered conditions")
    if len({(row["loops"], row["gpu_layers"], row["prompt_tokens"]) for row in rows}) != 1:
        raise ValueError("backend configuration changed within audit")
    data = {row["arm"]: row for row in rows}
    reference = data["serial_auto"]
    for row in rows:
        for pos, expected in (("pos13", 1278), ("pos14", 26223)):
            cell = row[pos]
            if cell["ref_best"] != reference[pos]["best"] or cell["historical_expected"] != expected:
                raise ValueError("reference identity mismatch")
            if cell["argmax_match"] != (cell["finite"] and cell["best"] == cell["ref_best"]):
                raise ValueError("inconsistent argmax flag")
            if cell["finite"] and (
                not math.isfinite(cell["max_abs"]) or cell["max_abs"] < 0
                or not math.isfinite(cell["rms"]) or cell["rms"] < 0
            ):
                raise ValueError("invalid logit drift")
    poison = data["serial_w4_poison"]
    for pos in ("pos13", "pos14"):
        cell = poison["poison_vs_clean_" + pos]
        if cell["ref_best"] != data["serial_then_w4"][pos]["best"]:
            raise ValueError("wrong clean control")
        if cell["argmax_match"] != (cell["finite"] and cell["best"] == cell["ref_best"]):
            raise ValueError("inconsistent poison control")
    # The original transcript records a position-14 flip from 26223 to 44433.
    historical_pair = (reference["pos14"]["best"] == 26223
                       and data["chunk_noop_w4"]["pos14"]["best"] == 44433)
    failed = [row["arm"] for row in rows
              if any(not row[pos]["argmax_match"] for pos in ("pos13", "pos14"))]
    poison_failed = [pos for pos in ("pos13", "pos14")
                     if not poison["poison_vs_clean_" + pos]["argmax_match"]]
    return {
        "unit": "one previously exposed diagnostic prompt",
        "n_units": 1,
        "n_cases": len(rows),
        "comparisons": 2 * (len(rows) - 1) + 2,
        "backend": {"loops": reference["loops"], "gpu_layers": reference["gpu_layers"]},
        "historical_flip_reproduced": historical_pair,
        "serial_reference_matches_historical": all(
            reference[pos]["finite"] and reference[pos]["best"] == expected
            for pos, expected in (("pos13", 1278), ("pos14", 26223))
        ),
        "argmax_mismatch_arms": failed,
        "future_token_poison_argmax_mismatches": poison_failed,
        "pos14": {arm: data[arm]["pos14"] for arm in ARMS},
        "verdict": "REDESIGN_OR_PILOT_ONLY",
        "promotion": False,
        "note": "Forced-input localization only; no independent performance or parity confirmation. "
                "Graph switch and actual offload require runtime-log verification.",
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    result = summarize([json.loads(line) for line in args.results.read_text().splitlines()])
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "pos14"}, indent=2))


if __name__ == "__main__":
    main()
