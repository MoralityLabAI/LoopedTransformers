"""Procedural development fixtures for the BC01 Basil coda pilot.

The paired prompts differ at exactly one digit. Gold answers are metadata for
scoring; the runner must never insert them into its noisy generation block.
Character-length equality is checked here. Token-length equality must also be
checked by the runner using the pinned Basil tokenizer.
"""

from __future__ import annotations

import argparse
import json
import random
from typing import Any

DEFAULT_N = 32
DEFAULT_SEED = 20261210
CANDIDATE_DIGITS = tuple(str(digit) for digit in range(10))
_FAMILY_ORDER = ("add", "subtract", "add", "copy", "subtract", "add", "subtract", "copy")


def _record(
    *,
    root_id: str,
    operation: str,
    clean_prompt: str,
    corrupt_prompt: str,
    clean_answer: int,
    corrupt_answer: int,
    source: dict[str, Any],
    split: str = "development",
) -> dict[str, Any]:
    if len(clean_prompt) != len(corrupt_prompt):
        raise AssertionError("Paired prompt character lengths differ")
    if sum(a != b for a, b in zip(clean_prompt, corrupt_prompt)) != 1:
        raise AssertionError("Paired prompts must differ at exactly one digit")
    if clean_answer == corrupt_answer:
        raise AssertionError("A counterfactual pair must have different answers")
    if not (0 <= clean_answer <= 9 and 0 <= corrupt_answer <= 9):
        raise AssertionError("Every answer must be a single decimal digit")
    return {
        "root_id": root_id,
        "family": "copy" if operation == "copy" else "arithmetic",
        "operation": operation,
        "split": split,
        "clean_prompt": clean_prompt,
        "corrupt_prompt": corrupt_prompt,
        "clean_answer": str(clean_answer),
        "corrupt_answer": str(corrupt_answer),
        "candidate_digits": list(CANDIDATE_DIGITS),
        "source": source,
        "fixture_version": 1,
    }


def make_fixtures(n: int = DEFAULT_N, seed: int = DEFAULT_SEED) -> list[dict[str, Any]]:
    """Return a deterministic prefix of fresh procedural development pairs.

    At n=32 the list contains 12 addition, 12 subtraction, and eight copy roots.
    Every eight-root prefix adds six arithmetic roots and two copy controls.
    The maximum of 40 keeps every copy source digit unique within this run.
    Roots are bookkeeping units for paired interventions. This small finite
    generator does not establish independent draws from a broad population.
    """
    if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= 40:
        raise ValueError("n must be an integer from 1 through 40")
    rng = random.Random(seed)
    add_sources = [(a, b) for a in range(1, 9) for b in range(10 - a)]
    subtract_sources = [(a, b) for a in range(1, 10) for b in range(a + 1)]
    copy_sources = list(range(10))
    rng.shuffle(add_sources)
    rng.shuffle(subtract_sources)
    rng.shuffle(copy_sources)
    copy_offset = rng.randrange(1, 10)
    pools = {"add": add_sources, "subtract": subtract_sources, "copy": copy_sources}
    cursors = {operation: 0 for operation in pools}
    records: list[dict[str, Any]] = []

    for index in range(n):
        operation = _FAMILY_ORDER[index % len(_FAMILY_ORDER)]
        source = pools[operation][cursors[operation]]
        cursors[operation] += 1
        root_id = f"bc01-dev-s{seed}-r{index:03d}"
        if operation == "copy":
            digit = int(source)
            changed_digit = (digit + copy_offset) % 10
            record = _record(
                root_id=root_id,
                operation=operation,
                clean_prompt=f"Copy this digit: {digit}. Reply with one digit.",
                corrupt_prompt=f"Copy this digit: {changed_digit}. Reply with one digit.",
                clean_answer=digit,
                corrupt_answer=changed_digit,
                source={"digit": digit, "changed_digit": changed_digit, "changed_slot": "copied_digit"},
            )
        else:
            a, b = source
            valid_b = range(10 - a) if operation == "add" else range(a + 1)
            changed_b = rng.choice([value for value in valid_b if value != b])
            symbol = "+" if operation == "add" else "-"
            clean_answer = a + b if operation == "add" else a - b
            corrupt_answer = a + changed_b if operation == "add" else a - changed_b
            record = _record(
                root_id=root_id,
                operation=operation,
                clean_prompt=f"What is {a} {symbol} {b}? Reply with one digit.",
                corrupt_prompt=f"What is {a} {symbol} {changed_b}? Reply with one digit.",
                clean_answer=clean_answer,
                corrupt_answer=corrupt_answer,
                source={"a": a, "b": b, "changed_b": changed_b, "changed_slot": "right_operand"},
            )
        records.append(record)
    return records


def make_smoke_fixtures() -> list[dict[str, Any]]:
    """Separate, unscored interface checks; never merge these into BC01 rates."""
    return [
        _record(
            root_id="bc01-smoke-add-zero",
            operation="add",
            clean_prompt="What is 0 + 0? Reply with one digit.",
            corrupt_prompt="What is 0 + 1? Reply with one digit.",
            clean_answer=0,
            corrupt_answer=1,
            source={"a": 0, "b": 0, "changed_b": 1, "changed_slot": "right_operand"},
            split="smoke",
        ),
        _record(
            root_id="bc01-smoke-copy-echo",
            operation="copy",
            clean_prompt="Echo exactly this digit: 9.",
            corrupt_prompt="Echo exactly this digit: 8.",
            clean_answer=9,
            corrupt_answer=8,
            source={"digit": 9, "changed_digit": 8, "changed_slot": "copied_digit"},
            split="smoke",
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=DEFAULT_N)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    records = make_smoke_fixtures() if args.smoke else make_fixtures(args.n, args.seed)
    print(json.dumps(records, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
