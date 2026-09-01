"""Sealed, deterministic dataset compiler for the Intellect-3 reasoning shaper."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

from research_gym.benchmarks.intellect3_logic_router_v0_1 import question_hash
from research_gym.benchmarks.intellect3_logic_solver_tranche_v0_23 import (
    Grid,
    SolverError,
    parse_arc_question,
    synthesize_arc_with_trace,
)
from research_gym.benchmarks.intellect3_reasoning_shaper_v0_1 import (
    ReasoningShaperSealError,
    load_and_validate_frozen_teacher_receipt,
    require_training_split,
)


SPLIT_ORDER = {"fit": 0, "calibration": 1, "grouped_holdout": 2}


@dataclass(frozen=True)
class TrainingLogicRow:
    source_index: int
    task_name: str
    question: str
    question_hash: str


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_path(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def canonical_pairs_sha256(pairs: Sequence[tuple[Grid, Grid]]) -> str:
    payload = [
        {"input": source, "output": target}
        for source, target in pairs
    ]
    return _sha256_bytes(_canonical_json(payload))


def assign_source_splits(
    base_program_by_source: Mapping[int, str],
    *,
    seed: int,
) -> tuple[dict[int, str], list[str]]:
    """Assign source groups deterministically, stratifying when three groups exist."""

    by_program: dict[str, list[int]] = defaultdict(list)
    for source_index, base_program_id in base_program_by_source.items():
        by_program[base_program_id].append(source_index)

    assignments: dict[int, str] = {}
    rare_fit_only: list[str] = []
    for base_program_id in sorted(by_program):
        indices = sorted(
            by_program[base_program_id],
            key=lambda source_index: hashlib.sha256(
                f"{seed}\0{base_program_id}\0{source_index}".encode("utf-8")
            ).digest(),
        )
        if len(indices) < 3:
            rare_fit_only.append(base_program_id)
            for source_index in indices:
                assignments[source_index] = "fit"
            continue

        calibration_count = max(1, round(len(indices) * 0.15))
        holdout_count = max(1, round(len(indices) * 0.15))
        while calibration_count + holdout_count >= len(indices):
            if calibration_count >= holdout_count and calibration_count > 1:
                calibration_count -= 1
            elif holdout_count > 1:
                holdout_count -= 1
            else:
                break
        fit_count = len(indices) - calibration_count - holdout_count
        for source_index in indices[:fit_count]:
            assignments[source_index] = "fit"
        for source_index in indices[fit_count : fit_count + calibration_count]:
            assignments[source_index] = "calibration"
        for source_index in indices[fit_count + calibration_count :]:
            assignments[source_index] = "grouped_holdout"

    if set(assignments) != set(base_program_by_source):
        raise ReasoningShaperSealError("source split assignment is incomplete")
    return assignments, rare_fit_only


def _rotate90(grid: Grid) -> Grid:
    return [list(row) for row in zip(*grid[::-1])]


def _flip_horizontal(grid: Grid) -> Grid:
    return [row[::-1] for row in grid]


def _pad_zero(grid: Grid) -> Grid:
    width = len(grid[0]) + 2
    return [[0] * width] + [[0] + row[:] + [0] for row in grid] + [[0] * width]


def _crop_zero_border(grid: Grid) -> Grid:
    foreground = [
        (row, col)
        for row, values in enumerate(grid)
        for col, value in enumerate(values)
        if value != 0
    ]
    if not foreground:
        return [row[:] for row in grid]
    rows, cols = zip(*foreground)
    top, bottom = min(rows), max(rows)
    left, right = min(cols), max(cols)
    return [row[left : right + 1] for row in grid[top : bottom + 1]]


def _map_grid_colors(grid: Grid, mapping: Mapping[int, int]) -> Grid:
    return [[mapping.get(value, value) for value in row] for row in grid]


def _transform_pairs(
    pairs: Sequence[tuple[Grid, Grid]],
    transform: Callable[[Grid], Grid],
) -> list[tuple[Grid, Grid]]:
    return [(transform(source), transform(target)) for source, target in pairs]


def augmentation_candidates(
    pairs: Sequence[tuple[Grid, Grid]],
    *,
    source_index: int,
    seed: int,
) -> list[tuple[str, str, list[tuple[Grid, Grid]]]]:
    """Create bounded visible-demonstration-only candidates in deterministic order."""

    candidates: list[tuple[str, str, list[tuple[Grid, Grid]]]] = []
    if len(pairs) > 1:
        candidates.append(("demonstration_order", "reverse", list(reversed(pairs))))

    colors = sorted(
        {
            value
            for source, target in pairs
            for grid in (source, target)
            for row in grid
            for value in row
            if value != 0
        }
    )
    if colors:
        if len(colors) == 1:
            replacement = next(value for value in range(1, 10) if value not in colors)
            mapping = {colors[0]: replacement}
        else:
            mapping = {
                color: colors[(index + 1) % len(colors)]
                for index, color in enumerate(colors)
            }
        candidates.append(
            (
                "color_bijection",
                "cycle_nonzero_palette",
                _transform_pairs(pairs, lambda grid: _map_grid_colors(grid, mapping)),
            )
        )

    candidates.extend(
        [
            ("whole_task_symmetry", "rotate90", _transform_pairs(pairs, _rotate90)),
            (
                "whole_task_symmetry",
                "flip_horizontal",
                _transform_pairs(pairs, _flip_horizontal),
            ),
            ("zero_border", "pad_one", _transform_pairs(pairs, _pad_zero)),
        ]
    )
    cropped = _transform_pairs(pairs, _crop_zero_border)
    if canonical_pairs_sha256(cropped) != canonical_pairs_sha256(pairs):
        candidates.append(("zero_border", "crop_all_zero_border", cropped))

    candidates.sort(
        key=lambda candidate: hashlib.sha256(
            f"{seed}\0{source_index}\0{candidate[0]}\0{candidate[1]}".encode("utf-8")
        ).digest()
    )
    return candidates


def _encode_grid(grid: Grid, *, pair_index: int, role: str) -> dict[str, object]:
    return {
        "role": role,
        "pair_index": pair_index,
        "height": len(grid),
        "width": len(grid[0]),
        "row_indices": list(range(len(grid))),
        "column_indices": list(range(len(grid[0]))),
        "colors": grid,
    }


def encode_pairs(pairs: Sequence[tuple[Grid, Grid]]) -> list[dict[str, object]]:
    return [
        {
            "pair_index": pair_index,
            "input": _encode_grid(source, pair_index=pair_index, role="input"),
            "output": _encode_grid(target, pair_index=pair_index, role="output"),
        }
        for pair_index, (source, target) in enumerate(pairs)
    ]


def decode_pairs(encoded: Sequence[Mapping[str, object]]) -> list[tuple[Grid, Grid]]:
    result: list[tuple[Grid, Grid]] = []
    for pair in encoded:
        source = pair["input"]
        target = pair["output"]
        if not isinstance(source, Mapping) or not isinstance(target, Mapping):
            raise ReasoningShaperSealError("encoded pair has invalid grid records")
        result.append((source["colors"], target["colors"]))  # type: ignore[arg-type]
    return result


def _percentiles(values: Iterable[int]) -> dict[str, int]:
    ordered = sorted(values)
    if not ordered:
        return {"p50": 0, "p90": 0, "p95": 0, "p99": 0, "max": 0}

    def nearest_rank(percent: int) -> int:
        index = max(0, (percent * len(ordered) + 99) // 100 - 1)
        return ordered[min(index, len(ordered) - 1)]

    return {
        "p50": nearest_rank(50),
        "p90": nearest_rank(90),
        "p95": nearest_rank(95),
        "p99": nearest_rank(99),
        "max": ordered[-1],
    }


def _relative_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def load_training_question_rows(
    questions_path: Path,
    training_profile_path: Path,
) -> list[TrainingLogicRow]:
    """Load an already-sanitized training-only artifact against its frozen allowlist."""

    profile = json.loads(training_profile_path.read_text(encoding="utf-8"))
    if profile.get("schema") != "intellect3-logic-arc-agi-training-profile-v0.1":
        raise ReasoningShaperSealError("training profile schema mismatch")
    if profile.get("split") != "training" or profile.get("rows") != 313:
        raise ReasoningShaperSealError("training profile boundary mismatch")
    if profile.get("evaluation_rows_inspected") != 0:
        raise ReasoningShaperSealError("training profile inspected evaluation rows")
    checks = profile.get("checks", {})
    if not checks.get("all_training_rows_profiled") or not checks.get(
        "evaluation_rows_inspected_zero"
    ):
        raise ReasoningShaperSealError("training profile seal checks failed")

    allowed_indices = {
        int(source_index) for source_index in profile.get("supported_source_indices", [])
    }
    allowed_indices.update(
        int(record["source_index"]) for record in profile.get("unsupported", [])
    )
    if len(allowed_indices) != 313:
        raise ReasoningShaperSealError("training profile source allowlist is incomplete")
    if not questions_path.is_file():
        raise ReasoningShaperSealError(
            "sanitized training-only ARC question artifact is missing; refusing monolithic parquet access"
        )

    rows: list[TrainingLogicRow] = []
    for line_number, line in enumerate(
        questions_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        record = json.loads(line)
        if set(record) != {"source_index", "task_name", "question", "question_hash"}:
            raise ReasoningShaperSealError(
                f"training question row {line_number} has unexpected fields"
            )
        source_index = int(record["source_index"])
        task_name = str(record["task_name"])
        question = str(record["question"])
        observed_hash = str(record["question_hash"])
        if source_index not in allowed_indices:
            raise ReasoningShaperSealError("training question artifact contains a non-allowlisted row")
        if task_name != "arc_agi":
            raise ReasoningShaperSealError("training question artifact contains another task")
        expected_hash = question_hash(task_name, question)
        if observed_hash != expected_hash:
            raise ReasoningShaperSealError("training question hash mismatch")
        rows.append(
            TrainingLogicRow(
                source_index=source_index,
                task_name=task_name,
                question=question,
                question_hash=observed_hash,
            )
        )
    if len(rows) != 313 or {row.source_index for row in rows} != allowed_indices:
        raise ReasoningShaperSealError("training question artifact does not exactly cover the allowlist")
    if len({row.source_index for row in rows}) != len(rows):
        raise ReasoningShaperSealError("training question artifact repeats source indices")
    return sorted(rows, key=lambda row: row.source_index)


def _source_records(
    rows: Sequence[TrainingLogicRow],
    refusal_indices: set[int],
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for row in rows:
        pairs, _held_input = parse_arc_question(row.question)
        if row.source_index in refusal_indices:
            label = "REFUSE"
            base_program_id = "REFUSE"
        else:
            program, trace = synthesize_arc_with_trace(pairs)
            if not trace.demonstrations_exact or not all(
                program(source) == target for source, target in pairs
            ):
                raise ReasoningShaperSealError(
                    f"teacher trace is not demonstration-exact for source {row.source_index}"
                )
            label = trace.program_id
            base_program_id = trace.base_program_id
        records.append(
            {
                "source_index": row.source_index,
                "question_hash": row.question_hash,
                "pairs": pairs,
                "label": label,
                "base_program_id": base_program_id,
            }
        )
    return records


def collapse_duplicate_records(
    records: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Collapse observationally identical demonstrations before source splitting."""

    by_canonical: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for record in records:
        pairs = record["pairs"]
        by_canonical[canonical_pairs_sha256(pairs)].append(record)  # type: ignore[arg-type]

    collapsed: list[dict[str, object]] = []
    for canonical_sha256, group in sorted(by_canonical.items()):
        labels = {str(record["label"]) for record in group}
        base_program_ids = {str(record["base_program_id"]) for record in group}
        if len(labels) != 1 or len(base_program_ids) != 1:
            raise ReasoningShaperSealError(
                "identical visible demonstrations have contradictory teacher labels"
            )
        ordered = sorted(group, key=lambda record: int(record["source_index"]))
        representative = dict(ordered[0])
        representative["source_indices"] = [
            int(record["source_index"]) for record in ordered
        ]
        representative["question_hashes"] = [
            str(record["question_hash"]) for record in ordered
        ]
        representative["canonical_sha256"] = canonical_sha256
        collapsed.append(representative)
    return sorted(collapsed, key=lambda record: int(record["source_index"]))


def _make_example(
    record: Mapping[str, object],
    pairs: Sequence[tuple[Grid, Grid]],
    *,
    split_name: str,
    label: str,
    base_program_id: str,
    augmentation_family: str,
    augmentation_name: str,
) -> dict[str, object]:
    canonical_sha256 = canonical_pairs_sha256(pairs)
    return {
        "canonical_sha256": canonical_sha256,
        "source_index": record["source_index"],
        "source_indices": record.get("source_indices", [record["source_index"]]),
        "source_question_hashes": record.get(
            "question_hashes", [record["question_hash"]]
        ),
        "split": split_name,
        "is_augmented": augmentation_family != "original",
        "augmentation": {
            "family": augmentation_family,
            "name": augmentation_name,
            "teacher_revalidated": augmentation_family != "original",
        },
        "original_program_id": record["label"],
        "original_base_program_id": record["base_program_id"],
        "label": label,
        "base_program_id": base_program_id,
        "pairs": encode_pairs(pairs),
    }


def build_reasoning_shaper_dataset(
    *,
    config_path: Path,
    receipt_path: Path,
    training_questions_path: Path,
    training_profile_path: Path,
    input_seal_path: Path,
    dataset_output_path: Path,
    manifest_output_path: Path,
    split_name: str,
) -> dict[str, object]:
    """Compile the official training demonstrations without materializing held targets."""

    require_training_split(split_name)
    root = config_path.resolve().parents[1]
    config = json.loads(config_path.read_text(encoding="utf-8"))
    receipt = load_and_validate_frozen_teacher_receipt(receipt_path)
    input_seal = json.loads(input_seal_path.read_text(encoding="utf-8"))
    selected_rows = load_training_question_rows(
        training_questions_path,
        training_profile_path,
    )
    if len(selected_rows) != receipt["rows"]:
        raise ReasoningShaperSealError(
            f"training ARC row count drifted: {len(selected_rows)} != {receipt['rows']}"
        )

    refusal_indices = {
        int(failure["source_index"])
        for failure in receipt["failures"]
        if "source_index" in failure
    }
    if len(refusal_indices) != receipt["unsafe_or_unparseable_outputs"]:
        raise ReasoningShaperSealError("frozen refusal source indices are incomplete")

    source_records = _source_records(selected_rows, refusal_indices)
    records = collapse_duplicate_records(source_records)
    split_seed = int(config["training"]["seeds"][0])
    augmentation_seed = int(config["training"]["seeds"][1])
    representative_assignments, rare_fit_only = assign_source_splits(
        {
            int(record["source_index"]): str(record["base_program_id"])
            for record in records
        },
        seed=split_seed,
    )
    assignments = {
        int(member): representative_assignments[int(record["source_index"])]
        for record in records
        for member in record["source_indices"]  # type: ignore[union-attr]
    }

    maximum_examples = int(config["data"]["maximum_examples"])
    maximum_accepted = int(config["data"]["maximum_accepted_augmentations_per_source"])
    examples: list[dict[str, object]] = []
    canonical_to_split: dict[str, str] = {}
    acceptance: dict[str, Counter[str]] = defaultdict(Counter)

    for record in sorted(records, key=lambda item: int(item["source_index"])):
        source_index = int(record["source_index"])
        source_split = representative_assignments[source_index]
        pairs = record["pairs"]
        if not isinstance(pairs, Sequence):
            raise ReasoningShaperSealError("source record pairs are invalid")
        original = _make_example(
            record,
            pairs,  # type: ignore[arg-type]
            split_name=source_split,
            label=str(record["label"]),
            base_program_id=str(record["base_program_id"]),
            augmentation_family="original",
            augmentation_name="identity",
        )
        canonical = str(original["canonical_sha256"])
        previous_split = canonical_to_split.get(canonical)
        if previous_split is not None and previous_split != source_split:
            raise ReasoningShaperSealError("canonical original demonstrations cross splits")
        if previous_split is not None:
            raise ReasoningShaperSealError("duplicate canonical original demonstrations found")
        canonical_to_split[canonical] = source_split
        examples.append(original)

        if record["label"] == "REFUSE":
            continue
        accepted_for_source = 0
        candidates = augmentation_candidates(
            pairs,  # type: ignore[arg-type]
            source_index=source_index,
            seed=augmentation_seed,
        )
        for family, name, augmented_pairs in candidates:
            if len(examples) >= maximum_examples or accepted_for_source >= maximum_accepted:
                break
            key = f"{family}/{name}"
            acceptance[key]["candidates"] += 1
            augmented_hash = canonical_pairs_sha256(augmented_pairs)
            previous_split = canonical_to_split.get(augmented_hash)
            if previous_split is not None:
                if previous_split != source_split:
                    raise ReasoningShaperSealError("canonical augmentation hash crosses splits")
                acceptance[key]["duplicates"] += 1
                continue
            try:
                program, trace = synthesize_arc_with_trace(augmented_pairs)
            except SolverError:
                acceptance[key]["rejected"] += 1
                continue
            if not trace.demonstrations_exact or not all(
                program(source) == target for source, target in augmented_pairs
            ):
                acceptance[key]["rejected"] += 1
                continue
            example = _make_example(
                record,
                augmented_pairs,
                split_name=source_split,
                label=trace.program_id,
                base_program_id=trace.base_program_id,
                augmentation_family=family,
                augmentation_name=name,
            )
            canonical_to_split[augmented_hash] = source_split
            examples.append(example)
            accepted_for_source += 1
            acceptance[key]["accepted"] += 1

    if len(examples) > maximum_examples:
        raise ReasoningShaperSealError("dataset example cap exceeded")

    examples.sort(
        key=lambda example: (
            SPLIT_ORDER[str(example["split"])],
            int(example["source_index"]),
            bool(example["is_augmented"]),
            str(example["augmentation"]["family"]),  # type: ignore[index]
            str(example["augmentation"]["name"]),  # type: ignore[index]
            str(example["canonical_sha256"]),
        )
    )
    dataset_payload = b"".join(_canonical_json(example) + b"\n" for example in examples)
    dataset_output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_output_path.write_bytes(dataset_payload)

    by_split = Counter(str(example["split"]) for example in examples)
    by_split_program: dict[str, Counter[str]] = defaultdict(Counter)
    for example in examples:
        by_split_program[str(example["split"])][str(example["label"])] += 1
    split_sources = {
        split: sorted(
            source_index
            for source_index, assigned in assignments.items()
            if assigned == split
        )
        for split in SPLIT_ORDER
    }
    hashes_by_split = {
        split: sorted(
            str(example["canonical_sha256"])
            for example in examples
            if example["split"] == split
        )
        for split in SPLIT_ORDER
    }
    for left in SPLIT_ORDER:
        for right in SPLIT_ORDER:
            if left < right and not set(hashes_by_split[left]).isdisjoint(hashes_by_split[right]):
                raise ReasoningShaperSealError("canonical hashes are not split-disjoint")

    heights: list[int] = []
    widths: list[int] = []
    cells: list[int] = []
    pair_counts: list[int] = []
    for example in examples:
        encoded_pairs = example["pairs"]
        pair_counts.append(len(encoded_pairs))  # type: ignore[arg-type]
        for pair in encoded_pairs:  # type: ignore[union-attr]
            for role in ("input", "output"):
                grid = pair[role]
                height = int(grid["height"])
                width = int(grid["width"])
                heights.append(height)
                widths.append(width)
                cells.append(height * width)

    module_path = Path(__file__)
    script_path = root / "research_gym" / "scripts" / "build_intellect3_reasoning_shaper_dataset_v0_1.py"
    original_count = sum(not bool(example["is_augmented"]) for example in examples)
    augmented_count = len(examples) - original_count
    manifest = {
        "schema": "intellect3-reasoning-shaper-dataset-manifest-v0.1",
        "input_seal_schema": input_seal["schema"],
        "preflight_head": input_seal["preflight_head"],
        "required_ancestor_commit": input_seal["required_ancestor_commit"],
        "teacher_checkpoint": input_seal["teacher_checkpoint"],
        "sealed_inputs": input_seal["sealed_inputs"],
        "split_policy": {
            **input_seal["split_policy"],
            "split_before_augmentation": True,
            "group_key": "source_index",
            "fractions": {"fit": 0.70, "calibration": 0.15, "grouped_holdout": 0.15},
        },
        "code_and_config": {
            "dataset_compiler": {
                "path": _relative_path(module_path, root),
                "sha256": _sha256_path(module_path),
            },
            "dataset_cli": {
                "path": _relative_path(script_path, root),
                "sha256": _sha256_path(script_path),
            },
            "traced_teacher": {
                "path": "research_gym/benchmarks/intellect3_logic_solver_tranche_v0_23.py",
                "sha256": _sha256_path(
                    root / "research_gym" / "benchmarks" / "intellect3_logic_solver_tranche_v0_23.py"
                ),
            },
            "experiment_config": {
                "path": _relative_path(config_path, root),
                "sha256": _sha256_path(config_path),
            },
            "training_profile": {
                "path": _relative_path(training_profile_path, root),
                "sha256": _sha256_path(training_profile_path),
            },
            "sanitized_training_questions": {
                "path": _relative_path(training_questions_path, root),
                "sha256": _sha256_path(training_questions_path),
            },
        },
        "dataset": {
            "path": _relative_path(dataset_output_path, root),
            "bytes": len(dataset_payload),
            "sha256": _sha256_bytes(dataset_payload),
            "format": "canonical-jsonl",
            "examples": len(examples),
            "maximum_examples": maximum_examples,
            "original_examples": original_count,
            "augmented_examples": augmented_count,
            "teacher_correct_source_rows": int(receipt["correct"]),
            "refuse_source_rows": int(receipt["unsafe_or_unparseable_outputs"]),
            "unique_original_examples": original_count,
            "teacher_correct_unique_originals": sum(
                not bool(example["is_augmented"]) and example["label"] != "REFUSE"
                for example in examples
            ),
            "refuse_unique_originals": sum(
                not bool(example["is_augmented"]) and example["label"] == "REFUSE"
                for example in examples
            ),
            "duplicate_source_rows_collapsed": len(source_records) - len(records),
            "duplicate_equivalence_classes": sum(
                len(record["source_indices"]) > 1 for record in records  # type: ignore[arg-type]
            ),
            "examples_by_split": dict(sorted(by_split.items())),
            "examples_by_split_and_program": {
                split: dict(sorted(counts.items()))
                for split, counts in sorted(by_split_program.items())
            },
            "program_vocabulary": sorted({str(example["label"]) for example in examples}),
        },
        "source_splits": split_sources,
        "rare_fit_only_base_program_ids": rare_fit_only,
        "augmentation": {
            "maximum_accepted_per_source": maximum_accepted,
            "acceptance": {
                key: {
                    "candidates": counts["candidates"],
                    "accepted": counts["accepted"],
                    "rejected": counts["rejected"],
                    "duplicates": counts["duplicates"],
                    "acceptance_rate": (
                        counts["accepted"] / counts["candidates"]
                        if counts["candidates"]
                        else 0.0
                    ),
                }
                for key, counts in sorted(acceptance.items())
            },
        },
        "size_percentiles": {
            "pair_count": _percentiles(pair_counts),
            "grid_height": _percentiles(heights),
            "grid_width": _percentiles(widths),
            "grid_cells": _percentiles(cells),
        },
        "canonical_hashes": {
            split: {
                "count": len(hashes),
                "aggregate_sha256": _sha256_bytes(_canonical_json(hashes)),
            }
            for split, hashes in hashes_by_split.items()
        },
        "seeds": {
            "source_split": split_seed,
            "augmentation_order": augmentation_seed,
            "model_training": [int(seed) for seed in config["training"]["seeds"]],
        },
        "leakage_checks": {
            "official_held_outputs_present": False,
            "held_test_inputs_present": False,
            "evaluation_rows_present": False,
            "source_groups_disjoint": all(
                set(split_sources[left]).isdisjoint(split_sources[right])
                for left in SPLIT_ORDER
                for right in SPLIT_ORDER
                if left < right
            ),
            "canonical_hashes_disjoint": True,
            "every_augmented_example_teacher_revalidated": True,
        },
        "reproducibility": {
            **input_seal["reproducibility"],
            "dataset_byte_deterministic": True,
            "json_key_order": "sorted",
            "random_module_used": False,
        },
    }
    manifest_payload = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    manifest_output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_output_path.write_text(manifest_payload, encoding="utf-8")
    return manifest
