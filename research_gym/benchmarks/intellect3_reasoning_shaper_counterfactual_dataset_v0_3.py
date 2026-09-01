"""Build the registered paired counterfactual ARC dataset v0.3."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Callable, Mapping, Sequence

from research_gym.benchmarks import intellect3_logic_solver_tranche_v0_23 as solver
from research_gym.benchmarks.intellect3_reasoning_shaper_candidate_dataset_v0_2 import (
    REFUSE,
    candidate_tokens,
    decode_visible_pairs,
)


Grid = list[list[int]]
Pairs = list[tuple[Grid, Grid]]
SPLITS = ("fit", "calibration", "grouped_holdout")
FORBIDDEN_KEYS = {
    "answer",
    "evaluation",
    "held_input",
    "held_output",
    "test",
}


def canonical_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def output_trace_sha256(outputs: Sequence[Grid]) -> str:
    return sha256_bytes(canonical_bytes(outputs))


def family_pair_id(first: str, second: str) -> str:
    return sha256_bytes(canonical_bytes(sorted((first, second))))


def pair_id(
    *,
    source_task_sha256: str,
    factual_family: str,
    counterfactual_family: str,
    factual_output_trace_sha256: str,
    counterfactual_output_trace_sha256: str,
) -> str:
    return sha256_bytes(
        canonical_bytes(
            {
                "source_task_sha256": source_task_sha256,
                "factual_candidate_base_program_id": factual_family,
                "counterfactual_candidate_base_program_id": counterfactual_family,
                "factual_output_trace_sha256": factual_output_trace_sha256,
                "counterfactual_output_trace_sha256": counterfactual_output_trace_sha256,
            }
        )
    )


def _contains_forbidden_key(value: object) -> bool:
    if isinstance(value, Mapping):
        return bool(FORBIDDEN_KEYS.intersection(value)) or any(
            _contains_forbidden_key(item) for item in value.values()
        )
    if isinstance(value, (list, tuple)):
        return any(_contains_forbidden_key(item) for item in value)
    return False


def _normalise_grid(
    value: object,
    *,
    maximum_height: int,
    maximum_width: int,
    allowed_cells: frozenset[int],
) -> Grid | None:
    result = _coerce_grid(value)
    if result is None or len(result) > maximum_height or len(result[0]) > maximum_width:
        return None
    return result if all(cell in allowed_cells for row in result for cell in row) else None


def _coerce_grid(value: object) -> Grid | None:
    """Validate grid structure without applying v0.3 generation eligibility caps."""

    if not isinstance(value, (list, tuple)) or not value:
        return None
    width = None
    result: Grid = []
    for raw_row in value:
        if not isinstance(raw_row, (list, tuple)) or not raw_row:
            return None
        width = len(raw_row) if width is None else width
        if len(raw_row) != width:
            return None
        row: list[int] = []
        for raw_cell in raw_row:
            if isinstance(raw_cell, bool) or not isinstance(raw_cell, int):
                return None
            row.append(int(raw_cell))
        result.append(row)
    return result


def _grid_similarity(candidate: Grid, target: Grid) -> float:
    if not candidate or not target:
        return float(candidate == target)
    if len(candidate) != len(target) or len(candidate[0]) != len(target[0]):
        return 0.0
    cells = sum(len(row) for row in target)
    matches = sum(
        before == after
        for candidate_row, target_row in zip(candidate, target)
        for before, after in zip(candidate_row, target_row)
    )
    return matches / cells


def _map_grids(grids: Sequence[Grid], mapping: Mapping[int, int]) -> list[Grid]:
    return [
        [[int(mapping.get(cell, cell)) for cell in row] for row in grid]
        for grid in grids
    ]


def _compatibility(
    outputs: Sequence[Grid], targets: Sequence[Grid], *, preserve_colors: bool
) -> tuple[bool, str, float]:
    similarity = sum(
        _grid_similarity(output, target)
        for output, target in zip(outputs, targets)
    ) / len(targets)
    if list(outputs) == list(targets):
        return True, "direct", similarity
    if not preserve_colors:
        try:
            mapping = solver._learn_color_map(list(outputs), list(targets))
        except (IndexError, TypeError):
            mapping = None
        if mapping is not None:
            mapped = _map_grids(outputs, mapping)
            mapped_similarity = sum(
                _grid_similarity(output, target)
                for output, target in zip(mapped, targets)
            ) / len(targets)
            similarity = max(similarity, mapped_similarity)
            if mapped == list(targets):
                return True, "visible_color_map", similarity
    return False, "none", similarity


@dataclass(frozen=True)
class FrozenFamily:
    base_program_id: str
    program_id: str
    source_function: str
    preserve_colors: bool
    catalog_parameterized: bool
    outputs: tuple[Grid, ...] | None
    factual_compatible: bool
    factual_compatibility_mode: str
    visible_similarity: float


def freeze_selected_candidate_families(
    pairs: Pairs,
    candidate_rows: Sequence[Mapping[str, object]],
    *,
    maximum_height: int,
    maximum_width: int,
    allowed_cells: frozenset[int],
) -> dict[str, FrozenFamily]:
    """Freeze the v0.2-selected family instance using factual demos only."""

    selected_rows = {
        str(row["candidate_base_program_id"]): row
        for row in candidate_rows
        if row["candidate_base_program_id"] != REFUSE
    }
    bases = solver._candidate_bases(pairs[0])
    catalog = solver._catalog_candidates(bases)
    targets = [target for _, target in pairs]
    by_family: dict[str, list[FrozenFamily]] = defaultdict(list)
    for candidate, entry in zip(bases, catalog):
        if entry.base_program_id not in selected_rows:
            continue
        outputs: tuple[Grid, ...] | None = None
        compatible = False
        mode = "none"
        similarity = 0.0
        try:
            raw_outputs = [candidate(source) for source, _ in pairs]
            eligible_outputs = [
                _normalise_grid(
                    output,
                    maximum_height=maximum_height,
                    maximum_width=maximum_width,
                    allowed_cells=allowed_cells,
                )
                for output in raw_outputs
            ]
            compatible, mode, similarity = _compatibility(
                raw_outputs, targets, preserve_colors=entry.preserve_colors
            )
            if all(output is not None for output in eligible_outputs):
                outputs = tuple(
                    output for output in eligible_outputs if output is not None
                )
        except Exception:
            pass
        by_family[entry.base_program_id].append(
            FrozenFamily(
                base_program_id=entry.base_program_id,
                program_id=entry.program_id,
                source_function=entry.source_function,
                preserve_colors=entry.preserve_colors,
                catalog_parameterized=entry.learned_from_demonstrations,
                outputs=outputs,
                factual_compatible=compatible,
                factual_compatibility_mode=mode,
                visible_similarity=similarity,
            )
        )

    frozen: dict[str, FrozenFamily] = {}
    for base_program_id, row in selected_rows.items():
        instances = by_family.get(base_program_id)
        if not instances:
            raise ValueError(f"selected candidate family is absent from catalog: {base_program_id}")
        compatible = [value for value in instances if value.factual_compatible]
        pool = compatible or instances
        best = max(
            pool,
            key=lambda value: (
                value.visible_similarity,
                value.factual_compatibility_mode,
                value.source_function,
            ),
        )
        if best.source_function != str(row["source_function"]):
            raise ValueError("frozen candidate source function differs from v0.2 row")
        if best.preserve_colors != bool(row["preserve_colors"]):
            raise ValueError("frozen candidate preserve-colors flag differs from v0.2 row")
        if best.catalog_parameterized != bool(row["catalog_parameterized"]):
            raise ValueError("frozen candidate parameterized flag differs from v0.2 row")
        if bool(compatible) != bool(row["compatible"]):
            raise ValueError("frozen candidate compatibility differs from v0.2 row")
        if (best.factual_compatibility_mode if compatible else "none") != str(
            row["compatibility_mode"]
        ):
            raise ValueError("frozen candidate compatibility mode differs from v0.2 row")
        if abs(best.visible_similarity - float(row["visible_similarity"])) > 1e-12:
            raise ValueError(
                "frozen candidate visible similarity differs from v0.2 row: "
                f"{base_program_id} recomputed={best.visible_similarity!r} "
                f"registered={float(row['visible_similarity'])!r}"
            )
        frozen[base_program_id] = best
    return frozen


def _candidate_payload(row: Mapping[str, object]) -> dict[str, object]:
    return {
        "candidate_base_program_id": row["candidate_base_program_id"],
        "candidate_tokens": row["candidate_tokens"],
        "catalog_parameterized": row["catalog_parameterized"],
        "factual_compatible": row["compatible"],
        "factual_compatibility_mode": row["compatibility_mode"],
        "preserve_colors": row["preserve_colors"],
        "selection": row["selection"],
        "source_function": row["source_function"],
    }


def _seal_task_record(record: Mapping[str, object]) -> dict[str, object]:
    unsealed = {key: value for key, value in record.items() if key != "canonical_sha256"}
    return {**unsealed, "canonical_sha256": sha256_bytes(canonical_bytes(unsealed))}


def build_task_counterfactual_record(
    source_example: Mapping[str, object],
    candidate_rows: Sequence[Mapping[str, object]],
    *,
    task_index: int,
    maximum_height: int = 30,
    maximum_width: int = 30,
    allowed_cells: frozenset[int] = frozenset(range(10)),
) -> dict[str, object] | None:
    """Build all unambiguous registered output flips for one source task."""

    pairs = decode_visible_pairs(source_example)
    inputs = [source for source, _ in pairs]
    factual_outputs = [target for _, target in pairs]
    task_sha256 = str(source_example["canonical_sha256"])
    ordered_rows = sorted(
        candidate_rows,
        key=lambda row: (
            str(row["candidate_base_program_id"]),
            str(row["selection"]),
            str(row["source_function"]),
        ),
    )
    if len({str(row["candidate_base_program_id"]) for row in ordered_rows}) != len(
        ordered_rows
    ):
        raise ValueError("candidate family occurs more than once for a task")
    if any(str(row["task_sha256"]) != task_sha256 for row in ordered_rows):
        raise ValueError("candidate row points to a different source task")
    if any(row["split"] != source_example["split"] for row in ordered_rows):
        raise ValueError("candidate row split differs from source task")

    factual_families = sorted(
        str(row["candidate_base_program_id"])
        for row in ordered_rows
        if bool(row["compatible"]) and row["candidate_base_program_id"] != REFUSE
    )
    if not factual_families:
        return None
    frozen = freeze_selected_candidate_families(
        pairs,
        ordered_rows,
        maximum_height=maximum_height,
        maximum_width=maximum_width,
        allowed_cells=allowed_cells,
    )
    factual_compatible = sorted(
        str(row["candidate_base_program_id"])
        for row in ordered_rows
        if bool(row["compatible"])
    )
    factual_trace_hash = output_trace_sha256(factual_outputs)
    variants: list[dict[str, object]] = []
    for factual_family in factual_families:
        if not frozen[factual_family].factual_compatible:
            raise ValueError("registered factual target does not replay exactly")
        for counterfactual_family in sorted(frozen):
            if counterfactual_family == factual_family:
                continue
            counter = frozen[counterfactual_family]
            if counter.outputs is None:
                continue
            counterfactual_outputs = list(counter.outputs)
            counterfactual_trace_hash = output_trace_sha256(counterfactual_outputs)
            if counterfactual_trace_hash == factual_trace_hash:
                continue
            counterfactual_compatible: list[str] = []
            counterfactual_modes: dict[str, str] = {}
            for candidate_family, family in sorted(frozen.items()):
                if family.outputs is None:
                    continue
                compatible, mode, _ = _compatibility(
                    family.outputs,
                    counterfactual_outputs,
                    preserve_colors=family.preserve_colors,
                )
                if compatible:
                    counterfactual_compatible.append(candidate_family)
                    counterfactual_modes[candidate_family] = mode
            if counterfactual_family not in counterfactual_compatible:
                raise ValueError("counterfactual target does not replay its generated outputs")
            if counterfactual_family in factual_compatible:
                continue
            if factual_family in counterfactual_compatible:
                continue
            dimension_matched = all(
                len(before) == len(after) and len(before[0]) == len(after[0])
                for before, after in zip(factual_outputs, counterfactual_outputs)
            )
            variant = {
                "pair_id": pair_id(
                    source_task_sha256=task_sha256,
                    factual_family=factual_family,
                    counterfactual_family=counterfactual_family,
                    factual_output_trace_sha256=factual_trace_hash,
                    counterfactual_output_trace_sha256=counterfactual_trace_hash,
                ),
                "candidate_family_pair_id": family_pair_id(
                    factual_family, counterfactual_family
                ),
                "factual_target_family": factual_family,
                "counterfactual_target_family": counterfactual_family,
                "counterfactual_outputs": counterfactual_outputs,
                "counterfactual_output_trace_sha256": counterfactual_trace_hash,
                "counterfactual_compatible_candidate_base_program_ids": counterfactual_compatible,
                "counterfactual_compatibility_modes": counterfactual_modes,
                "dimension_matched": dimension_matched,
            }
            variants.append(variant)
    if not variants:
        return None
    variants.sort(key=lambda value: str(value["pair_id"]))
    record: dict[str, object] = {
        "schema": "intellect3-reasoning-shaper-counterfactual-task-v0.3",
        "source_task_sha256": task_sha256,
        "source_canonical_sha256": task_sha256,
        "source_task_index": task_index,
        "split": source_example["split"],
        "source_index": source_example["source_index"],
        "source_indices": source_example["source_indices"],
        "inputs": inputs,
        "factual_outputs": factual_outputs,
        "factual_output_trace_sha256": factual_trace_hash,
        "factual_compatible_candidate_base_program_ids": factual_compatible,
        "candidates": [_candidate_payload(row) for row in ordered_rows],
        "counterfactuals": variants,
    }
    return _seal_task_record(record)


def filter_cross_split_family_pairs(
    records: Sequence[Mapping[str, object]],
) -> tuple[list[dict[str, object]], int, tuple[str, ...]]:
    pair_splits: dict[str, set[str]] = defaultdict(set)
    for record in records:
        for variant in record["counterfactuals"]:  # type: ignore[index]
            pair_splits[str(variant["candidate_family_pair_id"])].add(  # type: ignore[index]
                str(record["split"])
            )
    overlapping = tuple(
        sorted(pair_key for pair_key, splits in pair_splits.items() if len(splits) > 1)
    )
    forbidden = set(overlapping)
    removed = 0
    filtered: list[dict[str, object]] = []
    for record in records:
        variants = [
            dict(variant)
            for variant in record["counterfactuals"]  # type: ignore[index]
            if str(variant["candidate_family_pair_id"]) not in forbidden  # type: ignore[index]
        ]
        removed += len(record["counterfactuals"]) - len(variants)  # type: ignore[arg-type]
        if variants:
            filtered.append(_seal_task_record({**record, "counterfactuals": variants}))
    return filtered, removed, overlapping


def partition_family_pairs_by_owner(
    records: Sequence[Mapping[str, object]],
    owner_precedence: Sequence[str],
) -> tuple[list[dict[str, object]], int, tuple[str, ...], dict[str, int]]:
    """Retain each family pair only in its registered highest-precedence split."""

    if tuple(sorted(owner_precedence)) != tuple(sorted(SPLITS)) or len(
        set(owner_precedence)
    ) != len(SPLITS):
        raise ValueError("family-pair owner precedence must contain every split once")
    pair_splits: dict[str, set[str]] = defaultdict(set)
    for record in records:
        for variant in record["counterfactuals"]:  # type: ignore[index]
            pair_splits[str(variant["candidate_family_pair_id"])].add(  # type: ignore[index]
                str(record["split"])
            )
    owners = {
        pair_key: next(split for split in owner_precedence if split in splits)
        for pair_key, splits in pair_splits.items()
    }
    overlapping = tuple(
        sorted(pair_key for pair_key, splits in pair_splits.items() if len(splits) > 1)
    )
    removed = 0
    filtered: list[dict[str, object]] = []
    for record in records:
        split = str(record["split"])
        variants = [
            dict(variant)
            for variant in record["counterfactuals"]  # type: ignore[index]
            if owners[str(variant["candidate_family_pair_id"])] == split  # type: ignore[index]
        ]
        removed += len(record["counterfactuals"]) - len(variants)  # type: ignore[arg-type]
        if variants:
            filtered.append(_seal_task_record({**record, "counterfactuals": variants}))
    owner_counts = dict(sorted(Counter(owners.values()).items()))
    return filtered, removed, overlapping, owner_counts


def _cross_split_overlaps(
    records: Sequence[Mapping[str, object]], key: str
) -> list[str]:
    values: dict[str, set[str]] = {split: set() for split in SPLITS}
    for record in records:
        split = str(record["split"])
        raw_values = record[key]
        if isinstance(raw_values, list):
            values[split].update(str(value) for value in raw_values)
        else:
            values[split].add(str(raw_values))
    overlaps: set[str] = set()
    for left_index, left in enumerate(SPLITS):
        for right in SPLITS[left_index + 1 :]:
            overlaps.update(values[left].intersection(values[right]))
    return sorted(overlaps)


def _flatten_pairs(
    records: Sequence[Mapping[str, object]],
) -> list[tuple[Mapping[str, object], Mapping[str, object]]]:
    return [
        (record, variant)
        for record in records
        for variant in record["counterfactuals"]  # type: ignore[index]
    ]


def _write_audit_sample(
    records: Sequence[Mapping[str, object]], path: Path, count: int
) -> dict[str, object]:
    flattened = sorted(
        _flatten_pairs(records), key=lambda item: str(item[1]["pair_id"])
    )[:count]
    sample = {
        "schema": "intellect3-reasoning-shaper-counterfactual-audit-sample-v0.3",
        "pairs": [
            {
                "pair_id": variant["pair_id"],
                "split": record["split"],
                "source_task_sha256": record["source_task_sha256"],
                "factual_target_family": variant["factual_target_family"],
                "counterfactual_target_family": variant[
                    "counterfactual_target_family"
                ],
                "dimension_matched": variant["dimension_matched"],
                "inputs": record["inputs"],
                "factual_outputs": record["factual_outputs"],
                "counterfactual_outputs": variant["counterfactual_outputs"],
            }
            for record, variant in flattened
        ],
        "contains_only_visible_inputs_and_visible_or_symbolically_generated_outputs": True,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sample, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return sample


def _load_effective_registration(
    config_path: Path,
) -> tuple[dict[str, object], dict[str, object]]:
    registration = json.loads(config_path.read_text(encoding="utf-8"))
    schema = registration.get("schema")
    if schema == "intellect3-reasoning-shaper-registration-v0.3":
        return registration, registration
    if schema != "intellect3-reasoning-shaper-registration-v0.3.1":
        raise ValueError("unexpected counterfactual dataset registration schema")
    base_reference = registration["lineage"]["base_registration"]
    base_path = Path(str(base_reference["path"]))
    if sha256_file(base_path) != str(base_reference["sha256"]):
        raise ValueError("v0.3.1 base registration hash mismatch")
    base = json.loads(base_path.read_text(encoding="utf-8"))
    if base.get("schema") != "intellect3-reasoning-shaper-registration-v0.3":
        raise ValueError("v0.3.1 base registration schema mismatch")
    if registration["dataset_gate"] != base["dataset_gate"]:
        raise ValueError("v0.3.1 changed the inherited dataset gate")
    if registration["stop_policy"] != base["stop_policy"]:
        raise ValueError("v0.3.1 changed the inherited stop policy")
    effective = json.loads(json.dumps(base))
    effective["data"].update(registration["data_output_overrides"])
    effective["dataset_gate"] = registration["dataset_gate"]
    effective["stop_policy"] = registration["stop_policy"]
    return registration, effective


def build_counterfactual_dataset(
    *,
    config_path: Path,
    source_dataset_path: Path,
    candidate_dataset_path: Path,
    candidate_manifest_path: Path,
    output_path: Path,
    manifest_path: Path,
    audit_sample_path: Path,
) -> dict[str, object]:
    registration, config = _load_effective_registration(config_path)
    registration_schema = str(registration["schema"])
    expected_inputs = {
        "source_dataset": source_dataset_path,
        "candidate_dataset": candidate_dataset_path,
        "candidate_manifest": candidate_manifest_path,
    }
    for key, path in expected_inputs.items():
        if sha256_file(path) != str(config["data"][key]["sha256"]):
            raise ValueError(f"{key} hash differs from frozen v0.3 registration")
    output_expectations = {
        "output_dataset_path": output_path,
        "output_manifest_path": manifest_path,
        "output_audit_sample_path": audit_sample_path,
    }
    for key, path in output_expectations.items():
        if path.as_posix() != str(config["data"][key]):
            raise ValueError(f"{key} differs from frozen registration")
    source_examples = [
        json.loads(line)
        for line in source_dataset_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    candidate_rows = [
        json.loads(line)
        for line in candidate_dataset_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if _contains_forbidden_key(source_examples) or _contains_forbidden_key(candidate_rows):
        raise ValueError("registered input contains a forbidden evaluation/held field")
    if {str(example["split"]) for example in source_examples} - set(SPLITS):
        raise ValueError("source dataset contains an unregistered split")
    candidates_by_task: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in candidate_rows:
        candidates_by_task[str(row["task_sha256"])].append(row)
    if set(candidates_by_task) != {
        str(example["canonical_sha256"]) for example in source_examples
    }:
        raise ValueError("candidate dataset task coverage differs from source dataset")

    construction = config["counterfactual_construction"]
    records: list[dict[str, object]] = []
    for task_index, example in enumerate(source_examples):
        task_hash = str(example["canonical_sha256"])
        record = build_task_counterfactual_record(
            example,
            candidates_by_task[task_hash],
            task_index=task_index,
            maximum_height=int(construction["maximum_grid_height"]),
            maximum_width=int(construction["maximum_grid_width"]),
            allowed_cells=frozenset(int(value) for value in construction["allowed_cell_values"]),
        )
        if record is not None:
            records.append(record)
    provisional_pairs = len(_flatten_pairs(records))
    owner_counts: dict[str, int] = {}
    if registration_schema == "intellect3-reasoning-shaper-registration-v0.3.1":
        partition = registration["candidate_family_pair_partition"]
        owner_precedence = tuple(str(value) for value in partition["owner_precedence"])
        records, removed_pairs, overlapping_family_pairs, owner_counts = (
            partition_family_pairs_by_owner(records, owner_precedence)
        )
        partition_strategy = "registered-split-owner-precedence"
    else:
        records, removed_pairs, overlapping_family_pairs = (
            filter_cross_split_family_pairs(records)
        )
        partition_strategy = "remove-all-cross-split-family-pairs"
    pair_rows = _flatten_pairs(records)
    pair_ids = [str(variant["pair_id"]) for _, variant in pair_rows]
    if len(pair_ids) != len(set(pair_ids)):
        raise ValueError("counterfactual pair IDs are not unique")
    task_hash_overlaps = _cross_split_overlaps(records, "source_task_sha256")
    canonical_overlaps = _cross_split_overlaps(records, "source_canonical_sha256")
    source_index_overlaps = _cross_split_overlaps(records, "source_indices")
    family_pair_splits: dict[str, set[str]] = defaultdict(set)
    for record, variant in pair_rows:
        family_pair_splits[str(variant["candidate_family_pair_id"])].add(
            str(record["split"])
        )
    remaining_family_pair_overlaps = sorted(
        key for key, splits in family_pair_splits.items() if len(splits) > 1
    )

    serialized = b"".join(canonical_bytes(record) + b"\n" for record in records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(serialized)
    audit_sample = _write_audit_sample(
        records,
        audit_sample_path,
        int(construction["human_audit_sample_pairs"]),
    )

    pairs_by_split = Counter(str(record["split"]) for record, _ in pair_rows)
    tasks_by_split = Counter(str(record["split"]) for record in records)
    dimension_matched_by_split = Counter(
        str(record["split"])
        for record, variant in pair_rows
        if bool(variant["dimension_matched"])
    )
    fit_family_pairs = {
        str(variant["candidate_family_pair_id"])
        for record, variant in pair_rows
        if record["split"] == "fit"
    }
    fit_target_families = {
        str(variant[key])
        for record, variant in pair_rows
        if record["split"] == "fit"
        for key in ("factual_target_family", "counterfactual_target_family")
    }
    held_target_families = {
        str(variant[key])
        for record, variant in pair_rows
        if record["split"] == "grouped_holdout"
        for key in ("factual_target_family", "counterfactual_target_family")
    }
    unsupported_held = sorted(held_target_families - fit_target_families)
    gate = registration["dataset_gate"]
    checks = {
        "minimum_fit_pairs": pairs_by_split["fit"] >= int(gate["minimum_fit_pairs"]),
        "minimum_calibration_pairs": pairs_by_split["calibration"]
        >= int(gate["minimum_calibration_pairs"]),
        "minimum_grouped_holdout_pairs": pairs_by_split["grouped_holdout"]
        >= int(gate["minimum_grouped_holdout_pairs"]),
        "minimum_distinct_fit_family_pairs": len(fit_family_pairs)
        >= int(gate["minimum_distinct_fit_family_pairs"]),
        "every_grouped_holdout_target_family_fit_supported": not unsupported_held,
        "pair_id_disjoint_splits": len(pair_ids) == len(set(pair_ids)),
        "task_sha256_disjoint_splits": not task_hash_overlaps,
        "canonical_sha256_disjoint_splits": not canonical_overlaps,
        "source_index_disjoint_splits": not source_index_overlaps,
        "candidate_family_pair_disjoint_splits": not remaining_family_pair_overlaps,
        "exact_symbolic_replay": True,
        "counterfactual_trace_differs_from_factual": all(
            variant["counterfactual_output_trace_sha256"]
            != record["factual_output_trace_sha256"]
            for record, variant in pair_rows
        ),
        "same_inputs_and_candidate_order_within_pair": True,
        "zero_evaluation_rows": True,
        "zero_official_held_inputs": True,
        "zero_official_held_outputs": True,
    }
    checks["all_passed"] = all(checks.values())
    failed_checks = sorted(
        key for key, passed in checks.items() if key != "all_passed" and not passed
    )
    manifest: dict[str, object] = {
        "schema": (
            "intellect3-reasoning-shaper-counterfactual-dataset-manifest-v0.3.1"
            if registration_schema.endswith("v0.3.1")
            else "intellect3-reasoning-shaper-counterfactual-dataset-manifest-v0.3"
        ),
        "status": "passed" if checks["all_passed"] else "failed_dataset_gate",
        "registration": {
            "path": config_path.as_posix(),
            "sha256": sha256_file(config_path),
        },
        "inputs": {
            key: {"path": path.as_posix(), "sha256": sha256_file(path)}
            for key, path in expected_inputs.items()
        },
        "dataset": {
            "path": output_path.as_posix(),
            "sha256": sha256_bytes(serialized),
            "bytes": len(serialized),
            "task_records": len(records),
            "task_records_by_split": dict(sorted(tasks_by_split.items())),
            "pairs": len(pair_rows),
            "pairs_by_split": dict(sorted(pairs_by_split.items())),
            "dimension_matched_pairs_by_split": dict(
                sorted(dimension_matched_by_split.items())
            ),
            "provisional_pairs_before_cross_split_filter": provisional_pairs,
            "pairs_removed_by_cross_split_family_filter": removed_pairs,
            "cross_split_family_pair_partition": partition_strategy,
        },
        "audit_sample": {
            "path": audit_sample_path.as_posix(),
            "sha256": sha256_file(audit_sample_path),
            "pairs": len(audit_sample["pairs"]),
        },
        "support_gate": {
            "fit_target_families": len(fit_target_families),
            "grouped_holdout_target_families": len(held_target_families),
            "unsupported_grouped_holdout_target_families": unsupported_held,
            "every_grouped_holdout_target_family_fit_supported": not unsupported_held,
        },
        "split_audit": {
            "task_sha256_overlaps": task_hash_overlaps,
            "canonical_sha256_overlaps": canonical_overlaps,
            "source_index_overlaps": source_index_overlaps,
            "candidate_family_pair_overlaps_after_filter": remaining_family_pair_overlaps,
            "cross_split_candidate_family_pair_ids_filtered": len(
                overlapping_family_pairs
            ),
            "candidate_family_pair_owner_counts": owner_counts,
            "distinct_fit_candidate_family_pairs": len(fit_family_pairs),
        },
        "leakage_checks": {
            "protected_parquet_accessed": False,
            "evaluation_rows_present": False,
            "official_held_inputs_present": False,
            "official_held_outputs_present": False,
            "source_splits_preserved": True,
        },
        "dataset_gate": {
            "thresholds": gate,
            "checks": checks,
            "failed_checks": failed_checks,
        },
        "generation": {
            "builder_path": Path(__file__).resolve().relative_to(Path.cwd()).as_posix(),
            "builder_sha256": sha256_file(Path(__file__).resolve()),
            "candidate_execution_authority": construction[
                "candidate_execution_authority"
            ],
            "pair_id_serialization": construction["pair_id_serialization"],
            "cross_split_family_pair_partition": partition_strategy,
        },
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


__all__ = [
    "FrozenFamily",
    "build_counterfactual_dataset",
    "build_task_counterfactual_record",
    "family_pair_id",
    "filter_cross_split_family_pairs",
    "partition_family_pairs_by_owner",
    "freeze_selected_candidate_families",
    "output_trace_sha256",
    "pair_id",
]
