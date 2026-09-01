"""Build the sealed candidate-conditioned ARC reasoning dataset v0.2."""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from typing import Callable, Mapping, Sequence

from research_gym.benchmarks import intellect3_logic_solver_tranche_v0_23 as solver


Grid = list[list[int]]
Pairs = list[tuple[Grid, Grid]]
REFUSE = "REFUSE"


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def candidate_tokens(base_program_id: str, *, preserve_colors: bool, learned: bool) -> list[str]:
    if base_program_id == REFUSE:
        return ["refuse"]
    name = base_program_id.split("/", 1)[-1]
    tokens = [value.lower() for value in re.findall(r"[A-Za-z]+|\d+", name)]
    tokens.extend(
        (
            "preserve-colors" if preserve_colors else "color-map-eligible",
            "catalog-parameterized" if learned else "catalog-direct",
        )
    )
    return tokens


def decode_visible_pairs(example: Mapping[str, object]) -> Pairs:
    return [
        (
            [[int(cell) for cell in row] for row in pair["input"]["colors"]],
            [[int(cell) for cell in row] for row in pair["output"]["colors"]],
        )
        for pair in example["pairs"]  # type: ignore[union-attr]
    ]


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


def evaluate_candidate_families(pairs: Pairs) -> list[dict[str, object]]:
    """Score stable candidate families using visible demonstrations only."""

    bases = solver._candidate_bases(pairs[0])
    catalog = solver._catalog_candidates(bases)
    targets = [target for _, target in pairs]
    by_family: dict[str, list[dict[str, object]]] = defaultdict(list)
    for candidate, entry in zip(bases, catalog):
        mode = "none"
        similarity = 0.0
        compatible = False
        try:
            transformed = [candidate(source) for source, _ in pairs]
            similarity = sum(
                _grid_similarity(value, target)
                for value, target in zip(transformed, targets)
            ) / len(targets)
            if transformed == targets:
                compatible = True
                mode = "direct"
            elif not entry.preserve_colors:
                mapping = solver._learn_color_map(transformed, targets)
                if mapping is not None:
                    mapped = _map_grids(transformed, mapping)
                    mapped_similarity = sum(
                        _grid_similarity(value, target)
                        for value, target in zip(mapped, targets)
                    ) / len(targets)
                    similarity = max(similarity, mapped_similarity)
                    if mapped == targets:
                        compatible = True
                        mode = "visible_color_map"
        except Exception:
            pass
        by_family[entry.base_program_id].append(
            {
                "compatible": compatible,
                "compatibility_mode": mode,
                "visible_similarity": similarity,
                "preserve_colors": entry.preserve_colors,
                "catalog_parameterized": entry.learned_from_demonstrations,
                "source_function": entry.source_function,
            }
        )

    families = []
    for base_program_id in sorted(by_family):
        instances = by_family[base_program_id]
        compatible_instances = [value for value in instances if value["compatible"]]
        best = max(
            compatible_instances or instances,
            key=lambda value: (
                float(value["visible_similarity"]),
                str(value["compatibility_mode"]),
                str(value["source_function"]),
            ),
        )
        families.append(
            {
                "base_program_id": base_program_id,
                "candidate_tokens": candidate_tokens(
                    base_program_id,
                    preserve_colors=bool(best["preserve_colors"]),
                    learned=bool(best["catalog_parameterized"]),
                ),
                "compatible": bool(compatible_instances),
                "compatibility_mode": (
                    str(best["compatibility_mode"])
                    if compatible_instances
                    else "none"
                ),
                "visible_similarity": float(best["visible_similarity"]),
                "catalog_instances": len(instances),
                "preserve_colors": bool(best["preserve_colors"]),
                "catalog_parameterized": bool(best["catalog_parameterized"]),
                "source_function": str(best["source_function"]),
            }
        )
    return families


def select_candidate_examples(
    families: Sequence[Mapping[str, object]],
    *,
    task_sha256: str,
    maximum_hard_negatives: int,
    maximum_easy_negatives: int,
) -> list[dict[str, object]]:
    positives = [dict(value) for value in families if value["compatible"]]
    negatives = [dict(value) for value in families if not value["compatible"]]
    if not positives:
        positives = [
            {
                "base_program_id": REFUSE,
                "candidate_tokens": ["refuse"],
                "compatible": True,
                "compatibility_mode": "refuse",
                "visible_similarity": 1.0,
                "catalog_instances": 0,
                "preserve_colors": False,
                "catalog_parameterized": False,
                "source_function": "REFUSE",
            }
        ]
    positives.sort(key=lambda value: str(value["base_program_id"]))
    hard = sorted(
        negatives,
        key=lambda value: (
            -float(value["visible_similarity"]),
            str(value["base_program_id"]),
        ),
    )[:maximum_hard_negatives]
    hard_ids = {str(value["base_program_id"]) for value in hard}
    remaining = [
        value for value in negatives if str(value["base_program_id"]) not in hard_ids
    ]
    easy = sorted(
        remaining,
        key=lambda value: (
            _sha256_bytes(
                f"{task_sha256}\0{value['base_program_id']}\0easy".encode("utf-8")
            ),
            str(value["base_program_id"]),
        ),
    )[:maximum_easy_negatives]
    selected = []
    for selection, values in (("positive", positives), ("hard_negative", hard), ("easy_negative", easy)):
        for value in values:
            selected.append({**value, "selection": selection})
    return selected


def build_candidate_dataset(
    *,
    config_path: Path,
    source_dataset_path: Path,
    output_path: Path,
    manifest_path: Path,
) -> dict[str, object]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config["schema"] != "intellect3-reasoning-shaper-registration-v0.2":
        raise ValueError("unexpected candidate-dataset registration schema")
    expected_source_hash = str(config["data"]["source_dataset_sha256"])
    actual_source_hash = _sha256_file(source_dataset_path)
    if actual_source_hash != expected_source_hash:
        raise ValueError("source reasoning-shaper dataset hash mismatch")
    source_examples = [
        json.loads(line)
        for line in source_dataset_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    forbidden = {"test", "held_input", "held_output", "evaluation", "answer"}
    if any(forbidden.intersection(example) for example in source_examples):
        raise ValueError("source dataset contains a forbidden held/evaluation field")
    allowed_splits = {"fit", "calibration", "grouped_holdout"}
    if {str(example["split"]) for example in source_examples} - allowed_splits:
        raise ValueError("source dataset contains an unregistered split")

    maximum_hard = int(config["data"]["maximum_hard_negatives_per_task"])
    maximum_easy = int(config["data"]["maximum_easy_negatives_per_task"])
    rows: list[dict[str, object]] = []
    for task_index, example in enumerate(source_examples):
        task_sha256 = str(example["canonical_sha256"])
        families = evaluate_candidate_families(decode_visible_pairs(example))
        selected = select_candidate_examples(
            families,
            task_sha256=task_sha256,
            maximum_hard_negatives=maximum_hard,
            maximum_easy_negatives=maximum_easy,
        )
        for candidate in selected:
            row: dict[str, object] = {
                "task_sha256": task_sha256,
                "task_index": task_index,
                "split": example["split"],
                "source_index": example["source_index"],
                "source_indices": example["source_indices"],
                "candidate_base_program_id": candidate["base_program_id"],
                "candidate_tokens": candidate["candidate_tokens"],
                "compatible": candidate["compatible"],
                "compatibility_mode": candidate["compatibility_mode"],
                "visible_similarity": candidate["visible_similarity"],
                "catalog_instances": candidate["catalog_instances"],
                "preserve_colors": candidate["preserve_colors"],
                "catalog_parameterized": candidate["catalog_parameterized"],
                "source_function": candidate["source_function"],
                "selection": candidate["selection"],
            }
            row["canonical_sha256"] = _sha256_bytes(_canonical_bytes(row))
            rows.append(row)
    if len(rows) > int(config["data"]["maximum_candidate_examples"]):
        raise ValueError("candidate-conditioned dataset exceeds registered cap")
    if len({str(row["canonical_sha256"]) for row in rows}) != len(rows):
        raise ValueError("candidate-conditioned rows are not canonically unique")
    serialized = b"".join(_canonical_bytes(row) + b"\n" for row in rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(serialized)

    selection_counts = Counter(str(row["selection"]) for row in rows)
    split_counts = Counter(str(row["split"]) for row in rows)
    positive_counts = Counter(
        str(row["candidate_base_program_id"])
        for row in rows
        if bool(row["compatible"])
    )
    fit_positive_families = {
        str(row["candidate_base_program_id"])
        for row in rows
        if row["split"] == "fit" and bool(row["compatible"])
    }
    held_positive_families = {
        str(row["candidate_base_program_id"])
        for row in rows
        if row["split"] == "grouped_holdout" and bool(row["compatible"])
    }
    unsupported = sorted(held_positive_families - fit_positive_families)
    manifest: dict[str, object] = {
        "schema": "intellect3-reasoning-shaper-candidate-dataset-manifest-v0.2",
        "registration": {
            "path": config_path.as_posix(),
            "sha256": _sha256_file(config_path),
        },
        "source_dataset": {
            "path": source_dataset_path.as_posix(),
            "sha256": actual_source_hash,
            "tasks": len(source_examples),
        },
        "candidate_dataset": {
            "path": output_path.as_posix(),
            "sha256": _sha256_bytes(serialized),
            "bytes": len(serialized),
            "examples": len(rows),
            "examples_by_split": dict(sorted(split_counts.items())),
            "examples_by_selection": dict(sorted(selection_counts.items())),
            "compatible_examples": sum(bool(row["compatible"]) for row in rows),
            "incompatible_examples": sum(not bool(row["compatible"]) for row in rows),
            "candidate_family_vocabulary": sorted(
                {str(row["candidate_base_program_id"]) for row in rows}
            ),
            "candidate_token_vocabulary": sorted(
                {str(token) for row in rows for token in row["candidate_tokens"]}
            ),
            "compatible_examples_by_family": dict(sorted(positive_counts.items())),
        },
        "support_gate": {
            "fit_positive_families": len(fit_positive_families),
            "grouped_holdout_positive_families": len(held_positive_families),
            "unsupported_grouped_holdout_positive_families": unsupported,
            "all_grouped_holdout_positive_families_fit_supported": not unsupported,
        },
        "leakage_checks": {
            "evaluation_rows_present": False,
            "official_held_inputs_present": False,
            "official_held_outputs_present": False,
            "source_splits_preserved": True,
        },
        "generation": {
            "maximum_hard_negatives_per_task": maximum_hard,
            "maximum_easy_negatives_per_task": maximum_easy,
            "deterministic_easy_negative_key": "sha256(task_sha256\\0base_program_id\\0easy)",
            "builder_path": Path(__file__).resolve().relative_to(Path.cwd()).as_posix(),
            "builder_sha256": _sha256_file(Path(__file__).resolve()),
        },
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


__all__ = [
    "build_candidate_dataset",
    "candidate_tokens",
    "decode_visible_pairs",
    "evaluate_candidate_families",
    "select_candidate_examples",
]
