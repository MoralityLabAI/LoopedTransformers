"""Paired output-causal training for candidate reasoning shaper v0.3.1."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import time
from typing import Mapping, Sequence

try:
    import torch
    from torch import Tensor, nn
    from torch.nn import functional as F
except ImportError as exc:  # pragma: no cover
    raise ImportError("counterfactual candidate training requires the neural extra") from exc

from .candidate_reasoning_shaper import (
    CandidateReasoningConfig,
    CandidateReasoningOutput,
    CandidateReasoningShaper,
)
from .reasoning_shaper_training import peak_rss_bytes, tensorize_examples


SPLITS = ("fit", "calibration", "grouped_holdout")
FORBIDDEN_KEYS = {"answer", "evaluation", "held_input", "held_output", "test"}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _trace_hash(outputs: object) -> str:
    return hashlib.sha256(_canonical_bytes(outputs)).hexdigest()


def _contains_forbidden_key(value: object) -> bool:
    if isinstance(value, Mapping):
        return bool(FORBIDDEN_KEYS.intersection(value)) or any(
            _contains_forbidden_key(item) for item in value.values()
        )
    if isinstance(value, (list, tuple)):
        return any(_contains_forbidden_key(item) for item in value)
    return False


@dataclass(frozen=True)
class CounterfactualPair:
    record: Mapping[str, object]
    variant: Mapping[str, object]

    @property
    def pair_id(self) -> str:
        return str(self.variant["pair_id"])

    @property
    def split(self) -> str:
        return str(self.record["split"])


@dataclass(frozen=True)
class CounterfactualCorpus:
    records: tuple[dict[str, object], ...]
    pairs: tuple[CounterfactualPair, ...]
    token_vocabulary: tuple[str, ...]
    registration_sha256: str
    dataset_sha256: str
    manifest_sha256: str
    candidate_manifest_sha256: str

    @property
    def token_to_index(self) -> dict[str, int]:
        return {token: index + 1 for index, token in enumerate(self.token_vocabulary)}

    def split_pairs(self, split: str) -> tuple[CounterfactualPair, ...]:
        if split not in SPLITS:
            raise ValueError(f"counterfactual corpus split is sealed: {split}")
        return tuple(pair for pair in self.pairs if pair.split == split)


@dataclass(frozen=True)
class CounterfactualBatch:
    colors: Tensor
    cell_mask: Tensor
    grid_shapes: Tensor
    pair_mask: Tensor
    candidate_tokens: Tensor
    candidate_token_mask: Tensor
    candidate_flags: Tensor
    candidate_task_index: Tensor
    candidate_reuse_index: Tensor
    score_reuse_index: Tensor
    shared_input_task_index: Tensor
    labels: Tensor
    factual_target_indices: Tensor
    factual_alternate_indices: Tensor
    counterfactual_target_indices: Tensor
    counterfactual_alternate_indices: Tensor
    factual_member_candidate_indices: tuple[tuple[int, ...], ...]
    counterfactual_member_candidate_indices: tuple[tuple[int, ...], ...]
    pair_ids: tuple[str, ...]
    dimension_matched: tuple[bool, ...]
    candidate_rows: tuple[dict[str, object], ...]

    def model_inputs(self) -> tuple[Tensor, ...]:
        return (
            self.colors,
            self.cell_mask,
            self.grid_shapes,
            self.pair_mask,
            self.candidate_tokens,
            self.candidate_token_mask,
            self.candidate_flags,
        )


@dataclass(frozen=True)
class CounterfactualLoss:
    total: Tensor
    pairwise: Tensor
    binary_cross_entropy: Tensor


@dataclass(frozen=True)
class CounterfactualTrainingRun:
    model: CandidateReasoningShaper
    metrics: dict[str, object]


def load_counterfactual_corpus(
    *, dataset_path: Path, manifest_path: Path, registration_path: Path
) -> CounterfactualCorpus:
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("schema") != (
        "intellect3-reasoning-shaper-counterfactual-dataset-manifest-v0.3.1"
    ):
        raise ValueError("unexpected counterfactual manifest schema")
    if manifest.get("status") != "passed" or not manifest["dataset_gate"]["checks"][
        "all_passed"
    ]:
        raise ValueError("counterfactual manifest did not pass every dataset gate")
    if _sha256(dataset_path) != str(manifest["dataset"]["sha256"]):
        raise ValueError("counterfactual dataset hash mismatch")
    if _sha256(registration_path) != str(manifest["registration"]["sha256"]):
        raise ValueError("counterfactual registration hash mismatch")
    candidate_manifest_reference = manifest["inputs"]["candidate_manifest"]
    candidate_manifest_path = Path(str(candidate_manifest_reference["path"]))
    if _sha256(candidate_manifest_path) != str(candidate_manifest_reference["sha256"]):
        raise ValueError("frozen candidate manifest hash mismatch")
    candidate_manifest = json.loads(candidate_manifest_path.read_text(encoding="utf-8"))
    token_vocabulary = tuple(
        str(value)
        for value in candidate_manifest["candidate_dataset"][
            "candidate_token_vocabulary"
        ]
    )
    records = tuple(
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line
    )
    if len(records) != int(manifest["dataset"]["task_records"]):
        raise ValueError("counterfactual task-record count mismatch")
    if _contains_forbidden_key(records):
        raise ValueError("counterfactual corpus contains held/evaluation data")
    pairs: list[CounterfactualPair] = []
    seen_pair_ids: set[str] = set()
    for record in records:
        if record.get("schema") != "intellect3-reasoning-shaper-counterfactual-task-v0.3":
            raise ValueError("unexpected counterfactual task schema")
        if str(record["split"]) not in SPLITS:
            raise ValueError("counterfactual task has an unregistered split")
        candidates = record["candidates"]
        families = [str(candidate["candidate_base_program_id"]) for candidate in candidates]
        if len(families) != len(set(families)):
            raise ValueError("counterfactual task repeats a candidate family")
        if families != sorted(families):
            raise ValueError("counterfactual candidates are not in registered order")
        factual_compatible = set(
            str(value)
            for value in record["factual_compatible_candidate_base_program_ids"]
        )
        for variant in record["counterfactuals"]:
            pair_identifier = str(variant["pair_id"])
            if pair_identifier in seen_pair_ids:
                raise ValueError("counterfactual pair ID is not unique")
            seen_pair_ids.add(pair_identifier)
            factual_target = str(variant["factual_target_family"])
            counter_target = str(variant["counterfactual_target_family"])
            counter_compatible = set(
                str(value)
                for value in variant[
                    "counterfactual_compatible_candidate_base_program_ids"
                ]
            )
            if factual_target not in factual_compatible or counter_target in factual_compatible:
                raise ValueError("factual member does not have an exclusive registered target")
            if counter_target not in counter_compatible or factual_target in counter_compatible:
                raise ValueError("counterfactual member does not have an exclusive target")
            if factual_target not in families or counter_target not in families:
                raise ValueError("counterfactual target is absent from candidate set")
            if _trace_hash(variant["counterfactual_outputs"]) != str(
                variant["counterfactual_output_trace_sha256"]
            ):
                raise ValueError("counterfactual output trace hash mismatch")
            pairs.append(CounterfactualPair(record, variant))
    if len(pairs) != int(manifest["dataset"]["pairs"]):
        raise ValueError("counterfactual pair count mismatch")
    split_counts = {
        split: sum(pair.split == split for pair in pairs) for split in SPLITS
    }
    for split, count in manifest["dataset"]["pairs_by_split"].items():
        if split_counts[str(split)] != int(count):
            raise ValueError("counterfactual split count mismatch")
    return CounterfactualCorpus(
        records=records,
        pairs=tuple(pairs),
        token_vocabulary=token_vocabulary,
        registration_sha256=_sha256(registration_path),
        dataset_sha256=_sha256(dataset_path),
        manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        candidate_manifest_sha256=_sha256(candidate_manifest_path),
    )


def _grid_payload(colors: object, *, pair_index: int, role: str) -> dict[str, object]:
    grid = [[int(cell) for cell in row] for row in colors]  # type: ignore[union-attr]
    return {
        "colors": grid,
        "column_indices": list(range(len(grid[0]))),
        "height": len(grid),
        "pair_index": pair_index,
        "role": role,
        "row_indices": list(range(len(grid))),
        "width": len(grid[0]),
    }


def _member_task(
    record: Mapping[str, object], outputs: Sequence[object]
) -> dict[str, object]:
    inputs = record["inputs"]
    if len(inputs) != len(outputs):  # type: ignore[arg-type]
        raise ValueError("counterfactual input/output demonstration count differs")
    return {
        "label": "member",
        "pairs": [
            {
                "input": _grid_payload(source, pair_index=index, role="input"),
                "output": _grid_payload(target, pair_index=index, role="output"),
                "pair_index": index,
            }
            for index, (source, target) in enumerate(zip(inputs, outputs))  # type: ignore[arg-type]
        ],
    }


def tensorize_counterfactual_pairs(
    pairs: Sequence[CounterfactualPair],
    corpus: CounterfactualCorpus,
    *,
    output_ablated: bool,
) -> CounterfactualBatch:
    if not pairs:
        raise ValueError("cannot tensorize an empty counterfactual pair batch")
    member_tasks: list[dict[str, object]] = []
    candidate_rows: list[dict[str, object]] = []
    candidate_task_indices: list[int] = []
    labels: list[float] = []
    factual_target_indices: list[int] = []
    factual_alternate_indices: list[int] = []
    counterfactual_target_indices: list[int] = []
    counterfactual_alternate_indices: list[int] = []
    factual_member_candidate_indices: list[tuple[int, ...]] = []
    counterfactual_member_candidate_indices: list[tuple[int, ...]] = []
    token_to_index = corpus.token_to_index
    encoded_token_rows: list[list[int]] = []
    flags: list[list[float]] = []
    candidate_reuse_indices: list[int] = []
    candidate_encoding_index: dict[tuple[tuple[int, ...], tuple[float, ...]], int] = {}
    member_keys: list[tuple[str, str]] = []
    member_source_hashes: list[str] = []
    for pair_index, pair in enumerate(pairs):
        record = pair.record
        variant = pair.variant
        factual_outputs = record["factual_outputs"]
        counter_outputs = (
            factual_outputs if output_ablated else variant["counterfactual_outputs"]
        )
        member_tasks.extend(
            (
                _member_task(record, factual_outputs),  # type: ignore[arg-type]
                _member_task(record, counter_outputs),  # type: ignore[arg-type]
            )
        )
        source_task_sha256 = str(record["source_task_sha256"])
        factual_trace = str(record["factual_output_trace_sha256"])
        counterfactual_trace = (
            factual_trace
            if output_ablated
            else str(variant["counterfactual_output_trace_sha256"])
        )
        member_keys.extend(
            (
                (source_task_sha256, factual_trace),
                (source_task_sha256, counterfactual_trace),
            )
        )
        member_source_hashes.extend((source_task_sha256, source_task_sha256))
        factual_compatible = set(
            str(value)
            for value in record["factual_compatible_candidate_base_program_ids"]
        )
        counter_compatible = set(
            str(value)
            for value in variant[
                "counterfactual_compatible_candidate_base_program_ids"
            ]
        )
        family_indices: dict[tuple[int, str], int] = {}
        member_candidate_indices: list[tuple[int, ...]] = []
        for member_offset, compatible in enumerate(
            (factual_compatible, counter_compatible)
        ):
            task_index = 2 * pair_index + member_offset
            indices: list[int] = []
            for candidate in record["candidates"]:
                family = str(candidate["candidate_base_program_id"])
                row_index = len(candidate_rows)
                family_indices[(member_offset, family)] = row_index
                indices.append(row_index)
                candidate_rows.append(
                    {
                        **candidate,
                        "compatible": family in compatible,
                        "member": "factual" if member_offset == 0 else "counterfactual",
                        "pair_id": pair.pair_id,
                    }
                )
                candidate_task_indices.append(task_index)
                labels.append(float(family in compatible))
                encoded = tuple(
                    token_to_index[str(token)] for token in candidate["candidate_tokens"]
                )
                candidate_flags = (
                    float(bool(candidate["preserve_colors"])),
                    float(bool(candidate["catalog_parameterized"])),
                )
                encoding_key = (encoded, candidate_flags)
                if encoding_key not in candidate_encoding_index:
                    candidate_encoding_index[encoding_key] = len(encoded_token_rows)
                    encoded_token_rows.append(list(encoded))
                    flags.append(list(candidate_flags))
                candidate_reuse_indices.append(candidate_encoding_index[encoding_key])
            member_candidate_indices.append(tuple(indices))
        factual_family = str(variant["factual_target_family"])
        counter_family = str(variant["counterfactual_target_family"])
        factual_target_indices.append(family_indices[(0, factual_family)])
        factual_alternate_indices.append(family_indices[(0, counter_family)])
        counterfactual_target_indices.append(family_indices[(1, counter_family)])
        counterfactual_alternate_indices.append(family_indices[(1, factual_family)])
        factual_member_candidate_indices.append(member_candidate_indices[0])
        counterfactual_member_candidate_indices.append(member_candidate_indices[1])
    logical_task_batch = tensorize_examples(member_tasks, {"member": 0})
    unique_member_index: dict[tuple[str, str], int] = {}
    member_to_unique: list[int] = []
    representatives: list[int] = []
    for logical_index, key in enumerate(member_keys):
        if key not in unique_member_index:
            unique_member_index[key] = len(representatives)
            representatives.append(logical_index)
        member_to_unique.append(unique_member_index[key])
    representative_index = torch.tensor(representatives, dtype=torch.long)
    colors = logical_task_batch.colors.index_select(0, representative_index)
    cell_mask = logical_task_batch.cell_mask.index_select(0, representative_index)
    grid_shapes = logical_task_batch.grid_shapes.index_select(0, representative_index)
    pair_mask = logical_task_batch.pair_mask.index_select(0, representative_index)
    model_score_index: dict[tuple[int, int], int] = {}
    model_candidate_task_indices: list[int] = []
    model_candidate_reuse_indices: list[int] = []
    score_reuse_indices: list[int] = []
    for logical_task_index, encoding_index in zip(
        candidate_task_indices, candidate_reuse_indices
    ):
        key = (member_to_unique[logical_task_index], encoding_index)
        if key not in model_score_index:
            model_score_index[key] = len(model_candidate_task_indices)
            model_candidate_task_indices.append(key[0])
            model_candidate_reuse_indices.append(key[1])
        score_reuse_indices.append(model_score_index[key])
    maximum_tokens = max(len(row) for row in encoded_token_rows)
    candidate_tokens = torch.zeros(
        len(encoded_token_rows), maximum_tokens, dtype=torch.long
    )
    candidate_token_mask = torch.zeros_like(candidate_tokens, dtype=torch.bool)
    for index, encoded in enumerate(encoded_token_rows):
        candidate_tokens[index, : len(encoded)] = torch.tensor(encoded)
        candidate_token_mask[index, : len(encoded)] = True
    shared_input_group: dict[str, int] = {}
    shared_input_task_indices: list[int] = []
    for representative in representatives:
        source_task_sha256 = member_source_hashes[representative]
        shared_input_task_indices.append(
            shared_input_group.setdefault(
                source_task_sha256, len(shared_input_group)
            )
        )
    shared_input_task_index = torch.tensor(shared_input_task_indices, dtype=torch.long)
    if output_ablated:
        for pair_index in range(len(pairs)):
            factual = 2 * pair_index
            counterfactual = factual + 1
            if not (
                torch.equal(
                    logical_task_batch.colors[factual],
                    logical_task_batch.colors[counterfactual],
                )
                and torch.equal(
                    logical_task_batch.cell_mask[factual],
                    logical_task_batch.cell_mask[counterfactual],
                )
                and torch.equal(
                    logical_task_batch.grid_shapes[factual],
                    logical_task_batch.grid_shapes[counterfactual],
                )
                and torch.equal(
                    logical_task_batch.pair_mask[factual],
                    logical_task_batch.pair_mask[counterfactual],
                )
            ):
                raise AssertionError("output-ablated pair members are not tensor-identical")
    return CounterfactualBatch(
        colors=colors,
        cell_mask=cell_mask,
        grid_shapes=grid_shapes,
        pair_mask=pair_mask,
        candidate_tokens=candidate_tokens,
        candidate_token_mask=candidate_token_mask,
       candidate_flags=torch.tensor(flags, dtype=torch.float32),
        candidate_task_index=torch.tensor(
            model_candidate_task_indices, dtype=torch.long
        ),
        candidate_reuse_index=torch.tensor(
            model_candidate_reuse_indices, dtype=torch.long
        ),
        score_reuse_index=torch.tensor(score_reuse_indices, dtype=torch.long),
        shared_input_task_index=shared_input_task_index,
        labels=torch.tensor(labels, dtype=torch.float32),
        factual_target_indices=torch.tensor(factual_target_indices, dtype=torch.long),
        factual_alternate_indices=torch.tensor(factual_alternate_indices, dtype=torch.long),
        counterfactual_target_indices=torch.tensor(
            counterfactual_target_indices, dtype=torch.long
        ),
        counterfactual_alternate_indices=torch.tensor(
            counterfactual_alternate_indices, dtype=torch.long
        ),
        factual_member_candidate_indices=tuple(factual_member_candidate_indices),
        counterfactual_member_candidate_indices=tuple(
            counterfactual_member_candidate_indices
        ),
        pair_ids=tuple(pair.pair_id for pair in pairs),
        dimension_matched=tuple(bool(pair.variant["dimension_matched"]) for pair in pairs),
        candidate_rows=tuple(candidate_rows),
    )


def counterfactual_training_loss(
    output: CandidateReasoningOutput,
    batch: CounterfactualBatch,
    *,
    margin: float = 1.0,
    binary_cross_entropy_weight: float = 0.25,
) -> CounterfactualLoss:
    logical_logits = output.logits.index_select(0, batch.score_reuse_index)
    factual_delta = (
        logical_logits.index_select(0, batch.factual_target_indices)
        - logical_logits.index_select(0, batch.factual_alternate_indices)
    )
    counterfactual_delta = (
        logical_logits.index_select(0, batch.counterfactual_target_indices)
        - logical_logits.index_select(0, batch.counterfactual_alternate_indices)
    )
    pairwise = torch.cat(
        (
            F.relu(torch.as_tensor(margin, dtype=logical_logits.dtype) - factual_delta),
            F.relu(
                torch.as_tensor(margin, dtype=logical_logits.dtype)
                - counterfactual_delta
            ),
        )
    ).mean()
    binary_cross_entropy = F.binary_cross_entropy_with_logits(
        logical_logits, batch.labels
    )
    return CounterfactualLoss(
        total=pairwise + binary_cross_entropy_weight * binary_cross_entropy,
        pairwise=pairwise,
        binary_cross_entropy=binary_cross_entropy,
    )


def _binary_auc(scores: Sequence[float], labels: Sequence[bool]) -> float:
    positives = [score for score, label in zip(scores, labels) if label]
    negatives = [score for score, label in zip(scores, labels) if not label]
    if not positives or not negatives:
        return 0.0
    wins = sum(
        1.0 if positive > negative else 0.5 if positive == negative else 0.0
        for positive in positives
        for negative in negatives
    )
    return wins / (len(positives) * len(negatives))


def evaluate_counterfactual_model(
    model: CandidateReasoningShaper,
    corpus: CounterfactualCorpus,
    *,
    split: str,
    pair_batch_size: int,
) -> dict[str, float]:
    pairs = corpus.split_pairs(split)
    model.eval()
    pair_successes = dimension_successes = dimension_count = 0
    counter_top1 = counter_top5 = factual_top5 = 0
    exact_gate_ranks: list[int] = []
    all_scores: list[float] = []
    all_labels: list[bool] = []
    loss_sum = 0.0
    candidate_count = 0
    refuse_actual = refuse_predicted = refuse_true_positive = 0
    with torch.no_grad():
        for start in range(0, len(pairs), pair_batch_size):
            selected = pairs[start : start + pair_batch_size]
            batch = tensorize_counterfactual_pairs(
                selected,
                corpus,
                output_ablated=model.policy == "demo_output_ablated",
            )
            output = model(
                *batch.model_inputs(),
                candidate_task_index=batch.candidate_task_index,
                candidate_reuse_index=batch.candidate_reuse_index,
                shared_input_task_index=batch.shared_input_task_index,
            )
            logical_logits = output.logits.index_select(0, batch.score_reuse_index)
            loss_sum += float(
                F.binary_cross_entropy_with_logits(
                    logical_logits, batch.labels, reduction="sum"
                )
            )
            candidate_count += len(batch.labels)
            scores = logical_logits.tolist()
            labels = [bool(value) for value in batch.labels.tolist()]
            all_scores.extend(float(value) for value in scores)
            all_labels.extend(labels)
            for pair_index, pair in enumerate(selected):
                factual_target = str(pair.variant["factual_target_family"])
                counter_target = str(pair.variant["counterfactual_target_family"])
                factual_target_score = scores[int(batch.factual_target_indices[pair_index])]
                factual_alternate_score = scores[
                    int(batch.factual_alternate_indices[pair_index])
                ]
                counter_target_score = scores[
                    int(batch.counterfactual_target_indices[pair_index])
                ]
                counter_alternate_score = scores[
                    int(batch.counterfactual_alternate_indices[pair_index])
                ]
                success = (
                    factual_target_score > factual_alternate_score
                    and counter_target_score > counter_alternate_score
                )
                pair_successes += success
                if batch.dimension_matched[pair_index]:
                    dimension_count += 1
                    dimension_successes += success
                for member_name, indices, target in (
                    (
                        "factual",
                        batch.factual_member_candidate_indices[pair_index],
                        factual_target,
                    ),
                    (
                        "counterfactual",
                        batch.counterfactual_member_candidate_indices[pair_index],
                        counter_target,
                    ),
                ):
                    ordered = sorted(
                        indices,
                        key=lambda index: (
                            -scores[index],
                            str(batch.candidate_rows[index]["candidate_base_program_id"]),
                        ),
                    )
                    ordered_families = [
                        str(batch.candidate_rows[index]["candidate_base_program_id"])
                        for index in ordered
                    ]
                    if member_name == "factual":
                        factual_top5 += target in ordered_families[:5]
                    else:
                        counter_top1 += ordered_families[0] == target
                        counter_top5 += target in ordered_families[:5]
                    positive_ranks = [
                        rank + 1
                        for rank, index in enumerate(ordered)
                        if bool(batch.candidate_rows[index]["compatible"])
                    ]
                    if not positive_ranks:
                        raise ValueError("counterfactual member has no compatible candidate")
                    exact_gate_ranks.append(min(positive_ranks))
                    actual_refuse = any(
                        bool(batch.candidate_rows[index]["compatible"])
                        and batch.candidate_rows[index]["candidate_base_program_id"]
                        == "REFUSE"
                        for index in ordered
                    )
                    predicted_refuse = ordered_families[0] == "REFUSE"
                    refuse_actual += actual_refuse
                    refuse_predicted += predicted_refuse
                    refuse_true_positive += actual_refuse and predicted_refuse
    count = len(pairs)
    return {
        "paired_target_flip_exactness": pair_successes / count,
        "dimension_matched_paired_target_flip_exactness": (
            dimension_successes / dimension_count if dimension_count else 0.0
        ),
        "counterfactual_top_1_family_recall": counter_top1 / count,
        "counterfactual_top_5_family_recall": counter_top5 / count,
        "original_demonstration_top_5_family_recall": factual_top5 / count,
        "binary_compatibility_auc": _binary_auc(all_scores, all_labels),
        "binary_cross_entropy": loss_sum / candidate_count,
        "refuse_precision": (
            refuse_true_positive / refuse_predicted if refuse_predicted else 0.0
        ),
        "refuse_recall": refuse_true_positive / refuse_actual if refuse_actual else 0.0,
        "mean_exact_gate_candidate_evaluations": sum(exact_gate_ranks)
        / len(exact_gate_ranks),
        "unsafe_execution_count": 0.0,
        "unsafe_execution_rate": 0.0,
        "pairs": float(count),
        "dimension_matched_pairs": float(dimension_count),
        "candidate_examples": float(candidate_count),
    }


def run_counterfactual_training(
    corpus: CounterfactualCorpus,
    *,
    policy: str,
    seed: int,
    epochs: int,
    pair_batch_size: int = 8,
    maximum_fit_pairs: int | None = None,
    learning_rate: float = 3e-4,
    weight_decay: float = 1e-4,
    gradient_clip: float = 1.0,
    margin: float = 1.0,
    binary_cross_entropy_weight: float = 0.25,
    calibration_selection: bool = True,
    config: CandidateReasoningConfig | None = None,
) -> CounterfactualTrainingRun:
    if epochs <= 0 or pair_batch_size <= 0:
        raise ValueError("counterfactual training dimensions must be positive")
    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    torch.manual_seed(seed)
    selected_config = config or CandidateReasoningConfig()
    model = CandidateReasoningShaper(
        candidate_token_vocabulary_size=len(corpus.token_vocabulary) + 1,
        policy=policy,
        config=selected_config,
    ).cpu()
    if model.unique_parameter_count() > 1_500_000:
        raise RuntimeError("counterfactual candidate parameter cap exceeded")
    fit_pairs = list(corpus.split_pairs("fit"))
    if maximum_fit_pairs is not None:
        if maximum_fit_pairs <= 0:
            raise ValueError("maximum_fit_pairs must be positive when provided")
        fit_pairs = fit_pairs[:maximum_fit_pairs]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    generator = torch.Generator().manual_seed(seed)
    epoch_losses: list[dict[str, float]] = []
    calibration_history: list[dict[str, float]] = []
    best_key = (-1.0, float("-inf"))
    best_state: dict[str, Tensor] | None = None
    selected_epoch = epochs
    optimizer_steps = 0
    measured_peak = peak_rss_bytes()
    started = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        indices_by_source: dict[str, list[int]] = defaultdict(list)
        for index, pair in enumerate(fit_pairs):
            indices_by_source[str(pair.record["source_task_sha256"])].append(index)
        source_groups = sorted(indices_by_source)
        source_order = torch.randperm(len(source_groups), generator=generator).tolist()
        ordering = []
        for source_index in source_order:
            group = indices_by_source[source_groups[source_index]]
            within_group = torch.randperm(len(group), generator=generator).tolist()
            ordering.extend(group[index] for index in within_group)
        total_sum = pairwise_sum = bce_sum = 0.0
        pair_count = 0
        for start in range(0, len(ordering), pair_batch_size):
            selected = [
                fit_pairs[index] for index in ordering[start : start + pair_batch_size]
            ]
            batch = tensorize_counterfactual_pairs(
                selected,
                corpus,
                output_ablated=policy == "demo_output_ablated",
            )
            optimizer.zero_grad(set_to_none=True)
            output = model(
               *batch.model_inputs(),
                candidate_task_index=batch.candidate_task_index,
                candidate_reuse_index=batch.candidate_reuse_index,
                shared_input_task_index=batch.shared_input_task_index,
            )
            losses = counterfactual_training_loss(
                output,
                batch,
                margin=margin,
                binary_cross_entropy_weight=binary_cross_entropy_weight,
            )
            if not torch.isfinite(losses.total):
                raise RuntimeError("non-finite counterfactual training loss")
            losses.total.backward()
            if any(
                parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                for parameter in model.parameters()
            ):
                raise RuntimeError("non-finite counterfactual training gradient")
            nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()
            optimizer_steps += 1
            batch_pairs = len(selected)
            total_sum += float(losses.total.detach()) * batch_pairs
            pairwise_sum += float(losses.pairwise.detach()) * batch_pairs
            bce_sum += float(losses.binary_cross_entropy.detach()) * batch_pairs
            pair_count += batch_pairs
            measured_peak = max(measured_peak, peak_rss_bytes())
        epoch_losses.append(
            {
                "epoch": float(epoch + 1),
                "total": total_sum / pair_count,
                "pairwise": pairwise_sum / pair_count,
                "binary_cross_entropy": bce_sum / pair_count,
            }
        )
        if calibration_selection:
            calibration = evaluate_counterfactual_model(
                model,
                corpus,
                split="calibration",
                pair_batch_size=pair_batch_size,
            )
            calibration_history.append({"epoch": float(epoch + 1), **calibration})
            key = (
                float(calibration["paired_target_flip_exactness"]),
                -float(calibration["binary_cross_entropy"]),
            )
            if key > best_key:
                best_key = key
                selected_epoch = epoch + 1
                best_state = {
                    name: value.detach().clone()
                    for name, value in model.state_dict().items()
                }
    if calibration_selection:
        if best_state is None:
            raise AssertionError("counterfactual calibration retained no state")
        model.load_state_dict(best_state)
    holdout = evaluate_counterfactual_model(
        model,
        corpus,
        split="grouped_holdout",
        pair_batch_size=pair_batch_size,
    )
    measured_peak = max(measured_peak, peak_rss_bytes())
    deterministic = {
        "epoch_losses": epoch_losses,
        "calibration_history": calibration_history,
        "selected_epoch": selected_epoch,
        "grouped_holdout": holdout,
        "optimizer_steps": optimizer_steps,
        "finite_gradients": True,
    }
    metrics: dict[str, object] = {
        "schema": "intellect3-counterfactual-candidate-training-metrics-v0.3.1",
        "policy": policy,
        "seed": seed,
        "epochs": epochs,
        "fit_pairs": len(fit_pairs),
        "pair_batch_size": pair_batch_size,
        "parameters": model.unique_parameter_count(),
        "pairwise_margin": margin,
        "pairwise_loss_weight": 1.0,
        "binary_cross_entropy_weight": binary_cross_entropy_weight,
        "registration_sha256": corpus.registration_sha256,
        "counterfactual_dataset_sha256": corpus.dataset_sha256,
        "counterfactual_manifest_sha256": corpus.manifest_sha256,
        "candidate_manifest_sha256": corpus.candidate_manifest_sha256,
        "deterministic": deterministic,
        "measured_peak_rss_bytes": measured_peak,
        "wall_clock_seconds": time.perf_counter() - started,
        "unsafe_execution_count": 0,
        "unsafe_execution_rate": 0.0,
    }
    return CounterfactualTrainingRun(model, metrics)


def deterministic_counterfactual_metrics(metrics: Mapping[str, object]) -> bytes:
    selected = {
        key: value
        for key, value in metrics.items()
        if key not in ("measured_peak_rss_bytes", "wall_clock_seconds")
    }
    return (json.dumps(selected, sort_keys=True, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )


__all__ = [
    "CounterfactualBatch",
    "CounterfactualCorpus",
    "CounterfactualLoss",
    "CounterfactualPair",
    "CounterfactualTrainingRun",
    "counterfactual_training_loss",
    "deterministic_counterfactual_metrics",
    "evaluate_counterfactual_model",
    "load_counterfactual_corpus",
    "run_counterfactual_training",
    "tensorize_counterfactual_pairs",
]
