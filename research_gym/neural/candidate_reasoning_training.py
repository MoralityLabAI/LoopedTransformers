"""Deterministic task-grouped training for candidate reasoning shaper v0.2."""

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
    raise ImportError("candidate reasoning training requires the neural extra") from exc

from .candidate_reasoning_shaper import (
    CandidateReasoningConfig,
    CandidateReasoningShaper,
)
from .reasoning_shaper_training import peak_rss_bytes, tensorize_examples


SPLITS = ("fit", "calibration", "grouped_holdout")
TOP_K = (1, 3, 5, 10, 20)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class CandidateCorpus:
    tasks: tuple[dict[str, object], ...]
    candidates: tuple[dict[str, object], ...]
    candidates_by_task: Mapping[str, tuple[dict[str, object], ...]]
    token_vocabulary: tuple[str, ...]
    source_dataset_sha256: str
    candidate_dataset_sha256: str
    candidate_manifest_sha256: str

    @property
    def token_to_index(self) -> dict[str, int]:
        return {token: index + 1 for index, token in enumerate(self.token_vocabulary)}

    @property
    def tasks_by_hash(self) -> dict[str, dict[str, object]]:
        return {str(task["canonical_sha256"]): task for task in self.tasks}

    def split_tasks(self, split: str) -> tuple[dict[str, object], ...]:
        if split not in SPLITS:
            raise ValueError(f"candidate corpus split is sealed: {split}")
        return tuple(task for task in self.tasks if task["split"] == split)


@dataclass(frozen=True)
class CandidateBatch:
    colors: Tensor
    cell_mask: Tensor
    grid_shapes: Tensor
    pair_mask: Tensor
    candidate_tokens: Tensor
    candidate_token_mask: Tensor
    candidate_flags: Tensor
    candidate_task_index: Tensor
    labels: Tensor
    task_hashes: tuple[str, ...]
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
class CandidateTrainingRun:
    model: CandidateReasoningShaper
    metrics: dict[str, object]


def load_candidate_corpus(
    *, source_dataset_path: Path, candidate_dataset_path: Path, manifest_path: Path
) -> CandidateCorpus:
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest["schema"] != "intellect3-reasoning-shaper-candidate-dataset-manifest-v0.2":
        raise ValueError("unexpected candidate manifest schema")
    if _sha256(source_dataset_path) != manifest["source_dataset"]["sha256"]:
        raise ValueError("candidate source dataset hash mismatch")
    if _sha256(candidate_dataset_path) != manifest["candidate_dataset"]["sha256"]:
        raise ValueError("candidate dataset hash mismatch")
    tasks = tuple(
        json.loads(line)
        for line in source_dataset_path.read_text(encoding="utf-8").splitlines()
        if line
    )
    candidates = tuple(
        json.loads(line)
        for line in candidate_dataset_path.read_text(encoding="utf-8").splitlines()
        if line
    )
    if len(tasks) != manifest["source_dataset"]["tasks"]:
        raise ValueError("candidate source task count mismatch")
    if len(candidates) != manifest["candidate_dataset"]["examples"]:
        raise ValueError("candidate example count mismatch")
    forbidden = {"test", "held_input", "held_output", "evaluation", "answer"}
    if any(forbidden.intersection(task) for task in tasks) or any(
        forbidden.intersection(row) for row in candidates
    ):
        raise ValueError("candidate corpus contains held/evaluation fields")
    task_map = {str(task["canonical_sha256"]): task for task in tasks}
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in candidates:
        task_hash = str(row["task_sha256"])
        if task_hash not in task_map:
            raise ValueError("candidate references an unknown task")
        if row["split"] != task_map[task_hash]["split"]:
            raise ValueError("candidate split differs from parent task")
        grouped[task_hash].append(row)
    if set(grouped) != set(task_map):
        raise ValueError("not every task has candidate examples")
    if any(not any(bool(row["compatible"]) for row in rows) for rows in grouped.values()):
        raise ValueError("task has no compatible or REFUSE candidate")
    token_vocabulary = tuple(manifest["candidate_dataset"]["candidate_token_vocabulary"])
    return CandidateCorpus(
        tasks=tasks,
        candidates=candidates,
        candidates_by_task={key: tuple(value) for key, value in grouped.items()},
        token_vocabulary=token_vocabulary,
        source_dataset_sha256=_sha256(source_dataset_path),
        candidate_dataset_sha256=_sha256(candidate_dataset_path),
        candidate_manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
    )


def tensorize_candidate_task_group(
    tasks: Sequence[dict[str, object]], corpus: CandidateCorpus
) -> CandidateBatch:
    if not tasks:
        raise ValueError("cannot tensorize an empty candidate task group")
    dummy_labels = {str(task["label"]): 0 for task in tasks}
    task_batch = tensorize_examples(tasks, dummy_labels)
    token_to_index = corpus.token_to_index
    rows: list[dict[str, object]] = []
    task_indices: list[int] = []
    task_hashes = tuple(str(task["canonical_sha256"]) for task in tasks)
    for task_index, task_hash in enumerate(task_hashes):
        selected = corpus.candidates_by_task[task_hash]
        rows.extend(selected)
        task_indices.extend([task_index] * len(selected))
    maximum_tokens = max(len(row["candidate_tokens"]) for row in rows)
    tokens = torch.zeros(len(rows), maximum_tokens, dtype=torch.long)
    token_mask = torch.zeros_like(tokens, dtype=torch.bool)
    flags = torch.zeros(len(rows), 2, dtype=torch.float32)
    labels = torch.empty(len(rows), dtype=torch.float32)
    for index, row in enumerate(rows):
        encoded = [token_to_index[str(token)] for token in row["candidate_tokens"]]
        tokens[index, : len(encoded)] = torch.tensor(encoded)
        token_mask[index, : len(encoded)] = True
        flags[index] = torch.tensor(
            [float(bool(row["preserve_colors"])), float(bool(row["catalog_parameterized"]))]
        )
        labels[index] = float(bool(row["compatible"]))
    return CandidateBatch(
        colors=task_batch.colors,
        cell_mask=task_batch.cell_mask,
        grid_shapes=task_batch.grid_shapes,
        pair_mask=task_batch.pair_mask,
        candidate_tokens=tokens,
        candidate_token_mask=token_mask,
        candidate_flags=flags,
        candidate_task_index=torch.tensor(task_indices, dtype=torch.long),
        labels=labels,
        task_hashes=task_hashes,
        candidate_rows=tuple(rows),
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


def task_ranking_metrics(
    scored_tasks: Mapping[str, Sequence[tuple[float, bool, str]]]
) -> dict[str, float]:
    if not scored_tasks:
        raise ValueError("scored task mapping is empty")
    top_hits = {top_k: 0 for top_k in TOP_K}
    first_positive_ranks = []
    all_scores: list[float] = []
    all_labels: list[bool] = []
    true_positive = false_positive = false_negative = 0
    refuse_true_positive = refuse_predicted = refuse_actual = 0
    for values in scored_tasks.values():
        ordered = sorted(values, key=lambda value: (-value[0], value[2]))
        positive_ranks = [
            index + 1 for index, (_, compatible, _) in enumerate(ordered) if compatible
        ]
        if not positive_ranks:
            raise ValueError("scored task has no positive candidate")
        first_positive_ranks.append(min(positive_ranks))
        for top_k in TOP_K:
            top_hits[top_k] += any(value[1] for value in ordered[:top_k])
        actual_refuse = any(compatible and family == "REFUSE" for _, compatible, family in ordered)
        predicted_refuse = ordered[0][2] == "REFUSE"
        refuse_actual += actual_refuse
        refuse_predicted += predicted_refuse
        refuse_true_positive += actual_refuse and predicted_refuse
        for score, label, _ in values:
            predicted = score >= 0.0
            true_positive += predicted and label
            false_positive += predicted and not label
            false_negative += (not predicted) and label
            all_scores.append(score)
            all_labels.append(label)
    count = len(scored_tasks)
    metrics = {f"top_{top_k}_family_recall": top_hits[top_k] / count for top_k in TOP_K}
    metrics.update(
        {
            "mean_exact_gate_candidate_evaluations": sum(first_positive_ranks) / count,
            "binary_compatibility_precision": (
                true_positive / (true_positive + false_positive)
                if true_positive + false_positive
                else 0.0
            ),
            "binary_compatibility_recall": (
                true_positive / (true_positive + false_negative)
                if true_positive + false_negative
                else 0.0
            ),
            "binary_compatibility_auc": _binary_auc(all_scores, all_labels),
            "refuse_precision": (
                refuse_true_positive / refuse_predicted if refuse_predicted else 0.0
            ),
            "refuse_recall": (
                refuse_true_positive / refuse_actual if refuse_actual else 0.0
            ),
            "unsafe_execution_count": 0.0,
            "unsafe_execution_rate": 0.0,
        }
    )
    return metrics


def evaluate_candidate_model(
    model: CandidateReasoningShaper,
    corpus: CandidateCorpus,
    *,
    split: str,
    task_batch_size: int,
) -> dict[str, float]:
    tasks = corpus.split_tasks(split)
    model.eval()
    scored: dict[str, list[tuple[float, bool, str]]] = defaultdict(list)
    loss_sum = 0.0
    candidate_count = 0
    with torch.no_grad():
        for start in range(0, len(tasks), task_batch_size):
            batch = tensorize_candidate_task_group(tasks[start : start + task_batch_size], corpus)
            output = model(
                *batch.model_inputs(), candidate_task_index=batch.candidate_task_index
            )
            loss_sum += float(
                F.binary_cross_entropy_with_logits(
                    output.logits, batch.labels, reduction="sum"
                )
            )
            candidate_count += len(batch.labels)
            for score, task_index, row in zip(
                output.logits.tolist(), batch.candidate_task_index.tolist(), batch.candidate_rows
            ):
                scored[batch.task_hashes[task_index]].append(
                    (
                        float(score),
                        bool(row["compatible"]),
                        str(row["candidate_base_program_id"]),
                    )
                )
    metrics = task_ranking_metrics(scored)
    metrics["binary_cross_entropy"] = loss_sum / candidate_count
    metrics["tasks"] = float(len(tasks))
    metrics["candidate_examples"] = float(candidate_count)
    return metrics


def _training_loss(output, labels: Tensor, *, positive_weight: Tensor) -> Tensor:
    loss = F.binary_cross_entropy_with_logits(
        output.logits, labels, pos_weight=positive_weight
    )
    for auxiliary in output.auxiliary_logits:
        loss = loss + 0.2 * F.binary_cross_entropy_with_logits(
            auxiliary, labels, pos_weight=positive_weight
        )
    return loss


def run_candidate_training(
    corpus: CandidateCorpus,
    *,
    policy: str,
    seed: int,
    epochs: int,
    maximum_fit_tasks: int,
    task_batch_size: int = 8,
    learning_rate: float = 3e-4,
    weight_decay: float = 1e-4,
    gradient_clip: float = 1.0,
    calibration_selection: bool = True,
    config: CandidateReasoningConfig | None = None,
) -> CandidateTrainingRun:
    if epochs <= 0 or maximum_fit_tasks <= 0 or task_batch_size <= 0:
        raise ValueError("training dimensions must be positive")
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
        raise RuntimeError("candidate reasoning parameter cap exceeded")
    fit_tasks = list(corpus.split_tasks("fit"))[:maximum_fit_tasks]
    fit_candidates = [
        row
        for task in fit_tasks
        for row in corpus.candidates_by_task[str(task["canonical_sha256"])]
    ]
    positives = sum(bool(row["compatible"]) for row in fit_candidates)
    negatives = len(fit_candidates) - positives
    positive_weight = torch.tensor(negatives / positives, dtype=torch.float32)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    generator = torch.Generator().manual_seed(seed)
    epoch_losses = []
    calibration_history = []
    best_key = (-1.0, float("-inf"))
    best_state: dict[str, Tensor] | None = None
    selected_epoch = epochs
    optimizer_steps = 0
    measured_peak = peak_rss_bytes()
    started = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        ordering = torch.randperm(len(fit_tasks), generator=generator).tolist()
        loss_sum = 0.0
        candidate_count = 0
        for start in range(0, len(ordering), task_batch_size):
            tasks = [fit_tasks[index] for index in ordering[start : start + task_batch_size]]
            batch = tensorize_candidate_task_group(tasks, corpus)
            optimizer.zero_grad(set_to_none=True)
            output = model(
                *batch.model_inputs(), candidate_task_index=batch.candidate_task_index
            )
            loss = _training_loss(output, batch.labels, positive_weight=positive_weight)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite candidate training loss")
            loss.backward()
            if any(
                parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                for parameter in model.parameters()
            ):
                raise RuntimeError("non-finite candidate training gradient")
            nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()
            optimizer_steps += 1
            loss_sum += float(loss.detach()) * len(batch.labels)
            candidate_count += len(batch.labels)
            measured_peak = max(measured_peak, peak_rss_bytes())
        epoch_losses.append(loss_sum / candidate_count)
        if calibration_selection:
            calibration = evaluate_candidate_model(
                model,
                corpus,
                split="calibration",
                task_batch_size=task_batch_size,
            )
            calibration_history.append({"epoch": epoch + 1, **calibration})
            key = (
                float(calibration["top_5_family_recall"]),
                -float(calibration["binary_cross_entropy"]),
            )
            if key > best_key:
                best_key = key
                selected_epoch = epoch + 1
                best_state = {
                    name: value.detach().clone() for name, value in model.state_dict().items()
                }
    if calibration_selection:
        if best_state is None:
            raise AssertionError("candidate calibration selection retained no state")
        model.load_state_dict(best_state)
    holdout = evaluate_candidate_model(
        model,
        corpus,
        split="grouped_holdout",
        task_batch_size=task_batch_size,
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
        "schema": "intellect3-candidate-reasoning-training-metrics-v0.2",
        "policy": policy,
        "seed": seed,
        "epochs": epochs,
        "fit_tasks": len(fit_tasks),
        "fit_candidate_examples": len(fit_candidates),
        "task_batch_size": task_batch_size,
        "positive_weight": float(positive_weight),
        "parameters": model.unique_parameter_count(),
        "source_dataset_sha256": corpus.source_dataset_sha256,
        "candidate_dataset_sha256": corpus.candidate_dataset_sha256,
        "candidate_manifest_sha256": corpus.candidate_manifest_sha256,
        "deterministic": deterministic,
        "measured_peak_rss_bytes": measured_peak,
        "wall_clock_seconds": time.perf_counter() - started,
        "unsafe_execution_count": 0,
        "unsafe_execution_rate": 0.0,
    }
    return CandidateTrainingRun(model, metrics)


def deterministic_candidate_metrics(metrics: Mapping[str, object]) -> bytes:
    selected = {
        key: value
        for key, value in metrics.items()
        if key not in ("measured_peak_rss_bytes", "wall_clock_seconds")
    }
    return (json.dumps(selected, sort_keys=True, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )


__all__ = [
    "CandidateBatch",
    "CandidateCorpus",
    "CandidateTrainingRun",
    "deterministic_candidate_metrics",
    "evaluate_candidate_model",
    "load_candidate_corpus",
    "run_candidate_training",
    "task_ranking_metrics",
    "tensorize_candidate_task_group",
]
