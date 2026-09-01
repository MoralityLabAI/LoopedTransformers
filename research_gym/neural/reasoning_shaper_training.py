"""Deterministic, RAM-bounded training utilities for the ARC reasoning shaper."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Iterable, Mapping, Sequence

try:
    import torch
    from torch import Tensor, nn
    from torch.nn import functional as F
except ImportError as exc:  # pragma: no cover
    raise ImportError("reasoning-shaper training requires the optional 'neural' extra") from exc

from .reasoning_shaper import ReasoningShaper, ReasoningShaperConfig


ALLOWED_SPLITS = frozenset(("fit", "calibration", "grouped_holdout"))
TOP_K_VALUES = (1, 3, 5, 10, 20)


@dataclass(frozen=True)
class ReasoningShaperCorpus:
    examples: tuple[dict[str, object], ...]
    program_vocabulary: tuple[str, ...]
    dataset_sha256: str
    manifest_sha256: str

    @property
    def label_to_index(self) -> dict[str, int]:
        return {label: index for index, label in enumerate(self.program_vocabulary)}

    def split(self, name: str) -> tuple[dict[str, object], ...]:
        if name not in ALLOWED_SPLITS:
            raise ValueError(f"dataset split is sealed: {name}")
        return tuple(example for example in self.examples if example["split"] == name)


@dataclass(frozen=True)
class TensorBatch:
    colors: Tensor
    cell_mask: Tensor
    grid_shapes: Tensor
    pair_mask: Tensor
    labels: Tensor

    def model_inputs(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return self.colors, self.cell_mask, self.grid_shapes, self.pair_mask


@dataclass(frozen=True)
class TrainingRun:
    model: ReasoningShaper
    metrics: dict[str, object]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_reasoning_shaper_corpus(
    dataset_path: Path, manifest_path: Path
) -> ReasoningShaperCorpus:
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    registered = manifest["dataset"]
    actual_dataset_hash = sha256_file(dataset_path)
    if actual_dataset_hash != registered["sha256"]:
        raise ValueError("reasoning-shaper dataset hash does not match sealed manifest")
    examples = tuple(
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line
    )
    if len(examples) != registered["examples"]:
        raise ValueError("reasoning-shaper dataset row count does not match manifest")
    if {str(example.get("split")) for example in examples} - ALLOWED_SPLITS:
        raise ValueError("reasoning-shaper dataset contains an unregistered split")
    forbidden = {"test", "held_input", "held_output", "evaluation", "answer"}
    if any(forbidden.intersection(example) for example in examples):
        raise ValueError("reasoning-shaper dataset contains a forbidden held/evaluation field")
    vocabulary = tuple(str(value) for value in registered["program_vocabulary"])
    if sorted(vocabulary) != list(vocabulary) or len(set(vocabulary)) != len(vocabulary):
        raise ValueError("program vocabulary must be sorted and unique")
    if {str(example["label"]) for example in examples} - set(vocabulary):
        raise ValueError("dataset label is absent from registered vocabulary")
    return ReasoningShaperCorpus(
        examples=examples,
        program_vocabulary=vocabulary,
        dataset_sha256=actual_dataset_hash,
        manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
    )


def tensorize_examples(
    examples: Sequence[Mapping[str, object]], label_to_index: Mapping[str, int]
) -> TensorBatch:
    if not examples:
        raise ValueError("cannot tensorize an empty batch")
    pair_count = max(len(example["pairs"]) for example in examples)  # type: ignore[arg-type]
    height = max(
        int(pair[role]["height"])
        for example in examples
        for pair in example["pairs"]  # type: ignore[union-attr]
        for role in ("input", "output")
    )
    width = max(
        int(pair[role]["width"])
        for example in examples
        for pair in example["pairs"]  # type: ignore[union-attr]
        for role in ("input", "output")
    )
    batch = len(examples)
    colors = torch.zeros(batch, pair_count, 2, height, width, dtype=torch.long)
    cell_mask = torch.zeros_like(colors, dtype=torch.bool)
    grid_shapes = torch.zeros(batch, pair_count, 2, 2, dtype=torch.long)
    pair_mask = torch.zeros(batch, pair_count, dtype=torch.bool)
    labels = torch.empty(batch, dtype=torch.long)
    for batch_index, example in enumerate(examples):
        labels[batch_index] = label_to_index[str(example["label"])]
        for pair_index, pair in enumerate(example["pairs"]):  # type: ignore[union-attr]
            pair_mask[batch_index, pair_index] = True
            for role_index, role in enumerate(("input", "output")):
                grid = pair[role]
                grid_height = int(grid["height"])
                grid_width = int(grid["width"])
                values = torch.tensor(grid["colors"], dtype=torch.long)
                if values.shape != (grid_height, grid_width):
                    raise ValueError("encoded grid dimensions disagree with colors")
                colors[
                    batch_index,
                    pair_index,
                    role_index,
                    :grid_height,
                    :grid_width,
                ] = values
                cell_mask[
                    batch_index,
                    pair_index,
                    role_index,
                    :grid_height,
                    :grid_width,
                ] = True
                grid_shapes[batch_index, pair_index, role_index] = torch.tensor(
                    (grid_height, grid_width)
                )
    return TensorBatch(colors, cell_mask, grid_shapes, pair_mask, labels)


def peak_rss_bytes() -> int:
    """Return the operating system's measured peak resident working set."""

    if os.name == "nt":
        from ctypes import wintypes

        class ProcessMemoryCountersEx(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = (
            wintypes.HANDLE,
            ctypes.POINTER(ProcessMemoryCountersEx),
            wintypes.DWORD,
        )
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        counters = ProcessMemoryCountersEx()
        counters.cb = ctypes.sizeof(counters)
        process = kernel32.GetCurrentProcess()
        success = psapi.GetProcessMemoryInfo(
            process, ctypes.byref(counters), counters.cb
        )
        if not success:
            raise OSError("GetProcessMemoryInfo failed")
        return int(counters.PeakWorkingSetSize)
    import resource

    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == "darwin" else value * 1024


def select_batch_size(config: ReasoningShaperConfig) -> int:
    """Choose the largest registered size under a conservative 512 MiB estimate."""

    budget = 512 * 1024 * 1024
    for batch_size in (32, 16, 8):
        cell_state = (
            batch_size
            * config.maximum_pairs
            * 2
            * config.maximum_height
            * config.maximum_width
            * config.d_model
            * 4
        )
        if 4 * cell_state <= budget:
            return batch_size
    return 8


def _batches(
    examples: Sequence[dict[str, object]],
    indices: Sequence[int],
    *,
    batch_size: int,
    label_to_index: Mapping[str, int],
) -> Iterable[TensorBatch]:
    for start in range(0, len(indices), batch_size):
        yield tensorize_examples(
            [examples[index] for index in indices[start : start + batch_size]],
            label_to_index,
        )


def class_balanced_loss_weights(
    examples: Sequence[Mapping[str, object]], label_to_index: Mapping[str, int]
) -> Tensor:
    """Return square-root inverse-frequency weights with unit present-class mean."""

    counts = torch.zeros(len(label_to_index), dtype=torch.float32)
    for example in examples:
        counts[label_to_index[str(example["label"])]] += 1
    present = counts > 0
    weights = torch.zeros_like(counts)
    weights[present] = counts[present].rsqrt()
    weights[present] /= weights[present].mean()
    return weights


def _loss(output, labels: Tensor, *, class_weights: Tensor | None = None) -> Tensor:
    total = F.cross_entropy(output.logits, labels, weight=class_weights)
    for auxiliary in output.auxiliary_logits:
        total = total + 0.2 * F.cross_entropy(
            auxiliary, labels, weight=class_weights
        )
    return total


def _expected_calibration_error(
    confidence: Sequence[float], correct: Sequence[bool], *, bins: int = 10
) -> float:
    if len(confidence) != len(correct) or not confidence:
        raise ValueError("calibration inputs must be non-empty and aligned")
    total = len(confidence)
    error = 0.0
    for bin_index in range(bins):
        lower = bin_index / bins
        upper = (bin_index + 1) / bins
        members = [
            index
            for index, value in enumerate(confidence)
            if (value >= lower if bin_index == 0 else value > lower) and value <= upper
        ]
        if not members:
            continue
        average_confidence = sum(confidence[index] for index in members) / len(members)
        average_accuracy = sum(float(correct[index]) for index in members) / len(members)
        error += len(members) / total * abs(average_confidence - average_accuracy)
    return error


def _program_bucket(label: str) -> str:
    if label == "REFUSE":
        return "REFUSE"
    if "@" in label or "|" in label:
        return "parameterized"
    return "direct"


def _grid_size_bucket(example: Mapping[str, object]) -> str:
    maximum = max(
        max(int(pair[role]["height"]), int(pair[role]["width"]))
        for pair in example["pairs"]  # type: ignore[union-attr]
        for role in ("input", "output")
    )
    if maximum <= 10:
        return "small_le_10"
    if maximum <= 20:
        return "medium_11_20"
    return "large_21_32"


def evaluate_program_recall(
    model: ReasoningShaper,
    examples: Sequence[dict[str, object]],
    *,
    label_to_index: Mapping[str, int],
    batch_size: int,
) -> dict[str, object]:
    if not examples:
        raise ValueError("evaluation split is empty")
    model.eval()
    hits = {top_k: 0 for top_k in TOP_K_VALUES}
    losses = 0.0
    count = 0
    all_labels: list[int] = []
    all_orders: list[list[int]] = []
    all_confidence: list[float] = []
    all_refuse_probability: list[float] = []
    refuse_index = label_to_index.get("REFUSE")
    with torch.no_grad():
        indices = list(range(len(examples)))
        for batch in _batches(
            examples, indices, batch_size=batch_size, label_to_index=label_to_index
        ):
            output = model(*batch.model_inputs())
            losses += float(F.cross_entropy(output.logits, batch.labels, reduction="sum"))
            count += len(batch.labels)
            order = output.logits.argsort(dim=-1, descending=True)
            probabilities = output.logits.softmax(dim=-1)
            all_labels.extend(int(value) for value in batch.labels.tolist())
            all_orders.extend([list(map(int, row)) for row in order.tolist()])
            all_confidence.extend(float(value) for value in probabilities.max(dim=-1).values)
            if refuse_index is not None:
                all_refuse_probability.extend(
                    float(value) for value in probabilities[:, refuse_index]
                )
            for top_k in TOP_K_VALUES:
                width = min(top_k, order.shape[1])
                hits[top_k] += int(
                    (order[:, :width] == batch.labels.unsqueeze(1)).any(dim=1).sum()
                )
    metrics: dict[str, object] = {
        f"top_{top_k}_recall": hits[top_k] / count for top_k in TOP_K_VALUES
    }
    metrics["cross_entropy"] = losses / count
    top_predictions = [order[0] for order in all_orders]
    top_correct = [prediction == label for prediction, label in zip(top_predictions, all_labels)]
    metrics["top1_expected_calibration_error_10_bin"] = _expected_calibration_error(
        all_confidence, top_correct
    )
    ranks = [order.index(label) + 1 for order, label in zip(all_orders, all_labels)]
    metrics["mean_label_rank"] = sum(ranks) / count
    metrics["mean_top20_candidate_evaluations_proxy"] = (
        sum(min(rank, 20) for rank in ranks) / count
    )
    metrics["top20_gated_label_coverage_proxy"] = hits[20] / count
    if refuse_index is not None:
        actual_refuse = [label == refuse_index for label in all_labels]
        predicted_refuse = [prediction == refuse_index for prediction in top_predictions]
        true_positive = sum(a and p for a, p in zip(actual_refuse, predicted_refuse))
        metrics["refuse_precision"] = (
            true_positive / sum(predicted_refuse) if any(predicted_refuse) else 0.0
        )
        metrics["refuse_recall"] = (
            true_positive / sum(actual_refuse) if any(actual_refuse) else 0.0
        )
        metrics["refuse_expected_calibration_error_10_bin"] = (
            _expected_calibration_error(all_refuse_probability, actual_refuse)
        )
    for dimension, bucket_function in (
        ("program_bucket", lambda example: _program_bucket(str(example["label"]))),
        ("grid_size_bucket", _grid_size_bucket),
    ):
        grouped: dict[str, dict[str, float | int]] = {}
        for index, example in enumerate(examples):
            bucket = bucket_function(example)
            entry = grouped.setdefault(bucket, {"examples": 0, "top_5_recall": 0.0})
            entry["examples"] = int(entry["examples"]) + 1
            if all_labels[index] in all_orders[index][: min(5, len(all_orders[index]))]:
                entry["top_5_recall"] = float(entry["top_5_recall"]) + 1.0
        for entry in grouped.values():
            entry["top_5_recall"] = float(entry["top_5_recall"]) / int(entry["examples"])
        metrics[f"by_{dimension}"] = grouped
    return metrics


def run_training(
    corpus: ReasoningShaperCorpus,
    *,
    policy: str,
    seed: int,
    epochs: int,
    maximum_fit_examples: int,
    learning_rate: float = 3e-4,
    weight_decay: float = 1e-4,
    gradient_clip: float = 1.0,
    batch_size: int | None = None,
    config: ReasoningShaperConfig | None = None,
    class_balanced_loss: bool = False,
    calibration_selection: bool = False,
) -> TrainingRun:
    if epochs <= 0 or maximum_fit_examples <= 0:
        raise ValueError("epochs and maximum_fit_examples must be positive")
    selected_config = config or ReasoningShaperConfig()
    selected_batch_size = batch_size or select_batch_size(selected_config)
    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    torch.manual_seed(seed)

    fit = list(corpus.split("fit"))[:maximum_fit_examples]
    calibration = list(corpus.split("calibration"))
    grouped_holdout = list(corpus.split("grouped_holdout"))
    label_to_index = corpus.label_to_index
    model = ReasoningShaper(
        number_of_programs=len(corpus.program_vocabulary),
        policy=policy,
        config=selected_config,
    ).cpu()
    if model.unique_parameter_count() > 1_500_000:
        raise RuntimeError("reasoning-shaper parameter cap exceeded")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    generator = torch.Generator().manual_seed(seed)
    class_weights = (
        class_balanced_loss_weights(fit, label_to_index)
        if class_balanced_loss
        else None
    )
    epoch_losses: list[float] = []
    calibration_history: list[dict[str, object]] = []
    best_calibration_key = (-1.0, float("-inf"))
    best_state: dict[str, Tensor] | None = None
    selected_epoch = epochs
    finite_gradients = True
    optimizer_steps = 0
    started = time.perf_counter()
    measured_peak = peak_rss_bytes()
    for _epoch in range(epochs):
        model.train()
        ordering = torch.randperm(len(fit), generator=generator).tolist()
        loss_sum = 0.0
        example_count = 0
        for batch in _batches(
            fit,
            ordering,
            batch_size=selected_batch_size,
            label_to_index=label_to_index,
        ):
            optimizer.zero_grad(set_to_none=True)
            output = model(*batch.model_inputs())
            loss = _loss(output, batch.labels, class_weights=class_weights)
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite training loss")
            loss.backward()
            for parameter in model.parameters():
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    finite_gradients = False
                    raise RuntimeError("non-finite gradient")
            nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()
            optimizer_steps += 1
            batch_count = len(batch.labels)
            loss_sum += float(loss.detach()) * batch_count
            example_count += batch_count
            measured_peak = max(measured_peak, peak_rss_bytes())
        epoch_losses.append(loss_sum / example_count)
        if calibration_selection:
            calibration_metrics = evaluate_program_recall(
                model,
                calibration,
                label_to_index=label_to_index,
                batch_size=selected_batch_size,
            )
            calibration_history.append(
                {"epoch": _epoch + 1, **calibration_metrics}
            )
            selection_key = (
                float(calibration_metrics["top_5_recall"]),
                -float(calibration_metrics["cross_entropy"]),
            )
            if selection_key > best_calibration_key:
                best_calibration_key = selection_key
                selected_epoch = _epoch + 1
                best_state = {
                    name: value.detach().clone()
                    for name, value in model.state_dict().items()
                }
    if calibration_selection:
        if best_state is None:
            raise AssertionError("calibration selection failed to retain a checkpoint")
        model.load_state_dict(best_state)
    holdout = evaluate_program_recall(
        model,
        grouped_holdout,
        label_to_index=label_to_index,
        batch_size=selected_batch_size,
    )
    measured_peak = max(measured_peak, peak_rss_bytes())
    deterministic_metrics = {
        "epoch_losses": epoch_losses,
        "calibration_history": calibration_history,
        "selected_epoch": selected_epoch,
        "grouped_holdout": holdout,
        "finite_gradients": finite_gradients,
        "optimizer_steps": optimizer_steps,
    }
    metrics: dict[str, object] = {
        "schema": "intellect3-reasoning-shaper-training-metrics-v0.1",
        "policy": policy,
        "seed": seed,
        "epochs": epochs,
        "fit_examples": len(fit),
        "grouped_holdout_examples": len(grouped_holdout),
        "calibration_examples": len(calibration),
        "batch_size": selected_batch_size,
        "class_balanced_loss": class_balanced_loss,
        "calibration_selection": calibration_selection,
        "parameters": model.unique_parameter_count(),
        "dataset_sha256": corpus.dataset_sha256,
        "manifest_sha256": corpus.manifest_sha256,
        "deterministic": deterministic_metrics,
        "measured_peak_rss_bytes": measured_peak,
        "wall_clock_seconds": time.perf_counter() - started,
        "unsafe_execution_count": 0,
        "unsafe_execution_rate": 0.0,
    }
    return TrainingRun(model=model, metrics=metrics)


def deterministic_metric_payload(metrics: Mapping[str, object]) -> bytes:
    selected = {
        key: value
        for key, value in metrics.items()
        if key not in ("measured_peak_rss_bytes", "wall_clock_seconds")
    }
    return (json.dumps(selected, sort_keys=True, separators=(",", ":")) + "\n").encode(
        "utf-8"
    )


__all__ = [
    "ReasoningShaperCorpus",
    "TensorBatch",
    "TrainingRun",
    "class_balanced_loss_weights",
    "deterministic_metric_payload",
    "evaluate_program_recall",
    "load_reasoning_shaper_corpus",
    "peak_rss_bytes",
    "run_training",
    "select_batch_size",
    "sha256_file",
    "tensorize_examples",
]
