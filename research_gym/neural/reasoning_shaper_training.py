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


def _loss(output, labels: Tensor) -> Tensor:
    total = F.cross_entropy(output.logits, labels)
    for auxiliary in output.auxiliary_logits:
        total = total + 0.2 * F.cross_entropy(auxiliary, labels)
    return total


def evaluate_program_recall(
    model: ReasoningShaper,
    examples: Sequence[dict[str, object]],
    *,
    label_to_index: Mapping[str, int],
    batch_size: int,
) -> dict[str, float]:
    if not examples:
        raise ValueError("evaluation split is empty")
    model.eval()
    hits = {top_k: 0 for top_k in TOP_K_VALUES}
    losses = 0.0
    count = 0
    with torch.no_grad():
        indices = list(range(len(examples)))
        for batch in _batches(
            examples, indices, batch_size=batch_size, label_to_index=label_to_index
        ):
            output = model(*batch.model_inputs())
            losses += float(F.cross_entropy(output.logits, batch.labels, reduction="sum"))
            count += len(batch.labels)
            order = output.logits.argsort(dim=-1, descending=True)
            for top_k in TOP_K_VALUES:
                width = min(top_k, order.shape[1])
                hits[top_k] += int(
                    (order[:, :width] == batch.labels.unsqueeze(1)).any(dim=1).sum()
                )
    metrics = {f"top_{top_k}_recall": hits[top_k] / count for top_k in TOP_K_VALUES}
    metrics["cross_entropy"] = losses / count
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
    epoch_losses: list[float] = []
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
            loss = _loss(output, batch.labels)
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
    holdout = evaluate_program_recall(
        model,
        grouped_holdout,
        label_to_index=label_to_index,
        batch_size=selected_batch_size,
    )
    measured_peak = max(measured_peak, peak_rss_bytes())
    deterministic_metrics = {
        "epoch_losses": epoch_losses,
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
        "batch_size": selected_batch_size,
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
    "deterministic_metric_payload",
    "evaluate_program_recall",
    "load_reasoning_shaper_corpus",
    "peak_rss_bytes",
    "run_training",
    "select_batch_size",
    "sha256_file",
    "tensorize_examples",
]
