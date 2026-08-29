"""Question-only task routing for the official INTELLECT-3-RL logic subset."""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import zlib
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

try:
    import pyarrow.parquet as parquet
except ImportError as exc:  # pragma: no cover
    raise ImportError("intellect3_logic_router_v0_1 requires pyarrow") from exc


POLICIES = (
    "hashed_word_char_router",
    "task_prior",
    "length_only_linear",
    "word_unigram_hashed_linear",
)
TOKEN_PATTERN = re.compile(r"[a-z0-9_]+")


@dataclass(frozen=True)
class OfficialLogicRow:
    source_index: int
    task_name: str
    question: str
    question_hash: str


class HashedLinearRouter(nn.Module):
    """A linear softmax classifier over deterministic hashed feature bags."""

    def __init__(self, feature_buckets: int, task_count: int) -> None:
        super().__init__()
        self.feature_buckets = feature_buckets
        self.task_count = task_count
        self.weights = nn.EmbeddingBag(
            feature_buckets,
            task_count,
            mode="mean",
            include_last_offset=False,
        )
        self.bias = nn.Parameter(torch.zeros(task_count))

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(self, indices: Tensor, offsets: Tensor) -> Tensor:
        return self.weights(indices, offsets) + self.bias


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def question_hash(task_name: str, question: str) -> str:
    material = f"{task_name}\x00{question}".encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def load_official_rows(
    parquet_path: Path,
    *,
    expected_sha256: str,
) -> list[OfficialLogicRow]:
    observed_sha256 = _file_sha256(parquet_path)
    if observed_sha256 != expected_sha256:
        raise ValueError(
            f"official parquet hash mismatch: {observed_sha256} != {expected_sha256}"
        )
    table = parquet.read_table(parquet_path, columns=["question", "info"])
    columns = table.to_pydict()
    rows = []
    for source_index, (question, raw_info) in enumerate(
        zip(columns["question"], columns["info"])
    ):
        info = json.loads(raw_info)
        task_name = str(info.get("task_name") or info.get("task") or "")
        if not task_name:
            raise ValueError(f"row {source_index} has no task key")
        text = str(question)
        rows.append(
            OfficialLogicRow(
                source_index=source_index,
                task_name=task_name,
                question=text,
                question_hash=question_hash(task_name, text),
            )
        )
    return rows


def split_rows(
    rows: Sequence[OfficialLogicRow], evaluation_fraction: float
) -> tuple[list[OfficialLogicRow], list[OfficialLogicRow]]:
    by_task: dict[str, dict[str, list[OfficialLogicRow]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        by_task[row.task_name][row.question_hash].append(row)
    training = []
    evaluation = []
    for task_name in sorted(by_task):
        groups = sorted(by_task[task_name].items())
        task_rows = sum(len(group) for _, group in groups)
        target = max(1, round(task_rows * evaluation_fraction))
        selected = 0
        for _, group in groups:
            if selected < target:
                evaluation.extend(group)
                selected += len(group)
            else:
                training.extend(group)
    training.sort(key=lambda row: row.source_index)
    evaluation.sort(key=lambda row: row.source_index)
    return training, evaluation


def split_is_verified(
    training: Sequence[OfficialLogicRow], evaluation: Sequence[OfficialLogicRow]
) -> bool:
    train_hashes = {row.question_hash for row in training}
    eval_hashes = {row.question_hash for row in evaluation}
    train_tasks = {row.task_name for row in training}
    eval_tasks = {row.task_name for row in evaluation}
    return (
        train_hashes.isdisjoint(eval_hashes)
        and train_tasks == eval_tasks
        and len(train_tasks) == 29
    )


def _split_sha256(rows: Sequence[OfficialLogicRow]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        payload = {
            "source_index": row.source_index,
            "task_name": row.task_name,
            "question_hash": row.question_hash,
        }
        digest.update(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        )
        digest.update(b"\n")
    return digest.hexdigest()


def _feature_bucket(namespace: str, value: str, buckets: int) -> int:
    material = f"{namespace}\x00{value}".encode("utf-8")
    return zlib.crc32(material) % buckets


def _even_positions(available: int, limit: int) -> list[int]:
    if available <= 0:
        return []
    if available <= limit:
        return list(range(available))
    if limit == 1:
        return [0]
    return [index * (available - 1) // (limit - 1) for index in range(limit)]


def feature_indices(
    question: str,
    *,
    policy: str,
    feature_buckets: int,
    maximum_features: int,
) -> list[int]:
    normalized = " ".join(question.lower().split())
    words = TOKEN_PATTERN.findall(normalized)
    features = [_feature_bucket("bias", "1", feature_buckets)]
    if policy == "length_only_linear":
        features.extend(
            [
                _feature_bucket("char_log2", str(int(math.log2(max(1, len(normalized))))), feature_buckets),
                _feature_bucket("word_log2", str(int(math.log2(max(1, len(words))))), feature_buckets),
                _feature_bucket("lines", str(min(31, question.count("\n"))), feature_buckets),
            ]
        )
    elif policy in ("hashed_word_char_router", "word_unigram_hashed_linear"):
        for word in words[:1024]:
            features.append(_feature_bucket("w1", word, feature_buckets))
        if policy == "hashed_word_char_router":
            for index in range(min(1024, max(0, len(words) - 1))):
                features.append(
                    _feature_bucket(
                        "w2", f"{words[index]}\x00{words[index + 1]}", feature_buckets
                    )
                )
            for ngram_size in (3, 4, 5):
                available = len(normalized) - ngram_size + 1
                for position in _even_positions(available, 680):
                    features.append(
                        _feature_bucket(
                            f"c{ngram_size}",
                            normalized[position : position + ngram_size],
                            feature_buckets,
                        )
                    )
    elif policy != "task_prior":
        raise ValueError(f"unknown policy: {policy}")
    return features[:maximum_features]


def prepare_features(
    rows: Sequence[OfficialLogicRow],
    *,
    policy: str,
    feature_buckets: int,
    maximum_features: int,
) -> list[Tensor]:
    return [
        torch.tensor(
            feature_indices(
                row.question,
                policy=policy,
                feature_buckets=feature_buckets,
                maximum_features=maximum_features,
            ),
            dtype=torch.long,
        )
        for row in rows
    ]


def _pack_feature_batch(features: Sequence[Tensor], indices: Tensor) -> tuple[Tensor, Tensor]:
    selected = [features[int(index)] for index in indices]
    lengths = [len(values) for values in selected]
    offsets = torch.tensor(
        [0] + list(torch.tensor(lengths[:-1]).cumsum(dim=0).tolist()),
        dtype=torch.long,
    )
    return torch.cat(selected), offsets


def train_router(
    *,
    seed: int,
    training_rows: Sequence[OfficialLogicRow],
    training_features: Sequence[Tensor],
    task_names: Sequence[str],
    config: Mapping[str, object],
) -> tuple[HashedLinearRouter, dict[str, object]]:
    router_config = config["phase_1_task_router"]
    candidate_config = router_config["candidate"]
    training_config = router_config["training"]
    assert isinstance(router_config, dict)
    assert isinstance(candidate_config, dict)
    assert isinstance(training_config, dict)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(int(training_config["cpu_threads"]))
    torch.use_deterministic_algorithms(True)
    task_to_id = {task: index for index, task in enumerate(task_names)}
    targets = torch.tensor(
        [task_to_id[row.task_name] for row in training_rows], dtype=torch.long
    )
    counts = Counter(row.task_name for row in training_rows)
    class_weights = torch.tensor(
        [len(training_rows) / (len(task_names) * counts[task]) for task in task_names],
        dtype=torch.float32,
    )
    model = HashedLinearRouter(
        int(candidate_config["feature_buckets"]), len(task_names)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_config["learning_rate"]),
        weight_decay=float(training_config["weight_decay"]),
    )
    epochs = int(training_config["epochs"])
    batch_size = int(training_config["batch_size"])
    final_loss = 0.0
    model.train()
    for epoch in range(epochs):
        generator = torch.Generator(device="cpu").manual_seed(seed * 1009 + epoch)
        order = torch.randperm(len(training_rows), generator=generator)
        for start in range(0, len(training_rows), batch_size):
            batch_indices = order[start : start + batch_size]
            feature_values, offsets = _pack_feature_batch(
                training_features, batch_indices
            )
            logits = model(feature_values, offsets)
            loss = F.cross_entropy(
                logits, targets[batch_indices], weight=class_weights
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            final_loss = float(loss.detach())
    return model, {
        "epochs": epochs,
        "batch_size": batch_size,
        "final_batch_loss": final_loss,
        "parameter_count": model.parameter_count,
    }


def predict_router(
    model: HashedLinearRouter,
    features: Sequence[Tensor],
    *,
    batch_size: int,
) -> Tensor:
    predictions = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            indices = torch.arange(start, min(len(features), start + batch_size))
            values, offsets = _pack_feature_batch(features, indices)
            predictions.append(model(values, offsets).argmax(dim=-1).cpu())
    return torch.cat(predictions)


def routing_metrics(
    predictions: Tensor,
    rows: Sequence[OfficialLogicRow],
    task_names: Sequence[str],
) -> dict[str, object]:
    task_to_id = {task: index for index, task in enumerate(task_names)}
    by_task: dict[str, list[bool]] = defaultdict(list)
    correct = 0
    for prediction, row in zip(predictions.tolist(), rows):
        match = int(prediction) == task_to_id[row.task_name]
        correct += int(match)
        by_task[row.task_name].append(match)
    task_accuracy = {
        task: sum(values) / len(values) for task, values in sorted(by_task.items())
    }
    return {
        "rows": len(rows),
        "micro_accuracy": correct / len(rows),
        "macro_accuracy": sum(task_accuracy.values()) / len(task_accuracy),
        "minimum_task_accuracy": min(task_accuracy.values()),
        "by_task_accuracy": task_accuracy,
    }


def _prior_predictions(
    training_rows: Sequence[OfficialLogicRow],
    evaluation_rows: Sequence[OfficialLogicRow],
    task_names: Sequence[str],
) -> Tensor:
    counts = Counter(row.task_name for row in training_rows)
    majority = max(task_names, key=lambda task: (counts[task], task))
    task_to_id = {task: index for index, task in enumerate(task_names)}
    return torch.full(
        (len(evaluation_rows),), task_to_id[majority], dtype=torch.long
    )


def _checkpoint_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_benchmark(
    config_path: Path,
    parquet_path: Path,
    *,
    checkpoint_dir: Path | None = None,
) -> dict[str, object]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    dataset_config = config["dataset"]
    split_config = config["split"]
    router_config = config["phase_1_task_router"]
    candidate_config = router_config["candidate"]
    training_config = router_config["training"]
    assert isinstance(dataset_config, dict)
    assert isinstance(split_config, dict)
    assert isinstance(router_config, dict)
    assert isinstance(candidate_config, dict)
    assert isinstance(training_config, dict)
    rows = load_official_rows(
        parquet_path, expected_sha256=str(dataset_config["sha256"])
    )
    training_rows, evaluation_rows = split_rows(
        rows, float(split_config["evaluation_fraction"])
    )
    if not split_is_verified(training_rows, evaluation_rows):
        raise ValueError("registered question-hash split failed isolation checks")
    task_names = sorted({row.task_name for row in rows})
    if len(task_names) != int(dataset_config["tasks"]):
        raise ValueError("official task count disagrees with registration")
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    seed_results = []
    checkpoint_receipts = []
    seeds = [int(value) for value in router_config["seeds"]]
    for policy in POLICIES:
        if policy == "task_prior":
            predictions = _prior_predictions(
                training_rows, evaluation_rows, task_names
            )
            metrics = routing_metrics(predictions, evaluation_rows, task_names)
            for seed in seeds:
                seed_results.append(
                    {
                        "seed": seed,
                        "policy": policy,
                        "training": {"parameter_count": 0, "epochs": 0},
                        "evaluation": metrics,
                    }
                )
            continue

        training_features = prepare_features(
            training_rows,
            policy=policy,
            feature_buckets=int(candidate_config["feature_buckets"]),
            maximum_features=int(candidate_config["maximum_features_per_question"]),
        )
        evaluation_features = prepare_features(
            evaluation_rows,
            policy=policy,
            feature_buckets=int(candidate_config["feature_buckets"]),
            maximum_features=int(candidate_config["maximum_features_per_question"]),
        )
        for seed in seeds:
            model, training = train_router(
                seed=seed,
                training_rows=training_rows,
                training_features=training_features,
                task_names=task_names,
                config=config,
            )
            predictions = predict_router(
                model,
                evaluation_features,
                batch_size=int(training_config["batch_size"]),
            )
            seed_results.append(
                {
                    "seed": seed,
                    "policy": policy,
                    "training": training,
                    "evaluation": routing_metrics(
                        predictions, evaluation_rows, task_names
                    ),
                }
            )
            if policy == "hashed_word_char_router" and checkpoint_dir is not None:
                checkpoint_path = checkpoint_dir / f"seed-{seed}.pt"
                torch.save(
                    {
                        "schema": "intellect3-logic-question-router-checkpoint-v0.1",
                        "seed": seed,
                        "policy": policy,
                        "task_names": task_names,
                        "feature_buckets": int(candidate_config["feature_buckets"]),
                        "state_dict": model.state_dict(),
                    },
                    checkpoint_path,
                )
                checkpoint_receipts.append(
                    {
                        "seed": seed,
                        "path": checkpoint_path.as_posix(),
                        "bytes": checkpoint_path.stat().st_size,
                        "sha256": _checkpoint_sha256(checkpoint_path),
                    }
                )

    aggregate: dict[str, dict[str, object]] = {}
    for policy in POLICIES:
        policy_rows = [row for row in seed_results if row["policy"] == policy]
        aggregate[policy] = {
            "parameter_count": int(policy_rows[0]["training"]["parameter_count"]),
            "micro_accuracy": sum(
                float(row["evaluation"]["micro_accuracy"]) for row in policy_rows
            )
            / len(policy_rows),
            "macro_accuracy": sum(
                float(row["evaluation"]["macro_accuracy"]) for row in policy_rows
            )
            / len(policy_rows),
            "minimum_task_accuracy": min(
                float(row["evaluation"]["minimum_task_accuracy"])
                for row in policy_rows
            ),
            "by_task_accuracy": {
                task: sum(
                    float(row["evaluation"]["by_task_accuracy"][task])
                    for row in policy_rows
                )
                / len(policy_rows)
                for task in task_names
            },
        }

    candidate = aggregate["hashed_word_char_router"]
    controls = [aggregate[policy] for policy in POLICIES if policy != "hashed_word_char_router"]
    best_control = max(controls, key=lambda row: float(row["micro_accuracy"]))
    candidate_seed_rows = [
        row for row in seed_results if row["policy"] == "hashed_word_char_router"
    ]
    gate = router_config["promotion_gate"]
    checks = {
        "mean_micro_accuracy": float(candidate["micro_accuracy"])
        >= float(gate["minimum_mean_micro_accuracy"]),
        "each_seed_micro_accuracy": min(
            float(row["evaluation"]["micro_accuracy"])
            for row in candidate_seed_rows
        )
        >= float(gate["minimum_each_seed_micro_accuracy"]),
        "mean_macro_accuracy": float(candidate["macro_accuracy"])
        >= float(gate["minimum_mean_macro_accuracy"]),
        "each_task_accuracy": float(candidate["minimum_task_accuracy"])
        >= float(gate["minimum_each_task_accuracy"]),
        "uplift_over_best_control": float(candidate["micro_accuracy"])
        - float(best_control["micro_accuracy"])
        >= float(gate["minimum_uplift_over_best_control"]),
        "question_only_input": set(OfficialLogicRow.__dataclass_fields__)
        == {"source_index", "task_name", "question", "question_hash"},
        "split_hash_receipts": bool(_split_sha256(training_rows))
        and bool(_split_sha256(evaluation_rows)),
        "all_29_tasks": len(task_names) == 29,
    }
    return {
        "schema": "intellect3-logic-question-router-result-v0.1",
        "scope": "Phase 1 routing infrastructure; not environment mastery",
        "receipt": {
            "config_sha256": _file_sha256(config_path),
            "implementation_sha256": _file_sha256(Path(__file__)),
            "parquet_sha256": _file_sha256(parquet_path),
            "training_split_sha256": _split_sha256(training_rows),
            "evaluation_split_sha256": _split_sha256(evaluation_rows),
            "torch_version": torch.__version__,
            "checkpoints": checkpoint_receipts,
        },
        "dataset": {
            "rows": len(rows),
            "tasks": task_names,
            "training_rows": len(training_rows),
            "evaluation_rows": len(evaluation_rows),
            "training_by_task": dict(sorted(Counter(row.task_name for row in training_rows).items())),
            "evaluation_by_task": dict(sorted(Counter(row.task_name for row in evaluation_rows).items())),
            "question_hashes_disjoint": {
                row.question_hash for row in training_rows
            }.isdisjoint({row.question_hash for row in evaluation_rows}),
        },
        "aggregate": aggregate,
        "promotion": {"passed": all(checks.values()), "checks": checks},
        "seed_results": seed_results,
        "mastery": {
            "achieved": False,
            "reason": "Task routing alone does not produce or verify task answers.",
            "covered_official_solver_tasks": 0,
            "required_official_solver_tasks": 29,
        },
    }


def summary_markdown(payload: Mapping[str, object]) -> str:
    aggregate = payload["aggregate"]
    lines = [
        "# INTELLECT-3 Logic Question Router v0.1",
        "",
        "This is Phase 1 routing infrastructure over the official 11,647-row, 29-task logic subset. It is not an environment-mastery result.",
        "",
        "| Policy | Micro accuracy | Macro accuracy | Minimum task | Parameters |",
        "|---|---:|---:|---:|---:|",
    ]
    for policy in POLICIES:
        row = aggregate[policy]
        lines.append(
            f"| `{policy}` | {float(row['micro_accuracy']):.4f} | "
            f"{float(row['macro_accuracy']):.4f} | "
            f"{float(row['minimum_task_accuracy']):.4f} | "
            f"{int(row['parameter_count'])} |"
        )
    lines.extend(
        [
            "",
            f"Router promotion gate passed: **{str(bool(payload['promotion']['passed'])).upper()}**",
            "",
            f"Train/evaluation rows: `{payload['dataset']['training_rows']}` / `{payload['dataset']['evaluation_rows']}`; question hashes disjoint: `{payload['dataset']['question_hashes_disjoint']}`.",
            "",
            "Mastery remains open: the router selects a task family but does not yet produce answers. Official verifier-backed solvers are still required for all 29 tasks.",
            "",
        ]
    )
    return "\n".join(lines)
