"""Direct terminal-class qualification of DataGoblin's native Aleph BPD path.

This executes the pinned native model and its calibrated interventions on fresh
synthetic development roots. Bounded task training uses independent roots. The
tiny vocabulary model supplies engineering evidence on symbolic tasks.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any

import torch

try:
    from .native_contract import file_hash, object_hash, tensor_state_hash
except ImportError:
    from native_contract import file_hash, object_hash, tensor_state_hash


DG_SOURCE_SHA = "82b88c8592c69fa209b57ef4dac2040db127f278"
ARMS = ("baseline", "bpd_selective", "ordinary_svd", "random_subspace", "shuffled_mask")
DOMAINS = ("synthetic_modular_sum7", "synthetic_indexed_recall7")
OPTIONS = list(range(32, 39))


def _jsonable(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if dataclasses.is_dataclass(value):
        return {
            field.name: _jsonable(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    return value


def _roots(
    split: str, seed: int, count: int | dict[str, int], excluded: set[str]
) -> list[dict[str, Any]]:
    """Generate roots independently of model outputs and reject token collisions."""
    rng = random.Random(seed)
    roots = []
    for domain in DOMAINS:
        domain_count = count[domain] if isinstance(count, dict) else count
        for index in range(domain_count):
            while True:
                values = [rng.randrange(7) for _ in range(rng.randrange(4, 9))]
                if domain == "synthetic_modular_sum7":
                    tokens = [1, *[16 + value for value in values], 3]
                    target = sum(values) % 7
                else:
                    query = rng.randrange(len(values))
                    tokens = [4, 40 + query, 5, *[16 + value for value in values], 3]
                    target = values[query]
                prompt_hash = object_hash(
                    {"token_ids": tokens, "option_tokens": OPTIONS}
                )
                if prompt_hash not in excluded:
                    excluded.add(prompt_hash)
                    break
            roots.append(
                {
                    "root_id": f"dg-native:{split}:{domain}:{index}:{prompt_hash[:16]}",
                    "domain": domain,
                    "token_ids": tokens,
                    "option_tokens": OPTIONS,
                    "optimal_option_indices": [target],
                    "target": target,
                    "prompt_sha256": prompt_hash,
                }
            )
    return roots


def _train_native(model, spec, roots, *, steps: int, seed: int) -> list[float]:
    """Train the native tied model at R=2 with terminal labels and no text trace."""
    if steps == 0:
        return []
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    model.train()
    losses = []
    for _ in range(steps):
        batch = rng.sample(roots, min(8, len(roots)))
        lengths = torch.tensor([len(item["token_ids"]) for item in batch])
        tokens = torch.zeros((len(batch), int(lengths.max())), dtype=torch.long)
        for index, item in enumerate(batch):
            tokens[index, : lengths[index]] = torch.tensor(item["token_ids"])
        targets = torch.tensor([item["target"] for item in batch], dtype=torch.long)
        x = model.embed(tokens)
        for physical in spec.schedule_for_k(2):
            x, _ = model.blocks[physical](x, start_pos=0, kv_cache=None)
        # Padding follows each real prefix; causal attention keeps it invisible
        # to that prefix's terminal position.
        terminal = x[torch.arange(len(batch)), lengths - 1]
        logits = torch.nn.functional.linear(model.norm(terminal), model.embed.weight)[
            :, OPTIONS
        ]
        loss = torch.nn.functional.cross_entropy(logits, targets)
        if not torch.isfinite(loss):
            raise AssertionError("Native task training produced a nonfinite loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach().item()))
    optimizer.zero_grad(set_to_none=True)
    return losses


def run(config: dict[str, Any]) -> dict[str, Any]:
    """Run actual native forwards at each depth and return auditable row receipts."""
    if config.get("gym") != "dg_native_aleph":
        raise ValueError("DataGoblin adapter supports only gym='dg_native_aleph'")
    started = time.perf_counter()
    dg_root = Path(config["dg_root"]).resolve()
    source_sha = subprocess.check_output(
        ["git", "-C", str(dg_root), "rev-parse", "HEAD"], text=True
    ).strip()
    if source_sha != DG_SOURCE_SHA:
        raise ValueError(f"DataGoblin source pin mismatch: {source_sha}")
    sys.path.insert(0, str(dg_root))
    from Agonist.bpd_infer import backend as native_backend
    from Agonist.bpd_infer.algebra import (
        BlockOperatorSpec,
        ComponentSelectionSpec,
        LoopScheduleAlgebra,
        StateSpaceSpec,
        StoppingSpec,
    )

    if (
        Path(native_backend.__file__).resolve()
        != dg_root / "Agonist/bpd_infer/backend.py"
    ):
        raise RuntimeError("Loaded DataGoblin backend came from a different checkout")
    worker = sys.modules["local_worker"]
    if (
        Path(worker.__file__).resolve()
        != dg_root / "scripts/research_v2/local_worker.py"
    ):
        raise RuntimeError("Loaded native Aleph model came from a different checkout")

    seed = int(config.get("seed", 101))
    depths = tuple(
        sorted(set(int(value) for value in config.get("depths", [1, 2, 3, 4])))
    )
    if not depths or min(depths) < 1 or max(depths) > 4:
        raise ValueError("The bounded native qualification supports depths 1 through 4")
    per_domain = int(config.get("per_domain", config.get("roots_per_domain", 8)))
    eval_case_count = int(
        next(
            (
                config[key]
                for key in ("eval_cases", "dev_roots", "eval_roots", "eval_case_count")
                if key in config
            ),
            per_domain * len(DOMAINS),
        )
    )
    calibration_per_domain = int(config.get("calibration_per_domain", 8))
    if not 1 <= eval_case_count <= 128 or not 2 <= calibration_per_domain <= 64:
        raise ValueError("Root counts must fit the bounded qualification limits")
    train_steps = int(config.get("train_steps", config.get("steps", 64)))
    if not 0 <= train_steps <= 256:
        raise ValueError("Task training must use between 0 and 256 optimizer updates")
    width, vocab, rank = 32, 64, 4
    torch.set_num_threads(int(config.get("threads", 2)))
    spec = StateSpaceSpec.tiny_aleph(width=width, vocab=vocab)
    model = native_backend.build_tiny_native_aleph(
        width=width,
        vocab=vocab,
        heads=4,
        kv=2,
        core_ff=width * 4,
        dtype=torch.float32,
        seed=seed,
    )
    backend = native_backend.AgonistBPDInferenceBackend(
        model, spec, dtype=torch.float32
    )
    initial_hash = tensor_state_hash(model)
    data_seed = int(config.get("data_seed", 27001))
    used_prompts: set[str] = set()
    training_roots = (
        _roots("training", data_seed, 32, used_prompts) if train_steps else []
    )
    calibration_roots = _roots(
        "calibration", data_seed + 1, calibration_per_domain, used_prompts
    )
    quotient, remainder = divmod(eval_case_count, len(DOMAINS))
    eval_counts = {
        domain: quotient + (index < remainder) for index, domain in enumerate(DOMAINS)
    }
    eval_roots = _roots("development", data_seed + 2, eval_counts, used_prompts)
    if len(eval_roots) != eval_case_count:
        raise AssertionError("Development root count differs from the requested count")
    prompt_overlap = len(
        {item["prompt_sha256"] for item in calibration_roots}
        & {item["prompt_sha256"] for item in eval_roots}
    )
    if prompt_overlap:
        raise AssertionError("Calibration and evaluation prompts overlap")

    counts = [0] * len(model.blocks)

    def record_visit(index: int):
        def hook(_module, _args, _output):
            counts[index] += 1

        return hook

    handles = [
        block.register_forward_hook(record_visit(index))
        for index, block in enumerate(model.blocks)
    ]

    rows: list[dict[str, Any]] = []
    deltas = {arm: [] for arm in ARMS[1:]}
    try:
        losses = _train_native(
            model, spec, training_roots, steps=train_steps, seed=seed + 1000
        )
        training_visits = list(counts)
        expected_training = [
            train_steps * (2 if 1 <= index <= 10 else 1) for index in range(14)
        ]
        if training_visits != expected_training:
            raise AssertionError(
                "Native training did not execute its registered shared schedule"
            )
        model.eval().requires_grad_(False)
        checkpoint_hash = tensor_state_hash(model)
        if train_steps and checkpoint_hash == initial_hash:
            raise AssertionError("Training left every native model parameter unchanged")
        counts[:] = [0] * len(counts)
        calibration = backend.fit_bpd_calibration(
            calibration_roots,
            depths=(1, 2, 3, 4),
            rank=rank,
            seed=seed + 3000,
        )
        calibration_visits = list(counts)
        expected_calibration = [
            len(calibration_roots) * (1 if index == 0 else 4) for index in range(14)
        ]
        if calibration_visits != expected_calibration:
            raise AssertionError(
                "Calibration did not execute every registered native trajectory"
            )
        factor_hash = object_hash(_jsonable(calibration))
        if tensor_state_hash(model) != checkpoint_hash:
            raise AssertionError("Calibration changed frozen model parameters")
        if calibration.calibration_root_count != len(calibration_roots):
            raise AssertionError("Calibration root count is incomplete")
        parity_diffs = []
        for item in eval_roots:
            for depth in depths:
                baseline_logits = None
                for arm in ARMS:
                    counts[:] = [0] * len(counts)
                    t0 = time.perf_counter()
                    if arm == "baseline":
                        logits, _, _ = backend.forward_cold_k(item["token_ids"], depth)
                        baseline_logits = logits.clone()
                    else:
                        algebra = LoopScheduleAlgebra(
                            name=arm,
                            S=spec,
                            Phi=BlockOperatorSpec(precision="float32"),
                            w=ComponentSelectionSpec(mode=arm, rank=rank, alpha=0.25),
                            sigma=StoppingSpec(fixed_k=depth, max_k=depth),
                        )
                        out = backend.forward_incremental_depths(
                            item["token_ids"],
                            depths=(depth,),
                            calibration=calibration,
                            algebra=algebra,
                        )
                        logits = out["logits"][depth]
                        deltas[arm].append(
                            float((logits - baseline_logits).abs().max().item())
                        )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    visit_counts = list(counts)
                    expected_counts = [
                        depth if 1 <= index <= 10 else 1 for index in range(14)
                    ]
                    if visit_counts != expected_counts:
                        raise AssertionError(
                            f"Native loop visits mismatch: {visit_counts} != {expected_counts}"
                        )
                    if not torch.isfinite(logits).all() or not math.isfinite(
                        elapsed_ms
                    ):
                        raise AssertionError("Native forward produced nonfinite values")
                    prediction = int(logits[item["option_tokens"]].argmax().item())
                    parameter_hash_after = tensor_state_hash(model)
                    if parameter_hash_after != checkpoint_hash:
                        raise AssertionError(
                            "Evaluation changed frozen model parameters"
                        )
                    rows.append(
                        {
                            "root_id": item["root_id"],
                            "domain": item["domain"],
                            "arm": arm,
                            "depth": depth,
                            "seed": seed,
                            "checkpoint_sha256": checkpoint_hash,
                            "prompt_sha256": item["prompt_sha256"],
                            "prediction": prediction,
                            "target": item["target"],
                            "correct": prediction == item["target"],
                            "observed_visits": visit_counts[1],
                            "expected_visits": depth,
                            "visit_unit": "shared_core_pass",
                            "physical_block_visits": visit_counts,
                            "actual_block_token_visits": sum(visit_counts)
                            * len(item["token_ids"]),
                            "latency_ms": elapsed_ms,
                            "answer_kind": "terminal_class",
                            "text_cot_tokens": 0,
                            "parameter_hash_after": parameter_hash_after,
                            "factor_sha256": factor_hash,
                            "answer_readout": "argmax_of_seven_fixed_answer_token_logits",
                            "evaluation_split": "synthetic_development",
                        }
                    )
                # Verify the exact incremental path on one root at every requested depth.
                if item is eval_roots[0]:
                    exact = backend.forward_incremental_depths(
                        item["token_ids"], depths=(depth,)
                    )
                    difference = float(
                        (exact["logits"][depth] - baseline_logits).abs().max().item()
                    )
                    parity_diffs.append(difference)
                    if difference > 1e-6:
                        raise AssertionError(
                            f"Cold/incremental logit parity failed: {difference}"
                        )
        if object_hash(_jsonable(calibration)) != factor_hash:
            raise AssertionError("Evaluation changed frozen calibration factors")
        if any(max(values, default=0.0) <= 1e-8 for values in deltas.values()):
            raise AssertionError(
                "A calibrated intervention or matched control did not affect logits"
            )
    finally:
        for handle in handles:
            handle.remove()

    artifacts = {}
    if config.get("checkpoint_dir") is not None:
        directory = Path(config["checkpoint_dir"])
        directory.mkdir(parents=True, exist_ok=True)
        model_path = directory / f"dg_native_aleph_seed{seed}.pt"
        factor_path = directory / f"dg_native_aleph_seed{seed}_calibration.pt"
        torch.save(
            {
                "state_dict": model.state_dict(),
                "tensor_state_sha256": checkpoint_hash,
                "source_commit": source_sha,
                "seed": seed,
                "train_steps": train_steps,
                "model_kwargs": {
                    "width": width,
                    "vocab": vocab,
                    "heads": 4,
                    "kv": 2,
                    "core_ff": width * 4,
                },
            },
            model_path,
        )
        torch.save(
            {
                "calibration": {
                    field.name: getattr(calibration, field.name)
                    for field in dataclasses.fields(calibration)
                },
                "factor_sha256": factor_hash,
                "model_tensor_state_sha256": checkpoint_hash,
                "source_commit": source_sha,
            },
            factor_path,
        )
        artifacts = {
            "checkpoint_file": str(model_path),
            "checkpoint_file_sha256": file_hash(model_path),
            "factor_file": str(factor_path),
            "factor_file_sha256": file_hash(factor_path),
        }

    return {
        "metadata": {
            "gym": "dg_native_aleph",
            "adapter": "datagoblin_native_aleph_bpd",
            "repository": "MoralityLabAI/DataGoblin",
            "source_commit": source_sha,
            "source_pr": 147,
            "source_url": f"https://github.com/MoralityLabAI/DataGoblin/blob/{source_sha}/Agonist/bpd_infer/backend.py",
            "model_class": "AlephNativeModel",
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "width": width,
            "vocab": vocab,
            "dtype": "float32",
            "device": "cpu",
            "depths": list(depths),
            "arms": list(ARMS),
            "seed": seed,
            "checkpoint_sha256": checkpoint_hash,
            "checkpoint_hash_kind": "canonical_tensor_state",
            "checkpoint_provenance": "local_synthetic_task_training"
            if train_steps
            else "deterministic_random_initialization",
            "initialization_sha256": initial_hash,
            "evidence_class": "native_tiny_trained_task_qualification"
            if train_steps
            else "untrained_execution_qualification",
            "language_benchmark_eligible": False,
            "score_scope": "synthetic_development_terminal_class",
            "factor_origin": "native_PR147_fit_bpd_calibration",
            "factor_estimator": "utility_weighted_loop_delta_svd",
            "bilinear_parameter_decomposition_trained": False,
            "factor_sha256": factor_hash,
            "rank": rank,
            "calibration_roots": len(calibration_roots),
            "development_roots": len(eval_roots),
            "eval_case_count": eval_case_count,
            "development_cases_by_domain": eval_counts,
            "training_roots": len(training_roots),
            "parameter_training_steps": train_steps,
            "train_steps": train_steps,
            "training_depth": 2,
            "training_batch_size": 8,
            "training_root_hash": object_hash(
                [item["root_id"] for item in training_roots]
            ),
            "calibration_root_hash": object_hash(
                [item["root_id"] for item in calibration_roots]
            ),
            "development_root_hash": object_hash(
                [item["root_id"] for item in eval_roots]
            ),
            "answer_tokens": OPTIONS,
            "text_cot_tokens": 0,
            **artifacts,
        },
        "rows": rows,
        "diagnostics": {
            "training_physical_block_visits": training_visits,
            "training_first_loss": losses[0] if losses else None,
            "training_last_loss": losses[-1] if losses else None,
            "calibration_physical_block_visits": calibration_visits,
            "calibration_eval_prompt_overlap": prompt_overlap,
            "cold_incremental_max_abs_diff": max(parity_diffs),
            "intervention_max_abs_logit_delta": {
                arm: max(values) for arm, values in deltas.items()
            },
            "bpd_basis_orthogonality_error": float(
                (calibration.bpd_basis.T @ calibration.bpd_basis - torch.eye(rank))
                .abs()
                .max()
                .item()
            ),
            "calibration_factor_hash_unchanged": True,
            "model_parameter_hash_unchanged": True,
            "wall_seconds": time.perf_counter() - started,
        },
    }
