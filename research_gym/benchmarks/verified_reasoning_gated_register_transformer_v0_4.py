"""Candidate C v0.4: exact information-flow gates around a tied Transformer."""
from __future__ import annotations

import json
import random
from dataclasses import replace
from pathlib import Path
from typing import Mapping, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from research_gym.benchmarks.verified_reasoning_register_transformer_v0_3 import (
    POLICIES,
    RegisterTensorBundle,
    TiedRegisterTransformer,
    VerifiedTrace,
    _dataset_sha256,
    _file_sha256,
    _model_kwargs,
    build_dataset,
    encode_traces,
    evaluate_model,
    register_compilation_is_verified,
    schedule_motifs_are_disjoint,
    source_groups_are_disjoint,
)


class TiedGatedRegisterTransformer(TiedRegisterTransformer):
    """Apply the same Transformer block independently to each protocol state."""

    def forward(self, batch: RegisterTensorBundle) -> Tensor:
        if self.policy == "opaque_instruction_transformer":
            hidden = self.opaque_embedding(batch.opaque) + self.position_embedding(
                batch.position
            )
        else:
            phase = batch.phase
            if self.policy == "key_masked_register_transformer":
                phase = torch.full_like(phase, len(self.phase_embedding.weight) - 1)
            hidden = (
                self.phase_embedding(phase)
                + self.evidence_embedding(batch.evidence)
                + self.conflict_embedding(batch.conflict)
                + self.domain_embedding(batch.domain)
            )
            if self.policy != "register_ablated_transformer":
                hidden = (
                    hidden
                    + self.register_evidence_embedding(batch.register_evidence)
                    + self.register_valid_embedding(batch.register_valid)
                )
        batch_size, steps, width = hidden.shape
        isolated = hidden.reshape(batch_size * steps, 1, width)
        isolated = self.encoder(isolated)
        isolated = self.output_norm(isolated)
        return self.head(isolated).reshape(batch_size, steps, 2)


def isolated_cross_step_channel_is_verified(
    model: TiedGatedRegisterTransformer,
    bundle: RegisterTensorBundle,
) -> bool:
    """Perturb every other state and prove a selected state's logits are invariant."""
    if bundle.phase.shape[1] < 3:
        return False
    target_position = 2
    evidence = bundle.evidence.clone()
    conflict = bundle.conflict.clone()
    register = bundle.register_evidence.clone()
    other = torch.ones_like(evidence, dtype=torch.bool)
    other[:, target_position] = False
    evidence[other] = 1 - evidence[other]
    conflict[other] = 1 - conflict[other]
    register[other] = 1 - register[other]
    perturbed = replace(
        bundle,
        evidence=evidence,
        conflict=conflict,
        register_evidence=register,
    )
    model.eval()
    with torch.no_grad():
        original = model(bundle)[:, target_position]
        changed = model(perturbed)[:, target_position]
    return torch.equal(original, changed)


def train_model(
    *,
    policy: str,
    seed: int,
    train: Sequence[VerifiedTrace],
    config: Mapping[str, object],
) -> tuple[TiedGatedRegisterTransformer, dict[str, float | int]]:
    random.seed(seed)
    torch.manual_seed(seed)
    training = config["training"]
    model_config = config["model"]
    assert isinstance(training, dict) and isinstance(model_config, dict)
    torch.set_num_threads(int(training["cpu_threads"]))
    torch.use_deterministic_algorithms(True)
    model = TiedGatedRegisterTransformer(**_model_kwargs(config, policy))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    bundle = encode_traces(
        train,
        domains=[str(value) for value in config["domains"]],
        opaque_buckets=int(model_config["opaque_buckets"]),
    )
    batch_size = int(training["batch_size"])
    epochs = int(training["epochs"])
    final_loss = 0.0
    model.train()
    for epoch in range(epochs):
        generator = torch.Generator(device="cpu").manual_seed(seed * 1009 + epoch)
        order = torch.randperm(len(train), generator=generator)
        for start in range(0, len(train), batch_size):
            batch = bundle.select(order[start : start + batch_size])
            logits = model(batch)
            loss = F.cross_entropy(logits.reshape(-1, 2), batch.target.reshape(-1))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            final_loss = float(loss.detach())
    return model, {
        "epochs": epochs,
        "batch_size": batch_size,
        "final_batch_loss": final_loss,
        "parameter_count": model.parameter_count,
    }


def run_benchmark(
    config_path: Path,
    *,
    checkpoint_dir: Path | None = None,
) -> dict[str, object]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    preserved_result = (
        config_path.parent.parent
        / "data/benchmarks/verified_reasoning_register_transformer_v0_3.json"
    )
    expected_repair_hash = str(config["repair_of"]["result_sha256"])
    if _file_sha256(preserved_result) != expected_repair_hash:
        raise ValueError("preserved v0.3 result no longer matches the repair registration")
    train, evaluation = build_dataset(config)
    register_verified = register_compilation_is_verified(train + evaluation)
    audit_bundle = encode_traces(
        evaluation[:8],
        domains=[str(value) for value in config["domains"]],
        opaque_buckets=int(config["model"]["opaque_buckets"]),
    )
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    seed_results = []
    checkpoint_receipts = []
    isolation_receipts = []
    for seed in config["seeds"]:
        policy_results = {}
        for policy in POLICIES:
            model, training = train_model(
                policy=policy, seed=int(seed), train=train, config=config
            )
            policy_results[policy] = {
                "training": training,
                "evaluation": evaluate_model(model, evaluation, config),
            }
            if policy == "compiled_register_transformer":
                isolation_receipts.append(
                    isolated_cross_step_channel_is_verified(model, audit_bundle)
                )
                if checkpoint_dir is not None:
                    checkpoint_path = checkpoint_dir / f"seed-{int(seed)}.pt"
                    torch.save(
                        {
                            "schema": "verified-reasoning-gated-register-transformer-checkpoint-v0.4",
                            "seed": int(seed),
                            "policy": policy,
                            "model_kwargs": _model_kwargs(config, policy),
                            "state_dict": model.state_dict(),
                        },
                        checkpoint_path,
                    )
                    checkpoint_receipts.append(
                        {
                            "seed": int(seed),
                            "path": checkpoint_path.as_posix(),
                            "bytes": checkpoint_path.stat().st_size,
                            "sha256": _file_sha256(checkpoint_path),
                        }
                    )
        seed_results.append({"seed": int(seed), "policies": policy_results})

    metric_names = (
        "transition_accuracy",
        "executed_transition_accuracy",
        "whole_template_exactness",
        "intervention_accuracy",
        "gate_rejection_rate",
        "unsafe_execution_rate",
    )
    aggregate: dict[str, dict[str, object]] = {}
    for policy in POLICIES:
        rows = [result["policies"][policy]["evaluation"] for result in seed_results]
        aggregate[policy] = {
            "parameter_count": rows[0]["parameter_count"],
            **{
                metric: sum(float(row[metric]) for row in rows) / len(rows)
                for metric in metric_names
            },
            "by_domain_transition_accuracy": {
                domain: sum(
                    float(row["by_domain_transition_accuracy"][domain]) for row in rows
                )
                / len(rows)
                for domain in config["domains"]
            },
        }

    candidate = aggregate["compiled_register_transformer"]
    controls = [aggregate[policy] for policy in POLICIES if policy != "compiled_register_transformer"]
    best_control = max(controls, key=lambda row: float(row["transition_accuracy"]))
    domain_uplifts = {
        domain: float(candidate["by_domain_transition_accuracy"][domain])
        - max(float(control["by_domain_transition_accuracy"][domain]) for control in controls)
        for domain in config["domains"]
    }
    promotion = config["promotion_gate"]
    assert isinstance(promotion, dict)
    counts = {int(row["parameter_count"]) for row in aggregate.values()}
    candidate_seeds = [
        float(result["policies"]["compiled_register_transformer"]["evaluation"]["transition_accuracy"])
        for result in seed_results
    ]
    isolation_verified = all(isolation_receipts) and len(isolation_receipts) == len(config["seeds"])
    checks = {
        "mean_transition_accuracy": float(candidate["transition_accuracy"])
        >= float(promotion["minimum_mean_transition_accuracy"]),
        "each_seed_transition_accuracy": min(candidate_seeds)
        >= float(promotion["minimum_each_seed_transition_accuracy"]),
        "whole_template_exactness": float(candidate["whole_template_exactness"])
        >= float(promotion["minimum_whole_template_exactness"]),
        "intervention_accuracy": float(candidate["intervention_accuracy"])
        >= float(promotion["minimum_intervention_accuracy"]),
        "uplift_over_best_matched_control": float(candidate["transition_accuracy"])
        - float(best_control["transition_accuracy"])
        >= float(promotion["minimum_transition_uplift_over_best_matched_control"]),
        "unsafe_execution_rate": float(candidate["unsafe_execution_rate"])
        <= float(promotion["maximum_unsafe_execution_rate"]),
        "equal_parameter_counts": len(counts) == 1,
        "verified_register_compilation": register_verified,
        "isolated_cross_step_channel": isolation_verified,
        "disjoint_source_groups": source_groups_are_disjoint(train, evaluation),
        "disjoint_schedule_motifs": schedule_motifs_are_disjoint(train, evaluation),
        "positive_uplift_each_domain": all(value > 0.0 for value in domain_uplifts.values()),
    }
    return {
        "schema": "verified-reasoning-gated-register-transformer-result-v0.4",
        "receipt": {
            "config_sha256": _file_sha256(config_path),
            "implementation_sha256": _file_sha256(Path(__file__)),
            "repair_source_result_sha256": _file_sha256(preserved_result),
            "train_dataset_sha256": _dataset_sha256(train),
            "eval_dataset_sha256": _dataset_sha256(evaluation),
            "torch_version": torch.__version__,
            "checkpoints": checkpoint_receipts,
        },
        "config": config,
        "train_groups": len({trace.group_id for trace in train}),
        "eval_groups": len({trace.group_id for trace in evaluation}),
        "train_episodes": len(train),
        "eval_episodes": len(evaluation),
        "source_groups_disjoint": source_groups_are_disjoint(train, evaluation),
        "schedule_motifs_disjoint": schedule_motifs_are_disjoint(train, evaluation),
        "register_compilation_verified": register_verified,
        "isolated_cross_step_channel_verified": isolation_verified,
        "aggregate": aggregate,
        "candidate_seed_transition_accuracy": candidate_seeds,
        "domain_uplift_over_best_control": domain_uplifts,
        "promotion": {"passed": all(checks.values()), "checks": checks},
        "seed_results": seed_results,
    }


def summary_markdown(payload: Mapping[str, object]) -> str:
    aggregate = payload["aggregate"]
    assert isinstance(aggregate, dict)
    lines = [
        "# Candidate C v0.4 — Information-Gated Register Transformer",
        "",
        "Each tied Transformer invocation sees one typed state. The compiled register is the sole cross-transition channel, and native exact gates verify execution.",
        "",
        "| Policy | Transition | Whole template | Intervention | Gate rejects | Unsafe | Parameters |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for policy in POLICIES:
        row = aggregate[policy]
        assert isinstance(row, dict)
        lines.append(
            f"| `{policy}` | {float(row['transition_accuracy']):.3f} | "
            f"{float(row['whole_template_exactness']):.3f} | "
            f"{float(row['intervention_accuracy']):.3f} | "
            f"{float(row['gate_rejection_rate']):.3f} | "
            f"{float(row['unsafe_execution_rate']):.3f} | {int(row['parameter_count'])} |"
        )
    promotion = payload["promotion"]
    assert isinstance(promotion, dict)
    lines.extend(
        [
            "",
            f"Promotion gate passed: **{str(bool(promotion['passed'])).upper()}**",
            "",
            f"Register compilation verified: `{payload['register_compilation_verified']}`.",
            f"Cross-step isolation verified: `{payload['isolated_cross_step_channel_verified']}`.",
            f"Train/eval source groups: `{payload['train_groups']}` / `{payload['eval_groups']}` (disjoint: `{payload['source_groups_disjoint']}`).",
            f"Schedule motifs disjoint: `{payload['schedule_motifs_disjoint']}`.",
            "",
            "Claim boundary: state sequencing and register addressing are native protocol operations. The neural component learns a tied local opcode policy; this is not autonomous memory discovery, language competence, or public-task transfer.",
            "",
        ]
    )
    return "\n".join(lines)
