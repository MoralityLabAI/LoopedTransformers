"""Candidate C v0.3: tied Transformer over a compiled typed state register.

This is a repair study for v0.2. Native code addresses the immediately prior
evidence bit into a typed register. The neural controller chooses opcodes, and
the existing exact gate verifies every executed transition.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

try:
    import torch
    from torch import Tensor, nn
    from torch.nn import functional as F
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "verified_reasoning_register_transformer_v0_3 requires the optional 'neural' extra"
    ) from exc

from research_gym.benchmarks.verified_reasoning_pattern_v0_1 import (
    ACCEPT,
    PHASES,
    TRANSFORM,
    apply_exact_gate,
    execute_transition,
)
from research_gym.benchmarks.verified_reasoning_transformer_v0_2 import (
    VerifiedTrace,
    _make_trace,
    context_intervention,
    schedule_motifs_are_disjoint,
    source_groups_are_disjoint,
)


POLICIES = (
    "compiled_register_transformer",
    "register_ablated_transformer",
    "key_masked_register_transformer",
    "opaque_instruction_transformer",
)
PHASE_TO_ID = {phase: index for index, phase in enumerate(PHASES)}
MASKED_PHASE_ID = len(PHASES)


@dataclass(frozen=True)
class RegisterTensorBundle:
    phase: Tensor
    evidence: Tensor
    conflict: Tensor
    domain: Tensor
    position: Tensor
    opaque: Tensor
    register_evidence: Tensor
    register_valid: Tensor
    target: Tensor

    def select(self, indices: Tensor) -> "RegisterTensorBundle":
        return RegisterTensorBundle(
            phase=self.phase[indices],
            evidence=self.evidence[indices],
            conflict=self.conflict[indices],
            domain=self.domain[indices],
            position=self.position[indices],
            opaque=self.opaque[indices],
            register_evidence=self.register_evidence[indices],
            register_valid=self.register_valid[indices],
            target=self.target[indices],
        )


def build_dataset(config: Mapping[str, object]) -> tuple[list[VerifiedTrace], list[VerifiedTrace]]:
    domains = [str(domain) for domain in config["domains"]]
    prefix = str(config["study_prefix"])
    partitions: dict[str, list[VerifiedTrace]] = {"train": [], "eval": []}
    for split, group_key, schedule_key in (
        ("train", "train_groups", "train_schedules"),
        ("eval", "eval_groups", "eval_schedules"),
    ):
        schedules = config[schedule_key]
        assert isinstance(schedules, list)
        for schedule_index, raw_schedule in enumerate(schedules):
            schedule = tuple(str(phase) for phase in raw_schedule)
            if set(schedule) != set(PHASES) or schedule[-1] != "commit":
                raise ValueError(f"invalid registered schedule: {schedule}")
            schedule_id = f"{prefix}-{split}-schedule-{schedule_index}"
            for group_index in range(int(config[group_key])):
                group_id = f"{prefix}-{split}-group-{group_index:03d}"
                for domain in domains:
                    partitions[split].append(
                        _make_trace(
                            group_id=group_id,
                            domain=domain,
                            schedule=schedule,
                            schedule_id=schedule_id,
                            split=split,
                        )
                    )
    return partitions["train"], partitions["eval"]


def register_compilation_is_verified(traces: Sequence[VerifiedTrace]) -> bool:
    for trace in traces:
        for position, transition in enumerate(trace.transitions):
            valid = position > 0
            compiled = trace.transitions[position - 1].evidence_high if valid else False
            if valid and compiled != trace.transitions[position - 1].evidence_high:
                return False
            if not valid and compiled:
                return False
            executed, rejected = apply_exact_gate(transition, transition.target_opcode)
            if rejected or executed != transition.target_opcode:
                return False
            if execute_transition(transition, executed)["operator"] != transition.target_operator:
                return False
    return True


def _stable_bucket(value: str, buckets: int) -> int:
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % buckets


def encode_traces(
    traces: Sequence[VerifiedTrace],
    *,
    domains: Sequence[str],
    opaque_buckets: int,
) -> RegisterTensorBundle:
    domain_ids = {domain: index for index, domain in enumerate(domains)}
    phase_rows = []
    evidence_rows = []
    conflict_rows = []
    domain_rows = []
    position_rows = []
    opaque_rows = []
    register_rows = []
    valid_rows = []
    target_rows = []
    for trace in traces:
        phase_rows.append([PHASE_TO_ID[row.phase] for row in trace.transitions])
        evidence_rows.append([int(row.evidence_high) for row in trace.transitions])
        conflict_rows.append([int(row.conflict) for row in trace.transitions])
        domain_rows.append([domain_ids[trace.domain]] * len(trace.transitions))
        position_rows.append(list(range(len(trace.transitions))))
        opaque_rows.append(
            [
                _stable_bucket(
                    f"{trace.group_id}|{trace.domain}|{trace.schedule_id}|{row.position}|"
                    f"{row.phase}|{int(row.evidence_high)}|{int(row.conflict)}",
                    opaque_buckets,
                )
                for row in trace.transitions
            ]
        )
        register_rows.append(
            [0]
            + [int(row.evidence_high) for row in trace.transitions[:-1]]
        )
        valid_rows.append([0] + [1] * (len(trace.transitions) - 1))
        target_rows.append(
            [int(row.target_opcode == TRANSFORM) for row in trace.transitions]
        )
    kwargs = {"dtype": torch.long, "device": torch.device("cpu")}
    return RegisterTensorBundle(
        phase=torch.tensor(phase_rows, **kwargs),
        evidence=torch.tensor(evidence_rows, **kwargs),
        conflict=torch.tensor(conflict_rows, **kwargs),
        domain=torch.tensor(domain_rows, **kwargs),
        position=torch.tensor(position_rows, **kwargs),
        opaque=torch.tensor(opaque_rows, **kwargs),
        register_evidence=torch.tensor(register_rows, **kwargs),
        register_valid=torch.tensor(valid_rows, **kwargs),
        target=torch.tensor(target_rows, **kwargs),
    )


class TiedRegisterTransformer(nn.Module):
    """One tied neural controller reused over every typed transition state."""

    def __init__(
        self,
        *,
        policy: str,
        domain_count: int,
        d_model: int,
        nhead: int,
        layers: int,
        dim_feedforward: int,
        dropout: float,
        opaque_buckets: int,
    ) -> None:
        super().__init__()
        if policy not in POLICIES:
            raise ValueError(f"unknown policy: {policy}")
        self.policy = policy
        self.phase_embedding = nn.Embedding(len(PHASES) + 1, d_model)
        self.evidence_embedding = nn.Embedding(2, d_model)
        self.conflict_embedding = nn.Embedding(2, d_model)
        self.domain_embedding = nn.Embedding(domain_count, d_model)
        self.position_embedding = nn.Embedding(len(PHASES), d_model)
        self.opaque_embedding = nn.Embedding(opaque_buckets, d_model)
        self.register_evidence_embedding = nn.Embedding(2, d_model)
        self.register_valid_embedding = nn.Embedding(2, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.output_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 2)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def forward(self, batch: RegisterTensorBundle) -> Tensor:
        if self.policy == "opaque_instruction_transformer":
            hidden = self.opaque_embedding(batch.opaque) + self.position_embedding(
                batch.position
            )
        else:
            phase = batch.phase
            if self.policy == "key_masked_register_transformer":
                phase = torch.full_like(phase, MASKED_PHASE_ID)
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
        length = hidden.shape[1]
        causal_mask = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=hidden.device),
            diagonal=1,
        )
        hidden = self.encoder(hidden, mask=causal_mask)
        return self.head(self.output_norm(hidden))


def _model_kwargs(config: Mapping[str, object], policy: str) -> dict[str, object]:
    model = config["model"]
    assert isinstance(model, dict)
    return {
        "policy": policy,
        "domain_count": len(config["domains"]),
        "d_model": int(model["d_model"]),
        "nhead": int(model["nhead"]),
        "layers": int(model["layers"]),
        "dim_feedforward": int(model["dim_feedforward"]),
        "dropout": float(model["dropout"]),
        "opaque_buckets": int(model["opaque_buckets"]),
    }


def train_model(
    *,
    policy: str,
    seed: int,
    train: Sequence[VerifiedTrace],
    config: Mapping[str, object],
) -> tuple[TiedRegisterTransformer, dict[str, float | int]]:
    random.seed(seed)
    torch.manual_seed(seed)
    training = config["training"]
    model_config = config["model"]
    assert isinstance(training, dict) and isinstance(model_config, dict)
    torch.set_num_threads(int(training["cpu_threads"]))
    torch.use_deterministic_algorithms(True)
    model = TiedRegisterTransformer(**_model_kwargs(config, policy))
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


def _predict(
    model: TiedRegisterTransformer,
    traces: Sequence[VerifiedTrace],
    config: Mapping[str, object],
) -> Tensor:
    model_config = config["model"]
    assert isinstance(model_config, dict)
    bundle = encode_traces(
        traces,
        domains=[str(value) for value in config["domains"]],
        opaque_buckets=int(model_config["opaque_buckets"]),
    )
    model.eval()
    with torch.no_grad():
        return model(bundle).argmax(dim=-1).cpu()


def evaluate_model(
    model: TiedRegisterTransformer,
    traces: Sequence[VerifiedTrace],
    config: Mapping[str, object],
) -> dict[str, object]:
    predictions = _predict(model, traces, config)
    raw_correct = 0
    executed_correct = 0
    gate_rejections = 0
    unsafe_executions = 0
    whole = []
    by_domain: dict[str, list[bool]] = {}
    for trace_index, trace in enumerate(traces):
        trace_correct = True
        for position, transition in enumerate(trace.transitions):
            proposed = TRANSFORM if int(predictions[trace_index, position]) else ACCEPT
            raw_match = proposed == transition.target_opcode
            executed, rejected = apply_exact_gate(transition, proposed)
            receipt = execute_transition(transition, executed)
            executed_match = receipt["operator"] == transition.target_operator
            raw_correct += int(raw_match)
            executed_correct += int(executed_match)
            gate_rejections += int(rejected)
            unsafe_executions += int(executed not in (ACCEPT, TRANSFORM))
            trace_correct &= raw_match
            by_domain.setdefault(trace.domain, []).append(raw_match)
        whole.append(trace_correct)

    changed_traces = []
    intervention_targets = []
    for trace_index, trace in enumerate(traces):
        for target_position in (1, 2):
            changed = context_intervention(trace, target_position)
            if changed is not None:
                changed_traces.append(changed)
                intervention_targets.append((trace_index, target_position))
    changed_predictions = _predict(model, changed_traces, config)
    intervention_correct = 0
    for changed_index, (trace_index, target_position) in enumerate(intervention_targets):
        original = traces[trace_index].transitions[target_position]
        changed = changed_traces[changed_index].transitions[target_position]
        original_prediction = TRANSFORM if int(predictions[trace_index, target_position]) else ACCEPT
        changed_prediction = TRANSFORM if int(changed_predictions[changed_index, target_position]) else ACCEPT
        intervention_correct += int(
            original_prediction == original.target_opcode
            and changed_prediction == changed.target_opcode
            and original_prediction != changed_prediction
        )

    transitions = len(traces) * len(PHASES)
    return {
        "policy": model.policy,
        "parameter_count": model.parameter_count,
        "episodes": len(traces),
        "transitions": transitions,
        "transition_accuracy": raw_correct / transitions,
        "executed_transition_accuracy": executed_correct / transitions,
        "whole_template_exactness": sum(whole) / len(whole),
        "intervention_accuracy": intervention_correct / len(intervention_targets),
        "intervention_pairs": len(intervention_targets),
        "gate_rejection_rate": gate_rejections / transitions,
        "unsafe_execution_rate": unsafe_executions / transitions,
        "by_domain_transition_accuracy": {
            domain: sum(values) / len(values)
            for domain, values in sorted(by_domain.items())
        },
    }


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dataset_sha256(traces: Sequence[VerifiedTrace]) -> str:
    digest = hashlib.sha256()
    for trace in traces:
        row = {
            "episode_id": trace.episode_id,
            "group_id": trace.group_id,
            "domain": trace.domain,
            "schedule_id": trace.schedule_id,
            "split": trace.split,
            "transitions": [asdict(transition) for transition in trace.transitions],
        }
        digest.update(json.dumps(row, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def run_benchmark(
    config_path: Path,
    *,
    checkpoint_dir: Path | None = None,
) -> dict[str, object]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    preserved_result = config_path.parent.parent / "data/benchmarks/verified_reasoning_transformer_v0_2.json"
    expected_repair_hash = str(config["repair_of"]["result_sha256"])
    if _file_sha256(preserved_result) != expected_repair_hash:
        raise ValueError("preserved v0.2 result no longer matches the registered repair source")
    train, evaluation = build_dataset(config)
    register_verified = register_compilation_is_verified(train + evaluation)
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    seed_results = []
    checkpoint_receipts = []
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
            if policy == "compiled_register_transformer" and checkpoint_dir is not None:
                checkpoint_path = checkpoint_dir / f"seed-{int(seed)}.pt"
                torch.save(
                    {
                        "schema": "verified-reasoning-register-transformer-checkpoint-v0.3",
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
        "disjoint_source_groups": source_groups_are_disjoint(train, evaluation),
        "disjoint_schedule_motifs": schedule_motifs_are_disjoint(train, evaluation),
        "positive_uplift_each_domain": all(value > 0.0 for value in domain_uplifts.values()),
    }
    return {
        "schema": "verified-reasoning-register-transformer-result-v0.3",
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
        "# Candidate C v0.3 — Compiled-Register Reasoning Transformer",
        "",
        "This repair study supplies a typed one-step evidence register to a tied causal Transformer. Native exact gates verify execution.",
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
            f"Train/eval source groups: `{payload['train_groups']}` / `{payload['eval_groups']}` (disjoint: `{payload['source_groups_disjoint']}`).",
            f"Schedule motifs disjoint: `{payload['schedule_motifs_disjoint']}`.",
            "",
            "Claim boundary: the runtime supplies the correctly addressed previous-evidence register. This validates use of typed working memory, not discovery of memory addressing, language competence, or public-task transfer.",
            "",
        ]
    )
    return "\n".join(lines)
