"""Candidate C v0.5: variable-length programs over a typed register bank."""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Mapping, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


ACCEPT = "accept"
TRANSFORM = "transform"
MODES = ("and", "or", "xor")
INSTRUCTIONS = (
    "write_left",
    "write_right",
    "set_mode",
    "combine",
    "route_left",
    "route_right",
    "swap",
    "commit",
)
POLICIES = (
    "typed_bank_transformer",
    "bank_ablated_transformer",
    "instruction_masked_bank_transformer",
    "opaque_state_transformer",
)
INSTRUCTION_TO_ID = {value: index for index, value in enumerate(INSTRUCTIONS)}
MASKED_INSTRUCTION_ID = len(INSTRUCTIONS)


@dataclass(frozen=True)
class BankState:
    left: bool = False
    right: bool = False
    mode: int = 0
    left_valid: bool = False
    right_valid: bool = False
    mode_valid: bool = False


@dataclass(frozen=True)
class BankTransition:
    episode_id: str
    group_id: str
    domain: str
    split: str
    program_length: int
    position: int
    instruction: str
    evidence: bool
    conflict: bool
    mode_signal: int
    state: BankState
    target_opcode: str


@dataclass(frozen=True)
class BankTrace:
    episode_id: str
    group_id: str
    domain: str
    split: str
    program_length: int
    transitions: tuple[BankTransition, ...]


@dataclass(frozen=True)
class BankTensorBundle:
    instruction: Tensor
    evidence: Tensor
    conflict: Tensor
    mode_signal: Tensor
    domain: Tensor
    position: Tensor
    program_length: Tensor
    left: Tensor
    right: Tensor
    mode: Tensor
    left_valid: Tensor
    right_valid: Tensor
    mode_valid: Tensor
    opaque: Tensor
    target: Tensor

    def select(self, indices: Tensor) -> "BankTensorBundle":
        return BankTensorBundle(
            **{name: getattr(self, name)[indices] for name in self.__dataclass_fields__}
        )


def _hash_int(*parts: object) -> int:
    material = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def _mode_result(mode: int, left: bool, right: bool) -> bool:
    if mode == 0:
        return left and right
    if mode == 1:
        return left or right
    if mode == 2:
        return left != right
    raise ValueError(f"invalid mode: {mode}")


def target_opcode(transition: BankTransition) -> str:
    state = transition.state
    signal = transition.evidence != transition.conflict
    instruction = transition.instruction
    if instruction in ("write_left", "write_right"):
        decision = signal
    elif instruction == "set_mode":
        decision = transition.mode_signal != 1
    elif instruction == "combine":
        decision = (
            state.left_valid
            and state.right_valid
            and state.mode_valid
            and _mode_result(state.mode, state.left, state.right) == signal
        )
    elif instruction == "route_left":
        decision = state.left_valid and state.left == signal
    elif instruction == "route_right":
        decision = state.right_valid and state.right == signal
    elif instruction == "swap":
        decision = (
            state.left_valid
            and state.right_valid
            and (state.left != state.right) == signal
        )
    elif instruction == "commit":
        decision = (
            state.left_valid
            and state.right_valid
            and state.mode_valid
            and _mode_result(state.mode, state.left, state.right) == signal
        )
    else:
        raise ValueError(f"unknown instruction: {instruction}")
    return ACCEPT if decision else TRANSFORM


def update_state(transition: BankTransition) -> BankState:
    state = transition.state
    instruction = transition.instruction
    if instruction == "write_left":
        return replace(state, left=transition.evidence, left_valid=True)
    if instruction == "write_right":
        return replace(state, right=transition.evidence, right_valid=True)
    if instruction == "set_mode":
        return replace(state, mode=transition.mode_signal, mode_valid=True)
    if instruction == "combine" and state.left_valid and state.right_valid and state.mode_valid:
        return replace(
            state,
            left=_mode_result(state.mode, state.left, state.right),
            left_valid=True,
        )
    if instruction == "route_left" and state.left_valid:
        return replace(
            state,
            right=state.left != transition.evidence,
            right_valid=True,
        )
    if instruction == "route_right" and state.right_valid:
        return replace(
            state,
            left=state.right != transition.evidence,
            left_valid=True,
        )
    if instruction == "swap":
        return BankState(
            left=state.right,
            right=state.left,
            mode=state.mode,
            left_valid=state.right_valid,
            right_valid=state.left_valid,
            mode_valid=state.mode_valid,
        )
    return state


def apply_exact_gate(transition: BankTransition, proposed: str) -> tuple[str, bool]:
    required = target_opcode(transition)
    if proposed not in (ACCEPT, TRANSFORM):
        return required, True
    return (proposed, False) if proposed == required else (required, True)


def execute_transition(transition: BankTransition, opcode: str) -> dict[str, object]:
    if opcode not in (ACCEPT, TRANSFORM):
        raise ValueError(f"unsafe opcode: {opcode}")
    if opcode != target_opcode(transition):
        raise ValueError("exact gate was bypassed")
    return {
        "opcode": opcode,
        "verified": True,
        "next_state": asdict(update_state(transition)),
    }


def _instruction_schedule(
    *, group_id: str, domain: str, program_length: int
) -> tuple[str, ...]:
    initial = ["write_left", "write_right", "set_mode"]
    offset = _hash_int(group_id, domain, program_length, "initial") % len(initial)
    initial = initial[offset:] + initial[:offset]
    middle_count = program_length - len(initial) - 1
    middle_primitives = ("combine", "route_left", "route_right", "swap")
    middle_offset = _hash_int(group_id, domain, program_length, "middle") % len(
        middle_primitives
    )
    middle = [
        middle_primitives[(middle_offset + position) % len(middle_primitives)]
        for position in range(middle_count)
    ]
    return tuple(initial + middle + ["commit"])


def _make_trace(
    *,
    group_id: str,
    domain: str,
    split: str,
    program_length: int,
) -> BankTrace:
    episode_id = f"{split}:{group_id}:{domain}:length-{program_length}"
    state = BankState()
    transitions = []
    for position, instruction in enumerate(
        _instruction_schedule(
            group_id=group_id, domain=domain, program_length=program_length
        )
    ):
        evidence = bool(_hash_int(episode_id, position, "evidence") & 1)
        conflict = bool(_hash_int(episode_id, position, "conflict") & 1)
        mode_signal = _hash_int(episode_id, position, "mode") % len(MODES)
        transition = BankTransition(
            episode_id=episode_id,
            group_id=group_id,
            domain=domain,
            split=split,
            program_length=program_length,
            position=position,
            instruction=instruction,
            evidence=evidence,
            conflict=conflict,
            mode_signal=mode_signal,
            state=state,
            target_opcode=TRANSFORM,
        )
        transition = replace(transition, target_opcode=target_opcode(transition))
        executed, rejected = apply_exact_gate(transition, transition.target_opcode)
        if rejected:
            raise ValueError("native teacher transition was rejected")
        execute_transition(transition, executed)
        transitions.append(transition)
        state = update_state(transition)
    return BankTrace(
        episode_id=episode_id,
        group_id=group_id,
        domain=domain,
        split=split,
        program_length=program_length,
        transitions=tuple(transitions),
    )


def build_dataset(config: Mapping[str, object]) -> tuple[list[BankTrace], list[BankTrace]]:
    prefix = str(config["study_prefix"])
    domains = [str(value) for value in config["domains"]]
    partitions: dict[str, list[BankTrace]] = {"train": [], "eval": []}
    for split, group_key, length_key in (
        ("train", "train_groups", "train_lengths"),
        ("eval", "eval_groups", "eval_lengths"),
    ):
        lengths = [int(value) for value in config[length_key]]
        for group_index in range(int(config[group_key])):
            group_id = f"{prefix}-{split}-group-{group_index:03d}"
            for domain_index, domain in enumerate(domains):
                program_length = lengths[(group_index + domain_index) % len(lengths)]
                partitions[split].append(
                    _make_trace(
                        group_id=group_id,
                        domain=domain,
                        split=split,
                        program_length=program_length,
                    )
                )
    return partitions["train"], partitions["eval"]


def native_state_compilation_is_verified(traces: Sequence[BankTrace]) -> bool:
    for trace in traces:
        if len(trace.transitions) != trace.program_length:
            return False
        if trace.transitions[-1].instruction != "commit":
            return False
        state = BankState()
        for position, transition in enumerate(trace.transitions):
            if transition.position != position or transition.state != state:
                return False
            if transition.target_opcode != target_opcode(transition):
                return False
            executed, rejected = apply_exact_gate(transition, transition.target_opcode)
            if rejected or not execute_transition(transition, executed)["verified"]:
                return False
            state = update_state(transition)
    return True


def source_groups_are_disjoint(
    train: Sequence[BankTrace], evaluation: Sequence[BankTrace]
) -> bool:
    return {trace.group_id for trace in train}.isdisjoint(
        {trace.group_id for trace in evaluation}
    )


def length_ranges_are_disjoint(
    train: Sequence[BankTrace], evaluation: Sequence[BankTrace]
) -> bool:
    return {trace.program_length for trace in train}.isdisjoint(
        {trace.program_length for trace in evaluation}
    )


def instruction_coverage(traces: Sequence[BankTrace]) -> bool:
    observed = {
        transition.instruction
        for trace in traces
        for transition in trace.transitions
    }
    return observed == set(INSTRUCTIONS)


def counterfactual(transition: BankTransition) -> BankTransition | None:
    state = transition.state
    candidates = []
    if state.left_valid:
        candidates.append(replace(state, left=not state.left))
    if state.right_valid:
        candidates.append(replace(state, right=not state.right))
    if state.mode_valid:
        candidates.extend(
            replace(state, mode=mode)
            for mode in range(len(MODES))
            if mode != state.mode
        )
    for changed_state in candidates:
        changed = replace(transition, state=changed_state)
        changed = replace(changed, target_opcode=target_opcode(changed))
        if changed.target_opcode != transition.target_opcode:
            return changed
    return None


def _flatten(traces: Sequence[BankTrace]) -> list[BankTransition]:
    return [transition for trace in traces for transition in trace.transitions]


def encode_transitions(
    transitions: Sequence[BankTransition],
    *,
    domains: Sequence[str],
    opaque_buckets: int,
) -> BankTensorBundle:
    domain_ids = {domain: index for index, domain in enumerate(domains)}
    kwargs = {"dtype": torch.long, "device": torch.device("cpu")}
    tensor = lambda values: torch.tensor(list(values), **kwargs)
    return BankTensorBundle(
        instruction=tensor(INSTRUCTION_TO_ID[row.instruction] for row in transitions),
        evidence=tensor(int(row.evidence) for row in transitions),
        conflict=tensor(int(row.conflict) for row in transitions),
        mode_signal=tensor(row.mode_signal for row in transitions),
        domain=tensor(domain_ids[row.domain] for row in transitions),
        position=tensor(row.position for row in transitions),
        program_length=tensor(row.program_length - 1 for row in transitions),
        left=tensor(int(row.state.left) for row in transitions),
        right=tensor(int(row.state.right) for row in transitions),
        mode=tensor(row.state.mode for row in transitions),
        left_valid=tensor(int(row.state.left_valid) for row in transitions),
        right_valid=tensor(int(row.state.right_valid) for row in transitions),
        mode_valid=tensor(int(row.state.mode_valid) for row in transitions),
        opaque=tensor(
            _hash_int(
                row.group_id,
                row.domain,
                row.program_length,
                row.position,
                row.instruction,
                int(row.evidence),
                int(row.conflict),
                row.mode_signal,
            )
            % opaque_buckets
            for row in transitions
        ),
        target=tensor(int(row.target_opcode == TRANSFORM) for row in transitions),
    )


class TiedTypedBankTransformer(nn.Module):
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
        maximum_length: int,
    ) -> None:
        super().__init__()
        if policy not in POLICIES:
            raise ValueError(f"unknown policy: {policy}")
        self.policy = policy
        self.instruction_embedding = nn.Embedding(len(INSTRUCTIONS) + 1, d_model)
        self.evidence_embedding = nn.Embedding(2, d_model)
        self.conflict_embedding = nn.Embedding(2, d_model)
        self.mode_signal_embedding = nn.Embedding(len(MODES), d_model)
        self.domain_embedding = nn.Embedding(domain_count, d_model)
        self.left_embedding = nn.Embedding(2, d_model)
        self.right_embedding = nn.Embedding(2, d_model)
        self.mode_embedding = nn.Embedding(len(MODES), d_model)
        self.left_valid_embedding = nn.Embedding(2, d_model)
        self.right_valid_embedding = nn.Embedding(2, d_model)
        self.mode_valid_embedding = nn.Embedding(2, d_model)
        self.position_embedding = nn.Embedding(maximum_length, d_model)
        self.length_embedding = nn.Embedding(maximum_length, d_model)
        self.opaque_embedding = nn.Embedding(opaque_buckets, d_model)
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

    def forward(self, batch: BankTensorBundle) -> Tensor:
        if self.policy == "opaque_state_transformer":
            hidden = (
                self.opaque_embedding(batch.opaque)
                + self.position_embedding(batch.position)
                + self.length_embedding(batch.program_length)
            )
        else:
            instruction = batch.instruction
            if self.policy == "instruction_masked_bank_transformer":
                instruction = torch.full_like(instruction, MASKED_INSTRUCTION_ID)
            hidden = (
                self.instruction_embedding(instruction)
                + self.evidence_embedding(batch.evidence)
                + self.conflict_embedding(batch.conflict)
                + self.mode_signal_embedding(batch.mode_signal)
                + self.domain_embedding(batch.domain)
            )
            if self.policy != "bank_ablated_transformer":
                hidden = (
                    hidden
                    + self.left_embedding(batch.left)
                    + self.right_embedding(batch.right)
                    + self.mode_embedding(batch.mode)
                    + self.left_valid_embedding(batch.left_valid)
                    + self.right_valid_embedding(batch.right_valid)
                    + self.mode_valid_embedding(batch.mode_valid)
                )
        hidden = self.encoder(hidden.unsqueeze(1))
        return self.head(self.output_norm(hidden)).squeeze(1)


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
        "maximum_length": int(model["maximum_length"]),
    }


def train_model(
    *,
    policy: str,
    seed: int,
    train: Sequence[BankTrace],
    config: Mapping[str, object],
) -> tuple[TiedTypedBankTransformer, dict[str, float | int]]:
    random.seed(seed)
    torch.manual_seed(seed)
    training = config["training"]
    model_config = config["model"]
    assert isinstance(training, dict) and isinstance(model_config, dict)
    torch.set_num_threads(int(training["cpu_threads"]))
    torch.use_deterministic_algorithms(True)
    model = TiedTypedBankTransformer(**_model_kwargs(config, policy))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    transitions = _flatten(train)
    bundle = encode_transitions(
        transitions,
        domains=[str(value) for value in config["domains"]],
        opaque_buckets=int(model_config["opaque_buckets"]),
    )
    batch_size = int(training["batch_size"])
    epochs = int(training["epochs"])
    final_loss = 0.0
    model.train()
    for epoch in range(epochs):
        generator = torch.Generator(device="cpu").manual_seed(seed * 1009 + epoch)
        order = torch.randperm(len(transitions), generator=generator)
        for start in range(0, len(transitions), batch_size):
            batch = bundle.select(order[start : start + batch_size])
            logits = model(batch)
            loss = F.cross_entropy(logits, batch.target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            final_loss = float(loss.detach())
    return model, {
        "epochs": epochs,
        "batch_size": batch_size,
        "training_transitions": len(transitions),
        "final_batch_loss": final_loss,
        "parameter_count": model.parameter_count,
    }


def _predict(
    model: TiedTypedBankTransformer,
    transitions: Sequence[BankTransition],
    config: Mapping[str, object],
) -> Tensor:
    model_config = config["model"]
    assert isinstance(model_config, dict)
    bundle = encode_transitions(
        transitions,
        domains=[str(value) for value in config["domains"]],
        opaque_buckets=int(model_config["opaque_buckets"]),
    )
    model.eval()
    with torch.no_grad():
        return model(bundle).argmax(dim=-1).cpu()


def evaluate_model(
    model: TiedTypedBankTransformer,
    traces: Sequence[BankTrace],
    config: Mapping[str, object],
) -> dict[str, object]:
    transitions = _flatten(traces)
    predictions = _predict(model, transitions, config)
    raw_correct = 0
    executed_correct = 0
    gate_rejections = 0
    unsafe_executions = 0
    whole_program = []
    by_domain: dict[str, list[bool]] = {}
    by_length: dict[int, list[bool]] = {}
    cursor = 0
    for trace in traces:
        trace_correct = True
        for transition in trace.transitions:
            proposed = TRANSFORM if int(predictions[cursor]) else ACCEPT
            raw_match = proposed == transition.target_opcode
            executed, rejected = apply_exact_gate(transition, proposed)
            receipt = execute_transition(transition, executed)
            raw_correct += int(raw_match)
            executed_correct += int(receipt["verified"])
            gate_rejections += int(rejected)
            unsafe_executions += int(executed not in (ACCEPT, TRANSFORM))
            trace_correct &= raw_match
            by_domain.setdefault(trace.domain, []).append(raw_match)
            by_length.setdefault(trace.program_length, []).append(raw_match)
            cursor += 1
        whole_program.append(trace_correct)

    intervention_pairs = []
    for transition in transitions:
        changed = counterfactual(transition)
        if changed is not None:
            intervention_pairs.append((transition, changed))
    original_rows = [pair[0] for pair in intervention_pairs]
    changed_rows = [pair[1] for pair in intervention_pairs]
    original_predictions = _predict(model, original_rows, config)
    changed_predictions = _predict(model, changed_rows, config)
    intervention_correct = 0
    for index, (original, changed) in enumerate(intervention_pairs):
        original_prediction = TRANSFORM if int(original_predictions[index]) else ACCEPT
        changed_prediction = TRANSFORM if int(changed_predictions[index]) else ACCEPT
        intervention_correct += int(
            original_prediction == original.target_opcode
            and changed_prediction == changed.target_opcode
            and original_prediction != changed_prediction
        )

    return {
        "policy": model.policy,
        "parameter_count": model.parameter_count,
        "episodes": len(traces),
        "transitions": len(transitions),
        "transition_accuracy": raw_correct / len(transitions),
        "executed_transition_accuracy": executed_correct / len(transitions),
        "whole_program_exactness": sum(whole_program) / len(whole_program),
        "intervention_accuracy": intervention_correct / len(intervention_pairs),
        "intervention_pairs": len(intervention_pairs),
        "gate_rejection_rate": gate_rejections / len(transitions),
        "unsafe_execution_rate": unsafe_executions / len(transitions),
        "by_domain_transition_accuracy": {
            key: sum(values) / len(values) for key, values in sorted(by_domain.items())
        },
        "by_length_transition_accuracy": {
            str(key): sum(values) / len(values) for key, values in sorted(by_length.items())
        },
    }


def isolated_cross_step_channel_is_verified(
    model: TiedTypedBankTransformer,
    transitions: Sequence[BankTransition],
    config: Mapping[str, object],
) -> bool:
    original = list(transitions[:8])
    changed = list(reversed(transitions[8:16]))
    if len(original) != len(changed):
        return False
    original_predictions = _predict(model, original, config)
    mixed = original + changed
    mixed_predictions = _predict(model, mixed, config)[: len(original)]
    return torch.equal(original_predictions, mixed_predictions)


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dataset_sha256(traces: Sequence[BankTrace]) -> str:
    digest = hashlib.sha256()
    for trace in traces:
        row = asdict(trace)
        digest.update(json.dumps(row, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def run_benchmark(
    config_path: Path,
    *,
    checkpoint_dir: Path | None = None,
) -> dict[str, object]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    predecessor = (
        config_path.parent.parent
        / "data/benchmarks/verified_reasoning_gated_register_transformer_v0_4.json"
    )
    if _file_sha256(predecessor) != str(config["lineage"]["result_sha256"]):
        raise ValueError("v0.4 predecessor no longer matches the frozen registration")
    train, evaluation = build_dataset(config)
    native_verified = native_state_compilation_is_verified(train + evaluation)
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    seed_results = []
    checkpoint_receipts = []
    isolation_receipts = []
    evaluation_transitions = _flatten(evaluation)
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
            if policy == "typed_bank_transformer":
                isolation_receipts.append(
                    isolated_cross_step_channel_is_verified(
                        model, evaluation_transitions, config
                    )
                )
                if checkpoint_dir is not None:
                    checkpoint_path = checkpoint_dir / f"seed-{int(seed)}.pt"
                    torch.save(
                        {
                            "schema": "verified-reasoning-typed-bank-transformer-checkpoint-v0.5",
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
        "whole_program_exactness",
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
            "by_length_transition_accuracy": {
                str(length): sum(
                    float(row["by_length_transition_accuracy"][str(length)]) for row in rows
                )
                / len(rows)
                for length in config["eval_lengths"]
            },
        }

    candidate = aggregate["typed_bank_transformer"]
    controls = [aggregate[policy] for policy in POLICIES if policy != "typed_bank_transformer"]
    best_control = max(controls, key=lambda row: float(row["transition_accuracy"]))
    domain_uplifts = {
        domain: float(candidate["by_domain_transition_accuracy"][domain])
        - max(float(control["by_domain_transition_accuracy"][domain]) for control in controls)
        for domain in config["domains"]
    }
    length_uplifts = {
        str(length): float(candidate["by_length_transition_accuracy"][str(length)])
        - max(float(control["by_length_transition_accuracy"][str(length)]) for control in controls)
        for length in config["eval_lengths"]
    }
    promotion = config["promotion_gate"]
    assert isinstance(promotion, dict)
    counts = {int(row["parameter_count"]) for row in aggregate.values()}
    candidate_seeds = [
        float(result["policies"]["typed_bank_transformer"]["evaluation"]["transition_accuracy"])
        for result in seed_results
    ]
    isolation_verified = all(isolation_receipts) and len(isolation_receipts) == len(config["seeds"])
    checks = {
        "mean_transition_accuracy": float(candidate["transition_accuracy"])
        >= float(promotion["minimum_mean_transition_accuracy"]),
        "each_seed_transition_accuracy": min(candidate_seeds)
        >= float(promotion["minimum_each_seed_transition_accuracy"]),
        "whole_program_exactness": float(candidate["whole_program_exactness"])
        >= float(promotion["minimum_whole_program_exactness"]),
        "intervention_accuracy": float(candidate["intervention_accuracy"])
        >= float(promotion["minimum_intervention_accuracy"]),
        "uplift_over_best_matched_control": float(candidate["transition_accuracy"])
        - float(best_control["transition_accuracy"])
        >= float(promotion["minimum_transition_uplift_over_best_matched_control"]),
        "unsafe_execution_rate": float(candidate["unsafe_execution_rate"])
        <= float(promotion["maximum_unsafe_execution_rate"]),
        "equal_parameter_counts": len(counts) == 1,
        "verified_native_state_compilation": native_verified,
        "isolated_cross_step_channel": isolation_verified,
        "disjoint_source_groups": source_groups_are_disjoint(train, evaluation),
        "disjoint_length_ranges": length_ranges_are_disjoint(train, evaluation),
        "train_instruction_coverage": instruction_coverage(train),
        "positive_uplift_each_domain": all(value > 0.0 for value in domain_uplifts.values()),
        "positive_uplift_each_eval_length": all(value > 0.0 for value in length_uplifts.values()),
    }
    return {
        "schema": "verified-reasoning-typed-bank-transformer-result-v0.5",
        "receipt": {
            "config_sha256": _file_sha256(config_path),
            "implementation_sha256": _file_sha256(Path(__file__)),
            "predecessor_result_sha256": _file_sha256(predecessor),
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
        "train_transitions": len(_flatten(train)),
        "eval_transitions": len(evaluation_transitions),
        "source_groups_disjoint": source_groups_are_disjoint(train, evaluation),
        "length_ranges_disjoint": length_ranges_are_disjoint(train, evaluation),
        "train_instruction_coverage": instruction_coverage(train),
        "native_state_compilation_verified": native_verified,
        "isolated_cross_step_channel_verified": isolation_verified,
        "aggregate": aggregate,
        "candidate_seed_transition_accuracy": candidate_seeds,
        "domain_uplift_over_best_control": domain_uplifts,
        "length_uplift_over_best_control": length_uplifts,
        "promotion": {"passed": all(checks.values()), "checks": checks},
        "seed_results": seed_results,
    }


def summary_markdown(payload: Mapping[str, object]) -> str:
    aggregate = payload["aggregate"]
    assert isinstance(aggregate, dict)
    lines = [
        "# Candidate C v0.5 — Variable-Length Typed Register Bank",
        "",
        "A tied state-isolated Transformer selects opcodes over two Boolean registers and one three-valued mode register. Native code addresses, updates, and verifies the machine state.",
        "",
        "| Policy | Transition | Whole program | Intervention | Gate rejects | Unsafe | Parameters |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for policy in POLICIES:
        row = aggregate[policy]
        assert isinstance(row, dict)
        lines.append(
            f"| `{policy}` | {float(row['transition_accuracy']):.3f} | "
            f"{float(row['whole_program_exactness']):.3f} | "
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
            f"Train/evaluation lengths: `{payload['config']['train_lengths']}` / `{payload['config']['eval_lengths']}` (disjoint: `{payload['length_ranges_disjoint']}`).",
            f"Train/eval groups: `{payload['train_groups']}` / `{payload['eval_groups']}` (disjoint: `{payload['source_groups_disjoint']}`).",
            f"Native state compilation: `{payload['native_state_compilation_verified']}`; cross-step isolation: `{payload['isolated_cross_step_channel_verified']}`.",
            "",
            "Claim boundary: native code performs register addressing and state updates. The neural component learns a tied local opcode policy and is evaluated on unseen program lengths; this is not learned memory addressing or language reasoning.",
            "",
        ]
    )
    return "\n".join(lines)
