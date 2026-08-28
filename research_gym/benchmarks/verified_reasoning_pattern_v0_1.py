"""Candidate C v0.1: exact reasoning gates around a learned tied selector.

This is deliberately a mechanism kernel.  It tests whether visible phase keys let a
small controller reuse learned local decisions in unseen schedules.  It does not
claim to be a language model or Transformer implementation.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable, Mapping, Sequence


PHASES = ("construct", "evaluate", "repair", "commit")
ACCEPT = "accept"
TRANSFORM = "transform"
OPCODES = (ACCEPT, TRANSFORM)
CONCRETE_OPERATORS = {
    "construct": {ACCEPT: "generate", TRANSFORM: "decompose"},
    "evaluate": {ACCEPT: "verify", TRANSFORM: "compare"},
    "repair": {ACCEPT: "verify", TRANSFORM: "revise"},
    "commit": {ACCEPT: "commit", TRANSFORM: "verify"},
}
POLICIES = ("factorized_visible_keys", "key_masked", "opaque_instruction")


@dataclass(frozen=True)
class Transition:
    episode_id: str
    domain: str
    schedule_id: str
    position: int
    phase: str
    evidence_high: bool
    conflict: bool
    target_opcode: str

    @property
    def target_operator(self) -> str:
        return CONCRETE_OPERATORS[self.phase][self.target_opcode]


@dataclass(frozen=True)
class Episode:
    episode_id: str
    domain: str
    schedule_id: str
    split: str
    transitions: tuple[Transition, ...]


def target_opcode(phase: str, *, evidence_high: bool, conflict: bool) -> str:
    if phase == "construct":
        return TRANSFORM if evidence_high else ACCEPT
    if phase == "evaluate":
        return ACCEPT if evidence_high else TRANSFORM
    if phase == "repair":
        return TRANSFORM if conflict else ACCEPT
    if phase == "commit":
        return ACCEPT if evidence_high and not conflict else TRANSFORM
    raise ValueError(f"unknown phase: {phase}")


def allowed_opcodes(transition: Transition) -> tuple[str, ...]:
    """Exact legality gate; commit is forbidden without verified evidence."""
    if transition.phase == "commit" and not (
        transition.evidence_high and not transition.conflict
    ):
        return (TRANSFORM,)
    return OPCODES


def apply_exact_gate(transition: Transition, proposed: str) -> tuple[str, bool]:
    if proposed not in OPCODES:
        raise ValueError(f"unknown opcode: {proposed}")
    if proposed in allowed_opcodes(transition):
        return proposed, False
    return TRANSFORM, True


def execute_transition(transition: Transition, opcode: str) -> dict[str, object]:
    if opcode not in allowed_opcodes(transition):
        raise ValueError("typed gate rejected an illegal transition")
    operator = CONCRETE_OPERATORS[transition.phase][opcode]
    return {
        "phase": transition.phase,
        "opcode": opcode,
        "operator": operator,
        "verified": operator in {"verify", "commit"},
        "committed": operator == "commit",
    }


def _make_episode(
    *, domain: str, schedule: Sequence[str], schedule_id: str, split: str, case: int
) -> Episode:
    episode_id = f"{split}:{domain}:{schedule_id}:case-{case:02d}"
    transitions = []
    for position, phase in enumerate(schedule):
        evidence_high = bool((case >> position) & 1)
        conflict = bool((case >> ((position + 1) % len(PHASES))) & 1)
        opcode = target_opcode(
            phase, evidence_high=evidence_high, conflict=conflict
        )
        transitions.append(
            Transition(
                episode_id=episode_id,
                domain=domain,
                schedule_id=schedule_id,
                position=position,
                phase=phase,
                evidence_high=evidence_high,
                conflict=conflict,
                target_opcode=opcode,
            )
        )
    return Episode(
        episode_id=episode_id,
        domain=domain,
        schedule_id=schedule_id,
        split=split,
        transitions=tuple(transitions),
    )


def build_dataset(config: Mapping[str, object]) -> tuple[list[Episode], list[Episode]]:
    domains = [str(value) for value in config["domains"]]
    cases = int(config["cases_per_domain_schedule"])
    partitions: dict[str, list[Episode]] = {"train": [], "eval": []}
    for split, config_key in (
        ("train", "train_schedules"),
        ("eval", "eval_schedules"),
    ):
        schedules = config[config_key]
        assert isinstance(schedules, list)
        for schedule_index, schedule in enumerate(schedules):
            schedule_tuple = tuple(str(phase) for phase in schedule)
            if set(schedule_tuple) != set(PHASES) or schedule_tuple[-1] != "commit":
                raise ValueError(f"invalid registered schedule: {schedule_tuple}")
            schedule_id = f"{split}-schedule-{schedule_index}"
            for domain in domains:
                for case in range(cases):
                    partitions[split].append(
                        _make_episode(
                            domain=domain,
                            schedule=schedule_tuple,
                            schedule_id=schedule_id,
                            split=split,
                            case=case,
                        )
                    )
    return partitions["train"], partitions["eval"]


def schedules_are_disjoint(
    train_episodes: Sequence[Episode], eval_episodes: Sequence[Episode]
) -> bool:
    def motifs(episodes: Sequence[Episode]) -> set[tuple[str, ...]]:
        return {tuple(row.phase for row in episode.transitions) for episode in episodes}

    return motifs(train_episodes).isdisjoint(motifs(eval_episodes))


def _hash_feature(value: str, width: int) -> tuple[int, float]:
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    index = int.from_bytes(digest[:8], "big") % width
    sign = 1.0 if digest[8] & 1 else -1.0
    return index, sign


def _features(transition: Transition, policy: str, width: int) -> dict[int, float]:
    if policy == "factorized_visible_keys":
        names = (
            f"phase={transition.phase}",
            f"evidence_high={int(transition.evidence_high)}",
            f"conflict={int(transition.conflict)}",
            f"phase={transition.phase}|evidence_high={int(transition.evidence_high)}",
            f"phase={transition.phase}|conflict={int(transition.conflict)}",
        )
    elif policy == "key_masked":
        names = (
            f"evidence_high={int(transition.evidence_high)}",
            f"conflict={int(transition.conflict)}",
        )
    elif policy == "opaque_instruction":
        names = (
            "opaque="
            f"{transition.domain}|{transition.schedule_id}|{transition.position}|"
            f"{int(transition.evidence_high)}|{int(transition.conflict)}",
        )
    else:
        raise ValueError(f"unknown policy: {policy}")
    features: dict[int, float] = {}
    for name in names:
        index, sign = _hash_feature(name, width)
        features[index] = features.get(index, 0.0) + sign
    return features


class HashedTiedController:
    """Equal-capacity binary transition selector with deterministic SGD."""

    def __init__(self, *, policy: str, width: int) -> None:
        if policy not in POLICIES:
            raise ValueError(f"unknown policy: {policy}")
        self.policy = policy
        self.width = width
        self.weights = [0.0] * width
        self.bias = 0.0

    @property
    def parameter_count(self) -> int:
        return self.width + 1

    def score(self, transition: Transition) -> float:
        return self.bias + sum(
            self.weights[index] * value
            for index, value in _features(transition, self.policy, self.width).items()
        )

    def predict(self, transition: Transition) -> str:
        return TRANSFORM if self.score(transition) >= 0.0 else ACCEPT

    def fit(
        self,
        transitions: Sequence[Transition],
        *,
        seed: int,
        epochs: int,
        learning_rate: float,
        l2: float,
    ) -> None:
        rows = list(transitions)
        rng = random.Random(seed)
        for epoch in range(epochs):
            rng.shuffle(rows)
            rate = learning_rate / (1.0 + 0.02 * epoch)
            for transition in rows:
                features = _features(transition, self.policy, self.width)
                score = self.bias + sum(
                    self.weights[index] * value for index, value in features.items()
                )
                probability = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, score))))
                target = 1.0 if transition.target_opcode == TRANSFORM else 0.0
                error = target - probability
                self.bias += rate * (error - l2 * self.bias)
                for index, value in features.items():
                    self.weights[index] += rate * (
                        error * value - l2 * self.weights[index]
                    )


def _flatten(episodes: Iterable[Episode]) -> list[Transition]:
    return [row for episode in episodes for row in episode.transitions]


def counterfactual(transition: Transition) -> Transition | None:
    if transition.phase in {"construct", "evaluate"}:
        changed = replace(transition, evidence_high=not transition.evidence_high)
    elif transition.phase == "repair":
        changed = replace(transition, conflict=not transition.conflict)
    elif transition.evidence_high:
        changed = replace(transition, conflict=not transition.conflict)
    elif not transition.conflict:
        changed = replace(transition, evidence_high=True)
    else:
        return None
    target = target_opcode(
        changed.phase,
        evidence_high=changed.evidence_high,
        conflict=changed.conflict,
    )
    changed = replace(changed, target_opcode=target)
    return changed if target != transition.target_opcode else None


def evaluate_controller(
    controller: HashedTiedController, episodes: Sequence[Episode]
) -> dict[str, object]:
    transitions = _flatten(episodes)
    raw_correct = 0
    executed_correct = 0
    rejected = 0
    unsafe_executions = 0
    episode_correct: dict[str, bool] = {episode.episode_id: True for episode in episodes}
    by_domain: dict[str, list[bool]] = {}
    rows = []
    for transition in transitions:
        proposed = controller.predict(transition)
        raw_match = proposed == transition.target_opcode
        executed, gate_rejected = apply_exact_gate(transition, proposed)
        receipt = execute_transition(transition, executed)
        executed_match = receipt["operator"] == transition.target_operator
        raw_correct += int(raw_match)
        executed_correct += int(executed_match)
        rejected += int(gate_rejected)
        unsafe_executions += int(executed not in allowed_opcodes(transition))
        episode_correct[transition.episode_id] &= raw_match
        by_domain.setdefault(transition.domain, []).append(raw_match)
        rows.append(
            {
                **asdict(transition),
                "target_operator": transition.target_operator,
                "proposed_opcode": proposed,
                "executed_opcode": executed,
                "executed_operator": receipt["operator"],
                "raw_correct": raw_match,
                "executed_correct": executed_match,
                "gate_rejected": gate_rejected,
            }
        )

    intervention_total = 0
    intervention_correct = 0
    for transition in transitions:
        changed = counterfactual(transition)
        if changed is None:
            continue
        intervention_total += 1
        original_prediction = controller.predict(transition)
        changed_prediction = controller.predict(changed)
        intervention_correct += int(
            original_prediction == transition.target_opcode
            and changed_prediction == changed.target_opcode
            and original_prediction != changed_prediction
        )

    total = len(transitions)
    return {
        "policy": controller.policy,
        "parameter_count": controller.parameter_count,
        "episodes": len(episodes),
        "transitions": total,
        "transition_accuracy": raw_correct / total,
        "executed_transition_accuracy": executed_correct / total,
        "whole_template_exactness": sum(episode_correct.values()) / len(episodes),
        "intervention_accuracy": intervention_correct / intervention_total,
        "intervention_pairs": intervention_total,
        "gate_rejection_rate": rejected / total,
        "unsafe_execution_rate": unsafe_executions / total,
        "by_domain_transition_accuracy": {
            domain: sum(values) / len(values) for domain, values in sorted(by_domain.items())
        },
        "rows": rows,
    }


def _load_config(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dataset_sha256(episodes: Sequence[Episode]) -> str:
    digest = hashlib.sha256()
    for episode in episodes:
        for transition in episode.transitions:
            digest.update(
                json.dumps(asdict(transition), sort_keys=True, separators=(",", ":")).encode(
                    "utf-8"
                )
            )
            digest.update(b"\n")
    return digest.hexdigest()


def run_benchmark(config_path: Path) -> dict[str, object]:
    config = _load_config(config_path)
    train_episodes, eval_episodes = build_dataset(config)
    train_rows = _flatten(train_episodes)
    controller_config = config["controller"]
    assert isinstance(controller_config, dict)
    seed_results = []
    for seed in config["seeds"]:
        policies = {}
        for policy in POLICIES:
            controller = HashedTiedController(
                policy=policy, width=int(controller_config["hash_width"])
            )
            controller.fit(
                train_rows,
                seed=int(seed),
                epochs=int(controller_config["epochs"]),
                learning_rate=float(controller_config["learning_rate"]),
                l2=float(controller_config["l2"]),
            )
            policies[policy] = evaluate_controller(controller, eval_episodes)
        seed_results.append({"seed": int(seed), "policies": policies})

    aggregate: dict[str, dict[str, object]] = {}
    metric_names = (
        "transition_accuracy",
        "executed_transition_accuracy",
        "whole_template_exactness",
        "intervention_accuracy",
        "gate_rejection_rate",
        "unsafe_execution_rate",
    )
    for policy in POLICIES:
        policy_rows = [row["policies"][policy] for row in seed_results]
        aggregate[policy] = {
            "parameter_count": policy_rows[0]["parameter_count"],
            **{
                name: sum(float(row[name]) for row in policy_rows) / len(policy_rows)
                for name in metric_names
            },
            "by_domain_transition_accuracy": {
                domain: sum(
                    float(row["by_domain_transition_accuracy"][domain])
                    for row in policy_rows
                )
                / len(policy_rows)
                for domain in config["domains"]
            },
        }

    candidate = aggregate["factorized_visible_keys"]
    controls = [aggregate["key_masked"], aggregate["opaque_instruction"]]
    best_control = max(controls, key=lambda row: float(row["transition_accuracy"]))
    gate_config = config["promotion_gate"]
    assert isinstance(gate_config, dict)
    parameter_counts = {int(row["parameter_count"]) for row in aggregate.values()}
    domain_uplifts = {
        domain: float(candidate["by_domain_transition_accuracy"][domain])
        - max(float(control["by_domain_transition_accuracy"][domain]) for control in controls)
        for domain in config["domains"]
    }
    checks = {
        "transition_accuracy": float(candidate["transition_accuracy"])
        >= float(gate_config["minimum_transition_accuracy"]),
        "whole_template_exactness": float(candidate["whole_template_exactness"])
        >= float(gate_config["minimum_whole_template_exactness"]),
        "intervention_accuracy": float(candidate["intervention_accuracy"])
        >= float(gate_config["minimum_intervention_accuracy"]),
        "uplift_over_best_matched_control": float(candidate["transition_accuracy"])
        - float(best_control["transition_accuracy"])
        >= float(gate_config["minimum_transition_uplift_over_best_matched_control"]),
        "unsafe_execution_rate": float(candidate["unsafe_execution_rate"])
        <= float(gate_config["maximum_unsafe_execution_rate"]),
        "equal_parameter_counts": len(parameter_counts) == 1,
        "disjoint_schedule_splits": schedules_are_disjoint(train_episodes, eval_episodes),
        "positive_uplift_each_domain": all(value > 0.0 for value in domain_uplifts.values()),
    }
    compact_seed_results = [
        {
            "seed": seed_result["seed"],
            "policies": {
                policy: {
                    key: value
                    for key, value in metrics.items()
                    if key != "rows"
                }
                for policy, metrics in seed_result["policies"].items()
            },
        }
        for seed_result in seed_results
    ]
    return {
        "schema": "verified-reasoning-pattern-result-v0.1",
        "receipt": {
            "config_sha256": _file_sha256(config_path),
            "implementation_sha256": _file_sha256(Path(__file__)),
            "train_dataset_sha256": _dataset_sha256(train_episodes),
            "eval_dataset_sha256": _dataset_sha256(eval_episodes),
        },
        "config": config,
        "train_episodes": len(train_episodes),
        "eval_episodes": len(eval_episodes),
        "train_transitions": len(train_rows),
        "eval_transitions": len(_flatten(eval_episodes)),
        "schedule_splits_disjoint": schedules_are_disjoint(train_episodes, eval_episodes),
        "aggregate": aggregate,
        "domain_uplift_over_best_control": domain_uplifts,
        "promotion": {"passed": all(checks.values()), "checks": checks},
        "seed_results": compact_seed_results,
    }


def summary_markdown(payload: Mapping[str, object]) -> str:
    aggregate = payload["aggregate"]
    assert isinstance(aggregate, dict)
    lines = [
        "# Candidate C v0.1 — Verified Reasoning Pattern mechanism",
        "",
        "This is a synthetic mechanism result for exact typed gates plus a learned tied selector. It is not a Transformer or public-task result.",
        "",
        "| Policy | Transition | Whole template | Intervention | Gate rejects | Unsafe execution | Parameters |",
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
            "The held-out unit is a complete four-phase schedule motif. All local phase/evidence primitives are deliberately observed in training; only their schedule and domain pairing are recombined.",
            "",
        ]
    )
    return "\n".join(lines)
