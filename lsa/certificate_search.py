"""Additive LSA-02CSP bounded certified proposal search contract and exact DP.

Strictly additive: leaves ``lsa.canonical``, ``lsa.retrofit``, and all existing
architecture/controller/run hashes completely untouched.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
import hashlib
import json
from typing import Any, Mapping, Sequence


class Verdict(str, Enum):
    PASS = "PASS"
    REJECT = "REJECT"
    UNKNOWN = "UNKNOWN"


class TerminalStatus(str, Enum):
    CERTIFIED = "CERTIFIED"
    UNRESOLVED = "UNRESOLVED"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    VERIFIER_UNAVAILABLE = "VERIFIER_UNAVAILABLE"


@dataclass(frozen=True)
class SpecIdentity:
    """Immutable identity for a fixed task instance, specification P_x, and checker V_x."""

    family: str
    instance_id: str
    root_id: str
    spec_version: str
    checker_id: str
    instance_sha256: str
    spec_sha256: str
    checker_sha256: str

    def full_dedup_scope(self) -> str:
        raw = json.dumps(
            {
                "family": self.family,
                "instance_id": self.instance_id,
                "spec_version": self.spec_version,
                "checker_id": self.checker_id,
                "instance_sha256": self.instance_sha256,
                "spec_sha256": self.spec_sha256,
                "checker_sha256": self.checker_sha256,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
        return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class ProposalActionSpec:
    """Admissible proposal action in Q (neural, recurrent, symbolic, or hybrid)."""

    action_id: str
    mechanism: str  # "symbolic" | "frozen_k1" | "resample_k1" | "frozen_loop" | "trained_loop" | "hybrid"
    model_id: str = ""
    loop_k: int = 1
    temperature: float = 0.0
    max_tokens: int = 128


@dataclass(frozen=True)
class SearchBudget:
    """Hard multi-resource budget vector B for bounded certified proposal search."""

    max_proposals: int
    max_verifier_calls: int
    max_tokens: int
    max_loop_stages: int
    max_wall_ms: float

    def __post_init__(self) -> None:
        if min(self.max_proposals, self.max_verifier_calls, self.max_tokens, self.max_loop_stages) < 0:
            raise ValueError("integer budgets must be non-negative")
        if self.max_wall_ms < 0.0:
            raise ValueError("max_wall_ms must be non-negative")


@dataclass(frozen=True)
class SearchContract:
    """LSA-02CSP search controller contract C_search = (P, V, Q, H, B, T)."""

    name: str
    spec_schema_version: str
    checker_family: str
    proposal_actions: tuple[ProposalActionSpec, ...]
    history_schema_version: str
    initial_budget: SearchBudget
    terminal_statuses: tuple[TerminalStatus, ...] = (
        TerminalStatus.CERTIFIED,
        TerminalStatus.UNRESOLVED,
        TerminalStatus.BUDGET_EXHAUSTED,
        TerminalStatus.VERIFIER_UNAVAILABLE,
    )
    baseline_first: bool = True
    deduplicate_definitive_rejects: bool = True
    retry_unknown_within_budget: bool = True

    def contract_hash(self) -> str:
        payload = {
            "name": self.name,
            "spec_schema_version": self.spec_schema_version,
            "checker_family": self.checker_family,
            "proposal_actions": [vars(a) for a in self.proposal_actions],
            "history_schema_version": self.history_schema_version,
            "initial_budget": vars(self.initial_budget),
            "terminal_statuses": [s.value for s in self.terminal_statuses],
            "baseline_first": self.baseline_first,
            "deduplicate_definitive_rejects": self.deduplicate_definitive_rejects,
            "retry_unknown_within_budget": self.retry_unknown_within_budget,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")
        return hashlib.sha256(raw).hexdigest()


def monitorability_coefficient(
    v_policy: float,
    v_static: float,
    v_oracle: float,
    lam: float = 0.0,
    obs_cost: float = 0.0,
) -> float | None:
    """Normalized monitorability diagnostic M_lambda(Z) = (V_Z - V_static - lam * C_Z) / (V_oracle - V_static).

    Returns ``None`` when denominator ``V_oracle - V_static <= 0`` (undefined).
    Negative values are valid when observation costs or misprediction exceed static value.
    """
    denom = v_oracle - v_static
    if denom <= 0.0:
        return None
    return (v_policy - v_static - lam * obs_cost) / denom


@dataclass(frozen=True)
class FiniteSearchBellmanMDP:
    """Exact rational finite-budget Bellman DP for certified proposal search with absorbing PASS."""

    states: tuple[str, ...]
    actions: tuple[str, ...]
    cert_reward: Fraction
    action_cost: Mapping[str, int]
    step_penalty: Mapping[str, Fraction]
    pass_prob: Mapping[tuple[str, str], Fraction]
    fail_transitions: Mapping[tuple[str, str], Mapping[str, Fraction]]

    def __post_init__(self) -> None:
        for a in self.actions:
            if self.action_cost[a] < 1:
                raise ValueError(f"action {a} must have positive integer cost >= 1")
            for s in self.states:
                p = self.pass_prob[(s, a)]
                if p < 0 or p > 1:
                    raise ValueError(f"pass_prob({s}, {a}) must lie in [0, 1]")
                dist = self.fail_transitions[(s, a)]
                if any(q < 0 for q in dist.values()):
                    raise ValueError("negative failure transition probability")
                if p + sum(dist.values()) != Fraction(1):
                    raise ValueError(f"pass_prob + sum(fail_transitions) must equal 1 for ({s}, {a})")

    def solve(
        self, max_budget: int
    ) -> tuple[dict[tuple[int, str], Fraction], dict[tuple[int, str], str | None]]:
        val: dict[tuple[int, str], Fraction] = {}
        pol: dict[tuple[int, str], str | None] = {}
        for s in self.states:
            val[(0, s)] = Fraction(0)
            pol[(0, s)] = None
        for b in range(1, max_budget + 1):
            for s in self.states:
                best = Fraction(0)
                best_a: str | None = None
                for a in self.actions:
                    c = self.action_cost[a]
                    if c <= b:
                        q = (
                            self.pass_prob[(s, a)] * self.cert_reward
                            + sum(
                                prob * val[(b - c, sp)]
                                for sp, prob in self.fail_transitions[(s, a)].items()
                            )
                            - self.step_penalty[a]
                        )
                        if q > best:
                            best = q
                            best_a = a
                val[(b, s)] = best
                pol[(b, s)] = best_a
        return val, pol

    def evaluate_policy(
        self,
        policy: Mapping[tuple[int, str], str | None],
        budget: int,
        start_state: str,
    ) -> Fraction:
        if budget == 0:
            return Fraction(0)
        act = policy.get((budget, start_state))
        if act is None or self.action_cost[act] > budget:
            return Fraction(0)
        c = self.action_cost[act]
        return (
            self.pass_prob[(start_state, act)] * self.cert_reward
            + sum(
                prob * self.evaluate_policy(policy, budget - c, sp)
                for sp, prob in self.fail_transitions[(start_state, act)].items()
            )
            - self.step_penalty[act]
        )
