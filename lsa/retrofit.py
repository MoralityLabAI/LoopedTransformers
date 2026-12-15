"""Additive LSA-02U v1 inference-retrofit controller algebra and recurrent registry.

Strictly additive: leaves ``lsa.canonical.canonical_algebra``, ``algebra_hash``,
``model_hash``, ``run_hash``, and gradient-visibility symbols completely untouched.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import json
from typing import Any, Mapping, Sequence

from .instances import Cell, InstanceExtraction, Provenance, ProvenanceStatus


@dataclass(frozen=True)
class ClockVector:
    """Three orthogonal inference clocks: recurrence, observation, verification."""

    t_rec: int = 0
    t_obs: int = 0
    t_ver: int = 0

    def __post_init__(self) -> None:
        if min(self.t_rec, self.t_obs, self.t_ver) < 0:
            raise ValueError("clock counts must be non-negative")

    def tick_rec(self, steps: int = 1) -> ClockVector:
        if steps < 0:
            raise ValueError("clock step must be non-negative")
        return ClockVector(self.t_rec + steps, self.t_obs, self.t_ver)

    def tick_obs(self, steps: int = 1) -> ClockVector:
        if steps < 0:
            raise ValueError("clock step must be non-negative")
        return ClockVector(self.t_rec, self.t_obs + steps, self.t_ver)

    def tick_ver(self, steps: int = 1) -> ClockVector:
        if steps < 0:
            raise ValueError("clock step must be non-negative")
        return ClockVector(self.t_rec, self.t_obs, self.t_ver + steps)


@dataclass(frozen=True)
class InferenceResourceLedger:
    """Exact inference compute & memory accounting, charging rejected work."""

    prelude_layers: int = 0
    window_layers: int = 0
    coda_layers: int = 0
    head_calls: int = 0
    probe_calls: int = 0
    verifier_calls: int = 0
    rejected_window_layers: int = 0
    rejected_coda_layers: int = 0
    scratch_bytes: int = 0
    kv_bytes: int = 0
    wall_ms: float = 0.0

    @property
    def total_layer_visits(self) -> int:
        return (
            self.prelude_layers
            + self.window_layers
            + self.coda_layers
            + self.rejected_window_layers
            + self.rejected_coda_layers
        )

    def add(self, other: InferenceResourceLedger) -> InferenceResourceLedger:
        return InferenceResourceLedger(
            prelude_layers=self.prelude_layers + other.prelude_layers,
            window_layers=self.window_layers + other.window_layers,
            coda_layers=self.coda_layers + other.coda_layers,
            head_calls=self.head_calls + other.head_calls,
            probe_calls=self.probe_calls + other.probe_calls,
            verifier_calls=self.verifier_calls + other.verifier_calls,
            rejected_window_layers=self.rejected_window_layers + other.rejected_window_layers,
            rejected_coda_layers=self.rejected_coda_layers + other.rejected_coda_layers,
            scratch_bytes=max(self.scratch_bytes, other.scratch_bytes),
            kv_bytes=max(self.kv_bytes, other.kv_bytes),
            wall_ms=self.wall_ms + other.wall_ms,
        )


@dataclass(frozen=True)
class RetrofitSpec:
    """LSA-02U operator specification Xi = (I, K, mu, T_int, eta, chi, tau)."""

    window_start: int
    window_end: int  # inclusive zero-based
    stage_budget_k: int
    granularity: str  # "window" | "layer"
    integrator: str  # "baseline" | "naive" | "euler" | "anchored_euler" | "rk2_midpoint"
    anchor_beta: float = 0.0
    routing_policy: str = "dense_static"
    cache_semantics: str = "cache_disabled_prefill"
    exit_rule: str = "fixed_k"
    reuse_stage0_anchor: bool = True

    def __post_init__(self) -> None:
        if self.window_start < 0 or self.window_end < self.window_start:
            raise ValueError("invalid inclusive zero-based window [a, b]")
        if self.stage_budget_k < 1:
            raise ValueError("stage budget K must be >= 1")
        if self.granularity not in ("window", "layer"):
            raise ValueError(f"unsupported granularity: {self.granularity}")
        if self.integrator not in (
            "baseline",
            "naive",
            "euler",
            "anchored_euler",
            "rk2_midpoint",
        ):
            raise ValueError(f"unsupported integrator: {self.integrator}")
        if not (0.0 <= self.anchor_beta <= 1.0):
            raise ValueError("anchor_beta must lie in [0, 1]")

    @property
    def window_width(self) -> int:
        return self.window_end - self.window_start + 1

    def expected_window_layer_visits(self) -> int:
        """Exact logical layer visits inside window [a, b] under fixed-K execution."""
        m = self.window_width
        if self.integrator == "baseline" or self.stage_budget_k == 1:
            return m
        if self.integrator == "rk2_midpoint":
            # Each RK2 midpoint substep evaluates U twice (midpoint + full step)
            return 2 * self.stage_budget_k * m
        if self.integrator == "anchored_euler" and not self.reuse_stage0_anchor:
            return (self.stage_budget_k + 1) * m
        # Stage-0 anchor reuse computes U(z_0) inside stage 0 => K * m visits
        return self.stage_budget_k * m


@dataclass(frozen=True)
class ObservationAction:
    """An explicitly costed information-acquisition action in nu."""

    name: str
    cut: str  # "Z_pre" | "Z_mid" | "Z_post" | "Z_ver"
    layer_cost: int
    head_cost: int = 0
    verifier_cost: int = 0
    modifies_authority: bool = False

    def __post_init__(self) -> None:
        if self.cut not in ("Z_pre", "Z_mid", "Z_post", "Z_ver"):
            raise ValueError(f"invalid observation cut: {self.cut}")
        if min(self.layer_cost, self.head_cost, self.verifier_cost) < 0:
            raise ValueError("observation costs must be non-negative")
        if self.modifies_authority and self.verifier_cost == 0:
            raise ValueError("only an external verifier action may modify certified authority")


@dataclass(frozen=True)
class ControllerSpec:
    """Controller object K = (Z, A, nu, d, ell) for inference-time recurrence control."""

    name: str
    observable_cuts: tuple[str, ...]
    actions: Mapping[str, RetrofitSpec]
    baseline_action_id: str
    observation_actions: tuple[ObservationAction, ...]
    decision_rule: str
    cost_weight_lambda: float = 0.0
    budget_limit: int | None = None

    def __post_init__(self) -> None:
        if self.baseline_action_id not in self.actions:
            raise ValueError("controller action set must include baseline_action_id")
        base = self.actions[self.baseline_action_id]
        if base.stage_budget_k != 1 and base.integrator != "baseline":
            raise ValueError("baseline action must have K=1 or integrator='baseline'")
        if self.cost_weight_lambda < 0:
            raise ValueError("cost_weight_lambda must be non-negative")
        if self.budget_limit is not None and self.budget_limit < 0:
            raise ValueError("budget_limit must be non-negative")

    def controller_hash(self) -> str:
        payload = {
            "name": self.name,
            "observable_cuts": list(self.observable_cuts),
            "actions": {k: vars(v) for k, v in sorted(self.actions.items())},
            "baseline_action_id": self.baseline_action_id,
            "observation_actions": [vars(o) for o in self.observation_actions],
            "decision_rule": self.decision_rule,
            "cost_weight_lambda": self.cost_weight_lambda,
            "budget_limit": self.budget_limit,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")
        return hashlib.sha256(raw).hexdigest()


@dataclass
class BranchState:
    """Isolated latent branch with snapshot/rollback and certified candidate protection."""

    branch_id: str
    parent_id: str | None
    stage: int
    residual_digest: str
    candidate_answer: str | None
    certified_candidates: frozenset[str]
    provenance: str = "NEURAL_PROPOSAL"
    committed: bool = False
    rolled_back: bool = False


class TrajectoryControllerRuntime:
    """Reference transactional runtime enforcing three-clock and membrane invariants."""

    def __init__(self, initial_candidates: frozenset[str], budget: int) -> None:
        if budget < 0:
            raise ValueError("budget must be non-negative")
        self.budget_initial = budget
        self.budget_remaining = budget
        self.clocks = ClockVector()
        self.ledger = InferenceResourceLedger()
        self.certified_candidates = initial_candidates
        self.branches: dict[str, BranchState] = {}
        self.events: list[dict[str, Any]] = []

    def create_root_branch(
        self, branch_id: str, residual_digest: str, prelude_layers: int
    ) -> BranchState:
        if prelude_layers > self.budget_remaining:
            raise RuntimeError("budget exceeded during prelude")
        self.budget_remaining -= prelude_layers
        self.ledger = self.ledger.add(InferenceResourceLedger(prelude_layers=prelude_layers))
        b = BranchState(
            branch_id=branch_id,
            parent_id=None,
            stage=0,
            residual_digest=residual_digest,
            candidate_answer=None,
            certified_candidates=self.certified_candidates,
        )
        self.branches[branch_id] = b
        self.events.append({"op": "root", "branch": branch_id, "clocks": vars(self.clocks)})
        return b

    def fork_branch(self, parent_id: str, new_id: str, scratch_bytes: int) -> BranchState:
        parent = self.branches[parent_id]
        b = BranchState(
            branch_id=new_id,
            parent_id=parent_id,
            stage=parent.stage,
            residual_digest=parent.residual_digest,
            candidate_answer=parent.candidate_answer,
            certified_candidates=self.certified_candidates,
        )
        self.branches[new_id] = b
        self.ledger = self.ledger.add(InferenceResourceLedger(scratch_bytes=scratch_bytes))
        self.events.append({"op": "fork", "parent": parent_id, "branch": new_id})
        return b

    def step_recurrence(
        self, branch_id: str, new_residual_digest: str, layer_visits: int
    ) -> BranchState:
        if layer_visits <= 0:
            raise ValueError("layer_visits must be positive")
        if layer_visits > self.budget_remaining:
            raise RuntimeError("compute budget exhausted before recurrence step")
        b = self.branches[branch_id]
        if b.rolled_back or b.committed:
            raise RuntimeError("cannot step a finalized branch")
        self.budget_remaining -= layer_visits
        self.clocks = self.clocks.tick_rec(layer_visits)
        self.ledger = self.ledger.add(InferenceResourceLedger(window_layers=layer_visits))
        b.stage += 1
        b.residual_digest = new_residual_digest
        self.events.append(
            {"op": "rec_step", "branch": branch_id, "stage": b.stage, "clocks": vars(self.clocks)}
        )
        return b

    def observe_coda(
        self,
        branch_id: str,
        proposed_answer: str,
        coda_layers: int,
        head_calls: int = 1,
    ) -> str:
        """Execute coda readout as an observation action; never mutates certified state."""
        cost = coda_layers + head_calls
        if cost > self.budget_remaining:
            raise RuntimeError("compute budget exhausted before coda observation")
        b = self.branches[branch_id]
        self.budget_remaining -= cost
        self.clocks = self.clocks.tick_obs(1)
        self.ledger = self.ledger.add(
            InferenceResourceLedger(coda_layers=coda_layers, head_calls=head_calls, probe_calls=1)
        )
        b.candidate_answer = proposed_answer
        b.provenance = "NEURAL_PROPOSAL"
        self.events.append(
            {
                "op": "obs_coda",
                "branch": branch_id,
                "proposal": proposed_answer,
                "clocks": vars(self.clocks),
            }
        )
        return proposed_answer

    def verify_external(
        self, branch_id: str, allowed_by_verifier: frozenset[str], verifier_cost: int = 1
    ) -> bool:
        """Authoritative external verifier check; refines certified candidate lattice via meet."""
        if verifier_cost > self.budget_remaining:
            raise RuntimeError("compute budget exhausted before verifier call")
        b = self.branches[branch_id]
        if b.candidate_answer is None:
            raise RuntimeError("cannot verify branch with no candidate answer")
        self.budget_remaining -= verifier_cost
        self.clocks = self.clocks.tick_ver(1)
        self.ledger = self.ledger.add(InferenceResourceLedger(verifier_calls=1))
        refined = self.certified_candidates & allowed_by_verifier
        if refined:
            self.certified_candidates = refined
        passed = b.candidate_answer in allowed_by_verifier
        b.certified_candidates = self.certified_candidates
        b.provenance = "VERIFIED_PASS" if passed else "VERIFIED_FAIL"
        self.events.append(
            {
                "op": "verify",
                "branch": branch_id,
                "passed": passed,
                "clocks": vars(self.clocks),
            }
        )
        return passed

    def rollback_branch(self, branch_id: str) -> None:
        """Discard a branch without refunding expended clocks or compute budget."""
        b = self.branches[branch_id]
        b.rolled_back = True
        self.events.append({"op": "rollback", "branch": branch_id, "clocks": vars(self.clocks)})


@dataclass(frozen=True)
class FiniteBellmanMDP:
    """Exact rational finite-horizon budgeted Bellman DP for controller planning."""

    states: tuple[str, ...]
    actions: tuple[str, ...]
    terminal_value: Mapping[str, Fraction]
    action_cost: Mapping[str, int]
    step_penalty: Mapping[str, Fraction]
    transitions: Mapping[tuple[str, str], Mapping[str, Fraction]]

    def __post_init__(self) -> None:
        for a in self.actions:
            if self.action_cost[a] < 1:
                raise ValueError(f"action {a} must have integer cost >= 1")
            for s in self.states:
                dist = self.transitions[(s, a)]
                if any(p < 0 for p in dist.values()):
                    raise ValueError("negative transition probability")
                if sum(dist.values()) != Fraction(1):
                    raise ValueError(f"transition distribution for ({s}, {a}) must sum to 1")

    def solve(
        self, max_budget: int
    ) -> tuple[dict[tuple[int, str], Fraction], dict[tuple[int, str], str | None]]:
        val: dict[tuple[int, str], Fraction] = {}
        pol: dict[tuple[int, str], str | None] = {}
        for s in self.states:
            val[(0, s)] = self.terminal_value[s]
            pol[(0, s)] = None
        for b in range(1, max_budget + 1):
            for s in self.states:
                best = self.terminal_value[s]
                best_a: str | None = None
                for a in self.actions:
                    c = self.action_cost[a]
                    if c <= b:
                        q = (
                            sum(
                                p * val[(b - c, sp)]
                                for sp, p in self.transitions[(s, a)].items()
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
            return self.terminal_value[start_state]
        act = policy.get((budget, start_state))
        if act is None or self.action_cost[act] > budget:
            return self.terminal_value[start_state]
        c = self.action_cost[act]
        return (
            sum(
                p * self.evaluate_policy(policy, budget - c, sp)
                for sp, p in self.transitions[(start_state, act)].items()
            )
            - self.step_penalty[act]
        )


def _v(source: str, locator: str, sha256: str, note: str = "") -> Provenance:
    return Provenance(ProvenanceStatus.VERIFIED, source, locator, sha256, note)


def _f(note: str) -> Provenance:
    return Provenance(ProvenanceStatus.FILL, "", note=note)


def recurrent_extension_registry() -> tuple[InstanceExtraction, ...]:
    """Source-verified LSA architecture rows for trained native recurrent models (Phase G).

    Unsupported or unverified fields are explicitly marked ``FILL``.
    """
    basil_src = "hf://Rhine-AI/basil-1b@4a6f256d268118832c62fa6e27aa2df9c3d3bd75"
    basil_cfg_sha = "config.json:4a6f256d"
    fern_src = "https://github.com/patrickdugan/FERN-Looped-LM@main"
    fern_dual_sha = "ce635ecadbb510657f6cfa1599e4f535af4a725b"
    fern_base_sha = "bc69e0f6b8ce08da76f1d3346a7683608358f478"

    rows: list[InstanceExtraction] = []
    rows.append(
        InstanceExtraction(
            "Basil-1B (Rhine-AI DuoDiT Loophole)",
            {
                "S": Cell("{hidden, prelude_anchor, block_kv_cache, noise_cond}", _v(basil_src, "config.json:dim=2048,block_size=32,loop_input_injection=prelude", basil_cfg_sha)),
                "Phi": Cell("14 DiT layers: 2 prelude (0..1), 5 tied core (2..6), 7 coda (7..13); adaLN + centered LayerNorm + GELU(tanh)", _v(basil_src, "config.json:n_layers=14,loop_layers=[2..6]", basil_cfg_sha)),
                "w": Cell("P0.P1.(C2.C3.C4.C5.C6)^K.D7..D13 (train K<=4, inference default K=4)", _v(basil_src, "config.json:loop_train_max_loops=4,loop_inference_loops=4", basil_cfg_sha)),
                "input": Cell("prelude injection into loop state; loop_state_init=noise", _v(basil_src, "config.json:loop_input_injection=prelude,loop_state_init=noise", basil_cfg_sha)),
                "g": Cell("FILL: training truncation mask not released in checkpoint config", _f("checkpoint config omits training autograd truncation mask")),
                "sigma": Cell("block-diffusion denoising loss on coda output", _v(basil_src, "config.json:model_type=basil_duodit,noise_schedule=log-linear", basil_cfg_sha)),
                "pi": Cell("blockwise X0KVCache across 32-token blocks; noise_seed reset per block", _v(basil_src, "config.json:block_size=32,align_prompt_to_block=true", basil_cfg_sha)),
                "rho": Cell("adaLN-gated residual updates + centered LayerNorm", _v(basil_src, "config.json:adaLN=true", basil_cfg_sha)),
            },
        )
    )
    rows.append(
        InstanceExtraction(
            "FERN-125M (Dual-Bank Fixed-Evidence Recurrent Network)",
            {
                "S": Cell("{stream, prelude_x0, dual_bank_kv(L+W)}", _v(fern_src, "README.md; src/fern_v5_dualbank.py", fern_dual_sha)),
                "Phi": Cell("2 prelude + 6 weight-tied core + 2 coda layers; QK-Norm + hybrid_damped_rope + SwiGLU + Conv1d", _v(fern_src, "README.md:n_prelude=2,n_core_layers=6,n_coda=2", fern_dual_sha)),
                "w": Cell("P^2 . (C1..C6)^T . D^2 (trained T<=4, tested up to T=32768)", _v(fern_src, "README.md; src/fern_v5_dualbank.py", fern_dual_sha)),
                "input": Cell("zero-homogeneous anchoring to static prelude x0; no explicit step clock", _v(fern_src, "README.md:zero-homogeneous anchoring", fern_dual_sha)),
                "g": Cell("tbptt_steps configurable (default full over T<=4 when tbptt_steps=0)", _v(fern_src, "README.md:tbptt_steps=0", fern_dual_sha)),
                "sigma": Cell("final coda LM head cross-entropy", _v(fern_src, "README.md; src/fern_v5_dualbank.py", fern_dual_sha)),
                "pi": Cell("constant O(L+W) measure-balanced dual-bank KV cache (-ln 2 conservation)", _v(fern_src, "README.md:kv_mode=dual_bank_live,w_draft=256", fern_dual_sha)),
                "rho": Cell("measure-normalized residual with zero-homogeneous anchor", _v(fern_src, "README.md:measure_norm=True", fern_dual_sha)),
            },
        )
    )
    rows.append(
        InstanceExtraction(
            "Huginn-125M (FERN-repo matched baseline)",
            {
                "S": Cell("{stream, per_iteration_kv_O(T*L)}", _v(fern_src, "src/baselines.py:SandwichCausalRoPELayer(sandwich_mode='huginn')", fern_base_sha)),
                "Phi": Cell("tied CausalQKNormRoPELayer core with post-residual sandwich RMSNorm", _v(fern_src, "src/baselines.py:37-85", fern_base_sha)),
                "w": Cell("prelude . core^T . coda (O(T*n_core*L) KV growth across iterations)", _v(fern_src, "src/baselines.py:HuginnStyleLoopedLM", fern_base_sha)),
                "input": Cell("adapter(cat(RMSNorm(h), RMSNorm(x0))) injecting static prelude x0 at every core step", _v(fern_src, "src/baselines.py:HuginnStyleLoopedLM._step_core", fern_base_sha)),
                "g": Cell("FILL: training truncation schedule per experiment script", _f("configured per run in experiments/")),
                "sigma": Cell("final coda LM head CE", _v(fern_src, "src/baselines.py:HuginnStyleLoopedLM._run_coda", fern_base_sha)),
                "pi": Cell("HuginnCache: conv + prelude + per-step rec[T][n_core] O(T*n_core*L) + coda", _v(fern_src, "src/baselines.py:HuginnCache", fern_base_sha)),
                "rho": Cell("post-residual sandwich norm: x <- post_attn_norm(x + attn_out); x <- post_ff_norm(x + mlp(norm_ff(x)))", _v(fern_src, "src/baselines.py:78-80", fern_base_sha)),
            },
        )
    )
    rows.append(
        InstanceExtraction(
            "Ouro-125M (FERN-repo matched baseline)",
            {
                "S": Cell("{stream, kv_cache}", _v(fern_src, "src/baselines.py:SandwichCausalRoPELayer(sandwich_mode='ouro')", fern_base_sha)),
                "Phi": Cell("tied CausalQKNormRoPELayer core with branch sandwich RMSNorm", _v(fern_src, "src/baselines.py:37-85", fern_base_sha)),
                "w": Cell("prelude . core^T . coda", _v(fern_src, "src/baselines.py", fern_base_sha)),
                "input": Cell("FILL: confirm prelude injection rule in Ouro baseline", _f("configured in src/baselines.py")),
                "g": Cell("FILL: training truncation schedule per experiment script", _f("configured per run in experiments/")),
                "sigma": Cell("final coda LM head CE", _v(fern_src, "src/baselines.py", fern_base_sha)),
                "pi": Cell("FILL: KV policy per Ouro baseline config", _f("verify KV sharing across T in src/baselines.py")),
                "rho": Cell("branch sandwich norm: x <- x + post_attn_norm(attn_out); x <- x + post_ff_norm(mlp(norm_ff(x)))", _v(fern_src, "src/baselines.py:82-84", fern_base_sha)),
            },
        )
    )
    basil_tsd_src = "hf://Rhine-AI/basil-1b-tsd@d7b35d413d3fcb9c174b7e52e7dcd61f161af283"
    rows.append(
        InstanceExtraction(
            "Basil-1B-TSD (Rhine-AI DuoDiT Loophole TSD)",
            {
                "S": Cell("{hidden, prelude_anchor, block_kv_cache, noise_cond}", _v(basil_tsd_src, "config.json:dim=2048,block_size=32,loop_input_injection=prelude", "config.json:d7b35d41")),
                "Phi": Cell("14 DiT layers: 2 prelude (0..1), 5 tied core (2..6), 7 coda (7..13); adaLN + centered LayerNorm + GELU(tanh)", _v(basil_tsd_src, "config.json:n_layers=14,loop_layers=[2..6]", "config.json:d7b35d41")),
                "w": Cell("P0.P1.(C2.C3.C4.C5.C6)^K.D7..D13 (train K<=4, inference default K=4)", _v(basil_tsd_src, "config.json:loop_train_max_loops=4,loop_inference_loops=4", "config.json:d7b35d41")),
                "input": Cell("prelude injection into loop state; loop_state_init=noise", _v(basil_tsd_src, "config.json:loop_input_injection=prelude,loop_state_init=noise", "config.json:d7b35d41")),
                "g": Cell("FILL: training truncation mask not released in checkpoint config", _f("checkpoint config omits training autograd truncation mask")),
                "sigma": Cell("block-diffusion denoising loss (TSD variant)", _v(basil_tsd_src, "config.json:model_type=basil_duodit,name=basil-1b-tsd", "config.json:d7b35d41")),
                "pi": Cell("blockwise X0KVCache across 32-token blocks", _v(basil_tsd_src, "config.json:block_size=32,align_prompt_to_block=true", "config.json:d7b35d41")),
                "rho": Cell("adaLN-gated residual updates + centered LayerNorm", _v(basil_tsd_src, "config.json:adaLN=true", "config.json:d7b35d41")),
            },
        )
    )
    trm_foundry_src = "local://E:/trm-foundry-01/checkpoints/foundry_5m_pc_C4_error_repair/step_000250.pt"
    trm_foundry_sha = "00bc798bd0c5695dd1fa55b04374de5ed909d2a9d9f844982caa242743966223"
    rows.append(
        InstanceExtraction(
            "Foundry-5M Faithful-TRM (local error-repair checkpoint)",
            {
                "S": Cell("{y_answer, z_latent, halting_logit} (d_model=448, vocab=64, max_seq=128)", _v(trm_foundry_src, "model_spec:arch_family=faithful_trm,d_model=448,use_halting_head=True", trm_foundry_sha)),
                "Phi": Cell("2-layer 8-head Transformer core (ffn_dim=1240, split_answer_net=False)", _v(trm_foundry_src, "model_spec:n_layers=2,n_heads=8,ffn_dim=1240", trm_foundry_sha)),
                "w": Cell("((core^n_inner . answer_update)^t_cycles)^supervision_steps with n_inner=2, t_cycles=1, supervision_steps=4", _v(trm_foundry_src, "model_spec:n_inner=2,t_cycles=1,supervision_steps=4", trm_foundry_sha)),
                "input": Cell("direct feedback_mode into tied TRM core", _v(trm_foundry_src, "model_spec:feedback_mode=direct", trm_foundry_sha)),
                "g": Cell("full_bptt across grad_cycles=1 (recipe R14_full_bptt)", _v(trm_foundry_src, "recipe:grad_schedule=full_bptt,grad_cycles=1", trm_foundry_sha)),
                "sigma": Cell("uniform deep supervision across 4 steps + halting loss (weight 0.2)", _v(trm_foundry_src, "recipe:deep_supervision_mode=uniform,halting_loss_weight=0.2", trm_foundry_sha)),
                "pi": Cell("FILL: confirm carry detach across supervision segments in training code", _f("checkpoint metadata records recipe only, not source file")),
                "rho": Cell("FILL: confirm norm placement inside faithful_trm block source", _f("checkpoint metadata records dimensions only")),
            },
        )
    )
    return tuple(rows)
