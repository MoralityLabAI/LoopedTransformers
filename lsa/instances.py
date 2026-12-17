"""Architecture instances and source-level extraction provenance."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

from .gradient_policy import GradientPolicy
from .schedule import GradientMask, Word


class ProvenanceStatus(str, Enum):
    VERIFIED = "VERIFIED"
    FILL = "FILL"


@dataclass(frozen=True)
class Provenance:
    status: ProvenanceStatus
    source: str
    locator: str = ""
    sha256: str = ""
    note: str = ""


@dataclass(frozen=True)
class Cell:
    value: Any
    provenance: Provenance


@dataclass(frozen=True)
class InstanceExtraction:
    name: str
    cells: Mapping[str, Cell]

    @property
    def complete(self) -> bool:
        return all(cell.provenance.status is ProvenanceStatus.VERIFIED for cell in self.cells.values())


@dataclass(frozen=True)
class ResidualSpec:
    alpha: float
    beta: float
    exponent: float | None = None

    def __post_init__(self) -> None:
        if self.alpha <= 0 or self.beta < 0:
            raise ValueError("residual alpha must be positive and beta non-negative")


@dataclass(frozen=True)
class ModuleSpec:
    name: str
    residual_sublayers: int
    parameter_count: int | None
    flops_per_token: int | None
    residual: ResidualSpec

    def __post_init__(self) -> None:
        if self.residual_sublayers < 0:
            raise ValueError("residual sublayer count must be non-negative")


@dataclass(frozen=True)
class SupervisionPoint:
    visit_position: int
    name: str = "loss"


@dataclass(frozen=True)
class CarrySpec:
    persistent_registers: frozenset[str] = field(default_factory=frozenset)
    detached_registers: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class ArchitectureInstance:
    name: str
    states: frozenset[str]
    modules: Mapping[str, ModuleSpec]
    word: Word
    gradient_mask: GradientMask
    supervision: tuple[SupervisionPoint, ...]
    gradient_policy: GradientPolicy | None = None
    carry: CarrySpec = CarrySpec()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        schedule_modules = {visit.symbol.module for visit in self.word.expand()}
        missing = schedule_modules - set(self.modules)
        if missing:
            raise ValueError(f"schedule references unknown modules: {sorted(missing)}")
        visit_count = len(self.word.expand())
        if any(point.visit_position not in range(visit_count) for point in self.supervision):
            raise ValueError("supervision point is outside the schedule")

    @property
    def effective_gradient_policy(self) -> GradientPolicy:
        return self.gradient_policy or GradientPolicy.from_legacy(self.gradient_mask)


def _verified(source: str, locator: str, sha256: str, note: str = "") -> Provenance:
    return Provenance(ProvenanceStatus.VERIFIED, source, locator, sha256, note)


def _fill(note: str) -> Provenance:
    return Provenance(ProvenanceStatus.FILL, "", note=note)


def _cells(source: str, sha256: str, values: Mapping[str, tuple[str, str]]) -> dict[str, Cell]:
    return {
        key: Cell(value, _verified(source, locator, sha256))
        for key, (value, locator) in values.items()
    }


def extraction_registry() -> tuple[InstanceExtraction, ...]:
    """Return source-backed rows; unresolved cells remain explicit ``FILL`` values."""

    deeploop = "https://arxiv.org/abs/2607.13491"
    hrm = "https://github.com/sapientinc/HRM@ac15626f8db096a63c775b84c9dc868776a6feda"
    hrm_sha = "756631b3c825acc97bae655876d4acdc8416b7bc8cc17531c44b6265a4474e92"
    hrm_text = "D:/Research_Engine/forks/HRM-Text@01ef01cab5b746c8419c602424ba2d49f477ab21"
    hrm_text_sha = "db73f328451eeed9132de8c5689f7dee53b85526faf559355dc66b1aab248a19"
    trm = "https://github.com/SamsungSAILMontreal/TinyRecursiveModels@c01103738605ba39d1430519b1ee0c62f4c707f8"
    trm_sha = "05d37524062ac6b7d958dbd7a173f3f7c99eaaa0b60cf78c57638a82ad185b46"
    gym_trm = "research_gym/neural/trm.py@89a1f69"
    gym_trm_sha = "53ecbe835b3885b62b4e1ab32c42dc690f5b6d67b1561b90ff7f7983b0c2b0cf"
    gym_lattice = "research_gym/core/lattice.py@89a1f69"
    gym_lattice_sha = "58c32190bdcd1e3b4dbdfdf72851cfdf863e0993e43c05b8479d77ff3077961e"
    gym_hybrid = "research_gym/core/hybrid.py@89a1f69"
    gym_hybrid_sha = "ea779956590ad72ba5d7943f30fbf2e8f7c8c357b357808b70a9eadd5f91363f"

    rows: list[InstanceExtraction] = []
    rows.append(
        InstanceExtraction(
            "DeepLoop-GPT",
            _cells(
                deeploop,
                "paper",
                {
                    "S": ("{stream}", "architecture definition"),
                    "Phi": ("K tied Transformer blocks, J=2 each", "architecture definition"),
                    "w": ("(B1...BK)^R", "architecture definition"),
                    "input": ("stream initialization", "architecture definition"),
                    "g": ("full", "analysis setting"),
                    "sigma": ("final stream", "architecture definition"),
                    "pi": ("not applicable", "architecture definition"),
                    "rho": ("alpha=(2N)^1/2; beta=(8N)^-1/2", "residual parameterization"),
                },
            ),
        )
    )
    rows.append(
        InstanceExtraction(
            "HRM (official implementation)",
            _cells(
                hrm,
                hrm_sha,
                {
                    "S": ("{z_H,z_L}", "models/hrm/hrm_act_v1.py:168-178"),
                    "Phi": ("distinct H_level and L_level Transformer stacks; J=2/layer", "models/hrm/hrm_act_v1.py:60-99,124-127"),
                    "w": ("(L^L_cycles.H)^H_cycles", "models/hrm/hrm_act_v1.py:188-204"),
                    "input": ("input embeddings injected into every L visit", "models/hrm/hrm_act_v1.py:185-203"),
                    "g": ("only final L and final H visits", "models/hrm/hrm_act_v1.py:188-204"),
                    "sigma": ("final z_H to LM and Q heads per ACT segment", "models/hrm/hrm_act_v1.py:206-213,248-254"),
                    "pi": ("z_H,z_L carried and detached between ACT segments", "models/hrm/hrm_act_v1.py:168-178,207"),
                    "rho": ("unit residual additions followed by RMSNorm", "models/hrm/hrm_act_v1.py:77-83"),
                },
            ),
        )
    )
    hrm_text_cells = _cells(
        hrm_text,
        hrm_text_sha,
        {
            "S": ("{z_H,z_L}", "models/baselines/hrm_nocarry_bp_warmup.py:69-76"),
            "Phi": ("distinct H_level and L_level Transformer stacks; J=2/layer", "models/baselines/hrm_nocarry_bp_warmup.py:54-57; models/transformer.py:65-126"),
            "w": ("(L^L_cycles.H)^H_cycles", "models/baselines/hrm_nocarry_bp_warmup.py:83-89"),
            "input": ("z_H initialized from x; no later raw-x injection", "models/baselines/hrm_nocarry_bp_warmup.py:75-89"),
            "g": ("H-prioritized module tails from bp_steps in [2,5]", "models/baselines/hrm_nocarry_bp_warmup.py:78-89"),
            "sigma": ("final z_H passed to LM head and token CE", "models/baselines/hrm_nocarry_bp_warmup.py:91; models/lm_head.py:34-72"),
            "pi": ("no carry", "models/baselines/hrm_nocarry_bp_warmup.py:75,91,96-97"),
            "rho": ("unit residual additions; output initialization depends on config", "models/transformer.py:49-62,90-96"),
        },
    )
    rows.append(InstanceExtraction("HRM-Text bp_warmup", hrm_text_cells))
    rows.append(
        InstanceExtraction(
            "TRM (official implementation)",
            _cells(
                trm,
                trm_sha,
                {
                    "S": ("{z_H,z_L}", "models/recursive_reasoning/trm.py:184-194"),
                    "Phi": ("one tied L_level Transformer stack used for both roles; J=2/layer", "models/recursive_reasoning/trm.py:65-115,149-154"),
                    "w": ("(L_low^L_cycles.L_high)^H_cycles", "models/recursive_reasoning/trm.py:204-216"),
                    "input": ("input embeddings injected into every low-state visit", "models/recursive_reasoning/trm.py:201-216"),
                    "g": ("only final low and final high applications", "models/recursive_reasoning/trm.py:207-216"),
                    "sigma": ("final z_H to LM and Q heads per ACT segment", "models/recursive_reasoning/trm.py:218-222"),
                    "pi": ("z_H,z_L carried and detached between ACT segments", "models/recursive_reasoning/trm.py:184-194,219"),
                    "rho": ("unit residual additions followed by RMSNorm", "models/recursive_reasoning/trm.py:90-104"),
                },
            ),
        )
    )
    rows.append(
        InstanceExtraction(
            "Gym TRMProposer",
            _cells(
                gym_trm,
                gym_trm_sha,
                {
                    "S": ("{encoded,hidden}", "lines 92-104"),
                    "Phi": ("one tied GRUCell", "lines 57-65"),
                    "w": ("GRU^recurrence_steps", "lines 92-104"),
                    "input": ("encoded input read at every recurrence", "lines 95-100"),
                    "g": ("full when training; propose() is inference-only", "lines 92-110,125-137"),
                    "sigma": ("final hidden to four proposal heads", "lines 104-110"),
                    "pi": ("none across calls", "lines 92-104"),
                    "rho": ("GRU gates; no residual alpha/beta form", "lines 61,92-100"),
                },
            ),
        )
    )
    ldt_cells = _cells(
        gym_lattice,
        gym_lattice_sha,
        {
            "S": ("named interval/product or powerset lattice", "lines 7-85; core/hybrid.py:20-70"),
            "Phi": ("parameter-free meet/join/refinement operators", "lines 26-37,58-74"),
            "w": ("caller-defined symbolic refinement sequence", "core/hybrid.py:257-330"),
            "input": ("current lattice plus proposal", "core/hybrid.py:257-264"),
            "g": ("not applicable: no autograd module", "lines 1-85"),
            "sigma": ("not applicable: no loss in lattice implementation", "lines 1-85"),
            "pi": ("caller retains returned CandidateState", "core/hybrid.py:257-330"),
            "rho": ("not applicable: symbolic, parameter-free", "lines 1-85"),
        },
    )
    rows.append(InstanceExtraction("Gym LDT", ldt_cells))
    hybrid_cells = {
        "S": Cell("TRM hidden plus CandidateState lattice", _verified(gym_hybrid, "lines 20-82,257-330", gym_hybrid_sha)),
        "Phi": Cell("TRMProposer plus parameter-free certification membrane", _verified(gym_hybrid, "lines 257-330; neural/trm.py:36-110", gym_hybrid_sha)),
        "w": Cell("TRM recurrence then certify_and_apply", _verified(gym_hybrid, "lines 257-330; neural/trm.py:92-110", gym_hybrid_sha)),
        "input": Cell("story/candidate features to TRM; proposal/current state to membrane", _verified(gym_hybrid, "lines 257-264; neural/trm.py:71-100", gym_hybrid_sha)),
        "g": Cell("TRM training mask is caller-defined; membrane has no gradient", _fill("no single hybrid training loop defines this cell")),
        "sigma": Cell("TRM head losses are benchmark-specific", _fill("no single hybrid supervision rule in core implementation")),
        "pi": Cell("CandidateState returned to caller; neural hidden is not carried", _verified(gym_hybrid, "lines 257-330; neural/trm.py:92-110", gym_hybrid_sha)),
        "rho": Cell("TRM GRU has no residual alpha/beta; membrane is symbolic", _verified(gym_hybrid, "neural/trm.py:61,92-100; lines 257-330", gym_hybrid_sha)),
    }
    rows.append(InstanceExtraction("Gym Hybrid TRM/LDT", hybrid_cells))

    basil_src = "https://github.com/Rhine-AI-Lab/basil@e3a743a21e294576e3daacb8799cbf51a4f2185c"
    basil_sha = "6de4d8a5f77c4c9dcd3ea210d21dc51c39626ec64b863f559763ff7ec31f0b92"
    rows.append(
        InstanceExtraction(
            "Basil-1B (Rhine-AI/basil-1b)",
            _cells(
                basil_src,
                basil_sha,
                {
                    "S": ("{prefix_kv, xt_block, commit_mask, s_core, loophole_latent}", "src/basil_infer/model.py:188-256; dit.py:745-835"),
                    "Phi": ("14 physical DDiTBlocks (P2 + C5 + D7), DiagonalWrite, LoopholeNorm, untied embed/output; 1,000,251,648 params", "src/basil_infer/dit.py:545-642"),
                    "w": ("(P2.C5^r.D7)^T_denoise (r=4 default => 29 executed blocks/pass)", "src/basil_infer/dit.py:688-722; samplers.py:60-121"),
                    "input": ("tok_embeddings(x_t) + LoopholeNorm(L_{t-1}); prelude output written into noise-init core via DiagonalWrite each visit", "src/basil_infer/dit.py:456-543,774-789"),
                    "g": ("full within denoising pass; detached across loophole passes", "src/basil_infer/dit.py:699-703,750-755"),
                    "sigma": ("FinalNorm + untied LM head logits per denoising pass over B=32 block", "src/basil_infer/model.py:173-176; dit.py:587-591"),
                    "pi": ("pre-FinalNorm coda output carried via LoopholeNorm across passes; prefix KV cache stored per schedule step (2+5r+7 slots)", "src/basil_infer/dit.py:739-763"),
                    "rho": ("adaLN-modulated residual stream (scale/shift/gate from sigma, no loop clock) + DiagonalWrite exponential decay/write", "src/basil_infer/dit.py:274-373,456-508"),
                },
            ),
        )
    )
    inkling_src = "https://thinkingmachines.ai/news/inkling-2-mini/"
    rows.append(
        InstanceExtraction(
            "Inkling-2-Mini (P6 C12^3 D6)",
            {
                "S": Cell("{stream, block_history_messages}", _verified(inkling_src, "architecture report", "literature")),
                "Phi": Cell("24 stored layers in 4x6-layer blocks (P6, C12, D6) + Attention-Residual cross-loop readers", _verified(inkling_src, "architecture report", "literature")),
                "w": Cell("P6.C12^3.D6 (48 executed layers/token)", _verified(inkling_src, "architecture report", "literature")),
                "input": Cell("Attention-Residual weighted mix of previous block outputs and prior-loop messages", _verified(inkling_src, "architecture report", "literature")),
                "g": Cell("variable-loop midtrain 1..5, post-train at 3", _verified(inkling_src, "varloop model card", "literature")),
                "sigma": Cell("final coda readout to causal LM head", _verified(inkling_src, "architecture report", "literature")),
                "pi": Cell("standard causal KV cache + cross-loop block messages", _verified(inkling_src, "architecture report", "literature")),
                "rho": Cell("Attention-Residual learned convex/gated depth routing (kappa*x + gamma*m)", _verified(inkling_src, "Goodfire/TML reports", "literature")),
            },
        )
    )
    aleph_src = "DataGoblin/docs/one_billion_pretraining_recipe.md@f76c5ada1a2f85c92c60a29e611965652faa1c94"
    rows.append(
        InstanceExtraction(
            "DG Aleph-1B (P1 (A5 B5)^r Y2^s D1)",
            _cells(
                aleph_src,
                "f76c5ada1a2f85c92c60a29e611965652faa1c94",
                {
                    "S": ("{reasoning_state, soft_answer_state, causal_kv}", "docs/one_billion_pretraining_recipe.md:16-42"),
                    "Phi": ("14 physical blocks (1 input shell, 10 shared reasoning A5+B5, 2 shared answer Y2, 1 output shell), tied 49,152 vocab; 999,352,320 unique params", "docs/one_billion_pretraining_recipe.md:16-31"),
                    "w": ("P1.(A5.B5)^r.Y2^s.D1 (r=2, s=1 => 24 executed blocks default)", "docs/one_billion_pretraining_recipe.md:28-31"),
                    "input": ("causal token context in P1; reasoning state + previous soft answer into Y2", "docs/one_billion_pretraining_recipe.md:18-22"),
                    "g": ("direct feedback default; RLT boundary interpolation alternative", "docs/one_billion_pretraining_recipe.md:5-9,32-41"),
                    "sigma": ("final output shell D1 to tied vocabulary / typed proposal readout", "docs/one_billion_pretraining_recipe.md:18-23"),
                    "pi": ("soft answer carry across visits; new epoch clears committed proof state", "docs/one_billion_pretraining_recipe.md:36-41"),
                    "rho": ("direct residual default or RLT endpoint interpolation (endpoint - state)/(planned_depth - visit_index)", "docs/one_billion_pretraining_recipe.md:34-36"),
                },
            ),
        )
    )
    return tuple(rows)


def basil_architecture_instance(loops: int = 4) -> ArchitectureInstance:
    """Build a typed LSA ``ArchitectureInstance`` for one Basil-1B denoising pass ``P2.C5^r.D7``."""
    from .schedule import FullGradient, VisitSymbol, parse_word

    block_params = 51_931_136  # exact per-DDiTBlock parameter count (d=2048, mlp_ratio=4, adaLN=128)
    flops_per_tok_block = 2 * 12 * 2048 * 2048
    modules = {
        "P2": ModuleSpec("P2", 4, 2 * block_params, 2 * flops_per_tok_block, ResidualSpec(1.0, 1.0)),
        "C5": ModuleSpec("C5", 10, 5 * block_params, 5 * flops_per_tok_block, ResidualSpec(1.0, 1.0)),
        "D7": ModuleSpec("D7", 14, 7 * block_params, 7 * flops_per_tok_block, ResidualSpec(1.0, 1.0)),
    }
    symbols = {
        "P2": VisitSymbol("P2", "P2", frozenset({"xt_block", "loophole_latent", "prefix_kv"}), "prelude_out"),
        "C5": VisitSymbol("C5", "C5", frozenset({"s_core", "prelude_out", "prefix_kv"}), "s_core"),
        "D7": VisitSymbol("D7", "D7", frozenset({"s_core", "prefix_kv"}), "loophole_latent"),
    }
    word = parse_word(f"P2.C5^{int(loops)}.D7", symbols)
    n_visits = len(word.expand())
    return ArchitectureInstance(
        name=f"Basil-1B-R{loops}",
        states=frozenset({"prefix_kv", "xt_block", "commit_mask", "prelude_out", "s_core", "loophole_latent"}),
        modules=modules,
        word=word,
        gradient_mask=FullGradient(),
        supervision=(SupervisionPoint(n_visits - 1, name="denoising_ce"),),
        carry=CarrySpec(
            persistent_registers=frozenset({"prefix_kv", "xt_block", "commit_mask"}),
            detached_registers=frozenset({"loophole_latent"}),
        ),
        metadata={
            "stored_parameters": 1_000_251_648,
            "physical_blocks": 14,
            "executed_blocks": 2 + 5 * int(loops) + 7,
            "block_size": 32,
            "checkpoint_revision": "4a6f256d268118832c62fa6e27aa2df9c3d3bd75",
        },
    )


def inkling_architecture_instance(loops: int = 3) -> ArchitectureInstance:
    """Build a typed LSA ``ArchitectureInstance`` for Inkling-2-Mini ``P6.C12^3.D6``."""
    from .schedule import FullGradient, VisitSymbol, parse_word

    modules = {
        "P6": ModuleSpec("P6", 12, None, None, ResidualSpec(1.0, 1.0)),
        "C12": ModuleSpec("C12", 24, None, None, ResidualSpec(1.0, 1.0)),
        "D6": ModuleSpec("D6", 12, None, None, ResidualSpec(1.0, 1.0)),
    }
    symbols = {
        "P6": VisitSymbol("P6", "P6", frozenset({"stream"}), "stream"),
        "C12": VisitSymbol("C12", "C12", frozenset({"stream", "block_messages"}), "stream"),
        "D6": VisitSymbol("D6", "D6", frozenset({"stream", "block_messages"}), "stream"),
    }
    word = parse_word(f"P6.C12^{int(loops)}.D6", symbols)
    return ArchitectureInstance(
        name=f"Inkling-2-Mini-R{loops}",
        states=frozenset({"stream", "block_messages"}),
        modules=modules,
        word=word,
        gradient_mask=FullGradient(),
        supervision=(SupervisionPoint(len(word.expand()) - 1, name="ar_ce"),),
        metadata={"physical_blocks": 24, "executed_blocks": 6 + 12 * int(loops) + 6, "hidden_dim": 2304},
    )


def aleph_architecture_instance(r: int = 2, s: int = 1) -> ArchitectureInstance:
    """Build a typed LSA ``ArchitectureInstance`` for DG Aleph-1B ``P1.(A5.B5)^r.Y2^s.D1``."""
    from .schedule import FullGradient, VisitSymbol, parse_word

    shell_block_params = 60_821_504
    modules = {
        "P1": ModuleSpec("P1", 2, shell_block_params, None, ResidualSpec(1.0, 1.0)),
        "A5": ModuleSpec("A5", 10, 5 * shell_block_params, None, ResidualSpec(1.0, 1.0)),
        "B5": ModuleSpec("B5", 10, 5 * shell_block_params, None, ResidualSpec(1.0, 1.0)),
        "Y2": ModuleSpec("Y2", 4, 2 * shell_block_params, None, ResidualSpec(1.0, 1.0)),
        "D1": ModuleSpec("D1", 2, shell_block_params, None, ResidualSpec(1.0, 1.0)),
    }
    symbols = {
        "P1": VisitSymbol("P1", "P1", frozenset({"stream"}), "reasoning_state"),
        "A5": VisitSymbol("A5", "A5", frozenset({"reasoning_state"}), "reasoning_state"),
        "B5": VisitSymbol("B5", "B5", frozenset({"reasoning_state"}), "reasoning_state"),
        "Y2": VisitSymbol("Y2", "Y2", frozenset({"reasoning_state", "soft_answer"}), "soft_answer"),
        "D1": VisitSymbol("D1", "D1", frozenset({"soft_answer"}), "stream"),
    }
    word = parse_word(f"P1.(A5.B5)^{int(r)}.Y2^{int(s)}.D1", symbols)
    return ArchitectureInstance(
        name=f"Aleph-1B-R{r}-S{s}",
        states=frozenset({"stream", "reasoning_state", "soft_answer"}),
        modules=modules,
        word=word,
        gradient_mask=FullGradient(),
        supervision=(SupervisionPoint(len(word.expand()) - 1, name="typed_ce"),),
        metadata={
            "stored_parameters": 999_352_320,
            "physical_blocks": 14,
            "executed_blocks": 1 + 10 * int(r) + 2 * int(s) + 1,
            "hidden_dim": 2048,
        },
    )
