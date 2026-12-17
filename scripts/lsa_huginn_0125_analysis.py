"""Source-verified Loop Schedule Algebra (LSA) extraction and invariant audit for Huginn-0125.

Builds canonical ``lsa`` objects (``ArchitectureInstance``, ``GradientPolicy``,
``NormSpec``, ``ScheduleDescriptors``, ``partition_lattice``) for:
  - ``tomg-group-umd/huginn-0125`` (pinned commit ``bb6621b65e90b6a4b9b29ef88dc83866d450470c``)
  - ``Rhine-AI/basil-1b`` (comparative 1B looped block-diffusion reference)
  - ``Aleph-A-1B`` (MoralityLabAI/DataGoblin 1B looped AR Muon reference)

Zero GPU or checkpoint download required; purely analytical and deterministic.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

from lsa import invariants
from lsa.canonical import digest
from lsa.gradient_policy import (
    ExplicitStateEdges,
    FullStateEdges,
    GradientPolicy,
)
from lsa.instances import (
    ArchitectureInstance,
    CarrySpec,
    Cell,
    InstanceExtraction,
    ModuleSpec,
    Provenance,
    ProvenanceStatus,
    ResidualSpec,
    SupervisionPoint,
)
from lsa.normalization import NormPlacement, NormSpec
from lsa.partition_lattice import (
    assert_type_safe_ties,
    canonical_partition,
    refines,
    tied_pair_distance,
    unique_block_count,
)
from lsa.schedule import ExplicitGradient, FullGradient, VisitSymbol, parse_word
from lsa.topology import canonical_module_word, minimal_period, schedule_descriptors

HUGINN_COMMIT = "bb6621b65e90b6a4b9b29ef88dc83866d450470c"
HUGINN_REPO = f"https://huggingface.co/tomg-group-umd/huginn-0125/tree/{HUGINN_COMMIT}"

HUGINN_SOURCE_SHA256 = {
    "config.json": "e9fe79df06a783ca33a76038c59a715b6a62f15c4a5b17b9681e697fea46c79c",
    "raven_config_minimal.py": "98d6bf35eeef7314adbc471e82e44131c511b0de9eb76ef101720ea05d2de363",
    "raven_modeling_minimal.py": "10dfdb4a7eba2e631a62ca611fbd175cbea76f54f4315ca23b02818e6388ec2b",
}

# Verified Huginn-0125 dimensions from config.json @ bb6621b6
HUGINN_DIMS = {
    "n_embd": 5280,
    "n_heads": 55,
    "num_key_value_heads": 55,
    "head_dim": 96,
    "intermediate_size": 17920,
    "vocab_size": 65536,
    "block_size": 4096,
    "n_layers_in_prelude": 2,
    "n_layers_in_recurrent_block": 4,
    "n_layers_in_coda": 2,
    "mean_recurrence": 32,
    "mean_backprop_depth": 8,
    "rope_base": 50000,
    "norm_eps": 1e-6,
    "qk_bias": True,
    "tie_embeddings": True,
    "safetensors_total_elements": 3_911_400_096,
}


def huginn_parameter_breakdown() -> dict[str, int]:
    """Exact tensor-by-tensor parameter accounting for Huginn-0125."""
    e = HUGINN_DIMS["n_embd"]
    i = HUGINN_DIMS["intermediate_size"]
    v = HUGINN_DIMS["vocab_size"]
    dh = HUGINN_DIMS["head_dim"]
    seq = HUGINN_DIMS["block_size"]

    block_norms = 4 * e  # norm_1, norm_2, norm_3, norm_4
    block_attn = 3 * e * e + 2 * e + e * e  # Wqkv (no bias) + qk_bias (2*1*H*Dh) + proj
    block_mlp = e * (2 * i) + i * e  # fused SwiGLU fc + proj
    sandwich_block = block_norms + block_attn + block_mlp

    wte = v * e
    prelude = 2 * sandwich_block
    adapter = (2 * e) * e  # Linear(2*n_embd -> n_embd, bias=False)
    core_block = 4 * sandwich_block
    coda = 2 * sandwich_block
    ln_f = e  # reused twice: core->coda and coda->lm_head
    unique_tied = wte + prelude + adapter + core_block + coda + ln_f

    lm_head_stored_copy = v * e
    freqs_cis_buffer = seq * dh  # [1, 4096, 1, 48, 2] persistent buffer in safetensors
    reconstructed_safetensors = unique_tied + lm_head_stored_copy + freqs_cis_buffer

    return {
        "sandwich_block_norms": block_norms,
        "sandwich_block_attn": block_attn,
        "sandwich_block_mlp": block_mlp,
        "sandwich_block_total": sandwich_block,
        "wte": wte,
        "prelude_2blocks": prelude,
        "adapter": adapter,
        "core_4blocks": core_block,
        "coda_2blocks": coda,
        "ln_f_shared_twice": ln_f,
        "unique_parameters_tied": unique_tied,
        "lm_head_stored_copy": lm_head_stored_copy,
        "freqs_cis_persistent_buffer": freqs_cis_buffer,
        "reconstructed_safetensors_elements": reconstructed_safetensors,
        "safetensors_exact_residual": HUGINN_DIMS["safetensors_total_elements"] - reconstructed_safetensors,
    }


def huginn_block_flops_per_token(seq_len: int = 4096) -> int:
    """Forward FLOPs per token for one Huginn SandwichBlock (dense matmuls + attention)."""
    e = HUGINN_DIMS["n_embd"]
    i = HUGINN_DIMS["intermediate_size"]
    linear_flops = 2 * (4 * e * e + 3 * e * i)
    attention_flops = 4 * seq_len * e
    return linear_flops + attention_flops


def huginn_extraction() -> InstanceExtraction:
    """Source-verified LSA 8-cell extraction row matching ``lsa/instances.py``."""
    model_sha = HUGINN_SOURCE_SHA256["raven_modeling_minimal.py"]
    cfg_sha = HUGINN_SOURCE_SHA256["raven_config_minimal.py"]

    def _v(value: Any, locator: str, sha: str = model_sha, note: str = "") -> Cell:
        return Cell(
            value=value,
            provenance=Provenance(
                status=ProvenanceStatus.VERIFIED,
                source=HUGINN_REPO,
                locator=locator,
                sha256=sha,
                note=note,
            ),
        )

    return InstanceExtraction(
        name="Huginn-0125 (tomg-group-umd/huginn-0125)",
        cells={
            "S": _v(
                "{e, s, h, kv}",
                "raven_modeling_minimal.py:148-159,666-700,736-779",
                note="e=prelude anchor, s=recurrent latent, h=coda stream, kv=indexed cache bank KV_{stage,r,i}",
            ),
            "Phi": _v(
                "2 prelude + 4 tied core + 2 coda SandwichBlocks (J=2 each, 4 RMSNorms/block), "
                "1 linear concat adapter (2E->E), 1 shared ln_f (used twice), tied wte/lm_head",
                "raven_modeling_minimal.py:512-576; raven_config_minimal.py:14-41",
            ),
            "w": _v(
                "P0.P1.(A.R0.R1.R2.R3)^r.N_mid.C0.C1.N_out (r ~ Poisson-LogNormal(mean=32) in train; elastic r in eval)",
                "raven_modeling_minimal.py:677-700,749-780,782-800",
            ),
            "input": _v(
                "e = P1(P0(sqrt(E)*wte(x))); s_0 ~ trunc_normal(0, sqrt(2/(5E)))*sqrt(E) (or carried s_{t-1} under continuous_compute); "
                "e concatenated into adapter([s, e]) at every recurrent visit",
                "raven_modeling_minimal.py:665-680,736,774,802-811",
            ),
            "g": _v(
                "non-contiguous: {P0, P1} live via non-detached e fanout + last k=min(8, r) core cycles (A,R0..R3) + N_mid,C0,C1,N_out; "
                "first n=max(r-8, 0) core cycles under torch.no_grad() (s-edges cut, e-edges live)",
                "raven_modeling_minimal.py:677-680,744-760,774,784-800; raven_config_minimal.py:36",
            ),
            "sigma": _v(
                "final N_out(C1(C0(N_mid(s_r)))) -> lm_head token CE (no intermediate deep supervision)",
                "raven_modeling_minimal.py:695-710",
            ),
            "pi": _v(
                "default: kv carried across tokens per (stage,r,i) slot, s re-sampled from noise; "
                "continuous_compute=True: s carried and detached (latent_states = x.clone().detach()) across tokens",
                "raven_modeling_minimal.py:148-274,692,1179-1204",
            ),
            "rho": _v(
                "SandwichBlock: norm_2(attn(norm_1(x)) + x), norm_4(mlp(norm_3(x)) + x) "
                "(unit alpha=1, beta=1 with Post-RMSNorm ellipsoid projection; Takase out_proj init std/sqrt(2*132))",
                "raven_modeling_minimal.py:26-34,94-112,512-537; raven_config_minimal.py:24-30,83-91",
                sha=cfg_sha,
            ),
        },
    )


def build_huginn_instance(
    *,
    r: int = 32,
    backprop_depth: int = 8,
    seq_len: int = 4096,
    continuous_compute: bool = False,
) -> ArchitectureInstance:
    """Construct an executable ``lsa.instances.ArchitectureInstance`` for Huginn-0125."""
    if r <= 0:
        raise ValueError("recurrence r must be positive")
    if backprop_depth < 0:
        raise ValueError("backprop_depth must be non-negative")

    counts = huginn_parameter_breakdown()
    block_p = counts["sandwich_block_total"]
    adapter_p = counts["adapter"]
    ln_f_p = counts["ln_f_shared_twice"]
    block_flops = huginn_block_flops_per_token(seq_len)

    p0 = VisitSymbol("P0", "P0", frozenset({"e", "kv"}), "e")
    p1 = VisitSymbol("P1", "P1", frozenset({"e", "kv"}), "e")
    a = VisitSymbol("A", "A", frozenset({"s", "e"}), "s")
    r0 = VisitSymbol("R0", "R0", frozenset({"s", "kv"}), "s")
    r1 = VisitSymbol("R1", "R1", frozenset({"s", "kv"}), "s")
    r2 = VisitSymbol("R2", "R2", frozenset({"s", "kv"}), "s")
    r3 = VisitSymbol("R3", "R3", frozenset({"s", "kv"}), "s")
    n_mid = VisitSymbol("N_mid", "ln_f", frozenset({"s"}), "h")
    c0 = VisitSymbol("C0", "C0", frozenset({"h", "kv"}), "h")
    c1 = VisitSymbol("C1", "C1", frozenset({"h", "kv"}), "h")
    n_out = VisitSymbol("N_out", "ln_f", frozenset({"h"}), "h")

    symbols = {s.name: s for s in (p0, p1, a, r0, r1, r2, r3, n_mid, c0, c1, n_out)}
    word = parse_word(f"P0.P1.(A.R0.R1.R2.R3)^{r}.N_mid.C0.C1.N_out", symbols)
    expanded = word.expand()
    total_visits = len(expanded)

    k_live = min(backprop_depth, r)
    n_nograd = r - k_live
    live_start = 2 + 5 * n_nograd

    grad_positions = frozenset({0, 1} | set(range(live_start, total_visits)))
    # Sequential backbone edges live: 0 (P0->P1) and live_start..(total_visits-2).
    # Note: e also fans out live from P1 (pos 1) directly into A visits in the live tail.
    live_state_edges = frozenset({0} | set(range(live_start, total_visits - 1)))

    res_unit = ResidualSpec(alpha=1.0, beta=1.0)
    res_proj = ResidualSpec(alpha=1.0, beta=0.0)
    modules = {
        "P0": ModuleSpec("P0", 2, block_p, block_flops, res_unit),
        "P1": ModuleSpec("P1", 2, block_p, block_flops, res_unit),
        "A": ModuleSpec("A", 0, adapter_p, 2 * adapter_p, res_proj),
        "R0": ModuleSpec("R0", 2, block_p, block_flops, res_unit),
        "R1": ModuleSpec("R1", 2, block_p, block_flops, res_unit),
        "R2": ModuleSpec("R2", 2, block_p, block_flops, res_unit),
        "R3": ModuleSpec("R3", 2, block_p, block_flops, res_unit),
        "C0": ModuleSpec("C0", 2, block_p, block_flops, res_unit),
        "C1": ModuleSpec("C1", 2, block_p, block_flops, res_unit),
        "ln_f": ModuleSpec("ln_f", 0, ln_f_p, 4 * HUGINN_DIMS["n_embd"], res_proj),
    }

    gmask = ExplicitGradient(
        grad_positions,
        name=f"huginn-prelude-plus-last-{k_live}-core-plus-coda",
    )
    gpolicy = GradientPolicy(
        parameter_visits=gmask,
        retained_state_edges=ExplicitStateEdges(
            live_state_edges,
            name=f"huginn-split-e-live-s-last-{k_live}",
        ),
        detach_carry_between_segments=True,
    )
    carry = CarrySpec(
        persistent_registers=frozenset({"kv", "s"} if continuous_compute else {"kv"}),
        detached_registers=frozenset({"s"} if continuous_compute else set()),
    )

    return ArchitectureInstance(
        name=f"Huginn-0125(r={r},k={k_live})",
        states=frozenset({"e", "s", "h", "kv"}),
        modules=modules,
        word=word,
        gradient_mask=gmask,
        supervision=(SupervisionPoint(total_visits - 1, "lm_head_ce"),),
        gradient_policy=gpolicy,
        carry=carry,
        metadata={
            "commit": HUGINN_COMMIT,
            "norm_spec": asdict(NormSpec(NormPlacement.SANDWICH, applications=4, affine=True)),
            "kv_slots": 2 + 4 * r + 2,
            "continuous_compute": continuous_compute,
            "e_fanout_live_taps": k_live,
        },
    )


def build_aleph_1b_instance(r: int = 2) -> ArchitectureInstance:
    """Comparative LSA instance for Aleph-A-1B (DataGoblin: 14 blocks, R=2, full grad)."""
    # 1 prelude (B0), 10 shared core (B1..B10) x R, 3 coda (B11..B13), full BPTT.
    # Width 2048, GQA 16:4, shell ff=8192, core ff=8960, SmolLM2 vocab 49,152 -> 999,352,320 unique.
    e, q_h, kv_h = 2048, 16, 4
    dh = e // q_h
    attn_p = e * e + 2 * e * (kv_h * dh) + e * e  # Q,K,V,O
    shell_p = attn_p + 3 * e * 8192 + 2 * e
    core_p = attn_p + 3 * e * 8960 + 2 * e

    syms: dict[str, VisitSymbol] = {}
    modules: dict[str, ModuleSpec] = {}
    res_unit = ResidualSpec(alpha=1.0, beta=1.0)
    for idx in range(14):
        name = f"B{idx}"
        syms[name] = VisitSymbol(name, name, frozenset({"stream", "kv"}), "stream")
        p_cnt = core_p if 1 <= idx <= 10 else shell_p
        ff = 8960 if 1 <= idx <= 10 else 8192
        flops = 2 * (attn_p + 3 * e * ff) + 4 * 2048 * e
        modules[name] = ModuleSpec(name, 2, p_cnt, flops, res_unit)

    core_str = ".".join(f"B{i}" for i in range(1, 11))
    word = parse_word(f"B0.({core_str})^{r}.B11.B12.B13", syms)
    total = len(word.expand())
    gmask = FullGradient()
    gpolicy = GradientPolicy(gmask, FullStateEdges(), detach_carry_between_segments=False)
    return ArchitectureInstance(
        name=f"Aleph-A-1B(R={r})",
        states=frozenset({"stream", "kv"}),
        modules=modules,
        word=word,
        gradient_mask=gmask,
        supervision=(SupervisionPoint(total - 1, "lm_head_ce"),),
        gradient_policy=gpolicy,
        carry=CarrySpec(persistent_registers=frozenset({"kv"})),
        metadata={"norm_spec": asdict(NormSpec(NormPlacement.PRE, applications=2, affine=True))},
    )


def build_basil_1b_instance(r: int = 4) -> ArchitectureInstance:
    """Comparative LSA instance for Basil-1B (Rhine AI: 14 blocks, 2+5xR+7, block diffusion B=32)."""
    # 2 prelude (B0..B1), 5 core (B2..B6) x R (R=1..4 in train, 4 in eval), 7 coda (B7..B13).
    # Total unique ~1,000,251,648 (incl. 65536*2048 embed); approx block size ~61.85M each.
    approx_block_p = 61_850_000
    e = 2048
    approx_block_flops = 2 * approx_block_p + 4 * 4096 * e

    syms: dict[str, VisitSymbol] = {}
    modules: dict[str, ModuleSpec] = {}
    res_unit = ResidualSpec(alpha=1.0, beta=1.0)
    for idx in range(14):
        name = f"B{idx}"
        reads = frozenset({"block_state", "e_prelude", "kv_committed", "loophole"}) if 2 <= idx <= 6 else frozenset({"block_state", "kv_committed"})
        syms[name] = VisitSymbol(name, name, reads, "block_state")
        modules[name] = ModuleSpec(name, 2, approx_block_p, approx_block_flops, res_unit)

    core_str = ".".join(f"B{i}" for i in range(2, 7))
    word = parse_word(f"B0.B1.({core_str})^{r}.B7.B8.B9.B10.B11.B12.B13", syms)
    total = len(word.expand())
    gmask = FullGradient()
    gpolicy = GradientPolicy(gmask, FullStateEdges(), detach_carry_between_segments=True)
    return ArchitectureInstance(
        name=f"Basil-1B(R={r})",
        states=frozenset({"block_state", "e_prelude", "kv_committed", "loophole"}),
        modules=modules,
        word=word,
        gradient_mask=gmask,
        supervision=(SupervisionPoint(total - 1, "uniform_block_diffusion_ce"),),
        gradient_policy=gpolicy,
        carry=CarrySpec(
            persistent_registers=frozenset({"kv_committed", "loophole"}),
            detached_registers=frozenset({"kv_committed"}),
        ),
        metadata={"block_size": 32, "loop_range_train": [1, 2, 3, 4], "loop_eval": r},
    )


def compute_analysis_payload() -> dict[str, Any]:
    """Compute the full deterministic LSA audit payload."""
    ext = huginn_extraction()
    params = huginn_parameter_breakdown()
    wte_p = params["wte"]
    lm_head_flops = 2 * wte_p

    sweep: list[dict[str, Any]] = []
    for r in (1, 4, 8, 16, 32, 64):
        inst = build_huginn_instance(r=r, backprop_depth=8)
        gr = invariants.gradient_rounds(inst)
        b_decor = invariants.stability_functional(inst, {m: 1.0 for m in inst.modules})
        b_lsa01 = invariants.stability_functional(
            inst,
            {
                m: (
                    2.440651
                    if m in {"R0", "R1", "R2", "R3"} and gr[m] >= 8
                    else (float(gr[m]) ** 0.422909 if gr[m] > 0 else 0.0)
                )
                for m in inst.modules
            },
        )
        b_max = invariants.stability_functional(inst, {m: float(gr[m]) for m in inst.modules})

        # Takase init attenuation: out_proj_std / std = 1 / sqrt(2 * 132) -> ratio^2 = 1/264
        init_scale_sq = 1.0 / (2.0 * 132.0)

        sweep.append(
            {
                "r": r,
                "k_live": min(8, r),
                "executed_sandwich_blocks": 2 + 4 * r + 2,
                "expanded_visits_incl_adapter_lnf": len(invariants.visits(inst)),
                "gradient_visible_visits_incl_adapter_lnf": len(invariants.gradient_visible_visits(inst)),
                "M_residual_sublayers": invariants.residual_visit_count(inst),
                "M_g_grad_residual_sublayers": invariants.gradient_residual_visit_count(inst),
                "kv_slots_per_loop": 2 + 4 * r + 2,
                "P_unique_tied": invariants.parameter_count(inst) + wte_p,
                "P_applied_total": invariants.applied_parameter_count(inst) + wte_p,
                "P_grad_applied_total": invariants.gradient_applied_parameter_count(inst) + wte_p,
                "fwd_gflops_per_token_S4096": round((invariants.flops_per_token(inst) + lm_head_flops) / 1e9, 2),
                "B_decorrelated": round(b_decor, 3),
                "B_lsa_v0_1_kappa": round(b_lsa01, 3),
                "B_max_aligned": round(b_max, 3),
                "B_decorrelated_takase_init": round(b_decor * init_scale_sq, 4),
            }
        )

    # Partition lattice analysis on Huginn's full visit word at r=4 (compact witness) and r=32
    inst32 = build_huginn_instance(r=32, backprop_depth=8)
    visit_modules_32 = [v.symbol.module for v in invariants.visits(inst32)]
    visit_types_32 = [
        "adapter" if m == "A" else ("rmsnorm" if m == "ln_f" else "sandwich_block")
        for m in visit_modules_32
    ]
    huginn_part_32 = assert_type_safe_ties(visit_types_32, visit_modules_32)
    untied_part_32 = tuple(range(len(visit_modules_32)))
    # Compare with decoupled ln_f (N_mid != N_out)
    decoupled_lnf_modules = list(visit_modules_32)
    decoupled_lnf_modules[-1] = "ln_f_out"
    decoupled_part_32 = assert_type_safe_ties(visit_types_32, decoupled_lnf_modules)

    # Schedule descriptors across the three architectures (transformer blocks only)
    block_words = {
        "huginn_0125_r32_blocks": [0, 1] + [2, 3, 4, 5] * 32 + [6, 7],
        "huginn_0125_r32_with_adapter": [0, 1] + [2, 3, 4, 5, 6] * 32 + [7, 8],
        "basil_1b_R4_blocks": [0, 1] + [2, 3, 4, 5, 6] * 4 + [7, 8, 9, 10, 11, 12, 13],
        "aleph_a_1b_R2_blocks": [0] + list(range(1, 11)) * 2 + [11, 12, 13],
    }
    descriptors: dict[str, Any] = {}
    for label, raw_word in block_words.items():
        cw = canonical_module_word(raw_word)
        d = schedule_descriptors(cw)
        descriptors[label] = {
            "length": len(cw),
            "physical_modules": unique_block_count(cw),
            "minimal_period": minimal_period(cw),
            **{k: round(v, 6) for k, v in asdict(d).items()},
        }

    aleph = build_aleph_1b_instance(r=2)
    basil = build_basil_1b_instance(r=4)
    comparative_invariants = {
        "aleph_a_1b_R2": {
            "M": invariants.residual_visit_count(aleph),
            "M_g": invariants.gradient_residual_visit_count(aleph),
            "unique_blocks": 14,
            "executed_blocks": 24,
            "B_decorrelated": invariants.stability_functional(aleph, {m: 1.0 for m in aleph.modules}),
        },
        "basil_1b_R4": {
            "M": invariants.residual_visit_count(basil),
            "M_g": invariants.gradient_residual_visit_count(basil),
            "unique_blocks": 14,
            "executed_blocks": 29,
            "B_decorrelated": invariants.stability_functional(basil, {m: 1.0 for m in basil.modules}),
        },
        "huginn_0125_r32_k8": {
            "M": invariants.residual_visit_count(inst32),
            "M_g": invariants.gradient_residual_visit_count(inst32),
            "unique_blocks": 8,
            "executed_blocks": 132,
            "B_decorrelated": invariants.stability_functional(inst32, {m: 1.0 for m in inst32.modules}),
        },
    }

    payload: dict[str, Any] = {
        "schema": "lsa.huginn_0125_analysis.v1",
        "model": "tomg-group-umd/huginn-0125",
        "commit": HUGINN_COMMIT,
        "source_sha256": HUGINN_SOURCE_SHA256,
        "extraction_complete": ext.complete,
        "extraction": {
            k: {
                "value": c.value,
                "status": c.provenance.status.value,
                "source": c.provenance.source,
                "locator": c.provenance.locator,
                "sha256": c.provenance.sha256,
                "note": c.provenance.note,
            }
            for k, c in ext.cells.items()
        },
        "parameter_breakdown": params,
        "recurrence_sweep": sweep,
        "partition_lattice_r32": {
            "total_visits": len(huginn_part_32),
            "unique_modules_tied_ln_f": unique_block_count(huginn_part_32),
            "unique_modules_decoupled_ln_f": unique_block_count(decoupled_part_32),
            "decoupled_ln_f_refines_huginn": refines(decoupled_part_32, huginn_part_32),
            "untied_refines_huginn": refines(untied_part_32, huginn_part_32),
            "tied_pair_distance_vs_untied": tied_pair_distance(untied_part_32, huginn_part_32),
            "tied_pair_distance_ln_f_tie": tied_pair_distance(decoupled_part_32, huginn_part_32),
        },
        "schedule_descriptors": descriptors,
        "comparative_invariants": comparative_invariants,
    }
    payload["payload_digest_sha256"] = digest(payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/benchmarks/huginn_0125_lsa_extraction_20261217.json"),
        help="Destination JSON path",
    )
    args = parser.parse_args()
    payload = compute_analysis_payload()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.out} (digest={payload['payload_digest_sha256']})")


if __name__ == "__main__":
    main()
