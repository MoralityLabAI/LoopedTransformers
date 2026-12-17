"""The independently registered native CPU matrix and pinned upstream sources."""

from __future__ import annotations

from copy import deepcopy


SOURCE_PINS = {
    "bpd_root": "25c31aa0dfc2f1a6525de11fea47d299bc221ecc",
    "bpd_native_root": "722613a80d80af0e80bb9f5ac1ce83eef111e4f7",
    "bpd_slm_root": "42ecc8e8dc3675a839167a588767f53fba1224ff",
    "looped_slm_root": "68eb6f1c2cca99809e83142f6802c429decb6d3a",
    "dg_root": "82b88c8592c69fa209b57ef4dac2040db127f278",
}

LT_ARMS = [
    "lt_loop_t_trained", "lt_native_bpd_clean", "lt_native_bpd_reconstructed",
    "lt_native_bpd_component_ablation", "lt_native_bpd_sham",
]
SLM_ARMS = [
    "trace_sft_direct_final", "final_only_sft", "final_only_bpd_reconstruction",
    "final_only_bpd_sham", "final_only_bpd_ablate",
]
DG_ARMS = ["baseline", "bpd_selective", "ordinary_svd", "random_subspace", "shuffled_mask"]

GROUPS = {
    "lt": [
        "lt_rmp_pointer_chase", "lt_rmp_gated_pointer_chase", "lt_rmp_reachability",
        "lt_rmp_sudoku4", "lt_aux_masked_pointer_chase", "lt_aux_modular_recurrence",
    ],
    "bpd": [
        "bpd_trm_sudoku4", "bpd_trm_arc_style", "bpd_trm_storyworld",
        "bpd_inkling_router", "bpd_loop_slm",
    ],
    "dg": ["dg_native_aleph"],
}

REGISTRY = {
    gym: {
        "group": "lt", "arms": LT_ARMS, "visit_rule": "depth",
        "visit_unit": "physical_shared_transformer_block",
        "required_sources": ["bpd_native_root"],
        "bpd_kind": "native learned bilinear parameter decomposition",
    }
    for gym in GROUPS["lt"]
}
REGISTRY.update({
    gym: {
        "group": "bpd", "arms": ["native", "state_reset"],
        "visit_rule": "twice_depth", "visit_unit": "physical_transformer_block",
        "required_sources": ["bpd_root"],
        "bpd_kind": "BPD repository task companion; sparse factors unfitted",
    }
    for gym in GROUPS["bpd"] if gym.startswith("bpd_trm_")
})
REGISTRY["bpd_inkling_router"] = {
    "group": "bpd", "arms": ["native", "state_reset"], "visit_rule": "depth",
    "visit_unit": "physical_writer", "required_sources": ["bpd_root"],
    "bpd_kind": "BPD repository recurrent routing control; sparse factors unfitted",
}
REGISTRY["bpd_loop_slm"] = {
    "group": "bpd", "arms": SLM_ARMS, "visit_rule": "depth",
    "visit_unit": "physical_transformer_block",
    "required_sources": ["bpd_slm_root", "looped_slm_root"],
    "bpd_kind": "native learned bilinear parameter decomposition",
}
REGISTRY["dg_native_aleph"] = {
    "group": "dg", "arms": DG_ARMS, "visit_rule": "aleph_schedule",
    "visit_unit": "shared_core_pass", "required_sources": ["dg_root"],
    "bpd_kind": "native BPD-infer utility-weighted loop-delta SVD estimator",
}


def registration_for(gym, *, eval_case_count):
    if gym not in REGISTRY:
        raise ValueError(f"unregistered gym {gym!r}")
    if type(eval_case_count) is not int or not 1 <= eval_case_count <= 128:
        raise ValueError("eval_case_count must be an integer within 1..128")
    spec = deepcopy(REGISTRY[gym])
    spec.update(gym=gym, eval_case_count=eval_case_count,
                intervention_axis="latent_recurrence_at_fixed_input",
                official_benchmark_eligible=False)
    return spec
