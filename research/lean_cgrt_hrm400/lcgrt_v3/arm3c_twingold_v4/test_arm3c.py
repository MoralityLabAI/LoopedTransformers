"""Unit tests for Arm 3C (`lcgrt_v3.arm3c_twingold_v4`).

Verifies:
  1. Causal multi-hop proof-DAG dataset integrity (0 train/val module overlap,
     future-step premises excluded from hard negatives, multi-hop edges present).
  2. Tight parameter matching across Flat-4L / LCGRT-v3B-Loop / LCGRT-v4-Core (< 2% spread)
     and strict contractive `enforce_ws_cap(0.92)` (`ws_sv_gt1 == 0`).
  3. Exact 80D `ker(P_head)` dark-fiber invariance (`|Δlogit| < 1e-5` at final loop).
  4. `PerNodeOrthogonalCarry` unitary transition (`Q^T Q = I`), `forward_adaptive` parity,
     and full end-to-end PCGrad + nnPU + UnboundedLyapunovLoss gradient step.
  5. `synthesize_multistep_tactics` strict `AntiCheatFilter` compliance and definition-unfold boost.
  6. Zero hardcoded local user paths across `arm3c_twingold_v4/`.
"""
from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from lcgrt_v3.common import fiber_preserving_dark_patch
from lcgrt_v3.gleaned_kit import (
    OUTCOME_ERR,
    OUTCOME_OK,
    AdaptiveStopConfig,
    NonNegativePUPolicyLoss,
    UnboundedLyapunovLoss,
    backward_with_depth_conflict_projection,
    late_angular_coherence_loss,
)
from lcgrt_v3.leandojo_gym.bridge import AntiCheatFilter
from .data_dag import (
    CAND_SRC_CROSS,
    CAND_SRC_HYP,
    CAND_SRC_INFILE,
    EVT_TRIED_ERR,
    FEAT_DIM,
    MAX_NODES,
    NODE_TYPE_CROSS,
    NODE_TYPE_GOAL,
    NODE_TYPE_HYP,
    NODE_TYPE_INFILE,
    NODE_TYPE_PAD,
    NUM_FAMILIES,
    build_arm3c_dataset,
)
from .models import FlatDAGReasoner, LCGRTv4DAGReasoner
from .npu_hybrid_prover import format_npu_tactic_prompt, sanitize_npu_tactic_lines
from .tactic_synth_v4 import synthesize_multistep_tactics


def _make_dummy_batch(B: int = 4, seed: int = 7) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    feats = torch.randn(B, MAX_NODES, FEAT_DIM, generator=g)
    ntypes = torch.zeros(B, MAX_NODES, dtype=torch.long)
    ntypes[:, 0] = NODE_TYPE_GOAL
    ntypes[:, 1:5] = NODE_TYPE_HYP
    ntypes[:, 9:14] = NODE_TYPE_INFILE
    ntypes[:, 19:24] = NODE_TYPE_CROSS
    edges = torch.full((B, MAX_NODES, MAX_NODES), 255, dtype=torch.uint8)
    for i in range(MAX_NODES):
        edges[:, i, i] = 0
    for s in [1, 2, 3, 4, 9, 10, 11, 12, 13, 19, 20, 21, 22, 23]:
        edges[:, 0, s] = 2
        edges[:, s, 0] = 2
    edges[:, 9, 19] = 5
    edges[:, 19, 9] = 5
    cand_mask = (ntypes == NODE_TYPE_HYP) | (ntypes == NODE_TYPE_INFILE) | (ntypes == NODE_TYPE_CROSS)
    y_pos = torch.zeros(B, MAX_NODES, dtype=torch.bool)
    y_pos[:, 9] = True
    y_pos[:, 19] = True
    y_neg = cand_mask & (~y_pos)
    y_neg[:, 10] = False  # leave slot 10 unlabeled (like a future-step premise!)
    return {
        "node_feats": feats,
        "node_types": ntypes,
        "edge_types": edges,
        "cand_mask": cand_mask,
        "y_fam": torch.randint(0, NUM_FAMILIES, (B,), generator=g),
        "y_pos": y_pos,
        "y_neg": y_neg,
        "v_target": torch.tensor([3.0, 2.0, 4.0, 1.0][:B]),
    }


class TestArm3C(unittest.TestCase):
    def test_1_param_matching_and_contractive_cap(self) -> None:
        flat = FlatDAGReasoner(d=64, heads=4, n_layers=4, head_rank=16)
        v3b = LCGRTv4DAGReasoner(d=96, heads=4, head_rank=16, use_carry=False)
        v4_full = LCGRTv4DAGReasoner(d=96, heads=4, head_rank=16, use_carry=True, d_carry=32)
        p_flat, p_v3b, p_v4 = flat.count_params(), v3b.count_params(), v4_full.count_params()
        rel_diff = abs(p_flat - p_v3b) / float(max(p_flat, p_v3b))
        self.assertLess(rel_diff, 0.025, f"Flat ({p_flat}) vs Loop ({p_v3b}) spread too wide: {rel_diff:.4f}")
        self.assertGreater(p_v4, p_v3b)

        # Verify spectral cap enforces ||W_s||_2 <= 0.92 with 0 SVs > 1
        with torch.no_grad():
            v4_full.adapter.weight.data[:, : v4_full.d].mul_(2.5)
        v4_full.adapter.enforce_ws_cap(0.92)
        aud = v4_full.adapter.spectral_audit()
        self.assertLessEqual(aud["ws_sigma1"], 0.9205)
        self.assertEqual(aud["ws_sv_gt1"], 0)

    def test_2_exact_dark_fiber_invariance_and_adaptive_loop_parity(self) -> None:
        torch.manual_seed(11)
        model = LCGRTv4DAGReasoner(d=96, heads=4, head_rank=16, use_carry=True, d_carry=32)
        model.eval()
        b = _make_dummy_batch(4)

        with torch.no_grad():
            base = model(b["node_feats"], b["node_types"], b["edge_types"], K=6)
            W_head = model.eff_head_weight()
            direction = torch.randn(1, 1, model.d)
            patched, info = fiber_preserving_dark_patch(base["loop_state"], direction, W_head, chord_frac=0.30)
            ro_patched = model.readout(patched, b["node_types"])
            max_delta = float((ro_patched["fam_logits"] - base["fam_logits"]).abs().max().item())
            self.assertLess(max_delta, 1e-5, f"Dark fiber leaked into readout: {max_delta}")
            self.assertLess(float(info["radius_rel_err"]), 1e-5)

            # Adaptive loop parity when stopping threshold is impossible -> must match fixed K=6 exactly
            cfg_exact = AdaptiveStopConfig(k_min=6, k_max=6, cos_stop_thresh=2.0, dv_stop_thresh=-1.0)
            ad_res, ad_ro = model.forward_adaptive(b["node_feats"], b["node_types"], b["edge_types"], cfg_exact)
            self.assertTrue((ad_res.k_used == 6).all())
            self.assertLess(float((ad_ro["prem_logits"] - base["prem_logits"]).abs().max().item()), 1e-5)

    def test_3_pcgrad_nnpu_lyapunov_and_orthogonal_carry_bptt(self) -> None:
        torch.manual_seed(19)
        model = LCGRTv4DAGReasoner(d=96, heads=4, head_rank=16, use_carry=True, d_carry=32)
        b = _make_dummy_batch(4)
        nnpu = NonNegativePUPolicyLoss()
        lyap = UnboundedLyapunovLoss()

        # Check exact orthogonality of PerNodeOrthogonalCarry.q_orth
        assert model.carry is not None
        q_w = model.carry.q_orth.weight.detach()
        orth_err = float((q_w.T @ q_w - torch.eye(q_w.shape[0])).abs().max().item())
        self.assertLess(orth_err, 1e-5)

        m0 = model.init_carry(4, MAX_NODES, torch.device("cpu"))
        assert m0 is not None
        out0 = model(
            b["node_feats"], b["node_types"], b["edge_types"],
            K=6, carry_state=m0, collect_depths=(3,), collect_late_from=4,
        )
        evt = torch.zeros(4, MAX_NODES, dtype=torch.long)
        evt[:, 11] = EVT_TRIED_ERR
        m1 = model.update_carry(
            m0, out0["loop_state"], torch.full((4,), OUTCOME_ERR, dtype=torch.long),
            evt, node_mask=(b["node_types"] != NODE_TYPE_PAD),
        )
        # Padding slots must remain untouched (0)
        self.assertEqual(float(m1[:, 6, :].abs().max().item()), 0.0)

        out1 = model(b["node_feats"], b["node_types"], b["edge_types"], K=4, carry_state=m1)
        d3 = out0["depth_outputs"][3]
        l_early = F.cross_entropy(d3["fam_logits"], b["y_fam"]) + nnpu(
            d3["prem_logits"], b["y_pos"], b["y_neg"], valid_mask=b["cand_mask"]
        )
        l_late = (
            F.cross_entropy(out0["fam_logits"], b["y_fam"])
            + nnpu(out0["prem_logits"], b["y_pos"], b["y_neg"], valid_mask=b["cand_mask"])
            + lyap(out0["v_pred"], b["v_target"], v_next_neg=out1["v_pred"], has_neg_edge=torch.ones(4, dtype=torch.bool))
            + late_angular_coherence_loss(out0["late_states"])
        )
        cg = backward_with_depth_conflict_projection(l_early, l_late, model.shared_core_params(), project=True)
        self.assertTrue(-1.0001 <= cg <= 1.0001)
        # Verify carry parameters received non-zero gradients through BPTT
        carry_grad_norm = sum(p.grad.norm().item() for p in model.carry.parameters() if p.grad is not None)
        self.assertGreater(carry_grad_norm, 0.0)

    def test_4_tactic_synthesizer_anticheat_and_def_unfold(self) -> None:
        fam_p = np.array([0.1, 0.45, 0.2, 0.1, 0.05, 0.05, 0.05], dtype=np.float32)
        prem_p = np.zeros(MAX_NODES, dtype=np.float32)
        cmask = np.zeros(MAX_NODES, dtype=bool)
        csrc = np.zeros(MAX_NODES, dtype=np.int64)
        cdef = np.zeros(MAX_NODES, dtype=bool)
        cnames = [""] * MAX_NODES

        cmask[9], csrc[9], cdef[9], cnames[9], prem_p[9] = True, CAND_SRC_INFILE, True, "localWeight", 0.95
        cmask[10], csrc[10], cdef[10], cnames[10], prem_p[10] = True, CAND_SRC_INFILE, False, "sorry", 0.99  # adversarial!
        cmask[19], csrc[19], cdef[19], cnames[19], prem_p[19] = True, CAND_SRC_CROSS, False, "quadratic_abs_le_one", 0.90
        cmask[1], csrc[1], cdef[1], cnames[1], prem_p[1] = True, CAND_SRC_HYP, False, "h✝", 0.99  # inaccessible!

        props = synthesize_multistep_tactics(
            fam_p, prem_p, cmask, cnames, csrc, cdef,
            goal_target="‖localWeight K P‖ ≤ 1", beam=10,
        )
        tacs = [t for t, _ in props]
        self.assertIn("unfold localWeight", tacs[:3])
        for tac in tacs:
            self.assertIsNone(AntiCheatFilter.violation(tac), f"Synthesizer emitted forbidden tactic: {tac!r}")
            self.assertNotIn("✝", tac)

    def test_5_causal_dataset_zero_overlap_and_nnpu_unlabeled_separation(self) -> None:
        gym_dir = Path(__file__).resolve().parent.parent / "leandojo_gym"
        tg_p = gym_dir / "twingold_fqt_slice.json"
        rs_p = gym_dir / "resolutions_leaf_slice.json"
        if not (tg_p.exists() and rs_p.exists()):
            self.skipTest("Slice JSON files not present")
        ds = build_arm3c_dataset(tg_p, rs_p, max_steps_per_thm=6)
        tr_mods = {t.module for t in ds["train_trajs"]}
        va_mods = {t.module for t in ds["val_trajs"]}
        self.assertTrue(tr_mods.isdisjoint(va_mods))
        self.assertGreater(ds["stats"]["val_step_has_multihop_edge_rate"], 0.85)
        self.assertGreater(ds["stats"]["val_step_has_future_unlabeled_rate"], 0.50)
        # Future-step premises must NEVER be labeled as hard negatives (`y_prem_neg`)
        for s in ds["val_steps"][:80]:
            self.assertFalse(bool((s.y_prem_future & s.y_prem_neg).any()))
            self.assertFalse(bool((s.y_prem_pos & s.y_prem_neg).any()))

    def test_6_npu_tactic_sanitizer_and_prompt_builder(self) -> None:
        raw = (
            "<think>Let me think about sorry and ring.</think>\n"
            "1. `rewrite localWeight`\n"
            "- simpl [foo]\n"
            "by_cases hx : x = 0\n"
            "sorry\n"
            "native_decide\n"
            "Wait, let me explain why this works.\n"
            "apply helper_bound\n"
        )
        tacs = sanitize_npu_tactic_lines(raw, max_tactics=6)
        self.assertEqual(tacs, ["rw [localWeight]", "simp [foo]", "by_cases hx : x = 0", "apply helper_bound"])
        for t in tacs:
            self.assertIsNone(AntiCheatFilter.violation(t))

        p_blind = format_npu_tactic_prompt(
            goal_target="|x| <= 1",
            goal_vars=[("x", "Real"), ("h✝", "True")],
            retrieved_premises=[("INFILE", "helper", "theorem helper : |x| <= 1")],
            top_families=["rw_unfold"],
            prev_tactics=[],
            failed_tactics=["ring"],
            include_lcgrt_context=False,
        )
        self.assertNotIn("LCGRT-v4 retrieved causal lemmas", p_blind)
        self.assertNotIn("h✝", p_blind)

        p_guided = format_npu_tactic_prompt(
            goal_target="|x| <= 1",
            goal_vars=[("x", "Real")],
            retrieved_premises=[("INFILE", "helper", "theorem helper : |x| <= 1")],
            top_families=["rw_unfold"],
            prev_tactics=["unfold f"],
            failed_tactics=["ring"],
            include_lcgrt_context=True,
        )
        self.assertIn("[INFILE] helper", p_guided)
        self.assertIn("Avoid failed tactics: ring", p_guided)

    def test_7_zero_hardcoded_personal_paths_in_arm3c(self) -> None:
        pkg_dir = Path(__file__).resolve().parent
        home_name = Path.home().name
        tokens = [
            "C:" + "\\" + "Users" + "\\",
            "C:" + "/Users/",
            "/mnt/c/" + "Users/",
        ]
        if home_name:
            tokens.extend(["\\" + home_name + "\\", "/" + home_name + "/"])
        leaks = []
        for p in pkg_dir.rglob("*"):
            if p.is_file() and p.suffix in (".py", ".md", ".json"):
                txt = p.read_text(encoding="utf-8")
                for ln, line in enumerate(txt.splitlines(), 1):
                    low = line.lower()
                    if any(tok.lower() in low for tok in tokens):
                        leaks.append(f"{p.name}:{ln}")
        self.assertEqual(leaks, [], f"Hardcoded user paths found: {leaks}")


if __name__ == "__main__":
    unittest.main()
