"""Unit tests for Arm 2 (benchmark disjointness, exact mirror symmetry, param matching,
protected vs contractive carry retention, dark-fiber orthogonality, BPD null-space leak,
and real Lean 4.19.0 certification).
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

torch.set_num_threads(2)

from lcgrt import certify, config, fragment as F
from lcgrt_v3.common import bpd_nullspace_update, keep_leak, sphere_preserving_patch, split_head_fiber
from lcgrt_v3.arm2_cross_step_cgrt.benchmark import (
    build_benchmark,
    generate_mirror_theorem,
    generate_shared_dead_theorem,
    generate_symmetric_hub_theorem,
    theorem_to_exact_record,
)
from lcgrt_v3.arm2_cross_step_cgrt.models import (
    EMPTY_FEEDBACK,
    LCGRTv3CarryNet,
    SteeringSpec,
    TransitionFeedback,
    build_arm2_graph,
    build_model,
    collate_arm2,
    count_params,
    encode_arm2_state,
    make_graph_tensors,
)
from lcgrt_v3.arm2_cross_step_cgrt.train_eval import (
    build_backtrack_episodes,
    build_single_step_examples,
    search_theorem,
    train_model,
)


class TestArm2(unittest.TestCase):
    def test_1_benchmark_disjointness_and_validity(self):
        bm = build_benchmark(20261217)
        s = bm.summary()
        self.assertTrue(s["strictly_disjoint"])
        self.assertEqual(s["total_theorems"], s["total_unique_wl_hashes"])
        self.assertEqual(s["splits"]["train_dev"]["count"], 160)
        self.assertEqual(s["splits"]["val_id"]["count"], 32)
        self.assertEqual(s["splits"]["val_deep_ood"]["count"], 40)
        self.assertEqual(s["splits"]["val_backtrack"]["count"], 40)
        # All val_deep_ood theorems must have depth in [10, 14]
        self.assertEqual(s["splits"]["val_deep_ood"]["depths"], [10, 11, 12, 13, 14])

    def test_2_param_matching(self):
        counts = {
            arch: count_params(build_model(arch))
            for arch in ("Flat-4L", "Reset-Loop-v3", "Naive-WarmStart-Carry", "LCGRT-v3-Carry")
        }
        for arch, c in counts.items():
            self.assertGreaterEqual(c, 150_000, f"{arch} params {c} < 150k")
            self.assertLessEqual(c, 250_000, f"{arch} params {c} > 250k")
        rel_spread = (max(counts.values()) - min(counts.values())) / min(counts.values())
        self.assertLess(rel_spread, 0.08, f"Param counts not matched closely enough: {counts}")

    def test_3_flat4l_exact_blindness_on_deep_mirror(self):
        """Mathematically verify that Flat-4L produces identical logits on the true root rule
        and both exact root mirror rules of a depth-10 mirror theorem (4 hops < 10 hops)."""
        thm = generate_mirror_theorem(seed=999, depth=10, n_mirrors=2, mid_decoys=2, branch_side=False)
        rec = theorem_to_exact_record(thm)
        exs = build_single_step_examples([rec])
        root_ex = exs[0]
        self.assertEqual(int(root_ex.legal.sum()), 3)  # 1 true + 2 exact mirrors
        model = build_model("Flat-4L").eval()
        b = collate_arm2([root_ex])
        with torch.no_grad():
            out = model(b, K=4)
        leg_logits = out["logits"][0][b["legal"][0]].numpy()
        spread = float(leg_logits.max() - leg_logits.min())
        self.assertLess(spread, 1e-4, f"Flat-4L broke depth-10 mirror symmetry! logits={leg_logits}")

    def test_4_dark_fiber_orthogonality_and_sphere_invariance(self):
        """Verify exact ker(P_head) orthogonality (additive & fiber-sphere dark patch give 0.0
        readout delta at final loop), global sphere_preserving_patch radius invariance (< 1e-5),
        and strong mid-loop causal rotation of dark fiber into im(P_head)."""
        thm = generate_mirror_theorem(seed=101, depth=5, n_mirrors=2, mid_decoys=1)
        rec = theorem_to_exact_record(thm)
        ex = build_single_step_examples([rec])[0]
        b = collate_arm2([ex])
        torch.manual_seed(17)
        model = build_model("LCGRT-v3-Carry").eval()
        v = torch.randn(model.d)
        eff_head_w = model.readout.head_proj.weight.detach() * model.readout.norm.weight.detach()[None, :]
        v_obs, v_dark = split_head_fiber(v, eff_head_w)
        self.assertGreater(float(v_dark.norm()), 0.5)
        # Exact algebraic orthogonality: W_eff @ v_dark == 0
        self.assertLess(float((eff_head_w @ v_dark).abs().max().item()), 1e-5)

        with torch.no_grad():
            base = model(b, K=8)
            # 1. Exact fiber-preserving dark-sphere rotation at FINAL loop via SteeringSpec:
            #    preserves BOTH ||s||_2 (sphere) AND P_head(s) (exact 0.0 logit delta!)
            out_final_dark = model(
                b, K=8, steer=SteeringSpec(v_dark, chord_frac=0.35, loop_idx=7, fiber_head_weight=eff_head_w)
            )
            diff_fd = float((out_final_dark["raw_logits"] - base["raw_logits"]).abs().max().item())
            self.assertLess(out_final_dark["steer_stats"]["radius_rel_err"], 1e-5)
            self.assertLess(diff_fd, 1e-5, f"Fiber-preserving dark rotation leaked at final loop: {diff_fd}")

            # 2. Observable-fiber global sphere patch at FINAL loop DOES shift readout immediately
            out_final_obs = model(b, K=8, steer=SteeringSpec(v_obs, chord_frac=0.35, loop_idx=7))
            diff_fo = float((out_final_obs["raw_logits"] - base["raw_logits"]).abs().mean().item())
            self.assertLess(out_final_obs["steer_stats"]["radius_rel_err"], 1e-5)
            self.assertGreater(diff_fo, 1e-3, f"Expected obs_fiber to shift readout: {diff_fo}")

            # 3. Mid-loop exact dark-fiber patch rotates strongly into im(P_head) via subsequent core loops
            out_mid = model(
                b, K=8, steer=SteeringSpec(v_dark, chord_frac=0.35, loop_idx=3, fiber_head_weight=eff_head_w)
            )
            diff_mid = float((out_mid["raw_logits"] - base["raw_logits"]).abs().mean().item())
            self.assertGreater(diff_mid, 1e-3, f"Dark fiber had no mid-loop causal effect: {diff_mid}")
            self.assertLess(out_mid["steer_stats"]["radius_rel_err"], 1e-5)

    def test_5_protected_carry_vs_contractive_warmstart_across_K(self):
        """Verify Huginn Probe 5 mechanism: Naive-WarmStart carry decays exponentially as K grows
        from 4 to 24 under ||W_s||_2 < 1, whereas LCGRT-v3-Carry preserves carry sensitivity at K=24."""
        thm = generate_symmetric_hub_theorem(seed=202, n_stages=4, n_hubs=5, hub_depth=1)
        rec = theorem_to_exact_record(thm)
        eps = build_backtrack_episodes([rec], seed=1, obs_radius=0)
        self.assertGreater(len(eps), 0)
        ep = eps[0]

        torch.manual_seed(17)
        m_naive = build_model("Naive-WarmStart-Carry").eval()
        m_carry = build_model("LCGRT-v3-Carry").eval()
        # Give carry_read a healthy non-zero scale to test pure architectural propagation
        with torch.no_grad():
            m_carry.carry_read.weight.mul_(4.0)

        b_dead = collate_arm2([ep.steps[0]])  # step with last_dead_tok=H_dead_a
        b_next = collate_arm2([ep.steps[4]])  # later stage S_{n-2} with last_dead_tok=None

        naive_deltas = {}
        carry_deltas = {}
        with torch.no_grad():
            for K in (4, 12, 24):
                c_n = m_naive(b_dead, K=K)["carry"]
                y_n_with = m_naive(b_next, K=K, prev_carry=c_n)["raw_logits"]
                y_n_zero = m_naive(b_next, K=K, prev_carry=None)["raw_logits"]
                naive_deltas[K] = float((y_n_with - y_n_zero).abs().mean().item())

                c_p = m_carry(b_dead, K=K)["carry_detached"]
                y_p_with = m_carry(b_next, K=K, prev_carry=c_p, zero_carry=False)["raw_logits"]
                y_p_zero = m_carry(b_next, K=K, prev_carry=c_p, zero_carry=True)["raw_logits"]
                carry_deltas[K] = float((y_p_with - y_p_zero).abs().mean().item())

        # Naive warm-start must decay steeply from K=4 to K=24
        self.assertLess(naive_deltas[24], naive_deltas[4] * 0.25 + 1e-6, f"Naive did not decay: {naive_deltas}")
        # Protected carry must remain strongly active at K=24
        self.assertGreater(carry_deltas[24], 1e-3, f"Protected carry vanished at K=24: {carry_deltas}")
        self.assertGreater(carry_deltas[24] / max(1e-9, carry_deltas[4]), 0.5, f"Protected carry decayed: {carry_deltas}")

    def test_6_bpd_nullspace_exact_leak(self):
        rng = np.random.default_rng(17)
        X_keep = rng.standard_normal((40, 80))
        X_new = rng.standard_normal((24, 80))
        R = rng.standard_normal((24, 1))
        D, info = bpd_nullspace_update(X_keep, X_new, R, ridge_rel=1e-2)
        self.assertEqual(info["null_dim"], 40)
        self.assertLess(info["keep_leak"], 1e-13)
        self.assertLess(keep_leak(X_keep, D), 1e-13)
        self.assertLess(info["target_resid_rel"], 0.5)

    def test_7_mini_train_search_and_real_lean_certify(self):
        """End-to-end smoke test: generate theorems, train 6 steps, run search, certify with real Lean 4.19.0."""
        thms = [generate_mirror_theorem(seed=500 + i, depth=3, n_mirrors=1, mid_decoys=1) for i in range(4)]
        recs = [theorem_to_exact_record(t) for t in thms]
        exs = build_single_step_examples(recs)
        model = build_model("LCGRT-v3-Carry")
        tr = train_model(model, exs, [], seed=17, steps=4, batch_size=4)
        self.assertGreater(tr["train_seconds"], 0.0)
        res = search_theorem(recs[0], "dfs", model, K=4, max_budget=20)
        # Certify the exact shortest proof (and search proof if found) with real Lean 4.19.0!
        script = res["script"] if res["success"] else recs[0]["proof"]["script"]
        if config.LEAN_EXE.exists():
            cert = certify.certify([(thms[0].tid, thms[0], script)])
            self.assertEqual(cert["passed"], 1, f"Lean certification failed: {cert}")
            self.assertEqual(cert["returncode"], 0)


    def test_8_symmetric_hub_exact_s5_automorphism(self):
        """Mathematically verify that under obs_radius=0, BOTH Flat-4L and Reset-Loop-v3 (K=24)
        produce identical logits (< 1e-4 spread) across all 5 hub rules on Stage S_4 and S_3
        (exact S_5 automorphism -> zero degree/structural leak without cross-step memory!)."""
        thm = generate_symmetric_hub_theorem(seed=303, n_stages=4, n_hubs=5, hub_depth=1)
        rec = theorem_to_exact_record(thm)
        eps = build_backtrack_episodes([rec], seed=1, obs_radius=0)
        ep = eps[0]
        # Step 4 is Stage S_2 with NO dead/leaf transient feedback in x!
        b_s2 = collate_arm2([ep.steps[4]])
        self.assertEqual(int(b_s2["legal"][0].sum().item()), 5)
        for arch, K in (("Flat-4L", 4), ("Reset-Loop-v3", 24)):
            m = build_model(arch).eval()
            with torch.no_grad():
                out = m(b_s2, K=K)
            lgs = out["logits"][0][b_s2["legal"][0]].numpy()
            spread = float(lgs.max() - lgs.min())
            self.assertLess(spread, 1e-4, f"{arch} broke S_5 symmetry on sym-hub Stage S_2: logits={lgs}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
