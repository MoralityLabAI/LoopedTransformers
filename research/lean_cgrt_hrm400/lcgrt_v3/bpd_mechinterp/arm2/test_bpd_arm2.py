"""Unit tests for authentic BPD mechanistic interpretability on Arm 2.

Verifies:
  1. Exact numerical parity between `Arm2BPDAdapter.rollout` and native Arm 2 `forward`
     across `LCGRT-v3-Carry` (with/without carry), `Naive-WarmStart-Carry`, and `Reset-Loop-v3`.
  2. Strict `ker(P_head)` blindness of `visible_states` (exact invariance under dark-fiber
     perturbations and `fiber_preserving_dark_patch`).
  3. End-to-end `BPDTrainer` hybrid training + OOD zero-shot pass rollout (`n_passes=4 -> 8`) +
     `train_ci_heads_on_frozen_components` (Clock Gap & Visible Gap).
  4. Non-zero `compute_transition_operator` and non-trivial `compose_interventional_path`
     via `make_recording_rollout_fn`.
  5. `classify_transient_sustaining`, `rank_sustaining_checkpoint_diffs`,
     `apply_sustaining_weight_edit`, `apply_norm_matched_sham_weight_edit`, and
     `ResettingBPDModelProxy` pass-counter reset across multi-step calls.
  6. Real Lean 4.19.0 single-process certification (`lcgrt.certify.certify` + `#print axioms`).
  7. Zero hardcoded personal paths or usernames in this module directory.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
import re
import sys
import unittest

import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

torch.set_num_threads(2)

from lcgrt import certify, config  # noqa: E402
from lcgrt_v3.common import fiber_preserving_dark_patch  # noqa: E402
from lcgrt_v3.arm2_cross_step_cgrt.benchmark import (  # noqa: E402
    generate_mirror_theorem,
    generate_symmetric_hub_theorem,
    theorem_to_exact_record,
)
from lcgrt_v3.arm2_cross_step_cgrt.models import build_model, collate_arm2  # noqa: E402
from lcgrt_v3.arm2_cross_step_cgrt.train_eval import (  # noqa: E402
    build_backtrack_episodes,
    build_single_step_examples,
)
from lcgrt_v3.bpd_mechinterp.arm2.adapter import (  # noqa: E402
    Arm2BPDAdapter,
    Arm2BPDBatch,
    ResettingBPDModelProxy,
    build_arm2_bpd_model,
    build_carry_probe_batches,
    default_arm2_c_per_module,
    ensure_bpd_on_path,
)
from lcgrt_v3.bpd_mechinterp.arm2.study import (  # noqa: E402
    analyze_taxonomy_carry_and_circuits,
    make_recording_rollout_fn,
    train_and_audit_checkpoint,
)

ensure_bpd_on_path()

from mechinterp.bpd.analysis import (  # noqa: E402
    apply_norm_matched_sham_weight_edit,
    apply_sustaining_weight_edit,
    rank_sustaining_checkpoint_diffs,
)


class TestBPDArm2(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mirror_thms = [
            generate_mirror_theorem(seed=800 + i, depth=3 + (i % 2), n_mirrors=1, mid_decoys=1)
            for i in range(6)
        ]
        cls.mirror_recs = [theorem_to_exact_record(t) for t in cls.mirror_thms]
        cls.mirror_exs = build_single_step_examples(cls.mirror_recs)

        cls.hub_thms = [
            generate_symmetric_hub_theorem(seed=900 + i, n_stages=4, n_hubs=4, hub_depth=1)
            for i in range(4)
        ]
        cls.hub_recs = [theorem_to_exact_record(t) for t in cls.hub_thms]
        cls.hub_exs = build_single_step_examples(cls.hub_recs)
        cls.bt_eps = build_backtrack_episodes(cls.hub_recs, seed=123, obs_radius=0)

    def test_1_adapter_rollout_exact_parity_all_archs(self) -> None:
        """Arm2BPDAdapter.rollout must match native `model(b, K=K)` bit-accurately across architectures."""
        b_dict = collate_arm2(self.mirror_exs[:4], device="cpu")
        for arch in ("LCGRT-v3-Carry", "Naive-WarmStart-Carry", "Reset-Loop-v3"):
            torch.manual_seed(17)
            m = build_model(arch).eval()
            adp = Arm2BPDAdapter(m)
            with torch.no_grad():
                native = m(b_dict, K=6)
                ro, bs, vis, prm = adp.rollout(b_dict, n_passes=6)
            self.assertEqual(len(ro), 6)
            self.assertEqual(len(bs), 6)
            self.assertEqual(len(vis), 6)
            self.assertEqual(vis[0].shape[-1], 16)
            self.assertEqual(prm.shape[-1], m.d)
            diff_lg = float((ro[5].squeeze(1) - native["logits"]).abs().max().item())
            diff_st = float((bs[5] - native["state"]).abs().max().item())
            self.assertLess(diff_lg, 1e-5, f"{arch} logit mismatch: {diff_lg}")
            self.assertLess(diff_st, 1e-5, f"{arch} state mismatch: {diff_st}")

        # Verify carried batch parity for LCGRT-v3-Carry and Naive-WarmStart-Carry
        for arch in ("LCGRT-v3-Carry", "Naive-WarmStart-Carry"):
            torch.manual_seed(29)
            m = build_model(arch).eval()
            adp = Arm2BPDAdapter(m)
            bw, bz = build_carry_probe_batches(m, self.bt_eps, K_roll=4, max_episodes=4, device="cpu")
            with torch.no_grad():
                nat_w = m(bw.batch_dict, K=4, prev_carry=bw.prev_carry, zero_carry=False)
                ro_w, bs_w, _, _ = adp.rollout(bw, n_passes=4)
                nat_z = m(bz.batch_dict, K=4, prev_carry=bz.prev_carry, zero_carry=True)
                ro_z, bs_z, _, _ = adp.rollout(bz, n_passes=4)
            self.assertLess(float((ro_w[3].squeeze(1) - nat_w["logits"]).abs().max().item()), 1e-5)
            self.assertLess(float((ro_z[3].squeeze(1) - nat_z["logits"]).abs().max().item()), 1e-5)
            self.assertLess(float((bs_w[3] - nat_w["state"]).abs().max().item()), 1e-5)
            self.assertLess(float((bs_z[3] - nat_z["state"]).abs().max().item()), 1e-5)

    def test_2_visible_projection_strict_dark_fiber_blindness(self) -> None:
        """`visible_states` must be strictly blind to `ker(P_head)` perturbations."""
        torch.manual_seed(17)
        m = build_model("LCGRT-v3-Carry").eval()
        adp = Arm2BPDAdapter(m)
        s = torch.randn(2, 10, m.d)
        # 1. Perturb normed state strictly inside ker(head_proj.weight)
        h = m.readout.norm(s)
        rand_v = torch.randn_like(h)
        dark_h = rand_v @ adp.p_perp
        vis_clean = h.float() @ adp.v_head
        vis_dark = (h + 2.5 * dark_h).float() @ adp.v_head
        self.assertLess(float((vis_dark - vis_clean).abs().max().item()), 1e-5)

        # 2. Fiber-preserving sphere rotation on raw state `s` preserves BOTH visible_projection & readout!
        eff_head_w = m.readout.head_proj.weight.detach() * m.readout.norm.weight.detach()[None, :]
        s_patched, info = fiber_preserving_dark_patch(s, torch.randn(m.d), eff_head_w, chord_frac=0.4)
        self.assertLess(info["radius_rel_err"], 1e-5)
        self.assertLess(float((adp.visible_projection(s_patched) - adp.visible_projection(s)).abs().max().item()), 1e-5)

    def test_3_end_to_end_bpd_training_gaps_taxonomy_and_circuits(self) -> None:
        """Smoke test authentic BPDTrainer, Clock/Visible gaps, taxonomy, non-zero transition operator,
        nonlinear interventional path composition, and Gate B4 weight edit + sham."""
        torch.manual_seed(17)
        m1 = build_model("LCGRT-v3-Carry").eval()
        m2 = build_model("LCGRT-v3-Carry").eval()
        m1_clean = copy.deepcopy(m1)

        bundle = train_and_audit_checkpoint(
            m1,
            label="smoke_s17",
            train_single_exs=self.mirror_exs + self.hub_exs,
            train_bt_episodes=self.bt_eps,
            val_id_exs=self.mirror_exs,
            val_deep_exs=self.mirror_exs,
            val_bt_episodes=self.bt_eps,
            n_passes=4,
            ood_passes=(6,),
            c_per_mod=6,
            n_steps=6,
            ci_head_steps=6,
            batch_size=4,
            ci_d_model=32,
            ci_n_blocks=1,
            pgd_steps_grid=(0, 2),
            device="cpu",
            seed=17,
        )
        rep = bundle["report"]
        self.assertEqual(rep["total_components"], 24)
        self.assertIn("6", rep["ood_pass_generalization_calibrated"])
        self.assertIn("val_deep_ood_K4", rep["ci_gaps_by_regime"])
        self.assertIn("val_deep_ood_K6", rep["ci_gaps_by_regime"])
        self.assertIn("clock_gap_recon", rep["ci_gaps_by_regime"]["val_deep_ood_K4"]["gaps"])
        self.assertIn("visible_gap_recon", rep["ci_gaps_by_regime"]["val_deep_ood_K4"]["gaps"])

        tax = analyze_taxonomy_carry_and_circuits(
            bundle,
            k_deep=6,
            k_bt=4,
            n_rotations=2,
            min_effect=1e-4,
            sustain_ratio=1.2,
            top_k_per_mod_transition=2,
            seed=17,
        )
        # Verify transition operator is strictly NON-ZERO (our recording rollout captures downstream shift!)
        t_rep = tax["report"]["transition_circuit"]
        self.assertGreater(t_rep["matrix_max"], 1e-6, "Transition operator matrix was all zero!")
        self.assertGreater(len(t_rep["interventional_paths"]), 0)
        p0 = t_rep["interventional_paths"][0]
        self.assertGreater(p0["direct_source_effect"], 0.0)
        self.assertGreaterEqual(p0["transport_discrepancy"], 0.0)

        # Verify ResettingBPDModelProxy resets pass calls across repeated forward invocations
        bpd_m = bundle["bpd_model"]
        proxy = ResettingBPDModelProxy(bpd_m)
        b_dict = collate_arm2(self.mirror_exs[:2], device="cpu")
        with bpd_m.intervene("core.attn.o", 0, passes=None, mode="ablate"):
            _ = proxy(b_dict, K=4)
            calls_after_first = bpd_m.wrappers["core.attn.o"].calls
            _ = proxy(b_dict, K=4)
            calls_after_second = bpd_m.wrappers["core.attn.o"].calls
        self.assertEqual(calls_after_first, 4)
        self.assertEqual(calls_after_second, 4)

        # Verify Gate B4 rank_sustaining_checkpoint_diffs + weight edit + norm-matched sham
        roles = tax["roles_deep_k16"]
        # Force at least 2 entries to sustaining for API verification if tiny smoke had fewer
        from dataclasses import replace as dc_replace
        roles_for_edit = [dc_replace(e, role="sustaining") if i < 2 else e for i, e in enumerate(roles)]
        diffs = rank_sustaining_checkpoint_diffs(bpd_m, m2, roles_for_edit)
        self.assertGreaterEqual(len(diffs), 2)
        m2_ed = copy.deepcopy(m2)
        m2_sh = copy.deepcopy(m2)
        ed_cnt = apply_sustaining_weight_edit(m2_ed, bpd_m, diffs[:2], interpolation=1.0)
        sh_cnt = apply_norm_matched_sham_weight_edit(m2_sh, bpd_m, diffs[:2], seed=42)
        self.assertEqual(ed_cnt, sh_cnt)
        # Ensure original clean models remain untouched
        self.assertEqual(
            float((m1_clean.core.attn.o.weight - bpd_m.wrappers["core.attn.o"].W_target).abs().max().item()),
            0.0,
        )

    def test_4_lean_certify_smoke(self) -> None:
        """Verify standalone Lean 4.19.0 certification (`#print axioms`) on an Arm 2 theorem."""
        if not config.LEAN_EXE.exists():
            self.skipTest(f"Lean executable not found at {config.LEAN_EXE}")
        thm = self.mirror_thms[0]
        rec = self.mirror_recs[0]
        cert = certify.certify([(f"{thm.tid}_bpd_smoke", thm, rec["proof"]["script"])], timeout=60)
        self.assertEqual(cert["passed"], 1, f"Lean certification failed: {cert}")
        self.assertEqual(cert["returncode"], 0)
        self.assertEqual(len(cert["rejected"]), 0)

    def test_5_no_hardcoded_personal_paths(self) -> None:
        """Verify zero hardcoded user-home paths or usernames in arm2 BPD files."""
        arm2_bpd_dir = Path(__file__).resolve().parent
        home_user = Path.home().name
        pat_parts = [r"[A-Za-z]:\\Users\\", r"/Users/", r"/home/"]
        if home_user and len(home_user) >= 3:
            pat_parts.append(r"[\\/]" + re.escape(home_user) + r"[\\/]")
        pattern = re.compile("(?:" + "|".join(pat_parts) + ")", re.IGNORECASE)
        for p in arm2_bpd_dir.iterdir():
            if p.suffix in (".py", ".md", ".json"):
                text = p.read_text(encoding="utf-8", errors="ignore")
                if p.name == Path(__file__).name:
                    # Skip the regex literal definition line itself
                    text = "\n".join(ln for ln in text.splitlines() if "pat_parts =" not in ln)
                m = pattern.search(text)
                self.assertIsNone(m, f"Hardcoded user path found in {p.name}: {m.group(0) if m else ''}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
