"""Unit tests for the authentic Arm 1B BPD mechanistic interpretability pipeline."""
from __future__ import annotations

import copy
from pathlib import Path
import unittest

import numpy as np
import torch

from lcgrt_v3.arm1b_eq_transport_v2.dataset import generate_arm1b_dataset
from lcgrt_v3.arm1b_eq_transport_v2.models import build_model, collate_frames
from lcgrt_v3.common import fiber_preserving_dark_patch, split_head_fiber
from lcgrt_v3.bpd_mechinterp.arm1b.adapter import (
    TIED_CORE_MODULES,
    Arm1BBPDAdapter,
    default_arm1b_c_per_module,
    ensure_bpd_on_path,
    make_recording_rollout_fn,
    wrap_arm1b_bpd_model,
)
from lcgrt_v3.bpd_mechinterp.arm1b.analyses import (
    _make_ablation_specs,
    _rank_auroc_and_d,
    calibrate_ood_pass_means,
    compute_detour_selectivity,
    evaluate_bpd_over_split,
    run_checkpoint_diff_analysis,
    run_transition_and_mediation,
)

ensure_bpd_on_path()

from mechinterp.bpd.analysis import (  # noqa: E402
    apply_norm_matched_sham_weight_edit,
    apply_sustaining_weight_edit,
    classify_transient_sustaining,
    extract_schedule,
)
from mechinterp.bpd.components import RolloutTrajectory  # noqa: E402
from mechinterp.bpd.config import (  # noqa: E402
    AblationConfig,
    AdversaryConfig,
    BPDConfig,
    CIConfig,
    MinimalityConfig,
    NullCalibrationConfig,
)
from mechinterp.bpd.losses import kl_divergence_logits  # noqa: E402
from mechinterp.bpd.trainer import BPDTrainer, train_ci_heads_on_frozen_components  # noqa: E402

torch.set_num_threads(2)


class TestArm1BBPDMechInterp(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ds = generate_arm1b_dataset(
            seed=20261291,
            n_train_base=4,
            n_train_extra=2,
            n_train_cgrt_hard=2,
            n_adapt_ood=2,
            n_val_id=3,
            n_val_ood=3,
        )
        cls.batch_small = collate_frames(cls.ds["train_frames"][:6])
        cls.val_frames = cls.ds["val_ood_frames"]
        cls.val_tensors = collate_frames(cls.val_frames)

    def test_adapter_wraps_all_tied_layers_and_visible_projection_is_dark_fiber_blind(self):
        for arch in ("LCGRT-v3B-Loop", "Haar-Loop", "LCGRT-v3B-Carry"):
            model = build_model(arch).eval()
            adapter = Arm1BBPDAdapter(model)
            self.assertEqual(adapter.visible_dim, 16)
            self.assertEqual(adapter.prompt_dim, model.d_model)
            c_map = default_arm1b_c_per_module(model, c=6)
            self.assertEqual(tuple(sorted(c_map.keys())), tuple(sorted(TIED_CORE_MODULES)))

            # Verify visible_state is strictly invariant to fiber_preserving_dark_patch!
            rng = torch.Generator().manual_seed(11)
            s = torch.randn((4, 23, model.d_model), generator=rng)
            raw_dir = torch.randn((1, 23, model.d_model), generator=rng)
            eff_hw = model.head_readout_matrix().detach()
            obs, dark = split_head_fiber(raw_dir, eff_hw)

            s_dark, pinfo = fiber_preserving_dark_patch(s, dark, eff_hw, chord_frac=0.25)
            self.assertLess(pinfo["radius_rel_err"], 1e-6)
            self.assertLess(pinfo["head_invariance_err"], 1e-5)

            v_clean = adapter._visible_state(s)
            v_dark = adapter._visible_state(s_dark)
            max_dark_vis_err = float((v_dark - v_clean).abs().max().item())
            self.assertLess(
                max_dark_vis_err,
                1e-5,
                f"{arch}: visible_state leaked ker(P_head) dark-fiber shift ({max_dark_vis_err})",
            )

            # By contrast, an observable perturbation MUST change visible_state substantially
            s_obs = s + 0.25 * obs
            v_obs = adapter._visible_state(s_obs)
            self.assertGreater(float((v_obs - v_clean).abs().mean().item()), 1e-2)

    def test_clean_window_transplant_parity_and_kl_gradient_finiteness(self):
        model = build_model("LCGRT-v3B-Loop").eval()
        adapter = Arm1BBPDAdapter(model)
        bpd_model = wrap_arm1b_bpd_model(model, c_per_mod=6, max_passes=8)

        cached = adapter.make_batch_with_clean_cache(self.batch_small, n_passes=6, bpd_model=bpd_model)
        self.assertIsNotNone(cached.clean_states)
        self.assertEqual(len(cached.clean_states), 6)

        with torch.no_grad():
            full_ro, full_bs, full_vis, _ = adapter.rollout(cached, n_passes=6, pass_offset=0)
            init_s2 = adapter.sample_clean_window_state(cached, tau0=2)
            win_ro, win_bs, win_vis, _ = adapter.rollout(
                cached, n_passes=2, pass_offset=2, init_state=init_s2
            )

        for tau in (2, 3):
            mask = self.batch_small["cand_mask"].unsqueeze(1)
            ro_err = float((win_ro[tau][mask] - full_ro[tau][mask]).abs().max().item())
            bs_err = float((win_bs[tau] - full_bs[tau]).abs().max().item())
            vis_err = float((win_vis[tau] - full_vis[tau]).abs().max().item())
            self.assertLess(ro_err, 1e-5)
            self.assertLess(bs_err, 1e-5)
            self.assertLess(vis_err, 1e-5)

        # Verify kl_divergence_logits has zero NaNs in value and backward gradient on -1e9 masked logits
        target_lg = full_ro[5].detach()
        pred_lg = target_lg.clone().detach() + 0.05 * torch.randn_like(target_lg)
        pred_lg = pred_lg.masked_fill(~self.batch_small["cand_mask"].unsqueeze(1), -1e9)
        pred_lg.requires_grad_(True)
        kl = kl_divergence_logits(pred_lg, target_lg)
        self.assertTrue(torch.isfinite(kl).item())
        self.assertGreaterEqual(float(kl.item()), 0.0)
        kl.backward()
        self.assertIsNotNone(pred_lg.grad)
        self.assertTrue(torch.isfinite(pred_lg.grad).all().item())

    def test_end_to_end_bpd_trainer_ci_variants_taxonomy_transition_and_norm_matched_sham(self):
        torch.manual_seed(7)
        model = build_model("LCGRT-v3B-Loop").eval()
        clean_copy = copy.deepcopy(model)
        adapter = Arm1BBPDAdapter(model)
        bpd_model = wrap_arm1b_bpd_model(
            model,
            c_per_mod=4,
            max_passes=8,
            ablation=AblationConfig(mode="pass_mean", sphere_rescale=True),
            init_svd=True,
        )
        c_map = dict(bpd_model.c_per_module)
        cfg = BPDConfig(
            c_per_module=c_map,
            n_passes=4,
            n_steps=4,
            batch_size=6,
            seq_len=23,
            seed=7,
            faithfulness_warmup_steps=2,
            main_lr=2e-3,
            coeff_faith=1e3,
            coeff_stoch=0.5,
            coeff_adv=0.5,
            rollout_mode="hybrid",
            window_steps=2,
            closed_loop_prob=0.5,
            ci=CIConfig(variant="state_only", d_model=32, n_blocks=1, n_heads=4, mlp_hidden=64, max_passes=16, max_seq_len=32, clock_dim=8),
            ablation=AblationConfig(mode="pass_mean", sphere_rescale=True),
            minimality=MinimalityConfig(pool_mode="max", coeff_level=1e-3, coeff_switch=5e-4),
            adversary=AdversaryConfig(scope="shared_batch_and_pass", inner_steps=1),
            null_calibration=NullCalibrationConfig(use_tolerance_weights=True, n_rotations_train=1),
        )
        trainer = BPDTrainer(
            bpd_model,
            cfg,
            adapter.rollout,
            clean_window_state_fn=adapter.sample_clean_window_state,
            visible_dim=adapter.visible_dim,
            prompt_dim=adapter.prompt_dim,
            device="cpu",
        )
        cached = adapter.make_batch_with_clean_cache(self.batch_small, n_passes=4, bpd_model=bpd_model)
        trainer.run_faithfulness_warmup()
        tols = trainer.calibrate_baselines(cached)
        self.assertEqual(len(tols), 4)
        for st in range(4):
            sm = trainer.train_step(cached, st)
            self.assertTrue(np.isfinite(sm.total_loss))

        # Calibrate OOD pass means 4..7 and verify zero-shot n_passes=8 eval!
        calibrate_ood_pass_means(
            bpd_model, adapter, self.batch_small, n_passes_train=4, n_passes_ood=8, batch_size=6, n_batches=1
        )
        ev4 = evaluate_bpd_over_split(bpd_model, trainer.ci_net, adapter, self.val_tensors, n_passes=4, batch_size=6)
        ev8 = evaluate_bpd_over_split(bpd_model, trainer.ci_net, adapter, self.val_tensors, n_passes=8, batch_size=6)
        self.assertTrue(np.isfinite(ev4["metrics"]["recon_loss"]))
        self.assertTrue(np.isfinite(ev8["metrics"]["recon_loss"]))
        self.assertEqual(ev8["per_input_schedule"].shape[1], 8)

        # Frozen-component CI variants (Clock Gap & Visible Gap)
        ci_cfg = BPDConfig(
            c_per_module=c_map,
            n_passes=4,
            n_steps=2,
            batch_size=6,
            seq_len=23,
            seed=7,
            main_lr=2e-3,
            ci=cfg.ci,
            ablation=cfg.ablation,
            minimality=cfg.minimality,
        )
        nets, v_metrics, gaps = train_ci_heads_on_frozen_components(
            bpd_model,
            ci_cfg,
            adapter.rollout,
            lambda _: self.batch_small,
            self.batch_small,
            visible_dim=adapter.visible_dim,
            prompt_dim=adapter.prompt_dim,
            pass_tolerances=tols,
            device="cpu",
        )
        self.assertEqual(set(nets.keys()), {"state_only", "state_plus_clock", "visible_only"})
        self.assertIn("clock_gap_recon", gaps)
        self.assertIn("visible_gap_recon", gaps)

        # Taxonomy + Transition operator (must be non-zero with recording rollout!) + Path mediation
        with torch.no_grad():
            with bpd_model.target_capture(pass_offset=0, detach_inputs=True):
                ro, bs, vis, prm = adapter.rollout(self.batch_small, 4, 0, None)
            mod_in = bpd_model.collect_recorded_inputs(expected_passes=4)
        clean_traj = RolloutTrajectory(
            readouts=ro, boundary_states=bs, module_inputs=mod_in, visible_states=vis, prompt_features=prm
        )
        rec_fn = make_recording_rollout_fn(bpd_model, adapter, self.batch_small, 4)
        roles = classify_transient_sustaining(
            bpd_model, clean_traj, rec_fn, min_effect=1e-4, sustain_ratio=1.25, n_rotations=1, seed=7
        )
        self.assertEqual(len(roles), 16)
        det = compute_detour_selectivity(ev4, self.val_frames, roles=roles)
        self.assertEqual(len(det["all_components"]), 16)

        trans_rep = run_transition_and_mediation(
            bpd_model, adapter, self.batch_small, roles, det, n_passes=4, max_nodes=4
        )
        mat = np.array(trans_rep["matrix"])
        self.assertGreater(float(mat.max()), 1e-6, "Transition operator unexpectedly all-zero")
        self.assertGreater(len(trans_rep["interventional_paths"]), 0)
        self.assertGreater(trans_rep["interventional_paths"][0]["direct_source_effect"], 0.0)

        # Exact Frobenius norm parity between permanent ablation and norm-matched sham!
        specs, expected_frob = _make_ablation_specs(bpd_model, [("core.attn.o", 0, 0.1), ("core.mlp.w3", 0, 0.1)])
        m_ab = copy.deepcopy(clean_copy)
        m_sh = copy.deepcopy(clean_copy)
        apply_sustaining_weight_edit(m_ab, bpd_model, specs, interpolation=1.0)
        apply_norm_matched_sham_weight_edit(m_sh, bpd_model, specs, seed=42)
        for mod_name in ("core.attn.o", "core.mlp.w3"):
            w0 = clean_copy.get_submodule(mod_name).weight.detach().float()
            dab = (m_ab.get_submodule(mod_name).weight.detach().float() - w0).norm().item()
            dsh = (m_sh.get_submodule(mod_name).weight.detach().float() - w0).norm().item()
            self.assertAlmostEqual(dab, dsh, places=4)

        # Checkpoint diff analysis smoke
        other_m = build_model("Haar-Loop").eval()
        _, diff_rep = run_checkpoint_diff_analysis(bpd_model, roles, other_m, "smoke_diff")
        self.assertIn("n_sustaining", diff_rep)

    def test_detour_auroc_and_cohens_d_exactness(self):
        pos = np.array([2.0, 2.5, 3.0, 3.5, 4.0])
        neg = np.array([0.0, 0.5, 1.0, 1.5, 1.8])
        st = _rank_auroc_and_d(pos, neg)
        self.assertEqual(st["auroc"], 1.0)
        self.assertGreater(st["cohens_d"], 2.0)
        st_rev = _rank_auroc_and_d(neg, pos)
        self.assertEqual(st_rev["auroc"], 0.0)
        self.assertLess(st_rev["cohens_d"], -2.0)

    def test_no_hardcoded_user_paths_in_bpd_arm1b_dir(self):
        pkg_dir = Path(__file__).resolve().parent
        home = str(Path.home())
        uname = Path.home().name
        forbidden = [home, home.replace("\\", "/")]
        if len(uname) >= 3:
            forbidden.extend([f"Users\\{uname}", f"Users/{uname}"])
        for p in pkg_dir.iterdir():
            if p.is_file() and p.suffix in (".py", ".json", ".md"):
                txt = p.read_text(encoding="utf-8", errors="ignore")
                for bad in forbidden:
                    self.assertNotIn(bad, txt, f"Hardcoded host path {bad!r} leaked into {p.name}")


if __name__ == "__main__":
    unittest.main()
