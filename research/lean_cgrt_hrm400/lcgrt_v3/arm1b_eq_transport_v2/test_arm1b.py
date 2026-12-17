"""Unit tests for Arm 1B (`LSA-02K` Equality Transport with Arm 2 Winning Stack)."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from lcgrt_v3.common import (
    VisitDecoupledAdapter,
    bpd_nullspace_update,
    fiber_preserving_dark_patch,
    keep_leak,
    split_head_fiber,
    unprotected_svd_update,
)
from ppt_gym.equality_search import plan
from ppt_gym.equality_suite import SUITE_SEED
from lcgrt_v3.arm1b_eq_transport_v2.dataset import generate_arm1b_dataset
from lcgrt_v3.arm1b_eq_transport_v2.lean_cert import LeanBatchCertifier
from lcgrt_v3.arm1b_eq_transport_v2.models import (
    SteeringSpec,
    build_model,
    collate_frames,
    compute_step_loss,
    count_parameters,
    evaluate_episodes,
    evaluate_frames,
)
from lcgrt_v3.arm1b_eq_transport_v2.search import (
    ContextConfig,
    batch_search_cgrt_v3,
    batch_search_neural,
    search_bibfs_capped,
    search_hamming_astar,
    search_hamming_best_first,
)

torch.set_num_threads(2)


class TestArm1BEqTransport(unittest.TestCase):
    def test_seal_rejects_frozen_suite_seed(self):
        with self.assertRaises(ValueError):
            generate_arm1b_dataset(
                seed=SUITE_SEED,
                n_train_base=4,
                n_train_extra=2,
                n_train_cgrt_hard=2,
                n_adapt_ood=2,
                n_val_id=2,
                n_val_ood=2,
            )

    def test_param_matching_ws_cap_and_forward_shapes(self):
        archs = ("Flat-Matched", "Haar-Loop", "LCGRT-v3B-Loop", "LCGRT-v3B-Carry")
        counts = {}
        models = {}
        for a in archs:
            m = build_model(a)
            models[a] = m
            counts[a] = count_parameters(m)
            self.assertGreaterEqual(counts[a], 190_000, f"{a} too small: {counts[a]}")
            self.assertLessEqual(counts[a], 235_000, f"{a} too large: {counts[a]}")

        spread = (max(counts.values()) - min(counts.values())) / min(counts.values())
        self.assertLess(spread, 0.12, f"Param counts not tightly matched: {counts}")

        # Verify identity vs orthogonal init & enforce_ws_cap(0.92)
        for a in ("Haar-Loop", "LCGRT-v3B-Loop", "LCGRT-v3B-Carry"):
            m = models[a]
            audit = m.adapter.spectral_audit(k=8)
            self.assertLessEqual(audit["ws_sigma1"], 0.9205)
            self.assertEqual(audit["ws_sv_gt1"], 0)
            with torch.no_grad():
                m.adapter.weight.data[:, : m.d_model].mul_(2.0)
            pre = m.adapter.enforce_ws_cap(0.92)
            self.assertGreater(pre, 0.92)
            post = m.adapter.spectral_audit(k=8)["ws_sigma1"]
            self.assertLessEqual(post, 0.9205)

    def test_exact_dark_fiber_invariance_at_final_loop_and_rotation_at_mid_loop(self):
        ds = generate_arm1b_dataset(
            seed=20261299,
            n_train_base=4,
            n_train_extra=2,
            n_train_cgrt_hard=2,
            n_adapt_ood=2,
            n_val_id=2,
            n_val_ood=2,
        )
        batch = collate_frames(ds["val_id_frames"][:6])
        model = build_model("LCGRT-v3B-Loop")
        model.eval()
        eff_hw = model.head_readout_matrix().detach()
        self.assertEqual(tuple(eff_hw.shape), (16, model.d_model))

        rng = torch.Generator().manual_seed(42)
        raw_dir = torch.randn((1, 23, model.d_model), generator=rng)
        obs, dark = split_head_fiber(raw_dir, eff_hw)
        self.assertLess((obs + dark - raw_dir).abs().max().item(), 1e-5)
        self.assertLess((dark @ eff_hw.T).abs().max().item(), 1e-4)

        # Direct fiber_preserving_dark_patch invariant check
        s = torch.randn((4, 23, model.d_model), generator=rng)
        patched, pinfo = fiber_preserving_dark_patch(s, dark, eff_hw, chord_frac=0.25)
        self.assertLess(pinfo["radius_rel_err"], 1e-6)
        self.assertLess(pinfo["head_invariance_err"], 1e-5)

        # End-to-end model check: patching at final loop (r=K-1) leaves ALL logits & detour invariant!
        with torch.no_grad():
            base = model(batch, K=8)
            sp_final = SteeringSpec(dark, chord_frac=0.25, loop_idx=7, fiber_head_weight=eff_hw)
            out_final = model(batch, K=8, steer=sp_final)
            mask = batch["cand_mask"]
            max_lg_diff_final = (out_final["raw_move_logits"][mask] - base["raw_move_logits"][mask]).abs().max().item()
            max_det_diff_final = (out_final["detour_pred"] - base["detour_pred"]).abs().max().item()
            self.assertLess(max_lg_diff_final, 1e-4)
            self.assertLess(max_det_diff_final, 1e-4)
            self.assertLess(out_final["steer_stats"]["radius_rel_err"], 1e-6)
            self.assertLess(out_final["steer_stats"]["head_invariance_err"], 1e-5)

            # Patching at mid-loop (r=3 of K=8) rotates dark fiber into observable im(P_head)!
            sp_mid = SteeringSpec(dark, chord_frac=0.25, loop_idx=3, fiber_head_weight=eff_hw)
            out_mid = model(batch, K=8, steer=sp_mid)
            mean_lg_diff_mid = (out_mid["raw_move_logits"][mask] - base["raw_move_logits"][mask]).abs().mean().item()
            self.assertGreater(mean_lg_diff_mid, max_lg_diff_final * 10.0)

    def test_disjoint_5splits_carry_search_cgrt_bpd_and_lean_cert(self):
        ds = generate_arm1b_dataset(
            seed=20261298,
            n_train_base=5,
            n_train_extra=3,
            n_train_cgrt_hard=3,
            n_adapt_ood=2,
            n_val_id=3,
            n_val_ood=2,
        )
        # 5-split lineage disjointness
        lin_sets = [
            {c.lineage for c in ds["train_cases"]},
            {c.lineage for c in ds["train_cgrt_hard_cases"]},
            {c.lineage for c in ds["adapt_ood_cases"]},
            {c.lineage for c in ds["val_id_cases"]},
            {c.lineage for c in ds["val_ood_cases"]},
        ]
        for i in range(len(lin_sets)):
            for j in range(i + 1, len(lin_sets)):
                self.assertTrue(lin_sets[i].isdisjoint(lin_sets[j]))

        # Loss + VisitDecoupledAdapter + Carry vs Carry_Zeroed
        batch = collate_frames(ds["train_frames"][:8])
        carry_m = build_model("LCGRT-v3B-Carry")
        adp = VisitDecoupledAdapter(carry_m.d_model, rank=8, mode="late_only")
        out = carry_m(batch, K=4, visit_adapter=adp, return_trace=True, return_move_feats=True)
        self.assertEqual(len(out["loop_states"]), 4)
        self.assertEqual(out["move_feats"].shape[-1], 128)
        loss, stats = compute_step_loss(out, batch)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(stats["move_acc"], 0.0)

        # Episode eval with Carry vs Zeroed
        ep_res = evaluate_episodes(carry_m, ds["train_episodes"][:4], K=4, zero_carry=False)
        ep_zero = evaluate_episodes(carry_m, ds["train_episodes"][:4], K=4, zero_carry=True)
        self.assertGreater(ep_res["n_steps"], 0)
        self.assertEqual(ep_res["n_steps"], ep_zero["n_steps"])

        # Search engines + CGRT v3 + baselines
        cases = ds["val_id_cases"]
        r_hb = search_hamming_best_first(cases[0], cap=32)
        r_ha = search_hamming_astar(cases[0], cap=32)
        r_bi = search_bibfs_capped(cases[0], cap=64)
        self.assertIsInstance(r_hb["found"], bool)
        self.assertIsInstance(r_ha["found"], bool)
        self.assertIsInstance(r_bi["found"], bool)

        r_pol = batch_search_neural(carry_m, cases, cap=16, K=4, mode="policy_bf")
        r_res = batch_search_neural(carry_m, cases, cap=16, K=4, mode="residual_astar")
        r_z = batch_search_neural(carry_m, cases, cap=16, K=4, mode="residual_astar", zero_carry=True)
        self.assertEqual(len(r_pol), len(cases))
        self.assertEqual(len(r_res), len(cases))
        self.assertEqual(len(r_z), len(cases))

        ctxs = [
            ContextConfig("c1", K=4, radial_scale=1.0),
            ContextConfig("c2", K=6, radial_scale=1.25),
            ContextConfig("c3", K=6, visit_adapter=adp),
        ]
        r_cgrt = batch_search_cgrt_v3(carry_m, cases, cap=16, contexts=ctxs)
        r_shuf = batch_search_cgrt_v3(carry_m, cases, cap=16, contexts=ctxs, shuffle_siblings=True)
        self.assertEqual(len(r_cgrt), len(cases))
        self.assertEqual(len(r_shuf), len(cases))

        # BPD nullspace exact float64 leak invariant
        np_rng = np.random.default_rng(7)
        X_keep = np_rng.standard_normal((80, 128))
        X_new = np_rng.standard_normal((32, 128))
        R = np_rng.standard_normal((32, 1))
        D_bpd, binfo = bpd_nullspace_update(X_keep, X_new, R, ridge_rel=1e-2)
        D_unp, _ = unprotected_svd_update(X_new, R, ridge_rel=1e-2)
        self.assertLess(binfo["keep_leak"], 1e-13)
        self.assertLess(keep_leak(X_keep, D_bpd), 1e-13)
        self.assertGreater(keep_leak(X_keep, D_unp), 1e-2)

        # Native Lean 4.19.0 standalone + lgym certification
        ref = plan(cases[0])
        self.assertTrue(ref["found"])
        with tempfile.TemporaryDirectory() as td:
            cert = LeanBatchCertifier(Path(td))
            key, script = cert.register(cases[0], ref["words"])
            self.assertEqual(script[-1], "exact w")
            receipt = cert.certify_all_standalone(filename="unit_arm1b_cert.lean")
            self.assertEqual(receipt["returncode"], 0)
            self.assertTrue(receipt["all_axiom_free"])
            self.assertEqual(receipt["certified_axiom_free"], 1)
            self.assertTrue(cert.is_verified(key))
            lgym_rec = cert.spot_check_lgym(max_checks=1)
            if not lgym_rec.get("skipped"):
                self.assertTrue(lgym_rec["all_axiom_free"])
                self.assertEqual(lgym_rec["passed"], 1)

    def test_no_hardcoded_user_paths_in_arm1b_dir(self):
        pkg_dir = Path(__file__).resolve().parent
        _home = str(Path.home())
        forbidden = (_home, _home.replace("\\", "/"))
        for p in pkg_dir.iterdir():
            if p.is_file() and p.suffix in (".py", ".json", ".md"):
                txt = p.read_text(encoding="utf-8", errors="ignore")
                for bad in forbidden:
                    self.assertNotIn(bad, txt, f"Hardcoded host user path found in {p.name}")


if __name__ == "__main__":
    unittest.main()
