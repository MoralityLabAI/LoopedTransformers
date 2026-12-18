"""Unit tests for Authentic BPD Mechanistic Interpretability on Arm 3B.

Verifies:
  1. Strict Mathlib seal discipline (rejects all test_* splits).
  2. Exact numerical parity between `Arm3BBPDAdapter` and `LCGRTv3LoopReasoner.forward`.
  3. Exact dark-fiber blindness of `visible_states` under `fiber_preserving_dark_patch`.
  4. Exact 50/50 family + calibrated premise KL with zero NaNs even for empty `cand_mask`.
  5. End-to-end mini authentic `mechinterp.bpd` pipeline (`BPDTrainer`, CI variants,
     OOD pass calibration, `extract_schedule`, `classify_transient_sustaining`,
     non-zero `compute_transition_operator`, `compose_interventional_path`, permanent
     ablation vs norm-matched sham, `rank_sustaining_checkpoint_diffs`).
  6. Saved Arm 3B checkpoint spectral audit parity (if run root is present).
  7. Zero hardcoded personal paths or usernames in code.
"""
from __future__ import annotations

import copy
import os
import re
import sys
import unittest
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
os.environ["KMP_BLOCKTIME"] = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lcgrt_v3.arm3b_mathlib_local_v2.data_graph import (
    CAND_SRC_GLOBAL,
    CAND_SRC_INFILE,
    CAND_SRC_LOCAL,
    EDGE_SELF,
    FEAT_DIM,
    GraphBatchArrays,
    N_NODES,
    NODE_TYPE_GLOBAL,
    NODE_TYPE_HYP,
    NODE_TYPE_INFILE,
    NODE_TYPE_PAD,
    NODE_TYPE_TARGET,
    NUM_FAMILIES,
    assert_sealed_split_path,
)
from lcgrt_v3.arm3b_mathlib_local_v2.models import LCGRTv3LoopReasoner
from lcgrt_v3.common import fiber_preserving_dark_patch, sphere_preserving_patch
from lcgrt_v3.bpd_mechinterp.arm3b.adapter import (
    Arm3BBPDAdapter,
    Arm3BBatch,
    batch_from_dataset,
    calibrate_ood_pass_means,
    default_arm3b_c_per_module,
    ensure_bpd_on_path,
    load_arm3b_checkpoint,
    pack_joint_readout_logits,
)
from lcgrt_v3.bpd_mechinterp.arm3b.analysis_arm3b import (
    build_mathlib_specialization_atlas,
    cohens_d,
    exact_auroc,
    run_causal_component_ablations,
    run_cross_checkpoint_sustaining_diffs,
    run_transition_and_mediation_circuit,
    train_and_audit_bpd_model,
)


def _make_synthetic_dataset(n: int = 32, seed: int = 0) -> GraphBatchArrays:
    rng = np.random.default_rng(seed)
    nf = rng.standard_normal((n, N_NODES, FEAT_DIM)).astype(np.float16)
    nt = np.full((n, N_NODES), NODE_TYPE_PAD, dtype=np.uint8)
    nt[:, 0] = NODE_TYPE_TARGET
    nt[:, 1:5] = NODE_TYPE_HYP
    nt[:, 12:16] = NODE_TYPE_INFILE
    nt[:, 20:24] = NODE_TYPE_GLOBAL

    et = np.full((n, N_NODES, N_NODES), 255, dtype=np.uint8)
    for i in range(N_NODES):
        et[:, i, i] = EDGE_SELF
    et[:, 0, 1:5] = 1; et[:, 1:5, 0] = 1
    et[:, 0, 12:16] = 3; et[:, 12:16, 0] = 3
    et[:, 0, 20:24] = 6; et[:, 20:24, 0] = 6
    et[:, 1:5, 12:16] = 4; et[:, 12:16, 1:5] = 4

    cm = np.zeros((n, N_NODES), dtype=bool)
    cm[:, 1:5] = True
    cm[:, 12:16] = True
    cm[:, 20:24] = True

    cs = np.zeros((n, N_NODES), dtype=np.uint8)
    cs[:, 1:5] = CAND_SRC_LOCAL
    cs[:, 12:16] = CAND_SRC_INFILE
    cs[:, 20:24] = CAND_SRC_GLOBAL

    y_fam = (np.arange(n) % NUM_FAMILIES).astype(np.int64)
    y_prem = np.zeros((n, N_NODES), dtype=np.float32)
    has_vis_prem = np.zeros(n, dtype=bool)
    has_vis_inf = np.zeros(n, dtype=bool)
    has_vis_no_inf = np.zeros(n, dtype=bool)
    is_non_simp = np.zeros(n, dtype=bool)
    is_hard = np.zeros(n, dtype=bool)
    is_auto = np.zeros(n, dtype=bool)

    for i in range(n):
        if i % 3 == 0:
            y_prem[i, 12] = 1.0
            has_vis_prem[i] = True
            has_vis_inf[i] = True
            is_non_simp[i] = y_fam[i] != 0
        elif i % 3 == 1:
            y_prem[i, 1] = 1.0
            has_vis_prem[i] = True
            has_vis_no_inf[i] = True
            is_non_simp[i] = y_fam[i] != 0
            if i % 2 == 1:
                y_prem[i, 20] = 1.0
                is_hard[i] = True
        else:
            is_auto[i] = y_fam[i] in (0, 4)

    cand_names = [[f"cand_{j}" if cm[i, j] else "" for j in range(N_NODES)] for i in range(n)]
    meta = [{"file": f"Synth/F{i % 5}.lean", "decl": f"d{i}", "line": 10 + i, "col": 2} for i in range(n)]
    return GraphBatchArrays(
        node_feats=nf,
        node_types=nt,
        edge_types=et,
        cand_mask=cm,
        cand_source=cs,
        y_fam=y_fam,
        y_prem=y_prem,
        has_vis_prem=has_vis_prem,
        has_vis_infile=has_vis_inf,
        has_vis_no_infile=has_vis_no_inf,
        is_non_simp_prem=is_non_simp,
        is_hard_multihop=is_hard,
        is_plain_auto=is_auto,
        cand_names=cand_names,
        meta=meta,
    )


class TestBPDArm3B(unittest.TestCase):
    def test_seal_guard_blocks_all_test_splits(self) -> None:
        self.assertEqual(assert_sealed_split_path("D:/lean_cgrt/data/mathlib-c3/train.jsonl.gz").name, "train.jsonl.gz")
        self.assertEqual(assert_sealed_split_path("D:/lean_cgrt/data/mathlib-c3/val.jsonl.gz").name, "val.jsonl.gz")
        for forbidden in ("test_file.jsonl.gz", "test_long.jsonl.gz", "test_family.jsonl.gz"):
            with self.assertRaises(PermissionError):
                assert_sealed_split_path(f"D:/lean_cgrt/data/mathlib-c3/{forbidden}")

    def test_adapter_parity_and_dark_fiber_blindness(self) -> None:
        ensure_bpd_on_path()
        from mechinterp.bpd.components import BPDModel
        from mechinterp.bpd.config import AblationConfig

        torch.manual_seed(17)
        model = LCGRTv3LoopReasoner(d=96, heads=4, head_rank=16, exec_depth=16, init_mode="identity").eval()
        ds = _make_synthetic_dataset(n=8, seed=1)
        batch = batch_from_dataset(ds, np.arange(8), device="cpu")

        with torch.no_grad():
            ref = model(batch.node_feats, batch.node_types, batch.edge_types, K=6)

        adapter = Arm3BBPDAdapter(model)
        self.assertEqual(adapter.visible_dim, 16)
        self.assertEqual(adapter.prompt_dim, 96)

        c_map = default_arm3b_c_per_module(model, c=6)
        bpd = BPDModel(model, c_map, max_passes=8, ablation=AblationConfig(mode="pass_mean", sphere_rescale=True))

        with torch.no_grad():
            with bpd.target_capture(pass_offset=0, update_means=True):
                readouts, boundaries, visible, prompt = adapter.rollout(batch, n_passes=6, pass_offset=0)
            mod_in = bpd.collect_recorded_inputs(expected_passes=6)

        self.assertEqual(len(readouts), 6)
        self.assertEqual(tuple(readouts[5].shape), (8, 2, N_NODES + 1))
        self.assertEqual(tuple(boundaries[5].shape), (8, N_NODES, 96))
        self.assertEqual(tuple(visible[5].shape), (8, N_NODES, 16))
        self.assertEqual(tuple(prompt.shape), (8, N_NODES, 96))
        self.assertEqual(tuple(mod_in["core.attn.qkv"].shape), (8, 6, N_NODES, 96))
        self.assertEqual(tuple(mod_in["core.mlp.w3"].shape), (8, 6, N_NODES, 256))

        # Exact parity with unwrapped LCGRTv3LoopReasoner.forward at pass K=6 (tau=5)
        self.assertLess(float((boundaries[5] - ref["loop_state"]).abs().max().item()), 1e-5)
        self.assertLess(float((readouts[5][:, 0, :NUM_FAMILIES] - ref["fam_logits"]).abs().max().item()), 1e-5)
        masked_ref_prem = ref["prem_logits"].masked_fill(~batch.cand_mask, -1e4)
        self.assertLess(float((readouts[5][:, 1, :N_NODES] - masked_ref_prem).abs().max().item()), 1e-5)

        # Strict dark-fiber blindness of visible_states: fiber_preserving_dark_patch rotates s by chord 0.30
        # inside ker(P_head), yet _visible_proj(s) MUST remain invariant to < 1e-5!
        s_mid = boundaries[3]
        rand_dir = torch.randn_like(s_mid)
        eff_w = model.eff_head_weight()
        s_dark, info_d = fiber_preserving_dark_patch(s_mid, rand_dir, eff_w, chord_frac=0.30)
        self.assertLess(info_d["head_invariance_err"], 1e-5)
        self.assertGreater(float((s_dark - s_mid).norm(dim=-1).mean().item()), 0.1)

        vis_clean = adapter._visible_proj(s_mid)
        vis_dark = adapter._visible_proj(s_dark)
        self.assertLess(float((vis_dark - vis_clean).abs().max().item()), 1e-5)

        # Conversely, rotating along im(P_head) MUST strongly change _visible_proj(s)
        obs_dir = (rand_dir @ adapter.p_head)
        s_obs, _ = sphere_preserving_patch(s_mid, obs_dir, chord_frac=0.30)
        vis_obs = adapter._visible_proj(s_obs)
        self.assertGreater(float((vis_obs - vis_clean).abs().max().item()), 1e-2)

    def test_joint_readout_kl_and_empty_cand_mask_safety(self) -> None:
        ensure_bpd_on_path()
        from mechinterp.bpd.losses import kl_divergence_logits

        torch.manual_seed(0)
        fam_t = torch.randn(4, NUM_FAMILIES)
        fam_p = fam_t + 0.2 * torch.randn(4, NUM_FAMILIES)
        prem_t = torch.randn(4, N_NODES)
        prem_p = prem_t + 0.2 * torch.randn(4, N_NODES)
        cm = torch.zeros(4, N_NODES, dtype=torch.bool)
        cm[0, 1:6] = True
        cm[1, 12:18] = True
        cm[2, 20:25] = True
        # Row 3 intentionally has EMPTY cand_mask!

        jt = pack_joint_readout_logits(fam_t, prem_t, cm)
        jp = pack_joint_readout_logits(fam_p, prem_p, cm)
        kl_joint = kl_divergence_logits(jp, jt)
        self.assertTrue(torch.isfinite(kl_joint).item())
        self.assertGreater(float(kl_joint.item()), 0.0)

        kl_fam = kl_divergence_logits(fam_p, fam_t)
        kl_prem = kl_divergence_logits(jp[:, 1, :], jt[:, 1, :])
        self.assertAlmostEqual(float(kl_joint.item()), 0.5 * (float(kl_fam.item()) + float(kl_prem.item())), places=5)
        self.assertAlmostEqual(float(kl_divergence_logits(jt, jt).item()), 0.0, places=6)

    def test_end_to_end_mini_bpd_pipeline_on_cpu(self) -> None:
        torch.manual_seed(17)
        m1 = LCGRTv3LoopReasoner(d=96, heads=4, head_rank=16, exec_depth=16, init_mode="identity").eval()
        m2 = LCGRTv3LoopReasoner(d=96, heads=4, head_rank=16, exec_depth=16, init_mode="orthogonal").eval()
        tr_ds = _make_synthetic_dataset(n=24, seed=10)
        va_ds = _make_synthetic_dataset(n=24, seed=20)

        res = train_and_audit_bpd_model(
            m1,
            tr_ds,
            va_ds,
            label="unit_test_v3b",
            n_passes=3,
            ood_passes=5,
            c_per_mod=4,
            n_steps=8,
            ci_head_steps=6,
            batch_size=8,
            eval_val_n=12,
            n_rotations_classify=2,
            n_rotations_null_audit=3,
            min_effect=1e-4,
            sustain_ratio=1.2,
            device="cpu",
            seed=17,
        )
        summ = res["summary"]
        self.assertIn("clock_gap_recon", summ["ci_gaps_t6"])
        self.assertIn("visible_gap_recon", summ["ci_gaps_t6"])
        self.assertIn("clock_gap_recon", summ["ci_gaps_ood_t12"])
        self.assertEqual(summ["total_components"], 16)
        self.assertEqual(len(summ["taxonomy"]["all_components"]), 16)
        self.assertTrue(np.isfinite(summ["eval_ood_t12_main"]["final_kl"]))

        atlas = build_mathlib_specialization_atlas(
            res["bpd_model"],
            res["trainer"].ci_net,
            res["adapter"],
            va_ds,
            res["val_sched_bundle"],
            res["roles"],
            train_ds=tr_ds,
            n_passes=3,
            device="cpu",
        )
        self.assertIn("infile_pos", atlas["feature_atlas"])
        self.assertIn("local_hyp_pos", atlas["feature_atlas"])
        self.assertIn("fam:rw", atlas["feature_atlas"])
        self.assertEqual(len(atlas["train_selected_specialized_indices"]["infile_selective"]), 8)

        circ = run_transition_and_mediation_circuit(
            res["bpd_model"],
            res["adapter"],
            res["val_eval_batch"],
            res["clean_traj_eval"],
            res["roles"],
            atlas,
            n_passes=3,
        )
        # Crucial regression check: perturbed inputs MUST be captured, producing non-zero transitions!
        self.assertGreater(circ["max_transition_rms"], 1e-5)
        self.assertGreaterEqual(len(circ["interventional_paths"]), 2)

        abl, lean_models = run_causal_component_ablations(
            m1,
            res["bpd_model"],
            res["roles"],
            atlas,
            va_ds,
            K=3,
            ks=(2,),
            sham_seeds=(1, 2),
            seed=17,
        )
        self.assertIn("k2", abl["by_k"])
        self.assertIn("local_hyp_prem", abl["baseline"])
        self.assertIn("baseline", lean_models)
        self.assertIn("ablate_sustaining_k2", lean_models)
        self.assertIn("ablate_sham_k2", lean_models)

        xdiff = run_cross_checkpoint_sustaining_diffs(
            res["bpd_model"], res["roles"], {"m1_to_m2": m2}
        )
        self.assertIn("m1_to_m2", xdiff)

    def test_exact_auroc_and_cohens_d(self) -> None:
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        labels = np.array([False, False, True, True])
        self.assertAlmostEqual(exact_auroc(scores, labels), 1.0, places=6)
        self.assertGreater(cohens_d(scores[labels], scores[~labels]), 5.0)
        self.assertAlmostEqual(exact_auroc(np.ones(4), labels), 0.5, places=6)

    def test_saved_arm3b_checkpoints_if_present(self) -> None:
        run_root = os.environ.get("LCGRT_V3_RUN_ROOT")
        if not run_root:
            self.skipTest("LCGRT_V3_RUN_ROOT not set")
        ckpt_dir = Path(run_root) / "arm3b"
        p_v3b = ckpt_dir / "lcgrt_v3b_loop_seed17.pt"
        p_hr = ckpt_dir / "lcgrt_v3_haar_seed17.pt"
        if not (p_v3b.exists() and p_hr.exists()):
            self.skipTest("Saved Arm 3B checkpoints not present")
        m_v3b = load_arm3b_checkpoint(p_v3b, arch="lcgrt_v3b_loop", device="cpu")
        m_hr = load_arm3b_checkpoint(p_hr, arch="lcgrt_v3_haar", device="cpu")
        sp_v3b = m_v3b.adapter.spectral_audit()
        sp_hr = m_hr.adapter.spectral_audit()
        self.assertLessEqual(sp_v3b["ws_sigma1"], 0.9205)
        self.assertEqual(sp_v3b["ws_sv_gt1"], 0)
        self.assertGreater(sp_hr["ws_sigma1"], 1.0)
        self.assertGreaterEqual(sp_hr["ws_sv_gt1"], 1)

    def test_zero_hardcoded_personal_paths_in_arm3b_bpd_dir(self) -> None:
        arm3b_dir = Path(__file__).resolve().parent
        # Assemble regex dynamically so this test file does not match its own literal
        bad_pat = re.compile(
            r"[A-Za-z]:\\" + "Users" + r"\\|" + "/" + "Users" + r"/|" + "/" + "home" + r"/[a-z0-9_]+/",
            re.IGNORECASE,
        )
        for p in arm3b_dir.glob("*"):
            if p.suffix in {".py", ".md", ".json"}:
                text = p.read_text(encoding="utf-8", errors="replace")
                m = bad_pat.search(text)
                self.assertIsNone(m, f"Hardcoded personal path found in {p.name}: {m.group(0) if m else ''}")


if __name__ == "__main__":
    unittest.main()
