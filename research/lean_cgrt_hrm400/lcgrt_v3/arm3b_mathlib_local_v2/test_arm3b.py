"""Unit tests for Arm 3B: seal discipline, zero future/self-decl leakage, exact dark-fiber invariance,
param matching, BPD exact null-space protection, and upgraded tactic synthesis.
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
os.environ["KMP_BLOCKTIME"] = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lcgrt_v3.common import (
    VisitDecoupledAdapter,
    bpd_nullspace_update,
    fiber_preserving_dark_patch,
)
from lcgrt_v3.arm3b_mathlib_local_v2.data_graph import (
    CAND_SRC_GLOBAL,
    CAND_SRC_INFILE,
    CAND_SRC_LOCAL,
    EDGE_SELF,
    FAM_TO_ID,
    FEAT_DIM,
    N_NODES,
    NUM_FAMILIES,
    InFileDeclIndex,
    TrainPremiseRetriever,
    assert_sealed_split_path,
    build_single_graph,
    classify_tactic,
    default_mathlib_dir,
)
from lcgrt_v3.arm3b_mathlib_local_v2.models import (
    FlatStructReasoner,
    LCGRTv3LoopReasoner,
)
from lcgrt_v3.arm3b_mathlib_local_v2.tactic_synth import FORBIDDEN, synthesize_tactics


SYNTHETIC_LEAN = """\
import Mathlib.Init

namespace Foo

theorem helper_early (x : Nat) : x + 0 = x := by
  rfl

@[simp] theorem helper_simp (x y : Nat) : x + y = y + x := by
  omega

protected theorem prot_lem (x : Nat) : x = x := by
  rfl

namespace Inner

theorem inner_lem (a : Nat) : a * 1 = a := by
  rfl

end Inner

theorem target_thm (x y : Nat) :
    x + y = y + x := by
  rw [helper_simp]

theorem future_lem (x : Nat) : x + 1 = 1 + x := by
  omega

theorem oneliner_thm (x : Nat) : x + 1 = 1 + x := by exact future_lem x

end Foo
"""


class TestArm3BMathlibLocalV2(unittest.TestCase):
    def test_seal_guard_rejects_test_splits(self):
        self.assertEqual(assert_sealed_split_path("D:/lean_cgrt/data/mathlib-c3/train.jsonl.gz").name, "train.jsonl.gz")
        self.assertEqual(assert_sealed_split_path("D:/lean_cgrt/data/mathlib-c3/val.jsonl.gz").name, "val.jsonl.gz")
        for forbidden in ("test_file.jsonl.gz", "test_long.jsonl.gz", "test_family.jsonl.gz", "test.jsonl.gz"):
            with self.assertRaises(PermissionError):
                assert_sealed_split_path(f"D:/lean_cgrt/data/mathlib-c3/{forbidden}")

    def test_zero_future_line_and_self_decl_leakage_synthetic(self):
        idx = InFileDeclIndex()
        idx.register_synthetic_source("Synthetic/Test.lean", SYNTHETIC_LEAN)

        # Query at line 23 (inside multi-line `target_thm` whose header started at line 21!)
        lines = SYNTHETIC_LEAN.splitlines()
        target_tactic_line = next(i for i, l in enumerate(lines, 1) if "rw [helper_simp]" in l)
        legal, cur_ns = idx.get_legal_preceding("Synthetic/Test.lean", target_tactic_line, "Foo.target_thm")
        self.assertEqual(cur_ns, ("Foo",))
        usable_names = [u for _, u in legal]
        full_names = [d.full_name for d, _ in legal]
        decl_lines = [d.line for d, _ in legal]

        # Strictly before tactic line & enclosing header
        self.assertTrue(all(ln < target_tactic_line for ln in decl_lines))
        # Valid preceding lemmas included with exact in-scope names
        self.assertIn("helper_early", usable_names)
        self.assertIn("helper_simp", usable_names)
        self.assertIn("Foo.prot_lem", usable_names)     # protected keeps namespace prefix
        self.assertIn("Inner.inner_lem", usable_names)  # closed nested namespace retains Inner.
        # Self-declaration & ALL future declarations strictly excluded!
        self.assertNotIn("target_thm", usable_names)
        self.assertNotIn("Foo.target_thm", full_names)
        self.assertNotIn("future_lem", usable_names)
        self.assertNotIn("Foo.future_lem", full_names)
        self.assertNotIn("oneliner_thm", usable_names)

        # Query at single-line `oneliner_thm`: `future_lem` IS legal, `oneliner_thm` is EXCLUDED
        one_line = next(i for i, l in enumerate(lines, 1) if "theorem oneliner_thm" in l)
        legal2, _ = idx.get_legal_preceding("Synthetic/Test.lean", one_line, "Foo.oneliner_thm")
        names2 = [u for _, u in legal2]
        self.assertIn("future_lem", names2)
        self.assertNotIn("oneliner_thm", names2)
        self.assertTrue(all(d.line < one_line for d, _ in legal2))

        # Verify zero leakage through build_single_graph (including global retriever exclusion!)
        ret = TrainPremiseRetriever()
        ret.lemmas = ["target_thm", "Foo.target_thm", "add_comm"]
        ret.lemma_to_id = {l: i for i, l in enumerate(ret.lemmas)}
        ret.lemma_prior = np.array([2.0, 2.0, 0.5], dtype=np.float32)
        ret.lemma_tokens = [{"target", "thm"}, {"foo", "target", "thm"}, {"add", "comm"}]
        ret.lemma_sig_tokens = [{"add"}, {"add"}, {"add"}]
        ret.inv_index = {"add": [(0, 5.0), (1, 5.0), (2, 1.0)]}
        ret.cooc_edges = {}

        row = {
            "file": "Synthetic/Test.lean",
            "decl": "Foo.target_thm",
            "line": target_tactic_line,
            "col": 2,
            "tactic": "rw [helper_simp]",
            "terminal": True,
            "goals_before": ["x y : Nat\n⊢ x + y = y + x"],
        }
        g = build_single_graph(row, ret, idx)
        self.assertNotIn("target_thm", g["cand_names"])
        self.assertNotIn("Foo.target_thm", g["cand_names"])
        self.assertNotIn("future_lem", g["cand_names"])
        self.assertIn("helper_simp", g["cand_names"])
        self.assertTrue(g["has_vis_infile"])

    def test_zero_leakage_on_real_mathlib_file_if_present(self):
        mdir = default_mathlib_dir()
        rel = "Mathlib/Control/Traversable/Lemmas.lean"
        if not (mdir / rel).exists():
            self.skipTest("Mathlib source tree not mounted")
        idx = InFileDeclIndex(mdir)
        # Line 81 is inside `Traversable.id_sequence` (header at line 80); `traverse_map` is at line 69; `traverse_id` is at line 91
        legal, cur_ns = idx.get_legal_preceding(rel, 81, "Traversable.id_sequence")
        self.assertEqual(cur_ns, ("Traversable",))
        names = [u for _, u in legal]
        self.assertIn("traverse_map", names)
        self.assertNotIn("id_sequence", names)
        self.assertNotIn("traverse_id", names)
        self.assertTrue(all(d.line < 80 for d, _ in legal))

    def test_refined_9_class_tactic_classifier(self):
        self.assertEqual(classify_tactic("simp"), FAM_TO_ID["simp_auto"])
        self.assertEqual(classify_tactic("simp_all"), FAM_TO_ID["simp_auto"])
        self.assertEqual(classify_tactic("simp [traverse_map]"), FAM_TO_ID["simp_prem"])
        self.assertEqual(classify_tactic("simpa using h"), FAM_TO_ID["simp_prem"])
        self.assertEqual(classify_tactic("rw [← iterate_succ', h]"), FAM_TO_ID["rw"])
        self.assertEqual(classify_tactic("exact traverse_eq_map_id _ _"), FAM_TO_ID["exact_apply"])
        self.assertEqual(classify_tactic("rfl"), FAM_TO_ID["rfl_trivial"])
        self.assertEqual(classify_tactic("ring"), FAM_TO_ID["arith_alg"])
        self.assertEqual(classify_tactic("positivity"), FAM_TO_ID["arith_alg"])
        self.assertEqual(classify_tactic("infer_instance"), FAM_TO_ID["instance_prop"])
        self.assertEqual(classify_tactic("fun_prop"), FAM_TO_ID["instance_prop"])
        self.assertEqual(classify_tactic("continuity"), FAM_TO_ID["instance_prop"])
        self.assertEqual(classify_tactic("refine ⟨?_, ?_⟩"), FAM_TO_ID["structural"])
        self.assertEqual(classify_tactic("ext"), FAM_TO_ID["structural"])
        self.assertEqual(classify_tactic("have h := rfl"), FAM_TO_ID["other"])

    def test_models_param_match_ws_cap_and_exact_dark_fiber(self):
        torch.manual_seed(17)
        m_flat = FlatStructReasoner(d=64, heads=4, n_layers=4, head_rank=16)
        m_haar = LCGRTv3LoopReasoner(d=96, heads=4, head_rank=16, init_mode="orthogonal", ws_init_scale=0.65, we_init_scale=0.80)
        m_id = LCGRTv3LoopReasoner(d=96, heads=4, head_rank=16, init_mode="identity", ws_init_scale=0.75, we_init_scale=0.50)

        pf, ph, pi = m_flat.count_params(), m_haar.count_params(), m_id.count_params()
        self.assertEqual(ph, pi)
        for p in (pf, ph, pi):
            self.assertGreaterEqual(p, 205_000)
            self.assertLessEqual(p, 235_000)
        self.assertLess(abs(pf - pi) / pi, 0.05)

        # Test enforce_ws_cap(0.92)
        with torch.no_grad():
            m_id.adapter.weight[:, :96].mul_(2.0)
        pre = m_id.adapter.enforce_ws_cap(0.92)
        self.assertGreater(pre, 1.0)
        self.assertLessEqual(m_id.adapter.spectral_audit()["ws_sigma1"], 0.9205)

        # Synthetic batch
        B = 4
        nf = torch.randn(B, N_NODES, FEAT_DIM)
        nt = torch.zeros(B, N_NODES, dtype=torch.long)
        nt[:, 1:5] = 1
        nt[:, 12:16] = 3
        nt[:, 20:24] = 4
        et = torch.full((B, N_NODES, N_NODES), 255, dtype=torch.uint8)
        for i in range(N_NODES):
            et[:, i, i] = EDGE_SELF
        et[:, 0, 1:5] = 1; et[:, 1:5, 0] = 1
        et[:, 0, 12:16] = 3; et[:, 12:16, 0] = 3

        m_id.eval()
        eff_w = m_id.eff_head_weight()
        d_dir = torch.randn(1, N_NODES, 96)

        with torch.no_grad():
            o_base = m_id(nf, nt, et, K=8, return_phi=True)
            self.assertEqual(tuple(o_base["fam_logits"].shape), (B, NUM_FAMILIES))
            self.assertEqual(tuple(o_base["prem_logits"].shape), (B, N_NODES))
            self.assertEqual(tuple(o_base["phi_fam"].shape), (B, 96))

            # Final-loop (r=K=8) dark-fiber invariance check: MUST be < 1e-5!
            errs = {}
            def _dark_final(s):
                p, info = fiber_preserving_dark_patch(s, d_dir, eff_w, 0.25)
                errs.update(info)
                return p
            o_final = m_id(nf, nt, et, K=8, patch_fn=_dark_final, patch_step=8)
            self.assertLess(errs["head_invariance_err"], 1e-5)
            self.assertLess(errs["radius_rel_err"], 1e-6)
            fam_diff_fin = float((o_final["fam_logits"] - o_base["fam_logits"]).abs().max().item())
            prem_diff_fin = float((o_final["prem_logits"] - o_base["prem_logits"]).abs().max().item())
            self.assertLess(fam_diff_fin, 1e-4)
            self.assertLess(prem_diff_fin, 1e-4)

            # Mid-loop (r=4) dark-fiber rotation MUST propagate into im(P_head)!
            o_mid = m_id(nf, nt, et, K=8, patch_fn=_dark_final, patch_step=4)
            fam_diff_mid = float((o_mid["fam_logits"] - o_base["fam_logits"]).abs().max().item())
            self.assertGreater(fam_diff_mid, 1e-4)

            # VisitDecoupledAdapter zero-init is exact identity
            vad = VisitDecoupledAdapter(96, rank=8, mode="late_only")
            o_vad = m_id(nf, nt, et, K=8, visit_adapter=vad)
            self.assertLess(float((o_vad["fam_logits"] - o_base["fam_logits"]).abs().max().item()), 1e-6)

        # BPD exact null-space check (n_keep=60 < d_in=96 -> keep_leak ~ 1e-16)
        rng = np.random.default_rng(17)
        Xk = rng.standard_normal((60, 96))
        Xn = rng.standard_normal((40, 96))
        R = rng.standard_normal((40, NUM_FAMILIES))
        D, info = bpd_nullspace_update(Xk, Xn, R, ridge_rel=1e-2, rank=6)
        self.assertEqual(D.shape, (96, NUM_FAMILIES))
        self.assertLess(info["keep_leak"], 1e-13)

    def test_upgraded_tactic_synthesizer(self):
        # 1. instance_prop family produces infer_instance & fun_prop
        fam_p = np.zeros(NUM_FAMILIES, dtype=np.float32)
        fam_p[FAM_TO_ID["instance_prop"]] = 0.85
        prem_p = np.zeros(N_NODES, dtype=np.float32)
        cm = np.zeros(N_NODES, dtype=bool)
        src = np.zeros(N_NODES, dtype=np.uint8)
        names = [""] * N_NODES
        tacs = synthesize_tactics(fam_p, prem_p, cm, names, src, beam=8)
        self.assertEqual(tacs[0], "infer_instance")
        self.assertIn("fun_prop", tacs[:4])

        # 2. in-file + local premises with exact_apply / rw + FORBIDDEN filter
        fam_p2 = np.zeros(NUM_FAMILIES, dtype=np.float32)
        fam_p2[FAM_TO_ID["exact_apply"]] = 0.55
        fam_p2[FAM_TO_ID["rw"]] = 0.35
        cm[1] = True; src[1] = CAND_SRC_LOCAL; names[1] = "hn"; prem_p[1] = 0.85
        cm[12] = True; src[12] = CAND_SRC_INFILE; names[12] = "iterate_succ'"; prem_p[12] = 0.92
        cm[20] = True; src[20] = CAND_SRC_GLOBAL; names[20] = "sorry"; prem_p[20] = 0.99
        tacs2 = synthesize_tactics(fam_p2, prem_p, cm, names, src, beam=8)
        self.assertTrue(any("iterate_succ'" in t for t in tacs2))
        self.assertTrue(any("← iterate_succ'" in t or "exact iterate_succ'" in t for t in tacs2))
        for t in tacs2:
            self.assertIsNone(FORBIDDEN.search(t))


if __name__ == "__main__":
    unittest.main()
