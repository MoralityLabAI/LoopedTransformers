"""Unit tests for Arm 3 Structured Mathlib Premise-Graph Looped Reasoner + LSA/BPD Steering."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lcgrt_v3.common import bpd_nullspace_update, sphere_preserving_patch, split_head_fiber
from lcgrt_v3.arm3_mathlib_structured.data_graph import (
    EDGE_SELF,
    FAM_TO_ID,
    N_NODES,
    TrainPremiseRetriever,
    assert_sealed_split_path,
    build_single_graph,
    classify_tactic,
    extract_premises,
    parse_goal,
)
from lcgrt_v3.arm3_mathlib_structured.models import (
    FlatStructReasoner,
    LCGRTv3LoopReasoner,
    LegacyLoopReasoner,
)
from lcgrt_v3.arm3_mathlib_structured.tactic_synth import FORBIDDEN, synthesize_tactics


class TestArm3StructuredMathlib(unittest.TestCase):
    def test_seal_guard_rejects_test_splits(self):
        self.assertEqual(assert_sealed_split_path("D:/lean_cgrt/data/mathlib-c3/train.jsonl.gz").name, "train.jsonl.gz")
        self.assertEqual(assert_sealed_split_path("D:/lean_cgrt/data/mathlib-c3/val.jsonl.gz").name, "val.jsonl.gz")
        for forbidden in ("test_file.jsonl.gz", "test_long.jsonl.gz", "test_family.jsonl.gz"):
            with self.assertRaises(PermissionError):
                assert_sealed_split_path(f"D:/lean_cgrt/data/mathlib-c3/{forbidden}")

    def test_goal_parser_multiline_and_grouped_binders(self):
        goal = (
            "case succ\n"
            "R : Type u_1\n"
            "inst✝¹ : CommSemiring R\n"
            "inst✝ : AddMonoid G\n"
            "a b : G\n"
            "h : a + b =\n"
            "    b + a\n"
            "⊢ ∀ x : G,\n"
            "    a + x = x + a"
        )
        hyps, insts, target = parse_goal(goal)
        hnames = [h[0] for h in hyps]
        inames = [i[0] for i in insts]
        self.assertIn("a", hnames)
        self.assertIn("b", hnames)
        self.assertIn("h", hnames)
        self.assertEqual(len(inames), 2)
        self.assertTrue(target.startswith("∀ x : G,"))
        self.assertIn("a + x = x + a", target)

    def test_tactic_classification_separates_plain_simp(self):
        self.assertEqual(classify_tactic("simp"), FAM_TO_ID["simp_auto"])
        self.assertEqual(classify_tactic("simp_all"), FAM_TO_ID["simp_auto"])
        self.assertEqual(classify_tactic("simp [hx]"), FAM_TO_ID["simp_args"])
        self.assertEqual(classify_tactic("simp only [add_comm, mul_one]"), FAM_TO_ID["simp_args"])
        self.assertEqual(classify_tactic("simpa using h"), FAM_TO_ID["simp_args"])
        self.assertEqual(classify_tactic("rw [← hs, h, h0]"), FAM_TO_ID["rw"])
        self.assertEqual(classify_tactic("exact add_tsub_cancel_iff_le"), FAM_TO_ID["exact_apply"])
        self.assertEqual(classify_tactic("rfl"), FAM_TO_ID["rfl_trivial"])
        self.assertEqual(classify_tactic("omega"), FAM_TO_ID["arith_alg"])
        self.assertEqual(classify_tactic("rcases h with ⟨a, b⟩"), FAM_TO_ID["struct_intro"])

    def test_premise_extraction_local_and_global(self):
        loc, glob = extract_premises("rw [← hs, smul_eq_zero, not_or, h.symm]", {"hs", "h", "x"})
        self.assertEqual(loc, ["hs", "h"])
        self.assertIn("smul_eq_zero", glob)
        self.assertIn("not_or", glob)

    def test_graph_builder_and_models_no_nan_and_param_match(self):
        ret = TrainPremiseRetriever()
        ret.lemmas = ["smul_eq_zero", "add_comm", "mul_comm"]
        ret.lemma_to_id = {l: i for i, l in enumerate(ret.lemmas)}
        ret.lemma_prior = np.array([0.5, 0.4, 0.3], dtype=np.float32)
        ret.lemma_tokens = [{"smul", "eq", "zero"}, {"add", "comm"}, {"mul", "comm"}]
        ret.lemma_sig_tokens = [{"smul", "zero"}, {"add"}, {"mul"}]
        ret.inv_index = {"smul": [(0, 2.0)], "eq": [(0, 1.0)], "zero": [(0, 1.5)]}
        ret.cooc_edges = {0: {1}, 1: {0}}

        row = {
            "file": "Mathlib/Test.lean",
            "decl": "test_thm",
            "line": 10,
            "col": 2,
            "tactic": "rw [smul_eq_zero, hx]",
            "terminal": True,
            "goals_before": ["inst✝ : AddMonoid G\nc : R\nx : G\nhx : c = 0\n⊢ c • x = 0"],
        }
        g = build_single_graph(row, ret)
        self.assertEqual(g["node_feats"].shape, (N_NODES, 112))
        self.assertTrue(np.all(np.diag(g["edge_types"]) == EDGE_SELF))
        self.assertTrue(g["is_non_simp_prem"])
        self.assertGreaterEqual(int(g["y_prem"].sum()), 2)

        nf = torch.from_numpy(g["node_feats"][None]).float().repeat(4, 1, 1)
        nt = torch.from_numpy(g["node_types"][None]).long().repeat(4, 1)
        et = torch.from_numpy(g["edge_types"][None]).repeat(4, 1, 1)

        m_flat = FlatStructReasoner(d=64, heads=4, n_layers=4)
        m_leg = LegacyLoopReasoner(d=72, heads=4)
        m_v3 = LCGRTv3LoopReasoner(d=72, heads=4)

        p_flat, p_leg, p_v3 = m_flat.count_params(), m_leg.count_params(), m_v3.count_params()
        for p in (p_flat, p_leg, p_v3):
            self.assertGreater(p, 195_000)
            self.assertLess(p, 350_000)
        self.assertLess(abs(p_flat - p_v3) / p_v3, 0.10)

        for model, k in ((m_flat, 4), (m_leg, 8), (m_v3, 8)):
            out = model(nf, nt, et, K=k)
            self.assertEqual(tuple(out["fam_logits"].shape), (4, 8))
            self.assertEqual(tuple(out["prem_logits"].shape), (4, N_NODES))
            self.assertTrue(torch.isfinite(out["fam_logits"]).all())
            self.assertTrue(torch.isfinite(out["prem_logits"]).all())

        # Verify LCGRT-v3 norm stability vs Legacy-Loop norm growth across K=1..16
        o_v3 = m_v3(nf, nt, et, K=16, return_trace=True)
        o_lg = m_leg(nf, nt, et, K=16, return_trace=True)
        self.assertLess(o_v3["state_norms"][-1] / max(1e-6, o_v3["state_norms"][0]), 1.5)
        self.assertGreater(o_lg["state_norms"][-1], o_lg["state_norms"][0] * 3.0)

    def test_lsa_geometry_and_bpd_exact_nullspace(self):
        torch.manual_seed(7)
        s = torch.randn(4, 10, 88)
        d = torch.randn(1, 10, 88)
        w = torch.randn(9, 88)
        obs, dark = split_head_fiber(d, w)
        # Orthogonality between im(P_head) and ker(P_head)
        self.assertLess(float((obs * dark).sum().abs().item()), 1e-4)
        self.assertLess(float((dark @ w.T).abs().max().item()), 1e-4)

        patched, info = sphere_preserving_patch(s, dark, 0.20)
        self.assertLess(info["radius_rel_err"], 1e-5)
        self.assertAlmostEqual(info["mean_chord_frac"], 0.20, places=3)
        self.assertEqual(patched.shape, s.shape)

        # BPD null-space exact low-rank machine-precision leak check
        rng = np.random.default_rng(7)
        X_keep = rng.standard_normal((80, 176))
        X_new = rng.standard_normal((40, 176))
        R = rng.standard_normal((40, 8))
        D, binfo = bpd_nullspace_update(X_keep, X_new, R, ridge_rel=1e-2, rank=6)
        self.assertEqual(D.shape, (176, 8))
        self.assertLess(binfo["keep_leak"], 1e-13)
        self.assertLess(binfo["target_resid_rel"], 0.95)

    def test_tactic_synthesizer_and_forbidden_filter(self):
        fam_p = np.zeros(8, dtype=np.float32)
        fam_p[FAM_TO_ID["exact_apply"]] = 0.7
        fam_p[FAM_TO_ID["rw"]] = 0.2
        prem_p = np.zeros(N_NODES, dtype=np.float32)
        cm = np.zeros(N_NODES, dtype=bool)
        is_loc = np.zeros(N_NODES, dtype=bool)
        names = [""] * N_NODES
        cm[1] = True; is_loc[1] = True; names[1] = "hx"; prem_p[1] = 0.9
        cm[12] = True; names[12] = "smul_eq_zero"; prem_p[12] = 0.8
        cm[13] = True; names[13] = "sorry"; prem_p[13] = 0.99  # must be blocked!
        tacs = synthesize_tactics(fam_p, prem_p, cm, names, is_loc, beam=8)
        self.assertTrue(len(tacs) >= 4)
        self.assertIn("exact hx", tacs[:3])
        for t in tacs:
            self.assertIsNone(FORBIDDEN.search(t))


if __name__ == "__main__":
    unittest.main()
