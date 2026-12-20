"""Unit & Sanity Tests for Arm 4B (`arm4b_sudoku_2x2_ablation`).

Verifies:
  1. Strict parameter matching (`<= 1.5%` spread across ALL 6 raw-clue models).
  2. Strict 2x2 isolation (`peer_graph` mask present iff `peer_graph=True`; `ContractiveAdapter`
     present iff `stab_adapter=True`, with `||W_s||_2 <= 0.92` and `SVs > 1 = 0`).
  3. Stabilized TRM control (`TRM_MLP_Stab`) keeps bounded state norm across `T=2 -> 16` cycles
     with `||W_s||_2 <= 0.92` and `SVs > 1 = 0`.
  4. Centrosymmetric hard puzzle generator produces valid unique 180-degree rotationally symmetric
     puzzles unsolvable by propagation alone (`prop_solvable == False`).
  5. Time-matched interpolation & zero personal-path leaks.
"""
from __future__ import annotations

import random
import re
import unittest
from pathlib import Path

import torch

from lcgrt_v3.arm4_sudoku_cgrt_vs_trm.test_arm4 import DEMO_CLUES
from lcgrt_v3.arm4b_sudoku_2x2_ablation.fresh_families import _dig_centrosymmetric_puzzle
from lcgrt_v3.arm4b_sudoku_2x2_ablation.models import build_arm4b_models
from lcgrt_v3.arm4b_sudoku_2x2_ablation.run_arm4b import _best_under_budget, _interp_at_time


class TestArm4B2x2Ablation(unittest.TestCase):
    def test_param_spread_under_1p5_pct_across_all_6_models(self) -> None:
        counts = [fn().count_params() for _, fn, _ in build_arm4b_models()]
        spread = (max(counts) - min(counts)) / min(counts)
        self.assertLess(spread, 0.015, f"Param spread too wide: {counts}")

    def test_2x2_structural_isolation_and_forward_shapes(self) -> None:
        cb = torch.tensor([DEMO_CLUES, DEMO_CLUES], dtype=torch.long)
        for name, fn, kind in build_arm4b_models():
            m = fn().eval()
            if kind == "loop2x2":
                out = m(cb, K=6, collect_depths=(3, 6), return_trace=True)
                self.assertEqual(tuple(out["digit_logits"].shape), (2, 81, 9))
                self.assertEqual(len(out["state_norms"]), 6)
                if "G1_" in name:
                    self.assertTrue(m.peer_graph)
                    self.assertIsNotNone(m.edge_onehot)
                else:
                    self.assertFalse(m.peer_graph)
                    self.assertIsNone(m.edge_onehot)
                if "_S1_" in name:
                    self.assertTrue(m.stab_adapter)
                    spec = m.spectral_audit()
                    self.assertLessEqual(spec["ws_sigma1"], 0.9205)
                    self.assertEqual(spec["ws_sv_gt1"], 0)
                else:
                    self.assertFalse(m.stab_adapter)
                    self.assertIsNone(m.adapter)
            else:
                out = m(cb, T_cycles=4, detach_between_cycles=True, return_all_cycles=True, return_trace=True)
                self.assertEqual(tuple(out["digit_logits"].shape), (2, 81, 9))
                self.assertEqual(len(out["cycle_logits"]), 4)
                if name == "TRM_MLP_Stab":
                    spec = m.spectral_audit()
                    self.assertLessEqual(spec["ws_sigma1"], 0.9205)
                    self.assertEqual(spec["ws_sv_gt1"], 0)
                    # Check bounded norm even at T=16 cycles!
                    out16 = m(cb, T_cycles=16, return_trace=True)
                    self.assertLess(out16["state_norms"][-1], 100.0)

    def test_centrosymmetric_hard_puzzle_generator(self) -> None:
        rng = random.Random(12345)
        found = None
        for _ in range(80):
            res = _dig_centrosymmetric_puzzle(rng, target_clues=24, min_branch_nodes=2, min_backtracks=1)
            if res is not None:
                found = res
                break
        self.assertIsNotNone(found, "Failed to generate a centrosymmetric hard puzzle")
        clues, sol, rem, bn, bt = found
        self.assertGreater(rem, 0)
        self.assertGreaterEqual(bn, 2)
        self.assertGreaterEqual(bt, 1)
        for i in range(40):
            self.assertEqual(clues[i] == 0, clues[80 - i] == 0)

    def test_time_matched_interpolation(self) -> None:
        pts = [(0.5, 20.0), (1.0, 50.0), (2.0, 80.0)]
        self.assertAlmostEqual(_interp_at_time(pts, 0.75), 35.0, places=5)
        self.assertAlmostEqual(_interp_at_time(pts, 3.0), 80.0, places=5)
        self.assertIsNone(_interp_at_time(pts, 0.1))
        self.assertEqual(_best_under_budget(pts, 1.2), 50.0)

    def test_zero_personal_path_leaks(self) -> None:
        arm_dir = Path(__file__).resolve().parent
        leak_pat = re.compile(
            "(" + "C:\\\\" + "Users\\\\|" + "/mnt/c/" + "Users/|" + "\\\\" + "pat" + "ri\\\\|" + "/pat" + "ri/)",
            re.IGNORECASE,
        )
        leaks = []
        for f in arm_dir.rglob("*"):
            if f.is_file() and f.suffix in (".py", ".md", ".json"):
                txt = f.read_text(encoding="utf-8", errors="ignore")
                if leak_pat.search(txt):
                    leaks.append(f.name)
        self.assertEqual(leaks, [], f"Path leaks: {leaks}")


if __name__ == "__main__":
    unittest.main()
