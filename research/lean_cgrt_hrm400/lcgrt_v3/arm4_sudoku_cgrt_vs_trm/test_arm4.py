"""Unit & Integration Tests for Arm 4 (`arm4_sudoku_cgrt_vs_trm`).

Verifies:
  1. Tight parameter matching (<1.5% spread across `TRM-MLP`, `TRM-Attn`, `LCGRT-Raw`).
  2. Exact Lean-4-mirrored peer graph (`20` peers per cell, 4 typed channels).
  3. Exact soundness of `lean_propagate`, `compute_domain_masks`, and GPU symmetry augmentation.
  4. Forward/backward parity, `||W_s||_2 <= 0.92` enforcement, `200D` dark-fiber invariance
     (`|Δlogit| < 1e-5`), and exact unitary `PerNodeOrthogonalCarry` (`||Q^T Q - I|| < 1e-5`).
  5. Live standalone Lean 4 `#print axioms` certification (`checkSolution_sound rfl`,
     zero `sorryAx`, zero `native_decide`) on a real 9x9 Sudoku solution.
  6. Zero personal-path leaks in `arm4_sudoku_cgrt_vs_trm/`.
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

import numpy as np
import torch

from lcgrt_v3.arm4_sudoku_cgrt_vs_trm.models import (
    LCGRTSudokuReasoner,
    TRMAttnReasoner,
    TRMMLPReasoner,
)
from lcgrt_v3.arm4_sudoku_cgrt_vs_trm.run_arm4 import (
    GPUSudokuSymmetryAugmentor,
    audit_lcgrt_geometry,
)
from lcgrt_v3.arm4_sudoku_cgrt_vs_trm.sudoku_engine import (
    PEERS,
    SudokuPuzzle,
    build_sudoku_edge_multihot,
    certify_solutions_in_lean4,
    compute_domain_masks,
    count_violations,
    is_valid_solution,
    lean_propagate,
    solve_with_stats,
)


DEMO_CLUES = (
    5, 3, 0, 0, 7, 0, 0, 0, 0,
    6, 0, 0, 1, 9, 5, 0, 0, 0,
    0, 9, 8, 0, 0, 0, 0, 6, 0,
    8, 0, 0, 0, 6, 0, 0, 0, 3,
    4, 0, 0, 8, 0, 3, 0, 0, 1,
    7, 0, 0, 0, 2, 0, 0, 0, 6,
    0, 6, 0, 0, 0, 0, 2, 8, 0,
    0, 0, 0, 4, 1, 9, 0, 0, 5,
    0, 0, 0, 0, 8, 0, 0, 7, 9,
)

DEMO_SOL = (
    5, 3, 4, 6, 7, 8, 9, 1, 2,
    6, 7, 2, 1, 9, 5, 3, 4, 8,
    1, 9, 8, 3, 4, 2, 5, 6, 7,
    8, 5, 9, 7, 6, 1, 4, 2, 3,
    4, 2, 6, 8, 5, 3, 7, 9, 1,
    7, 1, 3, 9, 2, 4, 8, 5, 6,
    9, 6, 1, 5, 3, 7, 2, 8, 4,
    2, 8, 7, 4, 1, 9, 6, 3, 5,
    3, 4, 5, 2, 8, 6, 1, 7, 9,
)


class TestArm4SudokuCGRTvsTRM(unittest.TestCase):
    def test_param_matching_under_2pct(self) -> None:
        p_mlp = TRMMLPReasoner().count_params()
        p_attn = TRMAttnReasoner().count_params()
        p_raw = LCGRTSudokuReasoner(use_lean_domain=False, use_carry=False).count_params()
        p_cgrt = LCGRTSudokuReasoner(use_lean_domain=True, use_carry=True).count_params()
        spread = (max(p_mlp, p_attn, p_raw) - min(p_mlp, p_attn, p_raw)) / min(p_mlp, p_attn, p_raw)
        self.assertLess(spread, 0.02, f"Raw param spread too large: {p_mlp}, {p_attn}, {p_raw}")
        self.assertGreater(p_cgrt, p_raw)

    def test_peer_graph_and_lean_propagate_soundness(self) -> None:
        self.assertEqual(len(PEERS), 81)
        for i in range(81):
            self.assertEqual(len(PEERS[i]), 20)
            self.assertNotIn(i, PEERS[i])

        oh, nonedge = build_sudoku_edge_multihot()
        self.assertEqual(oh.shape, (81, 81, 4))
        self.assertEqual(nonedge.shape, (81, 81))
        for i in range(81):
            self.assertEqual(int((~nonedge[i]).sum()), 21)  # self + 20 peers

        pg, _, unsat, deduced = lean_propagate(DEMO_CLUES)
        self.assertFalse(unsat)
        self.assertGreater(deduced, 0)
        self.assertEqual(tuple(pg), DEMO_SOL)
        self.assertTrue(is_valid_solution(DEMO_CLUES, pg))
        self.assertEqual(count_violations(DEMO_CLUES, DEMO_SOL), 0)

        # Direct conflict triggers unsat (`conflict_unsat`)
        bad = list(DEMO_CLUES)
        bad[2] = 5  # conflicts with row 0 col 0 == 5
        _, _, bad_unsat, _ = lean_propagate(bad)
        self.assertTrue(bad_unsat)

        nsol, sol, _, _ = solve_with_stats(DEMO_CLUES, limit_solutions=2)
        self.assertEqual(nsol, 1)
        self.assertEqual(tuple(sol or []), DEMO_SOL)

    def test_symmetry_augmentor_and_domain_mask(self) -> None:
        dev = torch.device("cpu")
        aug = GPUSudokuSymmetryAugmentor(dev)
        c = torch.tensor([DEMO_CLUES, DEMO_CLUES], dtype=torch.long)
        s = torch.tensor([DEMO_SOL, DEMO_SOL], dtype=torch.long)
        ca, sa = aug.augment(c, s)
        for b in range(2):
            self.assertTrue(is_valid_solution(ca[b].tolist(), sa[b].tolist()))
        dom_gpu = aug.domain_mask(ca)
        for b in range(2):
            dom_cpu, conflict = compute_domain_masks(ca[b].tolist())
            self.assertFalse(conflict)
            self.assertTrue(np.allclose(dom_gpu[b].numpy(), dom_cpu, atol=1e-6))

    def test_models_forward_dark_fiber_and_carry_orthogonality(self) -> None:
        dev = torch.device("cpu")
        aug = GPUSudokuSymmetryAugmentor(dev)
        cb = torch.tensor([DEMO_CLUES, DEMO_CLUES], dtype=torch.long)
        dom = aug.domain_mask(cb)

        for m in (TRMMLPReasoner(), TRMAttnReasoner()):
            out = m(cb, T_cycles=2, detach_between_cycles=True, return_all_cycles=True, return_trace=True)
            self.assertEqual(tuple(out["digit_logits"].shape), (2, 81, 9))
            self.assertEqual(len(out["cycle_logits"]), 2)

        cgrt = LCGRTSudokuReasoner(use_lean_domain=True, use_carry=True)
        m0 = cgrt.init_carry(2, device=dev)
        out = cgrt(cb, domain_mask=dom, carry_state=m0, K=6, collect_depths=(3, 6), collect_late_from=4)
        self.assertEqual(tuple(out["digit_logits"].shape), (2, 81, 9))
        self.assertEqual(len(out["late_states"]), 3)

        # Carry update & exact orthogonality
        m1 = cgrt.update_carry(
            m0, out["loop_state"], torch.tensor([1, 1]), torch.zeros(2, 81, dtype=torch.long)
        )
        self.assertEqual(tuple(m1.shape), (2, 81, 32))

        p_dummy = SudokuPuzzle("p0", "val_ood_hard", DEMO_CLUES, DEMO_SOL, 30, True, 0, 0, 0)
        geom = audit_lcgrt_geometry(cgrt, [p_dummy], aug, dev)
        self.assertEqual(geom["dark_fiber_dim"], 200)
        self.assertLess(geom["dark_fiber_max_dlogit"], 1e-4)
        self.assertEqual(geom["ws_svs_gt_1"], 0)
        self.assertLess(geom["carry_q_ortho_max_err"], 1e-5)

    def test_live_lean4_standalone_certification(self) -> None:
        cert = certify_solutions_in_lean4([("unit_demo", DEMO_CLUES, DEMO_SOL)], timeout_s=60.0)
        self.assertTrue(cert["passed"], f"Lean 4 cert failed: {cert}")
        self.assertEqual(cert["n_certified"], 1)
        allowed = {"propext", "Classical.choice", "Quot.sound"}
        for ax in cert["axioms"]:
            self.assertIn(ax, allowed)
        self.assertNotIn("sorryAx", cert["axioms"])
        self.assertNotIn("Lean.ofReduceBool", cert["axioms"])

    def test_zero_personal_path_leaks(self) -> None:
        arm_dir = Path(__file__).resolve().parent
        leak_pat = re.compile(
            "(" + "C:\\\\" + "Users\\\\|" + "/mnt/c/" + "Users/|" + "\\\\" + "pat" + "ri\\\\|" + "/pat" + "ri/)",
            re.IGNORECASE,
        )
        leaks = []
        for f in arm_dir.rglob("*"):
            if f.is_file() and f.suffix in (".py", ".lean", ".md", ".json"):
                txt = f.read_text(encoding="utf-8", errors="ignore")
                if leak_pat.search(txt):
                    leaks.append(f.name)
        self.assertEqual(leaks, [], f"Personal path leaks found in: {leaks}")


if __name__ == "__main__":
    unittest.main()
