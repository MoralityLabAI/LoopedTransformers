"""Regression checks for the historical Arm 4B audit. CPU only."""

import random
import unittest

import torch

from lcgrt_v3.arm4b_sudoku_2x2_ablation import audit_arm4b as audit
from lcgrt_v3.arm4b_sudoku_2x2_ablation.models import build_arm4b_models
from lcgrt_v3.common import ContractiveAdapter, SandwichBlock


class TestArm4BAudit(unittest.TestCase):
    def test_template_search_handles_both_orientations_from_clues(self):
        rng = random.Random(992)
        for _ in range(8):
            grid = audit.engine._generate_random_complete_grid(rng)
            for board in (grid, [grid[c * 9 + r] for r in range(9) for c in range(9)]):
                clues = [0 if i % 5 == 0 else v for i, v in enumerate(board)]
                self.assertEqual(audit.template_completion(clues), board)

    def test_unrelated_valid_grid_and_inconsistent_clues(self):
        grid = list(
            map(int, "534678912672195348198342567859761423426853791713924856961537284287419635345286179")
        )
        self.assertTrue(audit.engine.is_valid_solution([0] * 81, grid))
        self.assertIsNone(audit.template_completion(grid))
        self.assertIsNone(audit.template_completion([1, 1] + [0] * 79))

    def test_counts_and_replay(self):
        data = audit.read_json(audit.HERE / "summary.json")
        with torch.random.fork_rng(devices=[]):
            counts = {
                name: sum(p.numel() for p in make().parameters()) for name, make, _ in build_arm4b_models()
            }
        self.assertEqual(counts, data["param_counts"])
        self.assertEqual(audit.audit_cells(data)["seed_family_depth_rows"], 528)
        scores = audit.audit_budgets(data)
        self.assertEqual(scores["model_family_budget_cells"], 96)
        high = scores["deepest_measured_within_budget"]["t_K96"]
        self.assertEqual(high["TRM_MLP_Base"]["depth"], 16)
        self.assertEqual(high["TRM_MLP_Stab"]["ood_by_seed"], [123, 125, 124])
        self.assertEqual(audit.audit_receipts(data)["G0_S1_Dense_Stab"]["ood_by_seed"], [115, 116, 139])

    def test_replay_rejects_altered_results(self):
        data = audit.read_json(audit.HERE / "summary.json")
        data["per_seed"]["17"]["TRM_MLP_Base"]["eval"][audit.OOD[0]]["24"]["n_solved"] += 1
        with self.assertRaises(ValueError):
            audit.audit_cells(data)
        with self.assertRaises(ValueError):
            audit.audit_budgets(data)
        pool = data["lean4_solution_certification"]["pools"]["G0_S1_Dense_Stab_K96"]
        pool["chunks"][0]["n_certified"] -= 1
        with self.assertRaises(ValueError):
            audit.audit_receipts(data)

    @torch.no_grad()
    def test_adapter_bound_does_not_imply_block_contraction(self):
        # A constructed counterexample, never a measurement of a trained model.
        with torch.random.fork_rng(devices=[]):
            adapter = ContractiveAdapter(8, init_mode="identity")
            core = SandwichBlock(8, 1)
        adapter.weight.zero_()
        adapter.weight[:, :8].copy_(0.9 * torch.eye(8))
        core.attn.o.weight.zero_()
        core.mlp.w3.weight.zero_()
        zero = torch.zeros(1, 1, 8)
        x = zero.clone()
        x[0, 0, 0] = 1e-7
        self.assertLess(torch.linalg.matrix_norm(adapter.w_s, ord=2).item(), 0.92)
        gap = core(adapter(x, zero)) - core(adapter(zero, zero))
        self.assertGreater(gap.norm().item(), x.norm().item())
