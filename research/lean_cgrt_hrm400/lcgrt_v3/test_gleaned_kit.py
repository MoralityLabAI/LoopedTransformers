"""Unit tests for gleaned & bug-fixed primitives in `lcgrt_v3/gleaned_kit.py`."""
from __future__ import annotations

import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from lcgrt_v3.common import ContractiveAdapter, SandwichBlock
from lcgrt_v3.gleaned_kit import (
    AdaptiveStopConfig,
    KernelStepOutcome,
    NonNegativePUPolicyLoss,
    OUTCOME_BACKTRACK,
    OUTCOME_ERR,
    OUTCOME_OK,
    PerNodeOrthogonalCarry,
    SafeKernelNegativeMiner,
    SoftQuarantineFrontier,
    UnboundedLyapunovLoss,
    backward_with_depth_conflict_projection,
    late_angular_coherence_loss,
    run_adaptive_loop,
)


class TestGleanedKit(unittest.TestCase):
    def test_nnpu_policy_loss_variable_graph_masks(self) -> None:
        torch.manual_seed(0)
        loss_fn = NonNegativePUPolicyLoss()
        logits = torch.randn(4, 12, requires_grad=True)
        valid = torch.zeros(4, 12, dtype=torch.bool)
        valid[:, :8] = True
        pos = torch.zeros(4, 12, dtype=torch.bool)
        neg = torch.zeros(4, 12, dtype=torch.bool)
        pos[:, 0] = True
        neg[:, 1:3] = True
        # Invalid padded positions must not affect gradient
        logits_bad = logits.detach().clone().requires_grad_(True)
        with torch.no_grad():
            logits_bad[:, 8:] = 1e6
        l1 = loss_fn(logits, pos, neg, valid_mask=valid)
        l2 = loss_fn(logits_bad, pos, neg, valid_mask=valid)
        self.assertAlmostEqual(float(l1.item()), float(l2.item()), places=6)
        l1.backward()
        self.assertEqual(float(logits.grad[:, 8:].abs().max().item()), 0.0)
        self.assertGreater(float(logits.grad[:, :8].abs().max().item()), 0.0)

    def test_per_node_orthogonal_carry_is_exact_unitary_and_node_local(self) -> None:
        torch.manual_seed(1)
        carry = PerNodeOrthogonalCarry(d_model=32, d_carry=16)
        Q = carry.q_orth.weight.detach()
        orth_err = float((Q.T @ Q - torch.eye(16)).abs().max().item())
        self.assertLess(orth_err, 1e-5)

        B, N = 2, 6
        m0 = carry.init_state(B, N, torch.device("cpu"))
        h = torch.randn(B, N, 32)
        evt = torch.zeros(B, N, dtype=torch.long)
        evt[:, 2] = 3  # mark ONLY node 2 as dead-end
        m1 = carry(m0, h, torch.tensor([OUTCOME_ERR, OUTCOME_BACKTRACK]), evt, gamma_cap=0.35)
        # Node 2 carries distinct dead-end memory vs untouched node 3
        self.assertGreater(float((m1[:, 2] - m1[:, 3]).norm().item()), 1e-3)
        # Zero-write step preserves exact L2 norm via unitary Q
        m2 = carry(m1, h, torch.tensor([OUTCOME_OK, OUTCOME_OK]), torch.zeros(B, N, dtype=torch.long), gamma_cap=0.0)
        norm_drift = float((m2.norm(dim=-1) - m1.norm(dim=-1)).abs().max().item())
        self.assertLess(norm_drift, 1e-5)
        # Multi-step BPTT gradient flows to carry weights
        m2.pow(2).mean().backward()
        grad_norm = sum(p.grad.norm().item() for p in carry.parameters() if p.grad is not None)
        self.assertGreater(grad_norm, 0.0)

    def test_pcgrad_resolves_opposing_early_late_gradients(self) -> None:
        w = nn.Parameter(torch.tensor([1.0, 0.0]))
        # Opposing objectives: early wants -w[0] + w[1], late wants +w[0]
        loss_early = -w[0] + 0.5 * w[1]
        loss_late = w[0]
        cos_g = backward_with_depth_conflict_projection(loss_early, loss_late, [w], project=True)
        self.assertLess(cos_g, 0.0)
        # Projected gradient must have nonnegative dot product with late gradient [1, 0]
        self.assertGreaterEqual(float(w.grad[0].item()), 0.999)
        self.assertAlmostEqual(float(w.grad[1].item()), 0.5, places=5)
        # Coherence loss is zero when aligned and positive on phase flip
        h1 = torch.tensor([[1.0, 0.0]])
        h_flip = torch.tensor([[-1.0, 0.0]])
        self.assertEqual(float(late_angular_coherence_loss([h1, h1], coh_floor=0.35).item()), 0.0)
        self.assertGreater(float(late_angular_coherence_loss([h1, h_flip], coh_floor=0.35).item()), 1.0)

    def test_unbounded_lyapunov_no_ood_saturation(self) -> None:
        lyap = UnboundedLyapunovLoss(desc_margin=0.5, asc_margin=0.5)
        # Deep OOD distances 12.0 -> 11.0 (good) vs 12.0 -> 12.0 (bad decoy)
        v_cur = torch.tensor([12.0, 14.0], requires_grad=True)
        v_tgt = torch.tensor([12.0, 14.0])
        v_pos_bad = torch.tensor([12.2, 13.9])   # fails to descend by 0.5
        v_neg_bad = torch.tensor([11.8, 14.1])   # fails to ascend by 0.5
        loss = lyap(
            v_cur, v_tgt,
            v_next_pos=v_pos_bad, has_pos_edge=torch.ones(2),
            v_next_neg=v_neg_bad, has_neg_edge=torch.ones(2),
        )
        self.assertGreater(float(loss.item()), 0.5)
        loss.backward()
        self.assertTrue(bool(torch.isfinite(v_cur.grad).all()))

    def test_adaptive_loop_exact_parity_with_sandwich_block(self) -> None:
        torch.manual_seed(4)
        D = 32
        ad = ContractiveAdapter(D, ws_init_scale=0.75, we_init_scale=0.50, init_mode="identity")
        core = SandwichBlock(D, heads=4, exec_depth=8)
        head = nn.Linear(D, 5)
        vhead = nn.Linear(D, 1)
        bhead = nn.Linear(D, 1)
        e = torch.randn(4, 6, D)

        def step_fn(s_sub, e_sub, idx):
            return core(ad(s_sub, e_sub))

        def readout_fn(s_sub, idx):
            h = s_sub.mean(dim=1)
            return head(h), F.softplus(vhead(h).squeeze(-1)), torch.sigmoid(bhead(h).squeeze(-1))

        # Force early stop on row 0 via relaxed thresholds
        cfg = AdaptiveStopConfig(k_min=2, k_max=8, cos_stop_thresh=0.5, dv_stop_thresh=5.0, margin_stop_thresh=0.0)
        res = run_adaptive_loop(e, step_fn, readout_fn, cfg)
        self.assertTrue(bool((res.k_used < 8).any()))

        # Verify exact numerical parity for every row against running that row alone for its k_used
        for i in range(4):
            s_ref = torch.zeros(1, 6, D)
            for _ in range(int(res.k_used[i].item())):
                s_ref = core(ad(s_ref, e[i:i+1]))
            lg_ref, v_ref, bot_ref = readout_fn(s_ref, torch.tensor([i]))
            self.assertLess(float((res.logits[i] - lg_ref[0]).abs().max().item()), 1e-5)
            self.assertLess(float((res.v_pred[i] - v_ref[0]).abs().item()), 1e-5)

    def test_soft_quarantine_rescue_and_bugfixed_child_deadend_miner(self) -> None:
        # 1. Quarantine rescue
        fr = SoftQuarantineFrontier(bot_prune_thresh=0.75, allow_rescue=True)
        fr.push(1.0, "solvable_false_pos", bot_prob=0.90, depth=1)
        fr.push(2.0, "normal_node", bot_prob=0.10, depth=1)
        self.assertEqual(fr.pop_batch(1), ["normal_node"])
        self.assertEqual(fr.pop_batch(1), ["solvable_false_pos"])
        self.assertEqual(fr.pruned_count, 1)
        self.assertEqual(fr.rescued_count, 1)

        # 2. Bug #5 regression: child is solvable by child's OWN action ("child_win"),
        # even though parent's top actions ("p_act0", "p_act1") all error on child!
        class MockKernel:
            def apply_tactic(self, sid, act):
                if sid == "root" and act == "to_good_child":
                    return KernelStepOutcome("ok", "good_child", "h_good", {"menu": ["child_win"]})
                if sid == "root" and act == "to_dead_child":
                    return KernelStepOutcome("ok", "dead_child", "h_dead", {"menu": ["bad1", "bad2"]})
                if sid == "good_child" and act == "child_win":
                    return KernelStepOutcome("solved")
                return KernelStepOutcome("err")

        miner = SafeKernelNegativeMiner(
            MockKernel(),
            child_candidates_fn=lambda raw: raw["menu"],
            probe_top_m=3,
            deadend_probe_k=4,
        )
        out = miner.mine_state("root", "h_root", {"h_root"}, ["to_good_child", "to_dead_child"])
        # Good child MUST remain unlabeled (NOT falsely marked dead-end!)
        self.assertIn("to_good_child", out["still_unlabeled"])
        self.assertNotIn("to_good_child", out["confirmed_neg"])
        # True dead child IS confirmed negative and buffered
        self.assertIn("to_dead_child", out["confirmed_neg"])
        self.assertEqual(len(miner.dead_end_buffer), 1)


if __name__ == "__main__":
    unittest.main()
