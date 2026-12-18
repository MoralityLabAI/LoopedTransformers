"""Track 1B (BPD-CODA-01): Dissecting Basil's 7-layer coda (D_0..D_6) on AMD XDNA2 NPU.

Runs on frozen basil-1b-npu and basil-1b-tsd-npu (0 MiB GPU VRAM) via DeliHookBus:
  0. Native output parity verification with DeliHookBus hooks enabled.
  1. Intermediate coda logit-lens & representation trajectory (C_4, D_0..D_6):
     answer rank, logit margin, entropy, effective rank, im(P_head) vs ker(P_head) energy.
  2. Paired counterfactual state transplants on N=32 paired verifiable roots (16 matched pairs)
     using lsa/observability.py matched shams across 10+ intervention arms separating
     terminal readout (h_r -> logits_0) from outer-clock loophole synthesis (h_r -> m_1 -> P_2).
  3. Saw-style mechanistic coda compactification pilot B_phi(h_k) (train_24 / holdout_8,
     linear + 1-hidden MLP + CATLOOP-13 im/ker ablations) for k in {0, 1, 2, 3, 5, 7}
     evaluated under two separate live gates: (i) single-pass readout, (ii) multi-pass loophole.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lsa.observability import matched_sham
from npu_deli.basil_runner import BasilNPURunner, _layer_norm_nobias
from npu_deli.deli_hooks import DeliHookBus, SliceSite
from npu_deli.xdna2_backend import Xdna2DeliBackend


# ---------------------------------------------------------------------------
# N = 32 Paired Verifiable Roots (16 matched pairs across 4 families)
# First 12 pairs (24 roots) = train_24; last 4 pairs (8 roots, 1/family) = holdout_8
# ---------------------------------------------------------------------------

def build_paired_roots() -> List[Dict[str, Any]]:
    pairs: List[Tuple[str, str, str, str, str]] = [
        # (family, prompt_A, ans_A, prompt_B, ans_B)
        # --- varchain (4 pairs = 8 roots) ---
        (
            "varchain",
            "Compute the final value of z. Output ONLY the single integer.\nx = 3\ny = x + 4\nz = y + 2\nz =",
            "9",
            "Compute the final value of z. Output ONLY the single integer.\nx = 2\ny = x + 1\nz = y + 3\nz =",
            "6",
        ),
        (
            "varchain",
            "Compute the final value of z. Output ONLY the single integer.\na = 5\nb = a + 2\nz = b - 3\nz =",
            "4",
            "Compute the final value of z. Output ONLY the single integer.\na = 6\nb = a + 3\nz = b - 1\nz =",
            "8",
        ),
        (
            "varchain",
            "Compute the final value of z. Output ONLY the single integer.\np = 4\nq = p * 2\nz = q - 1\nz =",
            "7",
            "Compute the final value of z. Output ONLY the single integer.\np = 2\nq = p * 3\nz = q - 1\nz =",
            "5",
        ),
        (
            "varchain",
            "Compute the final value of z. Output ONLY the single integer.\nm = 7\nn = m - 4\nz = n * 2\nz =",
            "6",
            "Compute the final value of z. Output ONLY the single integer.\nm = 8\nn = m - 6\nz = n * 4\nz =",
            "8",
        ),
        # --- arithmetic (4 pairs = 8 roots) ---
        (
            "arithmetic",
            "Solve the arithmetic problem. Output ONLY the final integer.\n14 + 27 =",
            "41",
            "Solve the arithmetic problem. Output ONLY the final integer.\n19 + 36 =",
            "55",
        ),
        (
            "arithmetic",
            "Solve the arithmetic problem. Output ONLY the final integer.\n63 - 28 =",
            "35",
            "Solve the arithmetic problem. Output ONLY the final integer.\n74 - 29 =",
            "45",
        ),
        (
            "arithmetic",
            "Solve the arithmetic problem. Output ONLY the final integer.\n12 * 6 =",
            "72",
            "Solve the arithmetic problem. Output ONLY the final integer.\n13 * 7 =",
            "91",
        ),
        (
            "arithmetic",
            "Solve the arithmetic problem. Output ONLY the final integer.\n84 / 7 =",
            "12",
            "Solve the arithmetic problem. Output ONLY the final integer.\n96 / 6 =",
            "16",
        ),
        # --- boolean_repair (4 pairs = 8 roots) ---
        (
            "boolean_repair",
            "Evaluate the Boolean expression. Output ONLY True or False.\n(True AND False) OR True =",
            "True",
            "Evaluate the Boolean expression. Output ONLY True or False.\n(True AND False) OR False =",
            "False",
        ),
        (
            "boolean_repair",
            "Evaluate the Boolean expression. Output ONLY True or False.\nNOT (False OR False) AND True =",
            "True",
            "Evaluate the Boolean expression. Output ONLY True or False.\nNOT (True OR False) AND True =",
            "False",
        ),
        (
            "boolean_repair",
            "Evaluate the Boolean expression. Output ONLY True or False.\n(True XOR False) AND (NOT False) =",
            "True",
            "Evaluate the Boolean expression. Output ONLY True or False.\n(True XOR True) AND (NOT False) =",
            "False",
        ),
        (
            "boolean_repair",
            "Evaluate the Boolean expression. Output ONLY True or False.\n(False IMPLIES True) AND True =",
            "True",
            "Evaluate the Boolean expression. Output ONLY True or False.\n(True IMPLIES False) AND True =",
            "False",
        ),
        # --- gsm8k_short (4 pairs = 8 roots) ---
        (
            "gsm8k_short",
            "Solve the word problem. Output ONLY the final integer.\nSara has 5 apples and buys 4 more apples. How many apples does she have?",
            "9",
            "Solve the word problem. Output ONLY the final integer.\nSara has 3 apples and buys 2 more apples. How many apples does she have?",
            "5",
        ),
        (
            "gsm8k_short",
            "Solve the word problem. Output ONLY the final integer.\nA box holds 6 pens. How many pens are in 4 boxes?",
            "24",
            "Solve the word problem. Output ONLY the final integer.\nA box holds 5 pens. How many pens are in 3 boxes?",
            "15",
        ),
        (
            "gsm8k_short",
            "Solve the word problem. Output ONLY the final integer.\nTom had 15 coins and gave 7 coins away. How many coins remain?",
            "8",
            "Solve the word problem. Output ONLY the final integer.\nTom had 14 coins and gave 9 coins away. How many coins remain?",
            "5",
        ),
        (
            "gsm8k_short",
            "Solve the word problem. Output ONLY the final integer.\nA train travels 20 miles each hour for 3 hours. Total miles traveled?",
            "60",
            "Solve the word problem. Output ONLY the final integer.\nA train travels 10 miles each hour for 4 hours. Total miles traveled?",
            "40",
        ),
    ]

    # Mark last pair of each family (pair_idx % 4 == 3) as holdout_8 (root-disjoint!)
    roots: List[Dict[str, Any]] = []
    for pidx, (fam, pa, aa, pb, ab) in enumerate(pairs):
        split = "holdout" if (pidx % 4 == 3) else "train"
        roots.append(
            {
                "root_id": f"{fam}_{pidx:02d}_A",
                "pair_id": pidx,
                "partner_idx": len(roots) + 1,
                "family": fam,
                "split": split,
                "prompt": pa,
                "gold": aa,
                "donor_gold": ab,
            }
        )
        roots.append(
            {
                "root_id": f"{fam}_{pidx:02d}_B",
                "pair_id": pidx,
                "partner_idx": len(roots) - 1,
                "family": fam,
                "split": split,
                "prompt": pb,
                "gold": ab,
                "donor_gold": aa,
            }
        )
    return roots


def _kl_logits(logits_ref: torch.Tensor, logits_cmp: torch.Tensor) -> float:
    lp = F.log_softmax(logits_ref.float(), dim=-1)
    lq = F.log_softmax(logits_cmp.float(), dim=-1)
    p = lp.exp()
    return float((p * (lp - lq)).sum(dim=-1).mean().item())


def _entropy_logits(logits: torch.Tensor) -> float:
    lp = F.log_softmax(logits.float(), dim=-1)
    p = lp.exp()
    return float((-(p * lp)).sum(dim=-1).mean().item())


def _effective_rank(mat_2d: torch.Tensor) -> float:
    # mat_2d: [S, D]
    s = torch.linalg.svdvals(mat_2d.float())
    p = s.pow(2)
    p = p / p.sum().clamp_min(1e-12)
    h = -(p * p.clamp_min(1e-12).log()).sum().item()
    return float(math.exp(h))


def compute_head_subspace(runner: BasilNPURunner) -> Dict[str, Any]:
    """Compute exact eigendecomposition of G = W_head^T W_head (2048x2048) for im/ker(P_head)."""
    q4m = runner.store.manifest.get("q4_matrices", {})
    lm_candidates = [k for k, v in q4m.items() if v["shape"][0] == runner.vocab_size]
    if not lm_candidates:
        raise KeyError(f"Could not find lm_head matrix with vocab={runner.vocab_size} in {list(q4m.keys())[-5:]}")
    lm_name = lm_candidates[0]
    w = runner.store.dequant_matrix_cpu(lm_name).float()  # [V, D]
    D = w.shape[1]
    G = torch.zeros((D, D), dtype=torch.float64)
    for s0 in range(0, w.shape[0], 8192):
        blk = w[s0 : min(s0 + 8192, w.shape[0])].double()
        G += blk.T @ blk
    evals, evecs = torch.linalg.eigh(G)  # ascending order
    evals = evals.clamp_min(0.0).flip(0)
    evecs = evecs.flip(1).float()  # columns are eigenvectors, descending eigenvalue
    cum = evals.cumsum(0) / evals.sum().clamp_min(1e-12)
    r90 = int((cum < 0.90).sum().item()) + 1
    r95 = int((cum < 0.95).sum().item()) + 1
    # Top-64 readout rows for matched_sham O matrix
    O_64 = evecs[:, :64].T.contiguous()  # [64, D]
    return {
        "evecs": evecs,  # [D, D]
        "evals": evals.float(),
        "r90": r90,
        "r95": r95,
        "U_im90": evecs[:, :r90].contiguous(),
        "U_ker90": evecs[:, r90:].contiguous(),
        "U_im256": evecs[:, :256].contiguous(),
        "O_64": O_64,
        "sigma1": float(evals[0].sqrt().item()),
        "sigma_min": float(evals[-1].sqrt().item()),
        "eff_rank_head": float(math.exp(-((evals / evals.sum()) * (evals / evals.sum()).clamp_min(1e-12).log()).sum().item())),
    }


def project_readout_logits(runner: BasilNPURunner, h: torch.Tensor, sigma_val: float) -> torch.Tensor:
    """Apply Basil's exact FinalAdaLN + lm_head to an intermediate state h [B, S, D]."""
    out = _layer_norm_nobias(h.float(), runner._final_norm_w)
    if runner.adaLN:
        sig_t = torch.full((h.shape[0],), float(sigma_val), dtype=torch.float32)
        base_cond = F.silu(runner._conditioning(sig_t))
        f_mod = F.linear(base_cond, runner._final_ada_w, runner._final_ada_b)
        shift_f, scale_f = f_mod.unsqueeze(1).chunk(2, dim=-1)
        out = out * (1.0 + scale_f) + shift_f
    return runner.store.lm_head(out, use_npu=runner.use_npu)


def _gold_token_id(tok: Any, answer_str: str) -> int:
    ids = tok.encode_text(answer_str)
    return int(ids[0])


def fit_ridge(X: torch.Tensor, Y: torch.Tensor, lam: float) -> Tuple[torch.Tensor, torch.Tensor]:
    """Closed-form ridge regression Y ~ X @ W + b with L2 penalty lam on W."""
    xm = X.mean(dim=0, keepdim=True)
    ym = Y.mean(dim=0, keepdim=True)
    Xc = (X - xm).double()
    Yc = (Y - ym).double()
    D = Xc.shape[1]
    A = Xc.T @ Xc + lam * torch.eye(D, dtype=torch.float64)
    W = torch.linalg.solve(A, Xc.T @ Yc).float()
    b = (ym.float() - xm.float() @ W).squeeze(0)
    return W, b


def fit_residual_mlp(X_tr: torch.Tensor, Y_tr: torch.Tensor, hidden: int = 512, steps: int = 250, seed: int = 42) -> nn.Module:
    torch.manual_seed(seed)
    D = X_tr.shape[1]

    class _ResAdapter(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(D)
            self.fc1 = nn.Linear(D, hidden)
            self.fc2 = nn.Linear(hidden, D)
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + self.fc2(F.gelu(self.fc1(self.norm(x))))

    model = _ResAdapter()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
    X_f = X_tr.float()
    Y_f = Y_tr.float()
    for _ in range(steps):
        opt.zero_grad()
        pred = model(X_f)
        loss = F.mse_loss(pred, Y_f)
        loss.backward()
        opt.step()
    model.eval()
    return model


def run_model_coda_dissection(model_dir: Path, model_tag: str, backend: Xdna2DeliBackend) -> Dict[str, Any]:
    print(f"\n================ BPD-CODA-01: {model_tag} ================", flush=True)
    t_start = time.perf_counter()
    runner = BasilNPURunner(model_dir, backend=backend, use_npu=True, fast_mode=False)
    tok = runner.tokenizer
    roots = build_paired_roots()

    try:
        # 0. Compute head subspace im(P_head) vs ker(P_head)
        sub = compute_head_subspace(runner)
        print(
            f"[{model_tag}] W_head subspace: r90={sub['r90']}/2048, r95={sub['r95']}/2048, "
            f"eff_rank={sub['eff_rank_head']:.1f}, sigma1={sub['sigma1']:.3f}",
            flush=True,
        )

        # Prepare prompts, caches, fixed seeds, and answer token IDs
        alpha0 = torch.tensor([0.05], dtype=torch.float32)  # t=0 high noise (sigma=2.996)
        sigma0 = float(-math.log(0.05))
        alpha1 = torch.tensor([0.45], dtype=torch.float32)  # t=1 mid noise (sigma=0.799)
        sigma1 = float(-math.log(0.45))

        prepared: List[Dict[str, Any]] = []
        for idx, r in enumerate(roots):
            pids = tok.build_prompt(r["prompt"], reserve=32, think=False, align_block=32)
            p_len = len(pids)
            block_index = p_len // 32
            cache = runner.create_cache(n_loops=4, initial_cap=max(256, p_len + 64))
            runner.extend_x0_cache(torch.tensor([pids], dtype=torch.long), p_len, cache, n_loops=4)

            g_tok = torch.Generator().manual_seed(1000 + r["pair_id"])
            x0_toks = torch.randint(0, runner.vocab_size, (1, 32), dtype=torch.long, generator=g_tok)
            g_n0 = torch.Generator().manual_seed(2000 + r["pair_id"])
            noise0 = torch.randn((1, 32, runner.hidden_size), dtype=torch.float32, generator=g_n0) * (runner.hidden_size ** -0.5)
            g_n1 = torch.Generator().manual_seed(3000 + r["pair_id"])
            noise1 = torch.randn((1, 32, runner.hidden_size), dtype=torch.float32, generator=g_n1) * (runner.hidden_size ** -0.5)

            prepared.append(
                {
                    **r,
                    "idx": idx,
                    "prompt_ids": pids,
                    "block_index": block_index,
                    "cache": cache,
                    "x0_toks": x0_toks,
                    "noise0": noise0,
                    "noise1": noise1,
                    "gold_id": _gold_token_id(tok, r["gold"]),
                    "donor_gold_id": _gold_token_id(tok, r["donor_gold"]),
                }
            )

        # Verify DeliHookBus native parity on root 0
        p0 = prepared[0]
        logits_no_hook, lat_no_hook = runner.forward_block_logits(
            p0["x0_toks"], p0["block_index"], alpha0, p0["cache"], n_loops=4, hooks=None, loop_init_noise=p0["noise0"]
        )
        hb_chk = DeliHookBus()
        hb_chk.add_capture(lambda s: s.sublayer in ("resid_post", "loop_boundary", "final_norm"), last_token_only=False)
        logits_hook, lat_hook = runner.forward_block_logits(
            p0["x0_toks"], p0["block_index"], alpha0, p0["cache"], n_loops=4, hooks=hb_chk, loop_init_noise=p0["noise0"]
        )
        parity_cos = float(F.cosine_similarity(logits_no_hook.reshape(-1), logits_hook.reshape(-1), dim=0).item())
        parity_lat_cos = float(F.cosine_similarity(lat_no_hook.reshape(-1), lat_hook.reshape(-1), dim=0).item())
        parity_top1 = bool((logits_no_hook.argmax(-1) == logits_hook.argmax(-1)).all().item())
        hook_parity = {
            "logit_cosine": round(parity_cos, 6),
            "latent_cosine": round(parity_lat_cos, 6),
            "top1_all32_match": parity_top1,
            "captured_sites": len(hb_chk.captures),
            "expected_sites": 2 + 4 * 5 + 7 + 8 + 1,  # 29 resid_post + 4 loop_entry + 4 loop_exit + 1 final_norm = 38
        }
        print(f"[{model_tag}] Hook parity: {hook_parity}", flush=True)
        assert parity_cos > 0.999, f"Hook parity failed: {hook_parity}"

        # 1. Capture Pass-0 (t=0) & Pass-1 (t=1) baseline trajectories across all N=32 roots
        coda_keys = ["C4", "D0", "D1", "D2", "D3", "D4", "D5", "D6"]
        traj_metrics: Dict[str, List[Dict[str, float]]] = {k: [] for k in coda_keys}
        base_records: List[Dict[str, Any]] = []

        U_im = sub["U_im90"]
        U_ker = sub["U_ker90"]

        for item in prepared:
            hb = DeliHookBus()
            hb.add_capture(
                lambda s: (s.stage == "core" and s.layer_idx == 6 and s.loop_idx == 3 and s.sublayer == "resid_post")
                or (s.stage == "coda" and s.sublayer == "resid_post"),
                last_token_only=False,
            )
            logits0, m1 = runner.forward_block_logits(
                item["x0_toks"], item["block_index"], alpha0, item["cache"], n_loops=4, hooks=hb, loop_init_noise=item["noise0"]
            )
            # Extract [1, 32, 2048] states for C4, D0..D6
            states: Dict[str, torch.Tensor] = {}
            for site, tensor in hb.captures.items():
                if site.stage == "core":
                    states["C4"] = tensor.float()
                elif site.stage == "coda":
                    states[f"D{site.layer_idx - 7}"] = tensor.float()
            assert len(states) == 8, f"Expected 8 coda-trajectory states, got {list(states.keys())}"

            # Construct Pass-1 partially denoised input x1 (commit top-1 at positions where confidence > 0.5 else keep x0,
            # EXCEPT always leave pos 0 as noisy x0_toks[0,0] so Pass-1 genuinely relies on loophole + context for pos 0!)
            probs0 = F.softmax(logits0[0].float(), dim=-1)
            max_p0, pred0 = probs0.max(dim=-1)
            x1_toks = item["x0_toks"].clone()
            # Keep pos 0 noisy (uncommitted) to test loophole transport into pos 0, commit high-conf tokens at pos 1..31
            commit_mask = max_p0 > 0.35
            commit_mask[0] = False
            x1_toks[0, commit_mask] = pred0[commit_mask]

            # Pass-1 baseline with true m1
            logits1, m2 = runner.forward_block_logits(
                x1_toks, item["block_index"], alpha1, item["cache"], latent=m1, n_loops=4, hooks=None, loop_init_noise=item["noise1"]
            )

            # Stale loophole from an extreme high-noise pass (alpha=0.001, sigma=6.91)
            _, m_stale = runner.forward_block_logits(
                item["x0_toks"],
                item["block_index"],
                torch.tensor([0.001], dtype=torch.float32),
                item["cache"],
                n_loops=4,
                hooks=None,
                loop_init_noise=item["noise0"],
            )

            # Intermediate logit-lens across C4, D0..D6 at pos 0 (answer slot) + block effective rank + im/ker energy
            final_l0 = logits0[0, 0].float()
            gid = item["gold_id"]
            did = item["donor_gold_id"]
            for ck in coda_keys:
                st_t = states[ck]  # [1, 32, D]
                h_pos0 = st_t[0, 0]  # [D]
                im_e = float((U_im.T @ h_pos0).pow(2).sum().item())
                ker_e = float((U_ker.T @ h_pos0).pow(2).sum().item())
                tot_e = max(im_e + ker_e, 1e-12)
                erank = _effective_rank(st_t[0])

                if ck == "D6":
                    l_pos0 = final_l0
                else:
                    l_pos0 = project_readout_logits(runner, st_t[:, :1, :], sigma0)[0, 0].float()

                # Gold rank (1-indexed)
                g_val = float(l_pos0[gid].item())
                rank = int((l_pos0 > g_val).sum().item()) + 1
                # Margin vs best other token
                l_other = l_pos0.clone()
                l_other[gid] = -1e9
                margin_best = g_val - float(l_other.max().item())
                margin_donor = g_val - float(l_pos0[did].item())
                ent = _entropy_logits(l_pos0)
                kl_fin = _kl_logits(final_l0, l_pos0)
                top1_ok = int(l_pos0.argmax().item() == gid)
                traj_metrics[ck].append(
                    {
                        "gold_rank": float(rank),
                        "gold_mrr": 1.0 / rank,
                        "margin_vs_best_other": margin_best,
                        "margin_vs_donor": margin_donor,
                        "entropy": ent,
                        "kl_to_D6": kl_fin,
                        "top1_gold": float(top1_ok),
                        "eff_rank": erank,
                        "im_head_frac": im_e / tot_e,
                        "ker_head_frac": ker_e / tot_e,
                        "state_norm": float(h_pos0.norm().item()),
                    }
                )

            base_records.append(
                {
                    "item": item,
                    "states": states,
                    "logits0": logits0,
                    "m1": m1,
                    "m_stale": m_stale,
                    "x1_toks": x1_toks,
                    "logits1": logits1,
                }
            )

        # Aggregate trajectory summary
        trajectory_summary = {}
        print(f"\n[{model_tag}] Intermediate Coda Trajectory (mean over N=32):", flush=True)
        for ck in coda_keys:
            rows = traj_metrics[ck]
            agg = {m: round(float(np.mean([r[m] for r in rows])), 5) for m in rows[0]}
            agg["gold_rank_median"] = round(float(np.median([r["gold_rank"] for r in rows])), 2)
            trajectory_summary[ck] = agg
            print(
                f"  {ck}: rank_med={agg['gold_rank_median']:6.1f}  MRR={agg['gold_mrr']:.3f}  "
                f"top1={agg['top1_gold']:.3f}  margin_d={agg['margin_vs_donor']:+6.2f}  "
                f"H={agg['entropy']:.3f}  KL->D6={agg['kl_to_D6']:.3f}  "
                f"erank={agg['eff_rank']:.2f}  im={agg['im_head_frac']:.3f}  ker={agg['ker_head_frac']:.3f}",
                flush=True,
            )

        # 2. Paired Counterfactual State Transplants (11 arms across N=32)
        print(f"\n[{model_tag}] Running 11-arm Paired Counterfactual Transplants (N=32)...", flush=True)
        arms = [
            "BASELINE",
            "SAME_ROOT_SHAM_D2",
            "SAME_ROOT_SHAM_LOOPHOLE",
            "FULL_COMPATIBLE_STATE_SWAP",
            "CORE_EXIT_SWAP",
            "CODA_MID_SWAP_D2",
            "CODA_MID_SWAP_D4",
            "ZERO_LOOPHOLE",
            "STALE_LOOPHOLE",
            "SHUFFLED_LOOPHOLE",
            "LOOPHOLE_STATE_SWAP",
            "NORM_MATCHED_RANDOM_CORE",
            "NORM_MATCHED_RANDOM_LOOPHOLE",
        ]
        arm_rows: Dict[str, List[Dict[str, float]]] = {a: [] for a in arms}
        O_64 = sub["O_64"]

        for i, rec in enumerate(base_records):
            item = rec["item"]
            donor = base_records[item["partner_idx"]]
            gid = item["gold_id"]
            did = item["donor_gold_id"]
            l0_base = rec["logits0"][0, 0].float()
            l1_base = rec["logits1"][0, 0].float()
            base_gap0 = float((l0_base[did] - l0_base[gid]).item())
            base_gap1 = float((l1_base[did] - l1_base[gid]).item())
            top1_0_base = int(l0_base.argmax().item())
            top1_1_base = int(l1_base.argmax().item())

            def _eval_pair(arm_name: str, l0_cur: torch.Tensor, l1_cur: torch.Tensor, sham_ok: float = 1.0) -> None:
                l0f = l0_cur[0, 0].float()
                l1f = l1_cur[0, 0].float()
                kl0 = _kl_logits(l0_base, l0f)
                kl1 = _kl_logits(l1_base, l1f)
                flip0 = float(int(l0f.argmax().item()) != top1_0_base)
                flip1 = float(int(l1f.argmax().item()) != top1_1_base)
                gold0 = float(int(l0f.argmax().item()) == gid)
                gold1 = float(int(l1f.argmax().item()) == gid)
                donor_top0 = float(int(l0f.argmax().item()) == did)
                donor_top1 = float(int(l1f.argmax().item()) == did)
                donor_beats_base0 = float(l0f[did].item() > l0f[gid].item())
                donor_beats_base1 = float(l1f[did].item() > l1f[gid].item())
                gap_lift0 = float((l0f[did] - l0f[gid]).item()) - base_gap0
                gap_lift1 = float((l1f[did] - l1f[gid]).item()) - base_gap1
                arm_rows[arm_name].append(
                    {
                        "pass0_kl": kl0,
                        "pass1_kl": kl1,
                        "pass0_flip": flip0,
                        "pass1_flip": flip1,
                        "pass0_gold_acc": gold0,
                        "pass1_gold_acc": gold1,
                        "pass0_donor_top1": donor_top0,
                        "pass1_donor_top1": donor_top1,
                        "pass0_donor_beats_base": donor_beats_base0,
                        "pass1_donor_beats_base": donor_beats_base1,
                        "pass0_donor_gap_lift": gap_lift0,
                        "pass1_donor_gap_lift": gap_lift1,
                        "sham_valid": sham_ok,
                    }
                )

            def _run_pass0_hooked(pred_fn, repl_tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                hb_i = DeliHookBus()
                hb_i.add_intervention(pred_fn, lambda s, t: repl_tensor.to(t.dtype))
                l0_i, m1_i = runner.forward_block_logits(
                    item["x0_toks"], item["block_index"], alpha0, item["cache"], n_loops=4, hooks=hb_i, loop_init_noise=item["noise0"]
                )
                l1_i, _ = runner.forward_block_logits(
                    rec["x1_toks"], item["block_index"], alpha1, item["cache"], latent=m1_i, n_loops=4, hooks=None, loop_init_noise=item["noise1"]
                )
                return l0_i, l1_i

            # 1. BASELINE
            _eval_pair("BASELINE", rec["logits0"], rec["logits1"])

            # 2. SAME_ROOT_SHAM_D2 (via lsa.observability.matched_sham at D2 pos 0..31)
            gen_s = torch.Generator().manual_seed(5000 + i)
            sham_d2 = rec["states"]["D2"].clone()
            sham_valid_cnt = 0
            for pos in range(32):
                b_vec = rec["states"]["D2"][0, pos]
                d_vec = donor["states"]["D2"][0, pos] - b_vec
                sh_delta, sh_rcpt = matched_sham(d_vec, b_vec, O_64, gen_s)
                if sh_rcpt["status"] in ("matched", "zero_dose"):
                    sham_valid_cnt += 1
                    sham_d2[0, pos] = (b_vec.double() + sh_delta).float()
            l0_s, l1_s = _run_pass0_hooked(lambda s: s.stage == "coda" and s.layer_idx == 9 and s.sublayer == "resid_post", sham_d2)
            _eval_pair("SAME_ROOT_SHAM_D2", l0_s, l1_s, sham_ok=sham_valid_cnt / 32.0)

            # 3. SAME_ROOT_SHAM_LOOPHOLE (via lsa.observability.matched_sham on m1 entering Pass-1)
            gen_sl = torch.Generator().manual_seed(6000 + i)
            sham_m1 = rec["m1"].clone()
            sl_valid = 0
            for pos in range(32):
                b_vec = rec["m1"][0, pos]
                d_vec = donor["m1"][0, pos] - b_vec
                sh_delta, sh_rcpt = matched_sham(d_vec, b_vec, O_64, gen_sl)
                if sh_rcpt["status"] in ("matched", "zero_dose"):
                    sl_valid += 1
                    sham_m1[0, pos] = (b_vec.double() + sh_delta).float()
            l1_sl, _ = runner.forward_block_logits(
                rec["x1_toks"], item["block_index"], alpha1, item["cache"], latent=sham_m1, n_loops=4, hooks=None, loop_init_noise=item["noise1"]
            )
            _eval_pair("SAME_ROOT_SHAM_LOOPHOLE", rec["logits0"], l1_sl, sham_ok=sl_valid / 32.0)

            # 4. FULL_COMPATIBLE_STATE_SWAP (swap D6 exit = both readout and loophole)
            l0_f, l1_f = _run_pass0_hooked(lambda s: s.stage == "coda" and s.layer_idx == 13 and s.sublayer == "resid_post", donor["states"]["D6"])
            _eval_pair("FULL_COMPATIBLE_STATE_SWAP", l0_f, l1_f)

            # 5. CORE_EXIT_SWAP (C4 -> D0)
            l0_c4, l1_c4 = _run_pass0_hooked(
                lambda s: s.stage == "core" and s.layer_idx == 6 and s.loop_idx == 3 and s.sublayer == "resid_post",
                donor["states"]["C4"],
            )
            _eval_pair("CORE_EXIT_SWAP", l0_c4, l1_c4)

            # 6. CODA_MID_SWAP_D2 (layer 9)
            l0_d2, l1_d2 = _run_pass0_hooked(lambda s: s.stage == "coda" and s.layer_idx == 9 and s.sublayer == "resid_post", donor["states"]["D2"])
            _eval_pair("CODA_MID_SWAP_D2", l0_d2, l1_d2)

            # 7. CODA_MID_SWAP_D4 (layer 11)
            l0_d4, l1_d4 = _run_pass0_hooked(lambda s: s.stage == "coda" and s.layer_idx == 11 and s.sublayer == "resid_post", donor["states"]["D4"])
            _eval_pair("CODA_MID_SWAP_D4", l0_d4, l1_d4)

            # 8. ZERO_LOOPHOLE (m1 = 0 entering Pass-1)
            l1_z, _ = runner.forward_block_logits(
                rec["x1_toks"], item["block_index"], alpha1, item["cache"], latent=None, n_loops=4, hooks=None, loop_init_noise=item["noise1"]
            )
            _eval_pair("ZERO_LOOPHOLE", rec["logits0"], l1_z)

            # 9. STALE_LOOPHOLE (high-noise m_stale entering Pass-1)
            l1_st, _ = runner.forward_block_logits(
                rec["x1_toks"], item["block_index"], alpha1, item["cache"], latent=rec["m_stale"], n_loops=4, hooks=None, loop_init_noise=item["noise1"]
            )
            _eval_pair("STALE_LOOPHOLE", rec["logits0"], l1_st)

            # 10. SHUFFLED_LOOPHOLE (cyclic shift by 13 positions across 32-token block)
            m1_shuf = torch.roll(rec["m1"], shifts=13, dims=1)
            l1_sh, _ = runner.forward_block_logits(
                rec["x1_toks"], item["block_index"], alpha1, item["cache"], latent=m1_shuf, n_loops=4, hooks=None, loop_init_noise=item["noise1"]
            )
            _eval_pair("SHUFFLED_LOOPHOLE", rec["logits0"], l1_sh)

            # 11. LOOPHOLE_STATE_SWAP (swap ONLY m1 <- donor m1 at Pass-1!)
            l1_ls, _ = runner.forward_block_logits(
                rec["x1_toks"], item["block_index"], alpha1, item["cache"], latent=donor["m1"], n_loops=4, hooks=None, loop_init_noise=item["noise1"]
            )
            _eval_pair("LOOPHOLE_STATE_SWAP", rec["logits0"], l1_ls)

            # 12. NORM_MATCHED_RANDOM_CORE (norm-matched Gaussian at C4 exit)
            g_rc = torch.Generator().manual_seed(7000 + i)
            rnd_c4 = torch.randn_like(rec["states"]["C4"], generator=g_rc)
            rnd_c4 = rnd_c4 * (rec["states"]["C4"].norm(dim=-1, keepdim=True) / rnd_c4.norm(dim=-1, keepdim=True).clamp_min(1e-8))
            l0_rc, l1_rc = _run_pass0_hooked(
                lambda s: s.stage == "core" and s.layer_idx == 6 and s.loop_idx == 3 and s.sublayer == "resid_post",
                rnd_c4,
            )
            _eval_pair("NORM_MATCHED_RANDOM_CORE", l0_rc, l1_rc)

            # 13. NORM_MATCHED_RANDOM_LOOPHOLE (norm-matched Gaussian at m1)
            g_rl = torch.Generator().manual_seed(8000 + i)
            rnd_m1 = torch.randn_like(rec["m1"], generator=g_rl)
            rnd_m1 = rnd_m1 * (rec["m1"].norm(dim=-1, keepdim=True) / rnd_m1.norm(dim=-1, keepdim=True).clamp_min(1e-8))
            l1_rl, _ = runner.forward_block_logits(
                rec["x1_toks"], item["block_index"], alpha1, item["cache"], latent=rnd_m1, n_loops=4, hooks=None, loop_init_noise=item["noise1"]
            )
            _eval_pair("NORM_MATCHED_RANDOM_LOOPHOLE", rec["logits0"], l1_rl)

        transplant_summary = {}
        print(f"\n[{model_tag}] Counterfactual Transplant Summary (N=32):", flush=True)
        for arm in arms:
            rows = arm_rows[arm]
            agg = {m: round(float(np.mean([r[m] for r in rows])), 5) for m in rows[0]}
            transplant_summary[arm] = agg
            print(
                f"  {arm:30s}: P0_KL={agg['pass0_kl']:6.3f} P0_dLift={agg['pass0_donor_gap_lift']:+6.2f} P0_dWin={agg['pass0_donor_beats_base']:.2f} | "
                f"P1_KL={agg['pass1_kl']:6.3f} P1_dLift={agg['pass1_donor_gap_lift']:+6.2f} P1_dWin={agg['pass1_donor_beats_base']:.2f}",
                flush=True,
            )

        # 3. Saw-Style Mechanistic Coda Compactification Pilot B_phi(h_k) (train_24 / holdout_8)
        print(f"\n[{model_tag}] Running Saw-Style Coda Compactification Pilot (train_24 / holdout_8)...", flush=True)
        tr_recs = [r for r in base_records if r["item"]["split"] == "train"]
        ho_recs = [r for r in base_records if r["item"]["split"] == "holdout"]
        assert len(tr_recs) == 24 and len(ho_recs) == 8

        # Map k -> state key: k=0 (C4, 0 coda layers), k=1 (D0), k=2 (D1), k=3 (D2), k=5 (D4), k=7 (D6 full)
        k_to_key = {0: "C4", 1: "D0", 2: "D1", 3: "D2", 5: "D4", 7: "D6"}
        Y_tr = torch.cat([r["states"]["D6"][0] for r in tr_recs], dim=0)  # [24*32, 2048]

        P_im_mat = U_im @ U_im.T
        P_ker_mat = U_ker @ U_ker.T

        compact_results: Dict[str, Any] = {}
        for k, skey in k_to_key.items():
            X_tr_full = torch.cat([r["states"][skey][0] for r in tr_recs], dim=0)  # [768, 2048]

            if k == 7:
                # Full unmodified D6 oracle reference
                eval_variants = [("identity_full_D6", lambda x: x)]
            else:
                # Fit ridge linear (select lam on simple holdout of last 4 train roots, then refit on all 24)
                best_lam, best_mse = 10.0, 1e18
                for lam in (1.0, 10.0, 50.0, 200.0):
                    W_t, b_t = fit_ridge(X_tr_full[:-128], Y_tr[:-128], lam)
                    mse_v = float(F.mse_loss(X_tr_full[-128:] @ W_t + b_t, Y_tr[-128:]).item())
                    if mse_v < best_mse:
                        best_mse, best_lam = mse_v, lam
                W_lin, b_lin = fit_ridge(X_tr_full, Y_tr, best_lam)
                mlp_mod = fit_residual_mlp(X_tr_full, Y_tr, hidden=512, steps=250, seed=42 + k)

                eval_variants = [
                    (f"ridge_full_lam{int(best_lam)}", lambda x, W=W_lin, b=b_lin: x @ W + b),
                    ("mlp_full", lambda x, m=mlp_mod: m(x.float())),
                ]
                # CATLOOP-13 im(P_head) vs ker(P_head) feature ablations at k=0 (C4) and k=2 (D1)
                if k in (0, 2):
                    W_im, b_im = fit_ridge(X_tr_full @ P_im_mat, Y_tr, best_lam)
                    W_ker, b_ker = fit_ridge(X_tr_full @ P_ker_mat, Y_tr, best_lam)
                    eval_variants.append((f"ridge_im_head_only", lambda x, W=W_im, b=b_im: (x @ P_im_mat) @ W + b))
                    eval_variants.append((f"ridge_ker_head_only", lambda x, W=W_ker, b=b_ker: (x @ P_ker_mat) @ W + b))

            k_entry: Dict[str, Any] = {"k_coda_layers": k, "source_state": skey, "variants": {}}
            for vname, fn in eval_variants:
                g1_cos, g1_kl, g1_top1_match, g1_gold = [], [], [], []
                g2_kl_true, g2_top1_match, g2_kl_vs_zero_gain = [], [], []
                with torch.no_grad():
                    for r in ho_recs:
                        h_in = r["states"][skey][0].float()  # [32, 2048]
                        h_hat = fn(h_in).unsqueeze(0)  # [1, 32, 2048]
                        h_true = r["states"]["D6"].float()
                        g1_cos.append(float(F.cosine_similarity(h_hat.reshape(-1), h_true.reshape(-1), dim=0).item()))

                        # Gate (i): Single-pass token readout preservation
                        l0_hat = project_readout_logits(runner, h_hat[:, :1, :], sigma0)[0, 0].float()
                        l0_true = r["logits0"][0, 0].float()
                        g1_kl.append(_kl_logits(l0_true, l0_hat))
                        g1_top1_match.append(float(int(l0_hat.argmax().item()) == int(l0_true.argmax().item())))
                        g1_gold.append(float(int(l0_hat.argmax().item()) == r["item"]["gold_id"]))

                        # Gate (ii): Multi-pass loophole m_{t+1} preservation across t -> t+1 (LIVE NPU PASS!)
                        l1_hat, _ = runner.forward_block_logits(
                            r["x1_toks"], r["item"]["block_index"], alpha1, r["item"]["cache"], latent=h_hat, n_loops=4, hooks=None, loop_init_noise=r["item"]["noise1"]
                        )
                        l1_zero, _ = runner.forward_block_logits(
                            r["x1_toks"], r["item"]["block_index"], alpha1, r["item"]["cache"], latent=None, n_loops=4, hooks=None, loop_init_noise=r["item"]["noise1"]
                        )
                        l1_true = r["logits1"][0, 0].float()
                        kl_hat = _kl_logits(l1_true, l1_hat[0, 0].float())
                        kl_zero = _kl_logits(l1_true, l1_zero[0, 0].float())
                        g2_kl_true.append(kl_hat)
                        g2_top1_match.append(float(int(l1_hat[0, 0].argmax().item()) == int(l1_true.argmax().item())))
                        g2_kl_vs_zero_gain.append(kl_zero - kl_hat)  # positive means better than ZERO_LOOPHOLE

                v_res = {
                    "gate1_state_cos": round(float(np.mean(g1_cos)), 5),
                    "gate1_readout_kl": round(float(np.mean(g1_kl)), 5),
                    "gate1_top1_match": round(float(np.mean(g1_top1_match)), 4),
                    "gate1_gold_acc": round(float(np.mean(g1_gold)), 4),
                    "gate2_loophole_pass1_kl": round(float(np.mean(g2_kl_true)), 5),
                    "gate2_loophole_top1_match": round(float(np.mean(g2_top1_match)), 4),
                    "gate2_kl_reduction_vs_zero_loophole": round(float(np.mean(g2_kl_vs_zero_gain)), 5),
                }
                k_entry["variants"][vname] = v_res
                print(
                    f"  k={k} ({skey}) {vname:22s}: G1[cos={v_res['gate1_state_cos']:.4f}, KL={v_res['gate1_readout_kl']:.3f}, top1={v_res['gate1_top1_match']:.2f}] | "
                    f"G2[P1_KL={v_res['gate2_loophole_pass1_kl']:.3f}, P1_top1={v_res['gate2_loophole_top1_match']:.2f}, vsZero={v_res['gate2_kl_reduction_vs_zero_loophole']:+.3f}]",
                    flush=True,
                )
            compact_results[f"k_{k}"] = k_entry

        elapsed_s = round(time.perf_counter() - t_start, 2)
        return {
            "model_tag": model_tag,
            "n_roots": len(roots),
            "n_pairs": len(roots) // 2,
            "train_roots": 24,
            "holdout_roots": 8,
            "elapsed_s": elapsed_s,
            "hook_parity": hook_parity,
            "head_subspace": {
                "r90": sub["r90"],
                "r95": sub["r95"],
                "eff_rank_head": round(sub["eff_rank_head"], 3),
                "sigma1": round(sub["sigma1"], 4),
                "sigma_min": round(sub["sigma_min"], 6),
            },
            "coda_trajectory": trajectory_summary,
            "counterfactual_transplants": transplant_summary,
            "saw_coda_compactification": compact_results,
        }
    finally:
        runner.store.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    models_root = Path(os.environ.get("NPU_DELI_MODELS_DIR", "models"))
    ap.add_argument("--basil-dir", type=Path, default=models_root / "basil-1b-npu")
    ap.add_argument("--basil-tsd-dir", type=Path, default=models_root / "basil-1b-tsd-npu")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bpd-mirror", type=Path, default=None)
    args = ap.parse_args()

    backend = Xdna2DeliBackend(lm_head_xclbin=None, pmode="turbo")
    try:
        res_base = run_model_coda_dissection(args.basil_dir, "basil-1b", backend)
        res_tsd = run_model_coda_dissection(args.basil_tsd_dir, "basil-1b-tsd", backend)
    finally:
        backend.close()

    payload = {
        "schema": "triad_loop_01.bpd_coda_01.v1",
        "hardware": "AMD Ryzen AI XDNA2 NPU (0 MiB GPU VRAM)",
        "models": {
            "basil_1b": res_base,
            "basil_1b_tsd": res_tsd,
        },
    }
    payload["sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {args.out} | sha256={payload['sha256'][:16]}", flush=True)
    if args.bpd_mirror is not None:
        args.bpd_mirror.parent.mkdir(parents=True, exist_ok=True)
        args.bpd_mirror.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Mirrored -> {args.bpd_mirror}", flush=True)


if __name__ == "__main__":
    main()
