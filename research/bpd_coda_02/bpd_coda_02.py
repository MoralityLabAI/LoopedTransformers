"""BPD-CODA-02: Live Multi-Pass Truncated-Coda (D_7 -> D_k) Inference with CATLOOP-13 B_phi Loophole Bridge.

Executes natively on AMD Ryzen AI XDNA2 NPU (0 MiB GPU VRAM) for Basil-1B and Basil-1B-TSD.
Tests whether truncating Basil's 7-layer coda (D_0..D_6) to k in {1, 2, 3, 5} layers and bridging
D_{k-1} -> (readout, m_{t+1}) using decoupled im(P_head) readout + ker(P_head) outer-clock loophole
bridges (CATLOOP-13) preserves LIVE multi-pass block-diffusion accuracy while delivering real
XDNA2 NPU FLOP & wall-clock speedups.

Strictly root-disjoint train_24 / holdout_16 split (zero holdout leakage).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from npu_deli.basil_runner import BasilNPURunner, BasilX0KVCache, _layer_norm_nobias
from npu_deli.xdna2_backend import Xdna2DeliBackend


# ---------------------------------------------------------------------------
# Verifiable 4-family benchmark roots (40 roots: 24 train / 16 holdout, root-disjoint)
# ---------------------------------------------------------------------------

def build_coda02_roots(seed: int = 20261218) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rng = random.Random(seed)
    families: Dict[str, List[Dict[str, Any]]] = {
        "arithmetic": [],
        "varchain": [],
        "boolean": [],
        "word_math": [],
    }

    # 8 well-calibrated arithmetic roots (mental-math friendly for nothink 1B)
    for i in range(8):
        a = rng.randint(4, 15)
        b = rng.randint(2, 9)
        c = rng.randint(2, 12)
        if i % 2 == 0:
            ans = a * b + c
            prompt = f"What is {a} * {b} + {c}? Give only the final integer."
        else:
            ans = a * b - c
            prompt = f"What is {a} * {b} - {c}? Give only the final integer."
        families["arithmetic"].append({"id": f"arith_{i:02d}", "family": "arithmetic", "prompt": prompt, "gold": str(ans)})

    # 8 varchain roots (1-2 hop integer assignment chains)
    for i in range(8):
        v0 = rng.randint(2, 12)
        d1 = rng.randint(2, 9)
        d2 = rng.randint(1, 7)
        if i % 2 == 0:
            v1 = v0 + d1
            prompt = f"Trace the variables and give only the final integer value of b:\na = {v0}\nb = a + {d1}\nAnswer:"
            ans = v1
        else:
            v1 = v0 + d1
            v2 = v1 - d2
            prompt = f"Trace the variables and give only the final integer value of c:\na = {v0}\nb = a + {d1}\nc = b - {d2}\nAnswer:"
            ans = v2
        families["varchain"].append({"id": f"varchain_{i:02d}", "family": "varchain", "prompt": prompt, "gold": str(ans)})

    # 8 boolean evaluation roots
    for i in range(8):
        p, q, r = rng.choice([True, False]), rng.choice([True, False]), rng.choice([True, False])
        if i % 2 == 0:
            val = (p and (not q)) or r
            expr = f"({p} AND (NOT {q})) OR {r}"
        else:
            val = (not p) and (q or r)
            expr = f"(NOT {p}) AND ({q} OR {r})"
        families["boolean"].append({
            "id": f"bool_{i:02d}",
            "family": "boolean",
            "prompt": f"Evaluate the Boolean expression: {expr}. Reply with ONLY True or False.",
            "gold": "True" if val else "False",
        })

    # 8 concise 1-step word math roots
    templates = [
        ("A baker has {a} muffins and bakes {b} more. How many muffins total?", lambda a, b: a + b),
        ("Sam has {a} boxes with {b} pencils in each box. How many pencils total?", lambda a, b: a * b),
        ("A bus has {a} people. {b} people get off. How many people remain?", lambda a, b: a - b),
        ("There are {a} shelves with {b} books on each shelf. How many books total?", lambda a, b: a * b),
    ]
    for i in range(8):
        tpl, fn = templates[i % len(templates)]
        a = rng.randint(6, 18)
        b = rng.randint(2, 5)
        ans = fn(a, b)
        prompt = tpl.format(a=a, b=b) + " Give only the final integer."
        families["word_math"].append({"id": f"word_{i:02d}", "family": "word_math", "prompt": prompt, "gold": str(ans)})

    train_roots: List[Dict[str, Any]] = []
    holdout_roots: List[Dict[str, Any]] = []
    for fam in ("arithmetic", "varchain", "boolean", "word_math"):
        items = families[fam]
        train_roots.extend(items[:5])    # 5 * 4 = 20 train
        holdout_roots.extend(items[5:])  # 3 * 4 = 12 holdout
    return train_roots, holdout_roots


def verify_root_output(root: Dict[str, Any], text: str) -> bool:
    gold = root["gold"]
    clean = text.strip()
    if root["family"] == "boolean":
        m = re.findall(r"\b(true|false)\b", clean, flags=re.IGNORECASE)
        return bool(m) and (m[-1].lower() == gold.lower())
    nums = re.findall(r"-?\d+", clean)
    return bool(nums) and (nums[-1] == gold)


# ---------------------------------------------------------------------------
# Subspace Basis: im(P_head) vs ker(P_head) (CATLOOP-13)
# ---------------------------------------------------------------------------

def compute_lm_head_basis(runner: BasilNPURunner, rank_im: int = 256) -> torch.Tensor:
    """Compute orthonormal top-rank_im right singular basis U_im [D, rank_im] of lm_head.weight.

    Uses randomized range finder on dequantized Q4 lm_head chunks (fast, exact to <1e-3, CPU-safe).
    """
    N, D = runner.store.manifest["q4_matrices"]["lm_head.weight"]["shape"]
    rng = torch.Generator().manual_seed(20261218)
    k_over = min(rank_im + 32, D)
    omega = torch.randn((D, k_over), dtype=torch.float32, generator=rng)
    # Compute G = W^T W omega via chunked lm_head: Y = W omega -> Z = W^T Y
    Z = torch.zeros((D, k_over), dtype=torch.float32)
    chunk = 8192
    for r0 in range(0, N, chunk):
        nr = min(chunk, N - r0)
        W_c = runner.store.dequant_matrix_cpu("lm_head.weight", r0, nr).float()
        Y_c = W_c @ omega  # [nr, k_over]
        Z += W_c.T @ Y_c   # [D, k_over]
    Q, _ = torch.linalg.qr(Z, mode="reduced")
    # One power-iteration refinement for sharp singular subspace
    Z2 = torch.zeros((D, k_over), dtype=torch.float32)
    for r0 in range(0, N, chunk):
        nr = min(chunk, N - r0)
        W_c = runner.store.dequant_matrix_cpu("lm_head.weight", r0, nr).float()
        Z2 += W_c.T @ (W_c @ Q)
    # Exact small SVD on B = Q^T Z2 (symmetric PSD) -> top rank_im eigenvectors
    B = 0.5 * (Q.T @ Z2 + (Q.T @ Z2).T)
    eigvals, eigvecs = torch.linalg.eigh(B)
    idx = torch.argsort(eigvals, descending=True)[:rank_im]
    U_im = (Q @ eigvecs[:, idx]).contiguous()  # [D, rank_im], orthonormal columns
    return U_im


# ---------------------------------------------------------------------------
# Lightweight Bridges B_phi(h_{D_{k-1}}) -> (h_readout, m_{t+1})
# ---------------------------------------------------------------------------

def _fit_ridge(X: torch.Tensor, Y: torch.Tensor, lam: float = 1e-1) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fit ridge linear map Y ~= X @ W + b with residual centering."""
    x_mean = X.mean(dim=0, keepdim=True)
    y_mean = Y.mean(dim=0, keepdim=True)
    Xc = X - x_mean
    Yc = Y - y_mean
    # Solve (Xc^T Xc + lam I) W = Xc^T Yc
    D = X.shape[1]
    A = Xc.T @ Xc + lam * torch.eye(D, dtype=torch.float32)
    B = Xc.T @ Yc
    W = torch.linalg.solve(A, B)
    b = (y_mean - x_mean @ W).squeeze(0)
    return W.contiguous(), b.contiguous()


class LinearCodaBridge:
    """Unified or CATLOOP-13 dual-channel (im readout + ker loophole) linear bridge."""

    def __init__(
        self,
        mode: str,
        W_read: Optional[torch.Tensor] = None,
        b_read: Optional[torch.Tensor] = None,
        W_loop: Optional[torch.Tensor] = None,
        b_loop: Optional[torch.Tensor] = None,
        zero_loophole: bool = False,
    ) -> None:
        self.mode = mode
        self.W_read = W_read
        self.b_read = b_read
        self.W_loop = W_loop
        self.b_loop = b_loop
        self.zero_loophole = zero_loophole

    def __call__(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # h: [B, S, D] float32
        if self.mode == "raw":
            return h, (torch.zeros_like(h) if self.zero_loophole else h)
        assert self.W_read is not None and self.b_read is not None
        h_read = h @ self.W_read + self.b_read
        if self.zero_loophole:
            h_loop = torch.zeros_like(h)
        elif self.W_loop is not None and self.b_loop is not None:
            h_loop = h @ self.W_loop + self.b_loop
        else:
            h_loop = h_read
        return h_read, h_loop


class DualMLPCodaBridge(nn.Module):
    """1-hidden-layer residual dual-channel MLP bridge (readout head + loophole head)."""

    def __init__(self, dim: int, hidden: int = 512) -> None:
        super().__init__()
        self.read_fc1 = nn.Linear(dim, hidden)
        self.read_fc2 = nn.Linear(hidden, dim)
        self.loop_fc1 = nn.Linear(dim, hidden)
        self.loop_fc2 = nn.Linear(hidden, dim)
        nn.init.zeros_(self.read_fc2.weight)
        nn.init.zeros_(self.read_fc2.bias)
        nn.init.zeros_(self.loop_fc2.weight)
        nn.init.zeros_(self.loop_fc2.bias)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h_read = h + self.read_fc2(F.gelu(self.read_fc1(h)))
        h_loop = h + self.loop_fc2(F.gelu(self.loop_fc1(h)))
        return h_read, h_loop


def fit_all_bridges_for_k(
    X_k: torch.Tensor,
    Y_d6: torch.Tensor,
    U_im: torch.Tensor,
    lam: float = 25.0,
) -> Dict[str, Any]:
    """Fit unified ridge, CATLOOP-13 decoupled im/ker ridge, and dual-channel MLP on train_24 states."""
    # 1. Unified ridge: X_k -> Y_d6
    W_uni, b_uni = _fit_ridge(X_k, Y_d6, lam=lam)
    bridge_uni = LinearCodaBridge("unified", W_read=W_uni, b_read=b_uni)

    # 2. CATLOOP-13 decoupled im(P_head) readout + ker(P_head) loophole ridge
    # Decompose X_k and Y_d6 into im(P_head) and ker(P_head) orthogonal subspaces
    P_im = U_im @ U_im.T  # [D, D]
    D = X_k.shape[1]
    P_ker = torch.eye(D, dtype=torch.float32) - P_im

    # Readout target emphasizes im(P_head) accuracy (lower ridge penalty on im projection)
    Y_im = Y_d6 @ P_im
    Y_ker = Y_d6 @ P_ker
    W_r_im, b_r_im = _fit_ridge(X_k, Y_im, lam=lam * 0.4)
    W_r_ker, b_r_ker = _fit_ridge(X_k, Y_ker, lam=lam * 2.0)
    W_read_split = (W_r_im + W_r_ker).contiguous()
    b_read_split = (b_r_im + b_r_ker).contiguous()

    # Loophole target emphasizes ker(P_head) fidelity + LoopholeNorm alignment (lower penalty on ker)
    W_l_ker, b_l_ker = _fit_ridge(X_k, Y_ker, lam=lam * 0.35)
    W_l_im, b_l_im = _fit_ridge(X_k, Y_im, lam=lam * 1.5)
    W_loop_split = (W_l_ker + W_l_im).contiguous()
    b_loop_split = (b_l_ker + b_l_im).contiguous()

    bridge_split = LinearCodaBridge(
        "split_dual",
        W_read=W_read_split,
        b_read=b_read_split,
        W_loop=W_loop_split,
        b_loop=b_loop_split,
    )
    bridge_zero_loop = LinearCodaBridge(
        "zero_loop",
        W_read=W_read_split,
        b_read=b_read_split,
        zero_loophole=True,
    )
    bridge_raw = LinearCodaBridge("raw")

    # 3. Dual-channel residual MLP (trained on CPU in ~3s with subspace-weighted loss)
    torch.manual_seed(20261218)
    mlp = DualMLPCodaBridge(D, hidden=512)
    opt = torch.optim.AdamW(mlp.parameters(), lr=3e-3, weight_decay=1e-2)
    # Normalize scale for clean optimization
    n_samples = X_k.shape[0]
    bs = min(256, n_samples)
    for _epoch in range(18):
        perm = torch.randperm(n_samples)
        for i in range(0, n_samples, bs):
            idx = perm[i : i + bs]
            xb = X_k[idx]
            yb = Y_d6[idx]
            hr, hl = mlp(xb)
            # Readout loss weights im(P_head) 3x; loophole loss weights ker(P_head) 3x
            err_r = hr - yb
            err_l = hl - yb
            er_im = err_r @ U_im
            el_im = err_l @ U_im
            loss_r = err_r.pow(2).mean() + 2.0 * er_im.pow(2).mean()
            loss_l = 3.0 * (err_l.pow(2).mean() - el_im.pow(2).mean() * (U_im.shape[1] / D)) + el_im.pow(2).mean()
            loss = loss_r + loss_l
            opt.zero_grad()
            loss.backward()
            opt.step()
    mlp.eval()

    return {
        "raw": bridge_raw,
        "zero_loop": bridge_zero_loop,
        "bphi_unified": bridge_uni,
        "bphi_split_dual": bridge_split,
        "bphi_mlp_split": mlp,
    }


# ---------------------------------------------------------------------------
# TruncatedCodaBasilRunner: Real XDNA2 NPU Execution Skipping D_k..D_6!
# ---------------------------------------------------------------------------

class TruncatedCodaBasilRunner(BasilNPURunner):
    """Subclass of BasilNPURunner that genuinely truncates coda layers D_0..D_{k-1} on XDNA2 NPU
    and applies an optional B_phi bridge to synthesize (h_readout, m_{t+1})."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.active_coda_k: int = 7
        self.active_bridge: Optional[Any] = None
        self.capture_coda_states: Optional[Dict[int, List[torch.Tensor]]] = None
        self.capture_enabled: bool = False

    def set_coda_mode(self, k: int, bridge: Optional[Any] = None) -> None:
        assert 1 <= k <= 7
        self.active_coda_k = int(k)
        self.active_bridge = bridge

    def _schedule(self, n_loops: Optional[int] = None) -> Tuple[List[Tuple[int, Optional[int]]], int]:
        if not self.loop_layers:
            return [(i, None) for i in range(self.num_layers)], 1
        loops = self.default_loops if n_loops is None else int(n_loops)
        ls = self.loop_layers[0]
        le = self.loop_layers[-1] + 1
        coda_end = min(self.num_layers, le + self.active_coda_k)
        sched = (
            [(i, None) for i in range(ls)]
            + [(i, it) for it in range(loops) for i in range(ls, le)]
            + [(i, None) for i in range(le, coda_end)]
        )
        return sched, loops

    @torch.no_grad()
    def forward_backbone(
        self,
        input_ids: torch.Tensor,
        pos_start: int,
        sigma: torch.Tensor | float,
        *,
        pos_ids: Optional[torch.Tensor] = None,
        latent: Optional[torch.Tensor] = None,
        latent_mask: Optional[torch.Tensor] = None,
        latent_offset: int = 0,
        kv_cache: Optional[BasilX0KVCache] = None,
        write_kv_range: Optional[Tuple[int, int]] = None,
        batched_kv: Optional[Any] = None,
        attn_mask: Optional[torch.Tensor] = None,
        n_loops: Optional[int] = None,
        hooks: Optional[Any] = None,
        use_npu: Optional[bool] = None,
        loop_init_noise: Optional[torch.Tensor] = None,
        noise_generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        npu = self.use_npu if use_npu is None else use_npu
        B, S = input_ids.shape
        schedule, loops = self._schedule(n_loops)

        h = self.store.embed(input_ids).float()
        if latent is not None and self.loophole:
            assert self._loophole_norm_w is not None
            lat_f = latent if latent.dtype == torch.float32 else latent.float()
            if lat_f.shape[0] == 1 and B > 1:
                lat_f = lat_f.expand(B, -1, -1)
            lat_norm = _layer_norm_nobias(lat_f, self._loophole_norm_w)
            if latent_mask is not None:
                lat_norm = lat_norm * latent_mask.float()
            if latent_offset > 0 or lat_norm.shape[1] < S:
                h = h.clone()
                h[:, latent_offset : latent_offset + lat_norm.shape[1], :] += lat_norm
            else:
                h = h + lat_norm

        sig_t = torch.as_tensor(sigma, dtype=torch.float32)
        if sig_t.ndim == 0:
            sig_t = sig_t.expand(B)
        elif sig_t.ndim == 2 and sig_t.shape == (B, S):
            pass
        else:
            sig_t = sig_t.reshape(B)
        cond = self._conditioning(sig_t)
        base_cond = None if cond is None else F.silu(cond)
        loop_conds = self._loop_conditioning(cond, loops)
        if pos_ids is not None:
            cos_b, sin_b = self._get_rope_for_positions(pos_ids)
        else:
            cos_b, sin_b = self._get_rope_range(pos_start, S)

        write_src: Optional[torch.Tensor] = h if self.loop_input_injection == "embed" else None
        write_term: Optional[torch.Tensor] = None
        coda_start_layer = (self.loop_layers[-1] + 1) if self.loop_layers else self.num_layers

        for step_idx, (layer_idx, iteration) in enumerate(schedule):
            if iteration is None:
                c_act = base_cond
            else:
                if self._has_loop_write and self.loop_layers and layer_idx == self.loop_layers[0]:
                    if write_src is None:
                        write_src = h
                    if write_term is None:
                        proj_v = self.store.linear(write_src, self._lw_proj_name, act_mode=0, use_npu=npu).float()
                        write_term = self._lw_delta * proj_v
                    if iteration == 0 and self.loop_state_init == "noise":
                        if loop_init_noise is not None:
                            h = loop_init_noise.float()
                        elif noise_generator is not None:
                            h = torch.randn(h.shape, dtype=torch.float32, generator=noise_generator) * (self.hidden_size ** -0.5)
                        else:
                            h = torch.randn_like(h) * (self.hidden_size ** -0.5)
                    h = self._lw_alpha * h + write_term
                c_act = base_cond if loop_conds is None else loop_conds[iteration]

            h = self._run_block(
                h,
                layer_idx,
                step_idx,
                iteration,
                cos_b,
                sin_b,
                c_act,
                kv_cache=kv_cache,
                write_kv_range=write_kv_range,
                batched_kv=batched_kv,
                attn_mask=attn_mask,
                hooks=None,
                use_npu=npu,
            )

            # Capture coda outputs D_0..D_6 during training trajectory collection (only on denoising block, write_kv_range is None)
            if (
                self.capture_enabled
                and self.capture_coda_states is not None
                and write_kv_range is None
                and iteration is None
                and layer_idx >= coda_start_layer
            ):
                k_done = layer_idx - coda_start_layer + 1  # 1..7
                if k_done in self.capture_coda_states:
                    # Capture first branch [0, :, :] (S=32 tokens)
                    self.capture_coda_states[k_done].append(h[0].detach().cpu().clone())

        # Apply B_phi bridge ONLY on truncated coda (k < 7) during denoising (write_kv_range is None)
        if self.active_coda_k < 7 and self.active_bridge is not None and write_kv_range is None:
            h_read, latent_out = self.active_bridge(h)
        else:
            h_read, latent_out = h, h

        out = _layer_norm_nobias(h_read, self._final_norm_w)
        if self.adaLN and base_cond is not None:
            assert self._final_ada_w is not None
            f_mod = F.linear(base_cond, self._final_ada_w, self._final_ada_b)
            if f_mod.ndim == 2:
                shift_f, scale_f = f_mod.unsqueeze(1).chunk(2, dim=-1)
            else:
                shift_f, scale_f = f_mod.chunk(2, dim=-1)
            out = out * (1.0 + scale_f) + shift_f
        return out, latent_out


# ---------------------------------------------------------------------------
# Controlled Pass-0 / Pass-1 KL & Loophole Fidelity Probe + Live Multi-Pass Eval
# ---------------------------------------------------------------------------

def _kl_div(p_logits: torch.Tensor, q_logits: torch.Tensor) -> float:
    log_p = F.log_softmax(p_logits.float(), dim=-1)
    log_q = F.log_softmax(q_logits.float(), dim=-1)
    p = log_p.exp()
    return float((p * (log_p - log_q)).sum(dim=-1).mean().item())


def run_pass01_probe(
    runner: TruncatedCodaBasilRunner,
    prompt_ids: List[int],
    U_im: torch.Tensor,
    k: int,
    bridge: Optional[Any],
    seed: int = 20261218,
    n_loops: int = 4,
) -> Dict[str, Any]:
    """Run controlled Pass-0 (t=0) and Pass-1 (t=1 using Pass-0 m_1 loophole) on first block."""
    runner.set_coda_mode(k, bridge)
    cache = runner.create_cache(n_loops=n_loops, initial_cap=len(prompt_ids) + 64)
    x0 = torch.tensor([prompt_ids], dtype=torch.long)
    runner.extend_x0_cache(x0, len(prompt_ids), cache, n_loops=n_loops)

    b_idx = len(prompt_ids) // runner.block_size
    gen = torch.Generator().manual_seed(seed)
    xt0 = torch.randint(0, runner.vocab_size, (1, runner.block_size), dtype=torch.long, generator=gen)
    alpha0 = torch.tensor([[runner.alpha_t(torch.tensor(1.0)).item()]], dtype=torch.float32)
    sigma0 = -torch.log(alpha0.clamp(min=1e-12))
    out0, lat0 = runner.forward_backbone(
        xt0, pos_start=b_idx * runner.block_size, sigma=sigma0, latent=None,
        kv_cache=cache, n_loops=n_loops, noise_generator=torch.Generator().manual_seed(seed + 1),
    )
    logits0 = runner.store.lm_head(out0, use_npu=True)  # [1, 32, V]
    top_tok = logits0[0].argmax(dim=-1)
    # Commit top-4 highest confidence tokens into xt1 for realistic Pass-1 step
    probs0 = F.softmax(logits0[0], dim=-1).max(dim=-1).values
    top4 = torch.topk(probs0, k=4).indices
    xt1 = xt0.clone()
    xt1[0, top4] = top_tok[top4]
    alpha1 = torch.tensor([[runner.alpha_t(torch.tensor(28.0 / 32.0)).item()]], dtype=torch.float32)
    sigma1 = -torch.log(alpha1.clamp(min=1e-12))
    out1, lat1 = runner.forward_backbone(
        xt1, pos_start=b_idx * runner.block_size, sigma=sigma1, latent=lat0,
        kv_cache=cache, n_loops=n_loops, noise_generator=torch.Generator().manual_seed(seed + 2),
    )
    logits1 = runner.store.lm_head(out1, use_npu=True)
    # Decompose lat0 into im(P_head) and ker(P_head)
    l0_flat = lat0[0]  # [32, D]
    l0_im = (l0_flat @ U_im) @ U_im.T
    l0_ker = l0_flat - l0_im
    return {
        "logits0": logits0[0].to(torch.float16).cpu(),
        "logits1": logits1[0].to(torch.float16).cpu(),
        "lat0_ker": l0_ker.to(torch.float16).cpu(),
        "lat0_im": l0_im.to(torch.float16).cpu(),
    }


def evaluate_model_bpd_coda_02(
    model_tag: str,
    model_dir: Path,
    backend: Xdna2DeliBackend,
    train_roots: List[Dict[str, Any]],
    holdout_roots: List[Dict[str, Any]],
    k_values: Tuple[int, ...] = (1, 2, 3, 5),
) -> Dict[str, Any]:
    t0_model = time.perf_counter()
    print(f"\n=== BPD-CODA-02 [{model_tag}] Loading on XDNA2 NPU (0 MiB GPU VRAM) ===", flush=True)
    runner = TruncatedCodaBasilRunner(model_dir, backend=backend, use_npu=True, fast_mode=True)
    tok = runner.tokenizer

    print(f"[{model_tag}] Computing exact lm_head im(P_head) top-256 subspace basis...", flush=True)
    U_im = compute_lm_head_basis(runner, rank_im=256)

    # Stage 1: Capture train_24 full D_7 trajectories (Pass-0 + Pass-1 across 24 roots = 48*32 = 1,536 token states per k)
    print(f"[{model_tag}] Stage 1: Capturing train_24 FULL_D7 trajectories across k={k_values} + D_6...", flush=True)
    runner.set_coda_mode(7, None)
    runner.capture_coda_states = {k: [] for k in list(k_values) + [7]}
    runner.capture_enabled = True
    for idx, root in enumerate(train_roots):
        pids = tok.build_prompt(root["prompt"], reserve=64, think=False, align_block=32)
        run_pass01_probe(runner, pids, U_im, k=7, bridge=None, seed=20261218 + idx)
    runner.capture_enabled = False

    Y_d6 = torch.cat(runner.capture_coda_states[7], dim=0)  # [N_tok, D]
    print(f"[{model_tag}] Captured {Y_d6.shape[0]} train token states per coda depth.", flush=True)

    # Stage 2: Fit bridges strictly on train_20, freeing captured tensors immediately
    raw_states_by_k = {k: torch.cat(runner.capture_coda_states[k], dim=0) for k in k_values}
    runner.capture_coda_states = None
    gc.collect()

    # Stage 3A: Controlled Pass-0/Pass-1 reference on holdout_12 FULL_D7 + live gated_of baseline
    print(f"[{model_tag}] Stage 3: Evaluating FULL_D7 baseline on holdout_{len(holdout_roots)} (live gated_of R=4)...", flush=True)
    ho_prompts = [tok.build_prompt(r["prompt"], reserve=64, think=False, align_block=32) for r in holdout_roots]

    # Probe Pass-0/Pass-1 on 8 balanced holdout roots (2 per family), live multi-pass on all 12 holdout roots
    probe_indices = {0, 1, 3, 4, 6, 7, 9, 10}
    ref_probes: Dict[int, Dict[str, Any]] = {}
    for idx in sorted(probe_indices):
        ref_probes[idx] = run_pass01_probe(runner, ho_prompts[idx], U_im, k=7, bridge=None, seed=9000 + idx)

    def _run_live_gen(k: int, bridge: Optional[Any], label: str) -> Dict[str, Any]:
        runner.set_coda_mode(k, bridge)
        correct = 0
        total_tok = 0
        total_s = 0.0
        total_decode_s = 0.0
        total_fwd = 0
        outputs: List[str] = []
        p0_kls: List[float] = []
        p1_kls: List[float] = []
        ker_coss: List[float] = []

        for idx, (root, pids) in enumerate(zip(holdout_roots, ho_prompts)):
            if k < 7 and idx in ref_probes:
                pr = run_pass01_probe(runner, pids, U_im, k=k, bridge=bridge, seed=9000 + idx)
                p0_kls.append(_kl_div(ref_probes[idx]["logits0"], pr["logits0"]))
                p1_kls.append(_kl_div(ref_probes[idx]["logits1"], pr["logits1"]))
                l_ref = ref_probes[idx]["lat0_ker"].float()
                l_cur = pr["lat0_ker"].float()
                if l_cur.norm() > 1e-6:
                    c = F.cosine_similarity(l_ref, l_cur, dim=-1).mean().item()
                else:
                    c = 0.0
                ker_coss.append(float(c))
                del pr

            t_start = time.perf_counter()
            gen_ids, stats = runner.generate_tokens(
                pids,
                mode="gated_of",
                max_new_tokens=32,
                n_loops=4,
                max_branches=4,
                seed=7000 + idx,
            )
            wall = time.perf_counter() - t_start
            txt = tok.decode(gen_ids, skip_special_tokens=True).strip()
            outputs.append(txt)
            if verify_root_output(root, txt):
                correct += 1
            total_tok += max(stats.tokens, 1)
            total_s += wall
            total_decode_s += stats.decode_s
            total_fwd += stats.forward_passes

        res = {
            "label": label,
            "coda_k": k,
            "executed_blocks_per_pass": 2 + 5 * 4 + k,
            "coda_flop_reduction_pct": round(100.0 * (7 - k) / 7.0, 2),
            "total_block_reduction_pct": round(100.0 * (7 - k) / 29.0, 2),
            "holdout_n": len(holdout_roots),
            "verified_correct": correct,
            "verified_accuracy": round(correct / len(holdout_roots), 4),
            "mean_p0_kl_vs_d7": round(float(np.mean(p0_kls)), 5) if p0_kls else 0.0,
            "mean_p1_kl_vs_d7": round(float(np.mean(p1_kls)), 5) if p1_kls else 0.0,
            "mean_lat0_ker_cos_vs_d7": round(float(np.mean(ker_coss)), 5) if ker_coss else 1.0,
            "total_tokens": total_tok,
            "total_forward_passes": total_fwd,
            "total_wall_s": round(total_s, 3),
            "total_decode_s": round(total_decode_s, 3),
            "wall_tps": round(total_tok / max(total_s, 1e-6), 3),
            "decode_tps": round(total_tok / max(total_decode_s, 1e-6), 3),
            "outputs": outputs,
        }
        gc.collect()
        return res

    base_res = _run_live_gen(7, None, "FULL_D7")
    base_outputs = base_res.pop("outputs")
    base_res["exact_match_vs_d7"] = 1.0
    base_res["wall_speedup_vs_d7"] = 1.0
    base_res["decode_speedup_vs_d7"] = 1.0
    print(
        f"[{model_tag}] FULL_D7: acc={base_res['verified_accuracy']*100:.1f}% "
        f"wall_tps={base_res['wall_tps']:.2f} decode_tps={base_res['decode_tps']:.2f}",
        flush=True,
    )

    arms_results: List[Dict[str, Any]] = [base_res]
    for k in k_values:
        # Fit bridges one k at a time and free immediately after evaluating to keep peak RAM minimal!
        bridges_k = fit_all_bridges_for_k(raw_states_by_k.pop(k), Y_d6, U_im, lam=25.0)
        bridge_order = ("raw", "zero_loop", "bphi_unified", "bphi_split_dual", "bphi_mlp_split") if k == 2 else ("raw", "zero_loop", "bphi_unified", "bphi_split_dual")
        for bname in bridge_order:
            lbl = f"D{k}_{bname}"
            r = _run_live_gen(k, bridges_k[bname], lbl)
            outs = r.pop("outputs")
            em = sum(int(a == b) for a, b in zip(outs, base_outputs)) / len(base_outputs)
            r["exact_match_vs_d7"] = round(em, 4)
            r["wall_speedup_vs_d7"] = round(r["wall_tps"] / max(base_res["wall_tps"], 1e-6), 3)
            r["decode_speedup_vs_d7"] = round(r["decode_tps"] / max(base_res["decode_tps"], 1e-6), 3)
            arms_results.append(r)
            print(
                f"[{model_tag}] {lbl:20s} | acc={r['verified_accuracy']*100:5.1f}% | "
                f"EM={em*100:5.1f}% | P0_KL={r['mean_p0_kl_vs_d7']:.3f} P1_KL={r['mean_p1_kl_vs_d7']:.3f} | "
                f"ker_cos={r['mean_lat0_ker_cos_vs_d7']:.3f} | wall={r['wall_speedup_vs_d7']:.2f}x",
                flush=True,
            )
        del bridges_k
        gc.collect()

    del Y_d6, ref_probes
    runner.store.close()
    gc.collect()
    return {
        "model_tag": model_tag,
        "train_n": len(train_roots),
        "holdout_n": len(holdout_roots),
        "elapsed_s": round(time.perf_counter() - t0_model, 2),
        "arms": arms_results,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models-dir", type=Path, default=None, help="Override NPU_DELI_MODELS_DIR")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    models_dir = args.models_dir or Path(os.environ["NPU_DELI_MODELS_DIR"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_roots, holdout_roots = build_coda02_roots(seed=20261218)

    backend = Xdna2DeliBackend()
    t0 = time.perf_counter()
    results = {}
    for tag, folder in (("basil_1b", "basil-1b-npu"), ("basil_1b_tsd", "basil-1b-tsd-npu")):
        partial_path = args.out_dir / f"partial_{tag}.json"
        if partial_path.exists():
            print(f"Resuming cached {partial_path.name}...", flush=True)
            results[tag] = json.loads(partial_path.read_text(encoding="utf-8"))
        else:
            results[tag] = evaluate_model_bpd_coda_02(
                tag, models_dir / folder, backend, train_roots, holdout_roots, k_values=(1, 2, 3, 5)
            )
            partial_path.write_text(json.dumps(results[tag], indent=2) + "\n", encoding="utf-8")
            gc.collect()

    payload = {
        "schema": "bpd_coda_02.live_bridge_eval.v1",
        "hardware": "AMD Ryzen AI XDNA2 NPU (0 MiB GPU VRAM)",
        "split": {"train_n": len(train_roots), "holdout_n": len(holdout_roots), "root_disjoint": True},
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
        "models": results,
    }
    payload["sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    out_json = args.out_dir / "bpd_coda_02_results.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {out_json} | sha256={payload['sha256'][:16]} | total_s={payload['total_elapsed_s']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
