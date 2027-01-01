"""Synthetic exact state-transition benchmarks for BD-COMPACT-01.

Two strictly disjoint, deterministically graded regimes:
  1. `nonlinear_ffn_res` (primary): exact discrete multi-task state machine
       - Primary exact tasks: mod-8 cyclic counter (8 classes), XOR parity (2 classes),
         4-state non-abelian FSM (4 classes), leaky continuous accumulator (tol < 0.15).
       - Retained secondary skills: 2-bit associative KV hold from t=0 (`recall_exact`)
         and 2-mode nonnormal-shear fast transient filter (`decay_mse`).
     Teacher: width n=32, d_ff=32 residual looped block
       h_{t+1} = h_t + alpha * W_out * tanh(W_in * h_t + U * u_t + b),  y_t = C * h_t + d.
  2. `nonnormal_linear` (controlled spectral regime): exact affine-recurrent teacher
       h_{t+1} = W * h_t + U * u_t + b,  y_t = C * h_t + d
     built in a random orthogonal basis with explicit nonnormal shear coupling so
     rho(W) < 1 while max_{t<=32} ||W^t||_2 is materially > 1 (true intrinsic rank 10-12
     embedded in n=32 with redundant echoes and damped low-energy modes).

Depth splits (disjoint RNG seeds):
  - train:     T in {4, 6, 8, 10}
  - val_id:    T in {4, 6, 8, 10}
  - test_mid:  T in {5, 7, 9}
  - test_long: T in {12, 16, 24, 32}
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

D_IN = 8
D_OUT_NL = 19  # mod8(8) + parity(2) + fsm(4) + accum(1) + recall(2) + decay(2)
D_OUT_LIN = 9  # phase_cos_sin(2) + accum(1) + recall(2) + decay(2) + echo_check(2)

TRAIN_DEPTHS = (4, 6, 8, 10)
MID_DEPTHS = (5, 7, 9)
LONG_DEPTHS = (12, 16, 24, 32)

# Non-abelian 4-state FSM: next_state = FSM_TABLE[state, sym]
# sym 0: stay; sym 1: cycle +1; sym 2: swap (0<->1, 2<->3); sym 3: reset to 0 if state==3 else +2 mod 4
FSM_TABLE = np.array(
    [
        [0, 1, 1, 2],  # state 0
        [1, 2, 0, 3],  # state 1
        [2, 3, 3, 0],  # state 2
        [3, 0, 2, 0],  # state 3
    ],
    dtype=np.int64,
)

# Nonnormal damped shear matrix (2x2): rho = 0.72 < 1, off-diagonal shear = 3.2
DECAY_MAT = np.array([[0.72, 3.20], [0.00, 0.52]], dtype=np.float64)


@dataclass
class Batch:
    u: torch.Tensor        # (B, T, D_IN) float64
    y_num: torch.Tensor    # (B, D_OUT_LIN) or auxiliary continuous targets
    mod8: torch.Tensor     # (B,) int64
    parity: torch.Tensor   # (B,) int64
    fsm: torch.Tensor      # (B,) int64
    accum: torch.Tensor    # (B,) float64
    recall: torch.Tensor   # (B, 2) float64 in {-1, +1}
    decay: torch.Tensor    # (B, 2) float64
    depth: int


def sample_nonlinear_batch(depth: int, batch_size: int, seed: int) -> Batch:
    """Sample exact state-transition sequences of fixed length `depth`."""
    rng = np.random.default_rng(seed)
    u = np.zeros((batch_size, depth, D_IN), dtype=np.float64)

    # Channel 0: mod-8 increment k_t in {-1, 0, +1}
    k_step = rng.integers(-1, 2, size=(batch_size, depth))
    u[:, :, 0] = k_step.astype(np.float64)

    # Channel 1: parity toggle b_t in {0, 1}
    b_bit = rng.integers(0, 2, size=(batch_size, depth))
    u[:, :, 1] = b_bit.astype(np.float64)

    # Channels 2,3: FSM symbol s_t in {0,1,2,3} encoded as signed 2-bit pair in {-1, +1}
    sym = rng.integers(0, 4, size=(batch_size, depth))
    u[:, :, 2] = np.where((sym & 1) != 0, 1.0, -1.0)
    u[:, :, 3] = np.where((sym & 2) != 0, 1.0, -1.0)

    # Channel 4: continuous increment for leaky accumulator
    inc = rng.uniform(-1.0, 1.0, size=(batch_size, depth))
    u[:, :, 4] = inc

    # Channels 5,6: associative KV hold injected ONLY at t=0
    rec = rng.choice([-1.0, 1.0], size=(batch_size, 2))
    u[:, 0, 5:7] = rec

    # Channel 7: transient drive for nonnormal fast filter
    drv = rng.uniform(-1.0, 1.0, size=(batch_size, depth))
    u[:, :, 7] = drv

    # Compute exact deterministic final states
    mod8 = np.zeros(batch_size, dtype=np.int64)
    parity = np.zeros(batch_size, dtype=np.int64)
    fsm = np.zeros(batch_size, dtype=np.int64)
    accum = np.zeros(batch_size, dtype=np.float64)
    dec_state = np.zeros((batch_size, 2), dtype=np.float64)

    for t in range(depth):
        mod8 = (mod8 + k_step[:, t]) % 8
        parity = parity ^ b_bit[:, t]
        fsm = FSM_TABLE[fsm, sym[:, t]]
        accum = 0.90 * accum + 0.25 * inc[:, t]
        dec_state = dec_state @ DECAY_MAT.T
        dec_state[:, 1] += 0.35 * drv[:, t]

    return Batch(
        u=torch.from_numpy(u),
        y_num=torch.zeros((batch_size, D_OUT_LIN), dtype=torch.float64),
        mod8=torch.from_numpy(mod8),
        parity=torch.from_numpy(parity),
        fsm=torch.from_numpy(fsm),
        accum=torch.from_numpy(accum),
        recall=torch.from_numpy(rec),
        decay=torch.from_numpy(dec_state),
        depth=depth,
    )


def build_split_batches(
    depths: tuple[int, ...], per_depth: int, base_seed: int
) -> list[Batch]:
    return [
        sample_nonlinear_batch(d, per_depth, base_seed + 1009 * d)
        for d in depths
    ]


def build_nonnormal_linear_teacher(
    n: int = 32, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Build exact ground-truth nonnormal linear recurrent teacher in width n=32.

    Intrinsic subspace (10 dims):
      - dims 0..1: 2D rotation (theta = pi/4, r = 0.985) driven by u[0] (phase-like oscillator)
      - dim  2:    leaky accumulator (0.90) driven by u[4]
      - dims 3..4: exact recall hold (0.992) injected at t=0 via u[5:7]
      - dims 5..6: nonnormal shear decay block [[0.72, 3.20], [0.00, 0.52]] driven by u[7]
      - dims 7..9: 3-mode weakly coupled nonnormal cascade (eigenvalues 0.85, 0.78, 0.65, shears 2.2)
    Nuance/redundant dims (10..31):
      - dims 10..13: 4 damped echo modes (rho in [0.25, 0.45]) coupled weakly from active modes
      - dims 14..31: 18 rapidly damped residual noise modes (rho in [0.10, 0.30])
    All rotated by a random orthogonal matrix Q in O(32) so axis-aligned truncation fails.
    Returns (W, U, b, C, d, info).
    """
    rng = np.random.default_rng(seed)
    W_loc = np.zeros((n, n), dtype=np.float64)
    # 0..1: damped rotation
    th = np.pi / 4.0
    r_rot = 0.985
    W_loc[0:2, 0:2] = r_rot * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    # 2: accumulator
    W_loc[2, 2] = 0.90
    # 3..4: long-horizon recall memory (nearly identity -> lambda shift helps enormously!)
    W_loc[3, 3] = 0.992
    W_loc[4, 4] = 0.992
    # 5..6: nonnormal shear decay
    W_loc[5:7, 5:7] = DECAY_MAT
    # 7..9: 3-mode nonnormal cascade
    W_loc[7:10, 7:10] = np.array(
        [
            [0.85, 2.40, 0.00],
            [0.00, 0.78, 2.10],
            [0.00, 0.00, 0.65],
        ]
    )
    # 10..13: weakly coupled damped echoes
    for j in range(10, 14):
        W_loc[j, j] = rng.uniform(0.25, 0.45)
        W_loc[j, j - 10] = 0.08
    # 14..31: rapidly damped residual modes
    for j in range(14, n):
        W_loc[j, j] = rng.uniform(0.10, 0.30)
        if j + 1 < n and j % 3 == 0:
            W_loc[j, j + 1] = 0.35

    U_loc = np.zeros((n, D_IN), dtype=np.float64)
    U_loc[0, 0] = 0.45
    U_loc[1, 1] = 0.35
    U_loc[2, 4] = 0.25
    U_loc[3, 5] = 1.00
    U_loc[4, 6] = 1.00
    U_loc[6, 7] = 0.35
    U_loc[9, 2] = 0.30
    U_loc[8, 3] = 0.20

    # Readout covers primary (0..2), recall (3..4), decay (5..6), cascade (7..8)
    C_loc = np.zeros((D_OUT_LIN, n), dtype=np.float64)
    for k in range(9):
        C_loc[k, k] = 1.0
    # Slight coupling to echo modes on dims 0..1 to make truncation nontrivial
    C_loc[0, 10] = 0.02
    C_loc[1, 11] = 0.02

    # Random orthogonal basis rotation Q
    G = rng.standard_normal((n, n))
    Q, _ = np.linalg.qr(G)
    W = Q @ W_loc @ Q.T
    U = Q @ U_loc
    b = np.zeros(n, dtype=np.float64)
    C = C_loc @ Q.T
    d = np.zeros(D_OUT_LIN, dtype=np.float64)

    eigs = np.linalg.eigvals(W)
    rho = float(np.max(np.abs(eigs)))
    Mt = np.eye(n)
    max_norm = 1.0
    t_peak = 0
    for t in range(1, 33):
        Mt = Mt @ W
        sn = float(np.linalg.norm(Mt, ord=2))
        if sn > max_norm:
            max_norm = sn
            t_peak = t

    return W, U, b, C, d, {"rho": rho, "max_pow_norm_2": max_norm, "t_peak": float(t_peak)}


def sample_linear_batch(
    W: np.ndarray,
    U: np.ndarray,
    b: np.ndarray,
    C: np.ndarray,
    d: np.ndarray,
    depth: int,
    batch_size: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (u, h_seq, y_final) for exact nonnormal linear teacher."""
    rng = np.random.default_rng(seed)
    u = np.zeros((batch_size, depth, D_IN), dtype=np.float64)
    u[:, :, 0:5] = rng.uniform(-1.0, 1.0, size=(batch_size, depth, 5))
    u[:, 0, 5:7] = rng.choice([-1.0, 1.0], size=(batch_size, 2))
    u[:, :, 7] = rng.uniform(-1.0, 1.0, size=(batch_size, depth))

    n = W.shape[0]
    h_seq = np.zeros((batch_size, depth + 1, n), dtype=np.float64)
    h = np.zeros((batch_size, n), dtype=np.float64)
    for t in range(depth):
        h = h @ W.T + u[:, t, :] @ U.T + b
        h_seq[:, t + 1, :] = h
    y = h @ C.T + d
    return torch.from_numpy(u), torch.from_numpy(h_seq), torch.from_numpy(y)


def nonlinear_task_loss(
    logits: torch.Tensor, batch: Batch
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Multi-head exact supervision loss for Regime A (`D_OUT_NL = 19`)."""
    ce = torch.nn.functional.cross_entropy
    mse = torch.nn.functional.mse_loss
    l_mod8 = ce(logits[:, 0:8], batch.mod8)
    l_par = ce(logits[:, 8:10], batch.parity)
    l_fsm = ce(logits[:, 10:14], batch.fsm)
    l_acc = mse(logits[:, 14], batch.accum)
    l_rec = mse(logits[:, 15:17], batch.recall)
    l_dec = mse(logits[:, 17:19], batch.decay)
    total = l_mod8 + l_par + l_fsm + 2.0 * l_acc + 2.0 * l_rec + 0.5 * l_dec
    return total, {
        "mod8": l_mod8.detach(),
        "parity": l_par.detach(),
        "fsm": l_fsm.detach(),
        "accum": l_acc.detach(),
        "recall": l_rec.detach(),
        "decay": l_dec.detach(),
    }


def score_nonlinear_exact(logits: torch.Tensor, batch: Batch) -> dict[str, np.ndarray]:
    """Return per-example boolean exactness arrays (unit = individual sequence)."""
    p_mod8 = logits[:, 0:8].argmax(dim=-1) == batch.mod8
    p_par = logits[:, 8:10].argmax(dim=-1) == batch.parity
    p_fsm = logits[:, 10:14].argmax(dim=-1) == batch.fsm
    p_acc = (logits[:, 14] - batch.accum).abs() < 0.15
    p_rec = ((torch.sign(logits[:, 15:17]) == torch.sign(batch.recall)).all(dim=-1))
    prim = p_mod8 & p_par & p_fsm & p_acc
    dec_err = ((logits[:, 17:19] - batch.decay) ** 2).mean(dim=-1)
    return {
        "primary_exact": prim.cpu().numpy(),
        "mod8_ok": p_mod8.cpu().numpy(),
        "parity_ok": p_par.cpu().numpy(),
        "fsm_ok": p_fsm.cpu().numpy(),
        "accum_ok": p_acc.cpu().numpy(),
        "recall_exact": p_rec.cpu().numpy(),
        "decay_mse": dec_err.cpu().numpy(),
    }
