"""Stable dense and tiled attention pullbacks, with measured persistent tape.

The tiled path regenerates probabilities from Q/K and saved row statistics.
It is a NumPy reference with no dropout, masking or fused GPU kernels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AttentionTape:
    q: np.ndarray
    k: np.ndarray
    v: np.ndarray
    output: np.ndarray
    row_max: np.ndarray
    row_sum: np.ndarray
    probabilities: np.ndarray | None
    query_tile: int
    key_tile: int

    @property
    def nbytes(self) -> int:
        arrays = (
            self.q,
            self.k,
            self.v,
            self.output,
            self.row_max,
            self.row_sum,
            self.probabilities,
        )
        return sum(a.nbytes for a in arrays if a is not None)

    @property
    def largest_score_block_elements(self) -> int:
        return min(self.query_tile, len(self.q)) * min(self.key_tile, len(self.k))


def _inputs(
    q: np.ndarray, k: np.ndarray, v: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if any(not isinstance(a, np.ndarray) or a.ndim != 2 for a in (q, k, v)):
        raise ValueError("Q, K and V must be rank-two arrays")
    if any(a.dtype.name not in {"float32", "float64"} for a in (q, k, v)):
        raise ValueError("Q, K and V require floating-point values")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("Q, K and V dtypes must match")
    if (
        q.shape[1] != k.shape[1]
        or k.shape[0] != v.shape[0]
        or min(*q.shape, *k.shape, *v.shape) <= 0
    ):
        raise ValueError("incompatible attention dimensions")
    if not all(np.isfinite(a).all() for a in (q, k, v)):
        raise ValueError("attention inputs must be finite")
    result = tuple(a.copy() for a in (q, k, v))
    for a in result:
        a.flags.writeable = False
    return result


def attention_forward(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    query_tile: int | None = None,
    key_tile: int | None = None,
) -> AttentionTape:
    q, k, v = _inputs(q, k, v)
    scale = 1 / math.sqrt(q.shape[1])
    if query_tile is None and key_tile is None:
        scores = (q @ k.T) * scale
        row_max = scores.max(axis=1, keepdims=True)
        probabilities = np.exp(scores - row_max)
        row_sum = probabilities.sum(axis=1, keepdims=True)
        probabilities /= row_sum
        output = probabilities @ v
        tape = AttentionTape(
            q, k, v, output, row_max, row_sum, probabilities, len(q), len(k)
        )
    else:
        if (
            type(query_tile) is not int
            or type(key_tile) is not int
            or min(query_tile, key_tile) <= 0
        ):
            raise ValueError("both tile sizes must be positive integers")
        output = np.empty((len(q), v.shape[1]), dtype=q.dtype)
        row_max = np.empty((len(q), 1), dtype=q.dtype)
        row_sum = np.empty_like(row_max)
        for qs in range(0, len(q), query_tile):
            qe = min(len(q), qs + query_tile)
            m = np.full((qe - qs, 1), -np.inf, dtype=q.dtype)
            ell = np.zeros_like(m)
            numerator = np.zeros((qe - qs, v.shape[1]), dtype=q.dtype)
            for ks in range(0, len(k), key_tile):
                ke = min(len(k), ks + key_tile)
                scores = (q[qs:qe] @ k[ks:ke].T) * scale
                new_max = np.maximum(m, scores.max(axis=1, keepdims=True))
                alpha = np.exp(m - new_max)
                block = np.exp(scores - new_max)
                ell = alpha * ell + block.sum(axis=1, keepdims=True)
                numerator = alpha * numerator + block @ v[ks:ke]
                m = new_max
            output[qs:qe] = numerator / ell
            row_max[qs:qe], row_sum[qs:qe] = m, ell
        tape = AttentionTape(
            q, k, v, output, row_max, row_sum, None, query_tile, key_tile
        )
    if not all(np.isfinite(a).all() for a in (tape.output, tape.row_max, tape.row_sum)):
        raise FloatingPointError("attention overflowed its floating-point domain")
    for a in (tape.output, tape.row_max, tape.row_sum, tape.probabilities):
        if a is not None:
            a.flags.writeable = False
    return tape


def attention_backward(
    tape: AttentionTape, cotangent: np.ndarray
) -> dict[str, np.ndarray]:
    if (
        not isinstance(cotangent, np.ndarray)
        or cotangent.shape != tape.output.shape
        or cotangent.dtype != tape.output.dtype
        or not np.isfinite(cotangent).all()
    ):
        raise ValueError("cotangent must match the finite output type")
    q, k, v = tape.q, tape.k, tape.v
    scale = 1 / math.sqrt(q.shape[1])
    dq, dk, dv = np.zeros_like(q), np.zeros_like(k), np.zeros_like(v)
    correction = (cotangent * tape.output).sum(axis=1, keepdims=True)
    for qs in range(0, len(q), tape.query_tile):
        qe = min(len(q), qs + tape.query_tile)
        for ks in range(0, len(k), tape.key_tile):
            ke = min(len(k), ks + tape.key_tile)
            if tape.probabilities is None:
                scores = (q[qs:qe] @ k[ks:ke].T) * scale
                probabilities = (
                    np.exp(scores - tape.row_max[qs:qe]) / tape.row_sum[qs:qe]
                )
            else:
                probabilities = tape.probabilities[qs:qe, ks:ke]
            dp = cotangent[qs:qe] @ v[ks:ke].T
            ds = probabilities * (dp - correction[qs:qe])
            dq[qs:qe] += (ds @ k[ks:ke]) * scale
            dk[ks:ke] += (ds.T @ q[qs:qe]) * scale
            dv[ks:ke] += probabilities.T @ cotangent[qs:qe]
    if not all(np.isfinite(a).all() for a in (dq, dk, dv)):
        raise FloatingPointError(
            "attention pullback overflowed its floating-point domain"
        )
    return {"Q": dq, "K": dk, "V": dv}
