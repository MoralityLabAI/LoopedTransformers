"""Batched exact readout for small integer anchors. The encoder still uses floating point."""

from math import lcm

import numpy as np

LIMIT = 2**30
COMMON = lcm(*range(10, 19))


def score_grid(grid):
    """Return limiting scores in units of 1/COMMON of an anchor grid step."""
    if (
        not isinstance(grid, np.ndarray)
        or grid.dtype != np.int64
        or grid.ndim < 2
        or grid.shape[-1] != 9
        or not grid.size
    ):
        raise ValueError("Expected a nonempty int64 array of nine-component anchors")
    # Bound intermediates before any abs, negation or multiplication. In particular
    # |numer| <= 48 M, 10 <= denom <= 18, and |numer| * COMMON fits in int64.
    if grid.max() > LIMIT or grid.min() < -LIMIT:
        raise ValueError("Use arbitrary precision for large inputs")
    v = grid[..., :8] * 4
    order = np.argsort(v, axis=-1)[..., ::-1]
    t = np.take_along_axis(v, order, axis=-1)
    signs = np.where(order < 4, np.int64(1), np.int64(-1))
    zero = np.zeros_like(grid[..., :1])

    def prefixes(x):
        return np.concatenate((zero, x.cumsum(axis=-1)), axis=-1)

    n = 16 * grid[..., 8:] + prefixes(signs * t)
    d = 14 - prefixes(signs)
    stop = np.concatenate((n[..., :-1] + d[..., :-1] * t <= 0, np.ones_like(zero, dtype=bool)), axis=-1)
    k = stop.argmax(axis=-1, keepdims=True)
    y = np.take_along_axis(n, k, axis=-1)
    den = np.take_along_axis(d, k, axis=-1)
    active = np.maximum(0, v * den + y)
    rhs = (
        16 * grid[..., 8:] * den
        + active[..., :4].sum(-1, keepdims=True)
        - active[..., 4:].sum(-1, keepdims=True)
    )
    if np.any(14 * y != rhs) or np.any(COMMON % den):
        raise ArithmeticError("Invalid exact score")
    return (y * (COMMON // den))[..., 0]


def winners(grid, mask):
    """Resolve ties by the lowest slot for top-1 reporting. Expose ties separately."""
    s = score_grid(grid)
    if mask.dtype != np.bool_ or s.shape != mask.shape or not mask.any(axis=-1).all():
        raise ValueError("Invalid candidates")
    live = np.where(mask, s, np.iinfo(np.int64).min)
    tied = (live == live.max(-1, keepdims=True)).sum(-1) > 1
    return live.argmax(-1), tied
