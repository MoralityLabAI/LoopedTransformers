"""Small graph constructors for recurrent weight sharing and attention."""

from __future__ import annotations

import numpy as np

from .ir import Builder, Program


def _step(
    builder: Builder, h: str, x: str, weight: str, bias: str, mask: str, prefix: str
) -> str:
    masked = builder.op("multiply", h, mask, name=prefix + "masked")
    linear = builder.op("matmul", masked, weight, name=prefix + "linear")
    driven = builder.op("add", linear, x, name=prefix + "driven")
    biased = builder.op("add", driven, bias, name=prefix + "biased")
    return builder.op("tanh", biased, name=prefix + "out")


def build_step(batch: int, width: int, dtype: str = "float64") -> Program:
    """h' = tanh((h * mask) @ W + x + b), with an explicit realized mask."""
    builder = Builder()
    h = builder.input("h", (batch, width), dtype)
    x = builder.input("x", (batch, width), dtype)
    weight = builder.input("W", (width, width), dtype)
    bias = builder.input("b", (width,), dtype)
    mask = builder.input("mask", (batch, width), dtype)
    return builder.finish(_step(builder, h, x, weight, bias, mask, "step_"))


def build_unrolled(
    batch: int, width: int, depth: int, dtype: str = "float64"
) -> Program:
    """Unroll a fixed number of visits, preserving one W, b, and x value."""
    if type(depth) is not int or depth < 0:
        raise ValueError("depth must be a nonnegative integer")
    builder = Builder()
    h = builder.input("h", (batch, width), dtype)
    x = builder.input("x", (batch, width), dtype)
    weight = builder.input("W", (width, width), dtype)
    bias = builder.input("b", (width,), dtype)
    for step in range(depth):
        mask = builder.input(f"mask_{step}", (batch, width), dtype)
        h = _step(builder, h, x, weight, bias, mask, f"visit_{step}_")
    return builder.finish(h)


def build_attention(
    queries: int,
    keys: int,
    width: int,
    value_width: int | None = None,
    dtype: str = "float64",
) -> Program:
    """Stable softmax(Q K^T / sqrt(width)) V for one attention head."""
    value_width = width if value_width is None else value_width
    builder = Builder()
    q = builder.input("Q", (queries, width), dtype)
    k = builder.input("K", (keys, width), dtype)
    v = builder.input("V", (keys, value_width), dtype)
    kt = builder.op("transpose", k, name="Kt")
    raw = builder.op("matmul", q, kt, name="raw_scores")
    scores = builder.op("scale", raw, name="scores", factor=width**-0.5)
    probabilities = builder.op("softmax", scores, name="probabilities", axis=-1)
    return builder.finish(builder.op("matmul", probabilities, v, name="attention"))


def recurrent_feeds(
    batch: int,
    width: int,
    depth: int | None = None,
    seed: int = 0,
    dtype: str = "float64",
    keep_probability: float = 0.8,
) -> dict[str, np.ndarray]:
    """Generate a reproducible small development fixture; depth=None is one step."""
    if not 0 < keep_probability <= 1:
        raise ValueError("keep_probability must be in (0, 1]")
    rng = np.random.default_rng(seed)
    result = {
        "h": rng.normal(0, 0.3, (batch, width)).astype(dtype),
        "x": rng.normal(0, 0.2, (batch, width)).astype(dtype),
        "W": rng.normal(0, 0.35 / np.sqrt(width), (width, width)).astype(dtype),
        "b": rng.normal(0, 0.1, (width,)).astype(dtype),
    }
    names = ["mask"] if depth is None else [f"mask_{i}" for i in range(depth)]
    for name in names:
        result[name] = (
            rng.binomial(1, keep_probability, (batch, width)) / keep_probability
        ).astype(dtype)
    return result
