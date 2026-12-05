"""Budgeted replay for a shared-weight recurrent graph.

The budget counts retained loop-state snapshots. Primitive scratch arrays,
parameters, output/cotangent arrays and gradient accumulators are separate.
This planner is exhaustive within uniform segments plus prefix replay; it
does not implement globally optimal pebbling or Revolve.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np

from .examples import build_step
from .ir import compile_reverse, evaluate


@dataclass(frozen=True)
class ReplayPlan:
    depth: int
    strategy: str
    interval: int
    state_bytes: int
    budget_bytes: int
    retained_state_slots: int
    replay_forward_calls: int

    @property
    def retained_state_bytes(self) -> int:
        return self.retained_state_slots * self.state_bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "retained_state_bytes": self.retained_state_bytes,
            "scope": "uniform_segments_or_prefix; retained_states_only",
        }


def _segment_slots(depth: int, interval: int) -> int:
    starts = list(range(0, depth, interval))
    # All segment starts survive the forward pass. Reverse frees a start before
    # restoring that segment, and frees each local state after its pullback.
    return max(
        len(starts),
        *(i + min(interval, depth - start) for i, start in enumerate(starts)),
    )


def plan_replay(depth: int, state_bytes: int, budget_bytes: int) -> ReplayPlan:
    """Minimize replay calls among every uniform interval and prefix fallback."""
    for name, value in (
        ("depth", depth),
        ("state_bytes", state_bytes),
        ("budget_bytes", budget_bytes),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    candidates = []
    for interval in range(1, depth + 1):
        slots = _segment_slots(depth, interval)
        if slots * state_bytes <= budget_bytes:
            strategy = "full" if interval == 1 else "segments"
            candidates.append(
                ReplayPlan(
                    depth,
                    strategy,
                    interval,
                    state_bytes,
                    budget_bytes,
                    slots,
                    depth - math.ceil(depth / interval),
                )
            )
    prefix_slots = min(depth, 2)
    if prefix_slots * state_bytes <= budget_bytes:
        candidates.append(
            ReplayPlan(
                depth,
                "prefix",
                0,
                state_bytes,
                budget_bytes,
                prefix_slots,
                depth * (depth - 1) // 2,
            )
        )
    if not candidates:
        raise ValueError(
            f"budget needs at least {min(depth, 2) * state_bytes} retained-state bytes"
        )
    return min(
        candidates,
        key=lambda p: (p.replay_forward_calls, p.retained_state_slots, p.interval),
    )


def mask_for_visit(
    shape: tuple[int, int],
    seed: int,
    visit: int,
    keep_probability: float = 1.0,
    dtype: str = "float64",
) -> np.ndarray:
    """Counter-addressed realized noise; replay never advances global RNG state."""
    if type(seed) is not int or seed < 0 or type(visit) is not int or visit < 0:
        raise ValueError("seed and visit must be nonnegative integers")
    if not math.isfinite(keep_probability) or not 0 < keep_probability <= 1:
        raise ValueError("keep_probability must be finite in (0, 1]")
    rng = np.random.Generator(
        np.random.PCG64(np.random.SeedSequence([seed, visit, 0xCA7100]))
    )
    return (rng.binomial(1, keep_probability, shape) / keep_probability).astype(dtype)


def loop_vjp(
    feeds: Mapping[str, np.ndarray],
    depth: int,
    cotangent: np.ndarray,
    *,
    budget_bytes: int | None = None,
    seed: int = 0,
    keep_probability: float = 1.0,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """Evaluate T visits and their shared W/b/x pullback using a bounded tape."""
    if set(feeds) != {"h", "x", "W", "b"}:
        raise ValueError("feeds must contain exactly h, x, W, b")
    if not isinstance(feeds["h"], np.ndarray) or feeds["h"].ndim != 2:
        raise ValueError("h must be a rank-two array")
    frozen = {name: np.array(value, copy=True) for name, value in feeds.items()}
    for value in frozen.values():
        value.flags.writeable = False
    shape = frozen["h"].shape
    dtype = frozen["h"].dtype.name
    step = build_step(*shape, dtype=dtype)
    reverse = compile_reverse(step)
    mask_for_visit(
        shape, seed, 0, keep_probability, dtype
    )  # Validate before execution.
    state_bytes = frozen["h"].nbytes
    if type(depth) is not int or depth <= 0:
        raise ValueError("depth must be positive")
    budget = depth * state_bytes if budget_bytes is None else budget_bytes
    plan = plan_replay(depth, state_bytes, budget)
    cotangent = np.asarray(cotangent)
    if (
        cotangent.shape != shape
        or cotangent.dtype.name != dtype
        or not np.isfinite(cotangent).all()
    ):
        raise ValueError(
            "cotangent must match the output shape/dtype and contain finite values"
        )
    constants = {name: frozen[name] for name in ("W", "b", "x")}
    forward_calls = 0
    replay_calls = 0
    peak_slots = 0

    def arguments(h: np.ndarray, visit: int) -> dict[str, np.ndarray]:
        return {
            **constants,
            "h": h,
            "mask": mask_for_visit(shape, seed, visit, keep_probability, dtype),
        }

    def forward(h: np.ndarray, visit: int, replay: bool = False) -> np.ndarray:
        nonlocal forward_calls, replay_calls
        forward_calls += int(not replay)
        replay_calls += int(replay)
        return evaluate(step, arguments(h, visit))

    started = time.perf_counter()
    h = frozen["h"]
    checkpoints: dict[int, np.ndarray] = {}
    for visit in range(depth):
        if (plan.strategy == "prefix" and visit == 0) or (
            plan.strategy != "prefix" and visit % plan.interval == 0
        ):
            checkpoints[visit] = h
        peak_slots = max(peak_slots, len(checkpoints))
        h = forward(h, visit)
    output = h
    del h
    gradients = {name: np.zeros_like(constants[name]) for name in ("W", "b", "x")}
    adjoint = cotangent.copy()

    def back(h: np.ndarray, visit: int) -> None:
        nonlocal adjoint
        grads = reverse.run(arguments(h, visit), adjoint)
        for name in gradients:
            gradients[name] += grads[name]
        adjoint = grads["h"]

    if plan.strategy == "prefix":
        for visit in reversed(range(depth)):
            h = checkpoints[0]
            for prefix_visit in range(visit):
                h = forward(h, prefix_visit, replay=True)
                peak_slots = max(peak_slots, 2)
            back(h, visit)
        checkpoints.clear()
    else:
        starts = sorted(checkpoints, reverse=True)
        for start in starts:
            local = [checkpoints.pop(start)]
            end = min(start + plan.interval, depth)
            for visit in range(start, end - 1):
                local.append(forward(local[-1], visit, replay=True))
            peak_slots = max(peak_slots, len(checkpoints) + len(local))
            for visit in reversed(range(start, end)):
                back(local.pop(), visit)
    gradients["h"] = adjoint
    if peak_slots > plan.retained_state_slots or peak_slots * state_bytes > budget:
        raise AssertionError("retained-state budget exceeded")
    if replay_calls != plan.replay_forward_calls:
        raise AssertionError("replay execution differs from the chosen plan")
    receipt = {
        **plan.to_dict(),
        "observed_peak_retained_state_slots": peak_slots,
        "observed_peak_retained_state_bytes": peak_slots * state_bytes,
        "initial_forward_calls": forward_calls,
        "replay_forward_calls": replay_calls,
        "vjp_primal_calls": depth,
        "reverse_calls": depth,
        "total_primal_calls": forward_calls + replay_calls + depth,
        "wall_seconds": time.perf_counter() - started,
        "mask_replay": "PCG64 SeedSequence(seed, visit, domain); fixed keep_probability",
        "excluded_from_budget": [
            "primitive workspace",
            "live forward/replay working state and temporary results",
            "parameters and driven input",
            "final output",
            "cotangents and gradient accumulators",
            "allocator and interpreter overhead",
        ],
        "program_sha256": step.sha256,
    }
    return output, gradients, receipt
