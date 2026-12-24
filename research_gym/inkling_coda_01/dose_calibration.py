"""Native-cast postcast L2 dose calibration adapted from archived SWL01 repair.

Source-pinned lineage:
  MoralityLabAI/BPD@18b225b28ee2f058ab0984e5384680b34538f0c7
  LoopedLensChallenge/work/swl_ndif_repair_math.py

Pure torch implementation compatible with both local BF16/FP32 PyTorch runs and
remote nnsight traces (`nnsight.register(dose_calibration)`).
"""
from __future__ import annotations

import math


def calibrated(pre, direction, target_dose=1.0, max_scale=None, steps=24):
    """Find scalar s >= 0 so ||(pre + (s * unit).to(pre.dtype)).float() - pre.float()||_2 ~= target_dose.

    Preserves exact zero identity when target_dose == 0. Operates without reading
    any downstream outcomes or labels.
    """
    import torch

    if target_dose < 0 or not math.isfinite(float(target_dose)):
        raise ValueError(f"invalid target_dose: {target_dose}")
    if target_dose == 0:
        return pre + torch.zeros_like(pre)

    dir_f = direction.to(device=pre.device, dtype=torch.float32)
    norm = dir_f.norm()
    if float(norm) <= 1e-12:
        raise ValueError("cannot calibrate zero-norm direction")
    unit = dir_f / norm
    target = dir_f.new_tensor(float(target_dose))
    upper = float(max_scale) if max_scale is not None else max(2.0 * float(target_dose), float(target_dose) + 1.0)
    scale_low = dir_f.new_tensor(0.0)
    scale_high = dir_f.new_tensor(upper)

    def applied(scale):
        return pre + (scale * unit).to(pre.dtype)

    pre_f = pre.float()
    # Expand upper bound if native quantization requires a slightly larger pre-cast scale
    for _ in range(8):
        if (applied(scale_high).float() - pre_f).norm() >= target:
            break
        scale_high = scale_high * 2.0

    for _ in range(steps):
        middle = (scale_low + scale_high) * 0.5
        too_small = (applied(middle).float() - pre_f).norm() < target
        scale_low = torch.where(too_small, middle, scale_low)
        scale_high = torch.where(too_small, scale_high, middle)

    small, large = applied(scale_low), applied(scale_high)
    small_err = ((small.float() - pre_f).norm() - target).abs()
    large_err = ((large.float() - pre_f).norm() - target).abs()
    return torch.where(small_err <= large_err, small, large)


def delivered_l2(before, after) -> float:
    return float((after.float() - before.float()).norm().item())


def check_dose_tolerance(actual: float, target: float, rel_tol: float = 0.01) -> bool:
    if target == 0:
        return actual == 0.0
    return abs(actual / target - 1.0) <= rel_tol
