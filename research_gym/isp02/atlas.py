"""Krylov and ordered tangent products with explicit scale accounting.

The column-normalized spectrum describes geometry after changing column units.
It is not the spectrum of the raw Krylov matrix. Coefficient costs restore those
units. All reported ranks are numerical ranks at a published threshold.
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

KINDS = ("frozen_jacobian", "trajectory_tangent")


def finite(value, *, ndim=None):
    result = np.asarray(value)
    if result.dtype.kind not in "fiu" or not np.isfinite(result).all():
        raise ValueError("finite real numeric arrays required")
    if ndim is not None and result.ndim != ndim:
        raise ValueError("array dimension mismatch")
    return result


def real_cast(value, dtype, *, ndim=None):
    result = finite(value, ndim=ndim)
    try:
        with np.errstate(over="raise", invalid="raise"):
            result = result.astype(dtype)
    except FloatingPointError as exc:
        raise ValueError("conversion exceeds the requested precision") from exc
    return finite(result, ndim=ndim)


def unit_and_log(vector):
    """Normalize through max-abs scaling; preserve representable subnormals."""
    maximum = float(np.max(np.abs(vector)))
    if maximum == 0:
        return np.zeros_like(vector), -np.inf
    scaled = vector / maximum
    length = float(np.linalg.norm(scaled.astype(np.float64)))
    return scaled / length, float(np.log2(maximum) + np.log2(length))


@dataclass(frozen=True)
class Products:
    raw: np.ndarray
    unit: np.ndarray
    log2_scales: np.ndarray
    kind: str
    precision: str

    def __post_init__(self):
        if self.kind not in KINDS or self.precision not in ("float32", "float64"):
            raise ValueError("unsupported product kind or precision")
        raw, unit = finite(self.raw, ndim=2), finite(self.unit, ndim=2)
        scales = np.asarray(self.log2_scales)
        if scales.dtype.kind not in "fiu":
            raise ValueError("product scales must be real numeric values")
        scales = scales.astype(np.float64)
        if raw.shape != unit.shape or scales.shape != (raw.shape[1],):
            raise ValueError("inconsistent product dimensions")
        if not 1 <= raw.shape[0] <= 4096 or not 1 <= raw.shape[1] <= 129:
            raise ValueError("product outside configured size limits")
        if raw.dtype != np.dtype(self.precision) or unit.dtype != np.dtype(self.precision):
            raise ValueError("stored product dtype differs from its declared precision")
        if np.isnan(scales).any() or np.isposinf(scales).any():
            raise ValueError("invalid product scale")
        lengths = np.linalg.norm(unit.astype(np.float64), axis=0)
        present = np.isfinite(scales)
        if np.any(np.abs(lengths[present] - 1.) > 64 * np.finfo(self.precision).eps):
            raise ValueError("finite-scale columns must have unit norm")
        if np.any(lengths[~present] != 0):
            raise ValueError("zero-scale columns must have zero direction")
        # Raw and normalized transport round independently. Their later columns
        # can diverge, including different underflow times; neither is a witness
        # authenticating the other. The scale-direction invariant holds exactly
        # at the representation level and is necessary for coefficient costs.
        for name, value in (("raw", raw), ("unit", unit), ("log2_scales", scales)):
            copied = value.copy()
            copied.setflags(write=False)
            object.__setattr__(self, name, copied)


def from_jvp(jvp: Callable[[int, np.ndarray], np.ndarray], source, steps: int,
             *, kind: str, precision="float64") -> Products:
    """Accept the same local JVP callback used by the SPC full-state adapter.

    For frozen_jacobian the caller must hold the evaluation state fixed. For
    trajectory_tangent callback k must differentiate the transition at state k.
    The resulting columns are v, J0 v, J1 J0 v, ... . The callback is called
    twice per transition, once for raw and once for normalized transport.
    """
    if kind not in KINDS or precision not in ("float32", "float64"):
        raise ValueError("explicit product kind and supported precision required")
    vector = finite(source, ndim=1)
    if not 1 <= vector.size <= 4096 or type(steps) is not int or not 0 <= steps <= 128:
        raise ValueError("dimension <=4096 and 0<=steps<=128 required")
    dtype = np.dtype(precision)
    vector = real_cast(vector, dtype, ndim=1)
    unit, scale = unit_and_log(vector)
    raw_columns, unit_columns, scales = [vector.copy()], [unit.copy()], [scale]
    for k in range(steps):
        with np.errstate(over="raise", invalid="raise"):
            vector = real_cast(jvp(k, vector), dtype, ndim=1)
            candidate = real_cast(jvp(k, unit), dtype, ndim=1)
        if vector.shape != unit.shape or candidate.shape != unit.shape:
            raise ValueError("JVP shape changed")
        finite(vector)
        finite(candidate)
        unit, increment = unit_and_log(candidate)
        scale = scale + increment
        raw_columns.append(vector.copy())
        unit_columns.append(unit.copy())
        scales.append(scale)
    return Products(np.column_stack(raw_columns), np.column_stack(unit_columns),
                    np.asarray(scales), kind, precision)


def from_jacobians(jacobians, source, steps: int, *, kind: str, precision="float64"):
    operators = finite(jacobians)
    dim = finite(source, ndim=1).size
    if dim > 256:
        raise ValueError("dense capture limit is 256; use the JVP interface")
    expected = (dim, dim) if kind == "frozen_jacobian" else (steps, dim, dim)
    if operators.shape != expected:
        raise ValueError(f"expected Jacobian shape {expected}")
    operators = real_cast(operators, precision)
    return from_jvp(lambda k, v: (operators if kind == "frozen_jacobian" else operators[k]) @ v,
                    source, steps, kind=kind, precision=precision)


def spectrum(matrix, precision):
    matrix = finite(matrix, ndim=2)
    singular = np.linalg.svd(matrix.astype(precision), compute_uv=False)
    threshold = float(max(matrix.shape) * np.finfo(precision).eps * (singular[0] if singular.size else 0))
    return {"rank": int(np.sum(singular > threshold)), "threshold": threshold,
            "singular_values": singular.astype(float).tolist()}


def reach(products: Products, readout, target, *, coefficient_bits=64):
    """One numerical witness; its over-budget cost is not an impossibility proof."""
    readout, target = finite(readout, ndim=2), finite(target, ndim=1)
    if readout.shape != (target.size, products.raw.shape[0]):
        raise ValueError("readout/target shape mismatch")
    if not np.isfinite(coefficient_bits) or not 0 <= coefficient_bits <= 4096:
        raise ValueError("coefficient budget out of range")
    task_columns = readout @ products.unit
    rcond = max(task_columns.shape) * np.finfo(products.precision).eps
    scaled_coefficients = np.linalg.lstsq(task_columns, target, rcond=rcond)[0]
    residual = float(np.linalg.norm(task_columns @ scaled_coefficients - target))
    active = (scaled_coefficients != 0) & np.isfinite(products.log2_scales)
    logs = np.log2(np.abs(scaled_coefficients[active])) - products.log2_scales[active]
    maximum = float(np.max(logs)) if logs.size else None
    raw_coefficients = np.zeros_like(scaled_coefficients, dtype=np.float64)
    representable = maximum is None or maximum <= 1023
    if representable:
        raw_coefficients[active] = np.sign(scaled_coefficients[active]) * np.exp2(logs)
    tolerance = float(100 * np.finfo(products.precision).eps * max(1., float(np.linalg.norm(target))))
    raw_error = None
    if representable:
        with np.errstate(over="ignore", invalid="ignore"):
            raw_error = float(np.linalg.norm(readout @ products.raw @ raw_coefficients - target))
        if not np.isfinite(raw_error):
            raw_error = None
    return {"normalized_solve_residual": residual, "raw_replay_residual": raw_error,
            "residual_tolerance": tolerance, "candidate_log2_coefficient_linf": maximum,
            "coefficient_bits": coefficient_bits,
            "candidate_within_budget": maximum is None or maximum <= coefficient_bits,
            "numerically_in_span": bool(residual <= tolerance),
            "raw_coefficients": raw_coefficients.tolist() if representable else None,
            "cost_scope": "candidate witness; no minimum-budget feasibility claim"}


def analyze(products: Products, *, readout=None, target=None, coefficient_bits=64, seed=20261203):
    raw = spectrum(products.raw, products.precision)
    normalized = spectrum(products.unit, products.precision)
    result = {"kind": products.kind, "precision": products.precision, "raw": raw,
              "column_normalized": normalized,
              "log2_column_scales": [float(x) if np.isfinite(x) else None for x in products.log2_scales],
              "spectrum_units": "raw and unit-column singular values use different column units"}
    if (readout is None) != (target is None):
        raise ValueError("readout and target must be supplied together")
    if readout is not None:
        result["reach"] = reach(products, readout, target, coefficient_bits=coefficient_bits)
        rng = np.random.default_rng(seed)
        rank = normalized["rank"]
        controls = []
        for _ in range(8):
            random_basis = np.linalg.qr(rng.normal(size=(products.raw.shape[0], rank)))[0]
            task = np.asarray(readout) @ random_basis
            c = np.linalg.lstsq(task, target, rcond=None)[0]
            controls.append(float(np.linalg.norm(task @ c - target)))
        result["random_rank_matched_controls"] = {"rank": rank, "seed": seed,
            "residuals": controls, "scope": "descriptive subspace geometry; coefficient units differ"}
    return result


def save_products(path, products: Products, *, provenance: dict):
    """Persist an observed capture; require context and reject overwrite."""
    path = Path(path)
    for key in ("root_id", "source", "evidence_class"):
        if not isinstance(provenance.get(key), str) or not provenance[key]:
            raise ValueError(f"provenance requires {key}")
    payload = json.dumps({**provenance, "schema_version": 1, "kind": products.kind,
                          "precision": products.precision}, sort_keys=True, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, raw=products.raw, unit=products.unit,
                            log2_scales=products.log2_scales, metadata=np.asarray(payload))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_products(path):
    path = Path(path)
    if path.stat().st_size > 64 * 1024**2:
        raise ValueError("capture exceeds 64 MiB")
    with zipfile.ZipFile(path) as archive:
        if sum(info.file_size for info in archive.infolist()) > 64 * 1024**2:
            raise ValueError("expanded capture exceeds 64 MiB")
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {"raw", "unit", "log2_scales", "metadata"}:
            raise ValueError("unsupported capture members")
        raw, unit = finite(data["raw"], ndim=2), finite(data["unit"], ndim=2)
        scales = np.asarray(data["log2_scales"])
        if scales.dtype.kind not in "fiu":
            raise ValueError("product scales must be real numeric values")
        metadata = json.loads(str(data["metadata"]))
        if raw.shape != unit.shape or scales.shape != (raw.shape[1],):
            raise ValueError("inconsistent capture shapes")
        if not 1 <= raw.shape[0] <= 4096 or not 1 <= raw.shape[1] <= 129:
            raise ValueError("capture outside configured limits")
        if np.isnan(scales).any() or np.isposinf(scales).any():
            raise ValueError("invalid column scale")
        if not isinstance(metadata, dict) or metadata.get("schema_version") != 1 or metadata.get("kind") not in KINDS:
            raise ValueError("invalid metadata")
        if metadata.get("precision") not in ("float32", "float64"):
            raise ValueError("invalid precision")
        for key in ("root_id", "source", "evidence_class"):
            if not isinstance(metadata.get(key), str) or not metadata[key]:
                raise ValueError("missing provenance")
        return Products(raw.copy(), unit.copy(), scales.copy(), metadata["kind"], metadata["precision"]), metadata
