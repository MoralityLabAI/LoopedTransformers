"""Core dataclasses for the LOOP-UTILITY-02 Certificate-Search Gym."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import inspect
import json
from typing import Any, Callable

from lsa.certificate_search import SpecIdentity, Verdict


def sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def sha256_callable(fn: Callable[..., Any]) -> str:
    src = inspect.getsource(fn).encode("utf-8")
    return hashlib.sha256(src).hexdigest()


@dataclass(frozen=True)
class CertInstance:
    """Immutable certificate-search instance. Never stores a planted solution in payload/prompt."""

    identity: SpecIdentity
    family: str
    tier: str  # "small" | "medium" | "hard"
    satisfiable_label: str  # "satisfiable" | "unsatisfiable" | "unknown"
    size_metric: int
    density_metric: float
    payload: dict[str, Any]
    prompt_text: str


@dataclass(frozen=True)
class CheckResult:
    verdict: Verdict
    reason: str
    check_wall_ms: float
    checker_id: str
    checker_sha256: str


@dataclass(frozen=True)
class SolveResult:
    solver_id: str
    status: str  # "SOLVED" | "UNSAT" | "TIMEOUT" | "FAILED"
    certificate: Any | None
    verified: bool
    wall_ms: float
    verify_wall_ms: float
    peak_mem_kib: int
    nodes: int
    note: str = ""
