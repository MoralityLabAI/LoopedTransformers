"""Trusted, inert, independently auditable certificate checkers (Phase B).

Every checker treats candidate certificates strictly as inert data.
Nothing proposed by a model can alter the fixed specification P_x or execute arbitrary code.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
from typing import Any

from lsa.certificate_search import Verdict
from .schema import CertInstance, CheckResult, sha256_callable


LEAN_EXE = Path(r"E:\elan\toolchains\leanprover--lean4---v4.36.0\bin\lean.exe")

# Strict allowlist / denylist for inert Lean 4 tactic proof bodies
_LEAN_FORBIDDEN_PATTERNS = [
    r"\bsorry\b",
    r"\badmit\b",
    r"\baxiom\b",
    r"\bunsafe\b",
    r"\bimplemented_by\b",
    r"\bextern\b",
    r"\bimport\b",
    r"\btheorem\b",
    r"\blemma\b",
    r"\bdef\b",
    r"\bstructure\b",
    r"\binductive\b",
    r"\bclass\b",
    r"\binstance\b",
    r"\bmacro\b",
    r"\belab\b",
    r"\bsyntax\b",
    r"\bset_option\b",
    r"\bopen\b",
    r"\bnamespace\b",
    r"\bend\b",
    r"#",
    r"\bIO\b",
    r"\bSystem\b",
    r"\brun_cmd\b",
    r"\bnative_decide\b",
]
_LEAN_FORBIDDEN_RE = re.compile("|".join(_LEAN_FORBIDDEN_PATTERNS))
_STANDARD_LEAN_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def _is_strict_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def check_graph_coloring(payload: dict[str, Any], candidate: Any) -> tuple[Verdict, str]:
    """Check explicit vertex-coloring vector `colors` against (n, k, edges)."""
    n = int(payload["n"])
    k = int(payload["k"])
    edges = payload["edges"]
    if not isinstance(candidate, list) or len(candidate) != n:
        return Verdict.REJECT, f"malformed_length: expected list of len {n}"
    for i, c in enumerate(candidate):
        if not _is_strict_int(c) or c < 0 or c >= k:
            return Verdict.REJECT, f"invalid_color_at_{i}: {c!r} not in 0..{k - 1}"
    for u, v in edges:
        if candidate[u] == candidate[v]:
            return Verdict.REJECT, f"edge_conflict: ({u}, {v}) both color {candidate[u]}"
    return Verdict.PASS, "valid_coloring"


def check_subset_sum(payload: dict[str, Any], candidate: Any) -> tuple[Verdict, str]:
    """Check distinct index list `indices` sums to exact `target`."""
    weights = payload["weights"]
    target = int(payload["target"])
    n = len(weights)
    if not isinstance(candidate, list):
        return Verdict.REJECT, "malformed_type: expected list of indices"
    seen: set[int] = set()
    total = 0
    for idx in candidate:
        if not _is_strict_int(idx) or idx < 0 or idx >= n:
            return Verdict.REJECT, f"invalid_index: {idx!r}"
        if idx in seen:
            return Verdict.REJECT, f"duplicate_index: {idx}"
        seen.add(idx)
        total += int(weights[idx])
    if total != target:
        return Verdict.REJECT, f"wrong_sum: {total} != {target}"
    return Verdict.PASS, "valid_subset_sum"


def check_exact_cover(payload: dict[str, Any], candidate: Any) -> tuple[Verdict, str]:
    """Check distinct subset indices partition universe 0..universe_size-1 exactly."""
    u_size = int(payload["universe_size"])
    subsets = payload["subsets"]
    m = len(subsets)
    if not isinstance(candidate, list):
        return Verdict.REJECT, "malformed_type: expected list of subset indices"
    seen_rows: set[int] = set()
    covered: set[int] = set()
    for r in candidate:
        if not _is_strict_int(r) or r < 0 or r >= m:
            return Verdict.REJECT, f"invalid_row: {r!r}"
        if r in seen_rows:
            return Verdict.REJECT, f"duplicate_row: {r}"
        seen_rows.add(r)
        for elem in subsets[r]:
            if elem in covered:
                return Verdict.REJECT, f"overlap_element: {elem}"
            covered.add(elem)
    if len(covered) != u_size or any(e not in covered for e in range(u_size)):
        return Verdict.REJECT, f"incomplete_cover: {len(covered)}/{u_size}"
    return Verdict.PASS, "valid_exact_cover"


def check_constrained_scheduling(payload: dict[str, Any], candidate: Any) -> tuple[Verdict, str]:
    """Check explicit schedule `[[machine, start], ...]` against release, deadline, precedence, and conflicts."""
    n = int(payload["n_jobs"])
    m_count = int(payload["n_machines"])
    durations = payload["durations"]
    releases = payload["releases"]
    deadlines = payload["deadlines"]
    precedences = payload["precedences"]
    conflicts = payload["conflicts"]

    if not isinstance(candidate, list) or len(candidate) != n:
        return Verdict.REJECT, f"malformed_schedule: expected {n} [machine, start] pairs"
    parsed: list[tuple[int, int, int]] = []
    for j, entry in enumerate(candidate):
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            return Verdict.REJECT, f"malformed_job_{j}: expected [machine, start]"
        mach, start = entry[0], entry[1]
        if not (_is_strict_int(mach) and _is_strict_int(start)):
            return Verdict.REJECT, f"non_int_job_{j}"
        if mach < 0 or mach >= m_count:
            return Verdict.REJECT, f"invalid_machine_job_{j}: {mach}"
        end = start + int(durations[j])
        if start < int(releases[j]) or end > int(deadlines[j]):
            return Verdict.REJECT, f"window_violation_job_{j}: [{start},{end}] not in [{releases[j]},{deadlines[j]}]"
        parsed.append((mach, start, end))

    for u, v in precedences:
        if parsed[u][2] > parsed[v][1]:
            return Verdict.REJECT, f"precedence_violation: ({u}->{v})"

    # Machine non-overlap
    by_m: dict[int, list[tuple[int, int, int]]] = {}
    for j, (mach, s, e) in enumerate(parsed):
        by_m.setdefault(mach, []).append((s, e, j))
    for mach, intervals in by_m.items():
        intervals.sort()
        for idx in range(len(intervals) - 1):
            if intervals[idx][1] > intervals[idx + 1][0]:
                return Verdict.REJECT, f"machine_overlap_{mach}: jobs {intervals[idx][2]}, {intervals[idx + 1][2]}"

    # Resource conflict non-overlap (across ANY machine)
    for u, v in conflicts:
        su, eu = parsed[u][1], parsed[u][2]
        sv, ev = parsed[v][1], parsed[v][2]
        if su < ev and sv < eu:
            return Verdict.REJECT, f"conflict_overlap: ({u}, {v})"

    return Verdict.PASS, "valid_schedule"


def check_synthetic_sat(payload: dict[str, Any], candidate: Any) -> tuple[Verdict, str]:
    """Check explicit boolean assignment `[0|1, ...]` of length `n_vars` against CNF clauses."""
    n_vars = int(payload["n_vars"])
    clauses = payload["clauses"]
    if not isinstance(candidate, list) or len(candidate) != n_vars:
        return Verdict.REJECT, f"malformed_assignment: expected list of len {n_vars}"
    bits: list[bool] = []
    for i, val in enumerate(candidate):
        if isinstance(val, bool):
            bits.append(val)
        elif _is_strict_int(val) and val in (0, 1):
            bits.append(bool(val))
        else:
            return Verdict.REJECT, f"invalid_bool_at_{i}: {val!r}"
    for ci, clause in enumerate(clauses):
        sat = False
        for lit in clause:
            var_idx = abs(int(lit)) - 1
            want = int(lit) > 0
            if bits[var_idx] == want:
                sat = True
                break
        if not sat:
            return Verdict.REJECT, f"unsatisfied_clause_{ci}"
    return Verdict.PASS, "valid_sat_witness"


def check_lean_proof(payload: dict[str, Any], candidate: Any, timeout_s: float = 5.0) -> tuple[Verdict, str]:
    """Inert Lean 4 kernel checker against a fixed immutable public statement + axiom audit."""
    if not isinstance(candidate, str) or not candidate.strip():
        return Verdict.REJECT, "malformed_proof_text"
    body = candidate.strip()
    if len(body) > 1200:
        return Verdict.REJECT, "proof_too_long"
    if _LEAN_FORBIDDEN_RE.search(body):
        return Verdict.REJECT, "forbidden_meta_or_sorry_token"
    if not LEAN_EXE.exists():
        return Verdict.UNKNOWN, "lean_executable_missing"

    thm_name = str(payload["theorem_name"])
    thm_header = str(payload["theorem_header"])
    indented = "\n".join("  " + ln for ln in body.splitlines())
    source = f"namespace LU02Check\n{thm_header} := by\n{indented}\nend LU02Check\n#print axioms LU02Check.{thm_name}\n"

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False, encoding="utf-8") as tf:
            tf.write(source)
            tmp_path = tf.name
        proc = subprocess.run(
            [str(LEAN_EXE), tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return Verdict.UNKNOWN, "lean_timeout"
    except Exception as exc:
        return Verdict.UNKNOWN, f"lean_exec_error: {type(exc).__name__}"
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    if proc.returncode != 0:
        return Verdict.REJECT, "lean_kernel_rejected"
    out = proc.stdout + "\n" + proc.stderr
    if "sorryAx" in out:
        return Verdict.REJECT, "sorry_axiom_detected"
    m = re.search(r"depends on axioms:\s*\[([^\]]*)\]", out)
    if m:
        used = {tok.strip() for tok in m.group(1).split(",") if tok.strip()}
        extra = used - _STANDARD_LEAN_AXIOMS
        if extra:
            return Verdict.REJECT, f"nonstandard_axioms:{sorted(extra)}"
    elif "does not depend on any axioms" not in out:
        return Verdict.UNKNOWN, "axiom_audit_unparsed"
    return Verdict.PASS, "lean_kernel_verified"


CHECKER_REGISTRY = {
    "graph_coloring": ("graph_coloring_v1", check_graph_coloring),
    "subset_sum": ("subset_sum_v1", check_subset_sum),
    "exact_cover": ("exact_cover_v1", check_exact_cover),
    "constrained_scheduling": ("constrained_scheduling_v1", check_constrained_scheduling),
    "synthetic_sat": ("synthetic_sat_v1", check_synthetic_sat),
    "lean_proofs": ("lean_kernel_v1", check_lean_proof),
}

_CHECKER_HASH_CACHE: dict[str, str] = {}


def get_checker_info(family: str) -> tuple[str, str]:
    cid, fn = CHECKER_REGISTRY[family]
    if family not in _CHECKER_HASH_CACHE:
        _CHECKER_HASH_CACHE[family] = sha256_callable(fn)
    return cid, _CHECKER_HASH_CACHE[family]


def verify_certificate(instance: CertInstance, candidate: Any, *, lean_timeout_s: float = 5.0) -> CheckResult:
    """Invoke the fixed trusted checker for `instance` on inert `candidate`, timing wall clock."""
    cid, csha = get_checker_info(instance.family)
    _, fn = CHECKER_REGISTRY[instance.family]
    t0 = time.perf_counter()
    if instance.family == "lean_proofs":
        verdict, reason = fn(instance.payload, candidate, timeout_s=lean_timeout_s)
    else:
        verdict, reason = fn(instance.payload, candidate)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return CheckResult(
        verdict=verdict,
        reason=reason,
        check_wall_ms=wall_ms,
        checker_id=cid,
        checker_sha256=csha,
    )
