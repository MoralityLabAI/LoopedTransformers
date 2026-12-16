"""Strict, inert parsers converting raw model text into structured certificate data.

NEVER uses `eval`, `exec`, or dynamic code loading. All outputs are pure inert Python
primitives (lists of ints or sanitized tactic strings) passed to the trusted checker.
"""
from __future__ import annotations

import json
import re
from typing import Any


_JSON_ARRAY_RE = re.compile(r"\[[\s\S]*?\]")
_NESTED_JSON_RE = re.compile(r"\[\s*\[[\s\S]*?\]\s*\]")
_CODE_FENCE_RE = re.compile(r"```(?:lean4?|json)?\s*([\s\S]*?)```", re.IGNORECASE)


def parse_inert_certificate(family: str, raw_text: str) -> tuple[bool, Any, str]:
    """Parse inert certificate from `raw_text` for `family`.

    Returns `(ok, parsed_candidate, reason)`.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        return False, None, "empty_output"
    text = raw_text.strip()

    if family == "lean_proofs":
        # Strip markdown fences or leading `:= by` / standalone `by` if present; keep inert tactic lines only
        m = _CODE_FENCE_RE.search(text)
        body = m.group(1).strip() if m else text
        if ":= by" in body:
            body = body.split(":= by", 1)[1].strip()
        lines = [ln.rstrip() for ln in body.splitlines() if ln.strip()]
        if lines and lines[0].strip() == "by":
            lines = lines[1:]
        elif lines and lines[0].lstrip().startswith("by "):
            lines[0] = lines[0].lstrip()[3:]
        # Drop common leading prose labels like "Proof:" if present
        if lines and lines[0].strip().lower() in ("proof:", "tactics:", "answer:"):
            lines = lines[1:]
        if not lines:
            return False, None, "empty_lean_body"
        # Cap at 16 lines so runaway text stays bounded
        cleaned = "\n".join(lines[:16])
        return True, cleaned, "parsed_lean_tactics"

    # For JSON-list combinatorial families, extract the last valid JSON list (handles brief CoT before answer)
    if family == "constrained_scheduling":
        candidates = _NESTED_JSON_RE.findall(text) + _JSON_ARRAY_RE.findall(text)
    else:
        candidates = _JSON_ARRAY_RE.findall(text)

    # Try fenced JSON first, then regex matches in reverse order (final answer first)
    m_fence = _CODE_FENCE_RE.search(text)
    if m_fence:
        candidates.append(m_fence.group(1).strip())

    for snippet in reversed(candidates):
        try:
            obj = json.loads(snippet)
        except Exception:
            continue
        if isinstance(obj, list):
            return True, obj, "parsed_json_list"

    # Fallback: parse bare comma/space-separated integers if present on the final line
    last_line = text.splitlines()[-1].strip()
    if family in ("graph_coloring", "subset_sum", "exact_cover", "synthetic_sat"):
        nums = re.findall(r"-?\d+", last_line)
        if nums:
            return True, [int(x) for x in nums], "parsed_int_fallback"

    return False, None, "json_parse_failed"
