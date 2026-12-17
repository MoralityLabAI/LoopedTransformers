"""Structured Lean 4 tactic proposal synthesizer from (tactic_family, candidate_premise) scores.

Produces FORBIDDEN-filtered, deduplicated concrete Lean 4 tactic strings driven strictly
by the model's structured predictions (zero ground-truth peeking).
"""
from __future__ import annotations

import re

import numpy as np

from .data_graph import FAM_TO_ID

FORBIDDEN = re.compile(
    r"sorry|admit|native_decide|run_tac|run_cmd|run_meta|by_elab|set_option|#|unsafe|"
    r"implemented_by|extern|IO\.|ofReduceBool|trustCompiler"
)

SAFE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_'.]*$")


def _clean_ident(name: str) -> str | None:
    if not name or "✝" in name:
        return None
    if not SAFE_IDENT_RE.match(name):
        return None
    if FORBIDDEN.search(name):
        return None
    return name


def synthesize_tactics(
    fam_probs: np.ndarray,
    prem_probs: np.ndarray,
    cand_mask: np.ndarray,
    cand_names: list[str],
    cand_is_local: np.ndarray,
    *,
    beam: int = 8,
) -> list[str]:
    """Synthesize up to `beam` ranked concrete Lean 4 tactic proposals from model probabilities."""
    # Gather valid clean candidate premises sorted by model score
    cands: list[tuple[float, str, bool]] = []
    seen_names: set[str] = set()
    for i in range(len(cand_names)):
        if not cand_mask[i]:
            continue
        nm = _clean_ident(cand_names[i])
        if nm is None or nm in seen_names:
            continue
        seen_names.add(nm)
        cands.append((float(prem_probs[i]), nm, bool(cand_is_local[i])))
    cands.sort(key=lambda x: -x[0])

    top_names = [nm for _, nm, _ in cands[:6]]
    top_scores = [sc for sc, _, _ in cands[:6]]
    local_top = [nm for _, nm, loc in cands if loc][:3]

    scored_tacs: list[tuple[float, str]] = []

    p_simp_auto = float(fam_probs[FAM_TO_ID["simp_auto"]])
    p_simp_args = float(fam_probs[FAM_TO_ID["simp_args"]])
    p_rw = float(fam_probs[FAM_TO_ID["rw"]])
    p_exact = float(fam_probs[FAM_TO_ID["exact_apply"]])
    p_rfl = float(fam_probs[FAM_TO_ID["rfl_trivial"]])
    p_arith = float(fam_probs[FAM_TO_ID["arith_alg"]])
    p_struct = float(fam_probs[FAM_TO_ID["struct_intro"]])

    # 1. exact / apply / refine family
    if top_names:
        p1, s1 = top_names[0], max(top_scores[0], 0.05)
        scored_tacs.append((p_exact * (0.7 + s1) * 1.15, f"exact {p1}"))
        scored_tacs.append((p_exact * (0.7 + s1) * 1.05, f"apply {p1}"))
        scored_tacs.append((p_exact * (0.6 + s1) * 0.72, f"exact {p1}.symm"))
        if len(top_names) >= 2:
            p2, s2 = top_names[1], max(top_scores[1], 0.05)
            scored_tacs.append((p_exact * (0.6 + s2) * 0.92, f"exact {p2}"))
            scored_tacs.append((p_exact * (0.6 + s2) * 0.85, f"apply {p2}"))
            scored_tacs.append((p_exact * (0.5 + 0.5 * (s1 + s2)) * 0.68, f"exact {p1} {p2}"))
        if len(top_names) >= 3:
            p3, s3 = top_names[2], max(top_scores[2], 0.05)
            scored_tacs.append((p_exact * (0.55 + s3) * 0.75, f"exact {p3}"))
            scored_tacs.append((p_exact * (0.55 + s3) * 0.70, f"apply {p3}"))
    scored_tacs.append((p_exact * 0.55, "assumption"))

    # 2. rw family
    if top_names:
        p1, s1 = top_names[0], max(top_scores[0], 0.05)
        scored_tacs.append((p_rw * (0.7 + s1) * 1.10, f"rw [{p1}]"))
        scored_tacs.append((p_rw * (0.65 + s1) * 0.90, f"rw [← {p1}]"))
        scored_tacs.append((p_rw * (0.65 + s1) * 0.82, f"rwa [{p1}]"))
        if len(top_names) >= 2:
            p2, s2 = top_names[1], max(top_scores[1], 0.05)
            scored_tacs.append((p_rw * (0.65 + 0.5 * (s1 + s2)) * 0.98, f"rw [{p1}, {p2}]"))
            scored_tacs.append((p_rw * (0.60 + 0.5 * (s1 + s2)) * 0.76, f"rw [← {p1}, {p2}]"))
            scored_tacs.append((p_rw * (0.55 + s2) * 0.78, f"rw [{p2}]"))
        if len(top_names) >= 3:
            p3, s3 = top_names[2], max(top_scores[2], 0.05)
            scored_tacs.append((p_rw * (0.60 + (s1 + s2 + s3) / 3.0) * 0.84, f"rw [{p1}, {p2}, {p3}]"))

    # 3. simp with explicit premises (premise-bearing)
    if top_names:
        p1, s1 = top_names[0], max(top_scores[0], 0.05)
        scored_tacs.append((p_simp_args * (0.7 + s1) * 1.15, f"simp [{p1}]"))
        scored_tacs.append((p_simp_args * (0.65 + s1) * 0.95, f"simp only [{p1}]"))
        scored_tacs.append((p_simp_args * (0.65 + s1) * 0.88, f"simpa using {p1}"))
        if len(top_names) >= 2:
            p2, s2 = top_names[1], max(top_scores[1], 0.05)
            scored_tacs.append((p_simp_args * (0.65 + 0.5 * (s1 + s2)) * 1.05, f"simp [{p1}, {p2}]"))
            scored_tacs.append((p_simp_args * (0.60 + 0.5 * (s1 + s2)) * 0.90, f"simp only [{p1}, {p2}]"))
            if local_top:
                scored_tacs.append((p_simp_args * (0.60 + s1) * 0.80, f"simpa [{p1}] using {local_top[0]}"))
        if len(top_names) >= 3:
            p3, s3 = top_names[2], max(top_scores[2], 0.05)
            scored_tacs.append((p_simp_args * (0.60 + (s1 + s2 + s3) / 3.0) * 0.92, f"simp [{p1}, {p2}, {p3}]"))

    # 4. plain simp / auto family
    scored_tacs.append((p_simp_auto * 1.10, "simp"))
    scored_tacs.append((p_simp_auto * 0.85, "simp_all"))
    scored_tacs.append((p_simp_auto * 0.65, "tauto"))
    scored_tacs.append((p_simp_auto * 0.55, "aesop"))

    # 5. rfl / trivial / infer_instance / decide
    scored_tacs.append((p_rfl * 1.20, "rfl"))
    scored_tacs.append((p_rfl * 0.85, "trivial"))
    scored_tacs.append((p_rfl * 0.75, "infer_instance"))
    scored_tacs.append((p_rfl * 0.60, "decide"))

    # 6. arithmetic / algebra automation
    scored_tacs.append((p_arith * 1.10, "omega"))
    scored_tacs.append((p_arith * 0.95, "linarith"))
    scored_tacs.append((p_arith * 0.90, "ring"))
    scored_tacs.append((p_arith * 0.80, "norm_num"))
    scored_tacs.append((p_arith * 0.65, "abel"))

    # 7. structural / intro
    scored_tacs.append((p_struct * 0.75, "ext"))
    scored_tacs.append((p_struct * 0.65, "constructor"))

    scored_tacs.sort(key=lambda kv: -kv[0])
    out: list[str] = []
    seen: set[str] = set()
    for _, tac in scored_tacs:
        if tac not in seen and not FORBIDDEN.search(tac):
            seen.add(tac)
            out.append(tac)
            if len(out) >= beam:
                break
    return out
