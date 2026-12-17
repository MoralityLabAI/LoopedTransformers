"""Upgraded Structured Lean 4 Tactic Synthesizer (Arm 3B).

Maps `(fam_probs [9], ranked local hyps, ranked in-file preceding lemmas, ranked global lemmas)`
into a diverse, deduplicated, FORBIDDEN-filtered top-K beam including:
  - Targeted non-`auto` closers (`infer_instance`, `fun_prop`, `continuity`, `measurability`,
    `aesop_cat`, `ring`, `linarith`, `norm_num`, `positivity`, `abel`, `field_simp`, `omega`, `ext`, `congr`),
  - Wildcard, directional, and multi-premise tactics over local + in-file + global premises
    (`exact <p>`, `exact <p> _`, `exact <p> _ _`, `exact <p1> <p2>`, `apply <p>`,
     `rw [<p>]`, `rw [← <p>]`, `rw [← <p1>, <p2>]`, `rwa [<p>]`, `rwa [← <p>]`,
     `simpa using <p>`, `simpa [<p1>] using <p2>`, `simp only [<p1>, <p2>]`, `simp [<p1>, <p2>]`).
"""
from __future__ import annotations

import re

import numpy as np

from .data_graph import (
    CAND_SRC_GLOBAL,
    CAND_SRC_INFILE,
    CAND_SRC_LOCAL,
    FAM_TO_ID,
)

FORBIDDEN = re.compile(
    r"sorry|admit|native_decide|run_tac|run_cmd|run_meta|by_elab|set_option|#|unsafe|"
    r"implemented_by|extern|IO\.|ofReduceBool|trustCompiler"
)

SAFE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_'.₀₁₂₃₄₅₆₇₈₉]*$")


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
    cand_source: np.ndarray,
    *,
    beam: int = 8,
) -> list[str]:
    """Synthesize up to `beam` ranked, diverse concrete Lean 4 tactic proposals from model predictions."""
    cands: list[tuple[float, str, int]] = []
    seen_names: set[str] = set()
    for i in range(len(cand_names)):
        if not cand_mask[i]:
            continue
        nm = _clean_ident(cand_names[i])
        if nm is None or nm in seen_names:
            continue
        seen_names.add(nm)
        cands.append((float(prem_probs[i]), nm, int(cand_source[i])))
    cands.sort(key=lambda x: -x[0])

    top_names = [nm for _, nm, _ in cands[:6]]
    top_scores = [max(sc, 0.05) for sc, _, _ in cands[:6]]
    local_cands = [(max(sc, 0.05), nm) for sc, nm, src in cands if src == CAND_SRC_LOCAL][:3]
    infile_cands = [(max(sc, 0.05), nm) for sc, nm, src in cands if src == CAND_SRC_INFILE][:3]
    ext_cands = [(max(sc, 0.05), nm) for sc, nm, src in cands if src in (CAND_SRC_INFILE, CAND_SRC_GLOBAL)][:4]

    p_simp_auto = float(fam_probs[FAM_TO_ID["simp_auto"]])
    p_simp_prem = float(fam_probs[FAM_TO_ID["simp_prem"]])
    p_rw = float(fam_probs[FAM_TO_ID["rw"]])
    p_exact = float(fam_probs[FAM_TO_ID["exact_apply"]])
    p_rfl = float(fam_probs[FAM_TO_ID["rfl_trivial"]])
    p_arith = float(fam_probs[FAM_TO_ID["arith_alg"]])
    p_inst = float(fam_probs[FAM_TO_ID["instance_prop"]])
    p_struct = float(fam_probs[FAM_TO_ID["structural"]])

    scored_tacs: list[tuple[float, str]] = []

    def _emit_family(fam_p: float, items: list[tuple[float, str]], decay: float = 0.85) -> None:
        if fam_p <= 1e-4 or not items:
            return
        # Deduplicate within family keeping highest internal priority, then apply rank decay
        best_by_tac: dict[str, float] = {}
        for w, tac in items:
            if tac not in best_by_tac or w > best_by_tac[tac]:
                best_by_tac[tac] = w
        ordered = sorted(best_by_tac.items(), key=lambda kv: -kv[1])
        for rank_idx, (tac, w) in enumerate(ordered):
            scored_tacs.append((fam_p * w * (decay ** rank_idx), tac))

    # 1. exact / apply / convert family (supports wildcards `_`, `_ _`, 2-arg, and in-file lemmas!)
    exact_items: list[tuple[float, str]] = []
    if top_names:
        p1, s1 = top_names[0], top_scores[0]
        exact_items.append(((0.85 + 0.55 * s1) * 1.15, f"exact {p1}"))
        exact_items.append(((0.85 + 0.55 * s1) * 1.06, f"apply {p1}"))
        exact_items.append(((0.75 + 0.50 * s1) * 0.90, f"exact {p1} _"))
        exact_items.append(((0.70 + 0.45 * s1) * 0.78, f"exact {p1} _ _"))
        exact_items.append(((0.70 + 0.45 * s1) * 0.74, f"exact {p1}.symm"))
        if len(top_names) >= 2:
            p2, s2 = top_names[1], top_scores[1]
            exact_items.append(((0.80 + 0.50 * s2) * 0.96, f"exact {p2}"))
            exact_items.append(((0.78 + 0.48 * s2) * 0.88, f"apply {p2}"))
            exact_items.append(((0.75 + 0.50 * 0.5 * (s1 + s2)) * 0.86, f"exact {p1} {p2}"))
            exact_items.append(((0.70 + 0.45 * 0.5 * (s1 + s2)) * 0.72, f"exact {p1} _ {p2}"))
        if ext_cands and local_cands:
            se, pe = ext_cands[0]
            sl, pl = local_cands[0]
            exact_items.append(((0.82 + 0.50 * 0.5 * (se + sl)) * 0.94, f"exact {pe} {pl}"))
            exact_items.append(((0.75 + 0.45 * se) * 0.85, f"apply {pe}"))
        if infile_cands:
            si, pi = infile_cands[0]
            exact_items.append(((0.84 + 0.52 * si) * 1.00, f"apply {pi}"))
            exact_items.append(((0.82 + 0.50 * si) * 0.95, f"exact {pi} _"))
            exact_items.append(((0.78 + 0.48 * si) * 0.88, f"exact {pi} _ _"))
            if local_cands:
                sl, pl = local_cands[0]
                exact_items.append(((0.82 + 0.50 * 0.5 * (si + sl)) * 0.96, f"exact {pi} {pl}"))
    exact_items.append((0.68, "assumption"))
    _emit_family(p_exact, exact_items, decay=0.84)

    # 2. rw / rwa family (forward, backward ←, and multi-premise pairs incl. in-file + local!)
    rw_items: list[tuple[float, str]] = []
    if top_names:
        p1, s1 = top_names[0], top_scores[0]
        rw_items.append(((0.85 + 0.55 * s1) * 1.12, f"rw [{p1}]"))
        rw_items.append(((0.82 + 0.52 * s1) * 0.98, f"rw [← {p1}]"))
        rw_items.append(((0.80 + 0.50 * s1) * 0.92, f"rwa [{p1}]"))
        rw_items.append(((0.76 + 0.48 * s1) * 0.84, f"rwa [← {p1}]"))
        if len(top_names) >= 2:
            p2, s2 = top_names[1], top_scores[1]
            s12 = 0.5 * (s1 + s2)
            rw_items.append(((0.82 + 0.52 * s12) * 1.04, f"rw [{p1}, {p2}]"))
            rw_items.append(((0.80 + 0.50 * s12) * 0.94, f"rw [← {p1}, {p2}]"))
            rw_items.append(((0.76 + 0.48 * s12) * 0.86, f"rw [{p1}, ← {p2}]"))
            rw_items.append(((0.76 + 0.48 * s2) * 0.88, f"rw [{p2}]"))
        if infile_cands and local_cands:
            si, pi = infile_cands[0]
            sl, pl = local_cands[0]
            sil = 0.5 * (si + sl)
            rw_items.append(((0.84 + 0.52 * sil) * 1.02, f"rw [← {pi}, {pl}]"))
            rw_items.append(((0.82 + 0.50 * sil) * 0.98, f"rw [{pi}, {pl}]"))
            rw_items.append(((0.80 + 0.48 * sil) * 0.90, f"rwa [{pi}]"))
        elif infile_cands:
            si, pi = infile_cands[0]
            rw_items.append(((0.82 + 0.50 * si) * 0.98, f"rw [{pi}]"))
            rw_items.append(((0.80 + 0.48 * si) * 0.92, f"rw [← {pi}]"))
    _emit_family(p_rw, rw_items, decay=0.84)

    # 3. simp_prem family (simp, simp only, simpa using, multi-premise incl. in-file + local!)
    sp_items: list[tuple[float, str]] = []
    if top_names:
        p1, s1 = top_names[0], top_scores[0]
        sp_items.append(((0.85 + 0.55 * s1) * 1.14, f"simp [{p1}]"))
        sp_items.append(((0.80 + 0.50 * s1) * 0.98, f"simp only [{p1}]"))
        sp_items.append(((0.80 + 0.50 * s1) * 0.94, f"simpa using {p1}"))
        if len(top_names) >= 2:
            p2, s2 = top_names[1], top_scores[1]
            s12 = 0.5 * (s1 + s2)
            sp_items.append(((0.84 + 0.52 * s12) * 1.08, f"simp [{p1}, {p2}]"))
            sp_items.append(((0.80 + 0.50 * s12) * 0.96, f"simp only [{p1}, {p2}]"))
            sp_items.append(((0.78 + 0.48 * s12) * 0.92, f"simpa [{p1}] using {p2}"))
        if ext_cands and local_cands:
            se, pe = ext_cands[0]
            sl, pl = local_cands[0]
            sel = 0.5 * (se + sl)
            sp_items.append(((0.84 + 0.52 * sel) * 1.04, f"simpa [{pe}] using {pl}"))
            sp_items.append(((0.82 + 0.50 * sel) * 1.00, f"simp [{pe}, {pl}]"))
        if infile_cands:
            si, pi = infile_cands[0]
            sp_items.append(((0.84 + 0.52 * si) * 1.05, f"simp [{pi}]"))
            if len(infile_cands) >= 2:
                si2, pi2 = infile_cands[1]
                sp_items.append(((0.82 + 0.50 * 0.5 * (si + si2)) * 1.00, f"simp [{pi}, {pi2}]"))
        if len(top_names) >= 3:
            p2, p3 = top_names[1], top_names[2]
            s123 = (top_scores[0] + top_scores[1] + top_scores[2]) / 3.0
            sp_items.append(((0.80 + 0.50 * s123) * 0.96, f"simp [{p1}, {p2}, {p3}]"))
    _emit_family(p_simp_prem, sp_items, decay=0.84)

    # 4. arith_alg family (targeted algebraic & arithmetic non-`auto` closers!)
    arith_items = [
        (1.22, "omega"),
        (1.16, "ring"),
        (1.10, "linarith"),
        (1.04, "norm_num"),
        (0.96, "positivity"),
        (0.90, "abel"),
        (0.84, "field_simp"),
        (0.76, "gcongr"),
        (0.72, "module"),
    ]
    _emit_family(p_arith, arith_items, decay=0.88)

    # 5. instance_prop family (ALL non-`auto` closers!)
    inst_items = [
        (1.30, "infer_instance"),
        (1.15, "fun_prop"),
        (1.05, "continuity"),
        (0.98, "measurability"),
        (0.92, "aesop_cat"),
    ]
    _emit_family(p_inst, inst_items, decay=0.86)

    # 6. rfl_trivial family
    rfl_items = [
        (1.28, "rfl"),
        (0.92, "trivial"),
        (0.76, "decide"),
    ]
    _emit_family(p_rfl, rfl_items, decay=0.82)

    # 7. structural family
    struct_items = [
        (1.05, "ext"),
        (0.98, "congr"),
        (0.84, "constructor"),
    ]
    _emit_family(p_struct, struct_items, decay=0.82)

    # 8. simp_auto family
    auto_items = [
        (1.12, "simp"),
        (0.92, "simp_all"),
        (0.74, "tauto"),
        (0.64, "aesop"),
    ]
    _emit_family(p_simp_auto, auto_items, decay=0.80)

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
