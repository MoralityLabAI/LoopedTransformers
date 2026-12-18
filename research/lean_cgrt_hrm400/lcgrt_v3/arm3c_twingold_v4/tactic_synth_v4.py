"""General Multi-Step Lean 4 Tactic Synthesizer for Arm 3C (TwinGoldFqt & Resolutions).

Maps `(fam_probs [7], prem_probs [32], cand_mask, cand_names, cand_source, cand_is_def, goal_target)`
into a ranked, deduplicated, `AntiCheatFilter`-verified list of `(tactic, priority_cost)` tuples
suitable for live multi-step Pantograph `SoftQuarantineFrontier` BFS and `SafeKernelNegativeMiner`.

Strictly general Lean 4 tactics — zero theorem-specific rules or hardcoded proof scripts.
"""
from __future__ import annotations

import math
import re
from typing import List, Optional, Sequence, Set, Tuple

import numpy as np

from lcgrt_v3.leandojo_gym.bridge import AntiCheatFilter
from .data_dag import (
    CAND_SRC_CROSS,
    CAND_SRC_HYP,
    CAND_SRC_INFILE,
    FAM_TO_ID,
)

_SAFE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_'.₀₁₂₃₄₅₆₇₈₉]*$")


def _clean_ident(name: str) -> Optional[str]:
    if not name or "✝" in name:
        return None
    if not _SAFE_IDENT_RE.match(name):
        return None
    if AntiCheatFilter.violation(name) is not None:
        return None
    return name


def synthesize_multistep_tactics(
    fam_probs: np.ndarray,
    prem_probs: np.ndarray,
    cand_mask: np.ndarray,
    cand_names: Sequence[str],
    cand_source: np.ndarray,
    cand_is_def: Optional[np.ndarray] = None,
    *,
    goal_target: str = "",
    beam: int = 12,
    exclude_tactics: Optional[Set[str]] = None,
) -> List[Tuple[str, float]]:
    """Return up to `beam` ranked `(tactic, cost)` pairs (lower cost = higher priority)."""
    excl = exclude_tactics or set()
    cands: List[Tuple[float, str, int, bool]] = []
    seen_names: Set[str] = set()
    for i in range(len(cand_names)):
        if not cand_mask[i]:
            continue
        nm = _clean_ident(cand_names[i])
        if nm is None or nm in seen_names:
            continue
        seen_names.add(nm)
        is_def = bool(cand_is_def[i]) if cand_is_def is not None else False
        cands.append((float(prem_probs[i]), nm, int(cand_source[i]), is_def))
    cands.sort(key=lambda x: -x[0])

    top_all = [(max(sc, 0.05), nm, src, is_d) for sc, nm, src, is_d in cands[:6]]
    def_cands = [(max(sc, 0.05), nm) for sc, nm, src, is_d in cands if is_d and src in (CAND_SRC_INFILE, CAND_SRC_CROSS)][:3]
    lem_cands = [(max(sc, 0.05), nm) for sc, nm, src, is_d in cands if (not is_d) and src in (CAND_SRC_INFILE, CAND_SRC_CROSS)][:4]
    hyp_cands = [(max(sc, 0.05), nm) for sc, nm, src, _ in cands if src == CAND_SRC_HYP][:3]

    p_have = float(fam_probs[FAM_TO_ID["have_let_obtain"]])
    p_rw = float(fam_probs[FAM_TO_ID["rw_unfold"]])
    p_exact = float(fam_probs[FAM_TO_ID["exact_apply_refine"]])
    p_simp = float(fam_probs[FAM_TO_ID["simp_auto"]])
    p_intro = float(fam_probs[FAM_TO_ID["intro_struct"]])
    p_case = float(fam_probs[FAM_TO_ID["case_classical"]])
    p_arith = float(fam_probs[FAM_TO_ID["arith_calc"]])

    scored: List[Tuple[float, str]] = []

    def _emit(fam_p: float, items: List[Tuple[float, str]], decay: float = 0.86) -> None:
        # Floor family weight slightly so BFS retains cross-family diversity at deeper beams
        eff_p = max(fam_p, 0.04)
        best: dict[str, float] = {}
        for w, tac in items:
            if tac not in best or w > best[tac]:
                best[tac] = w
        for r_idx, (tac, w) in enumerate(sorted(best.items(), key=lambda kv: -kv[1])):
            scored.append((eff_p * w * (decay ** r_idx), tac))

    # 1. rw / unfold family (crucial opening & step moves on TwinGoldFqt + Resolutions!)
    rw_items: List[Tuple[float, str]] = []
    for rank_d, (sd, dn) in enumerate(def_cands):
        # Boost unfold when definition name literally appears in the live goal target!
        in_goal = 1.28 if (goal_target and dn in goal_target) else 0.92
        rw_items.append(((0.95 + 0.55 * sd) * in_goal * (0.90 ** rank_d), f"unfold {dn}"))
        rw_items.append(((0.82 + 0.45 * sd) * in_goal * (0.88 ** rank_d), f"simp only [{dn}]"))
    if len(def_cands) >= 2:
        (sd1, d1), (sd2, d2) = def_cands[0], def_cands[1]
        in_both = 1.25 if (goal_target and d1 in goal_target and d2 in goal_target) else 0.85
        rw_items.append(((0.90 + 0.50 * 0.5 * (sd1 + sd2)) * in_both, f"unfold {d1} {d2}"))
        rw_items.append(((0.85 + 0.45 * 0.5 * (sd1 + sd2)) * in_both, f"simp [{d1}, {d2}]"))
    for rank_l, (sl, ln) in enumerate(lem_cands[:3]):
        rw_items.append(((0.90 + 0.50 * sl) * (0.90 ** rank_l), f"rw [{ln}]"))
        rw_items.append(((0.84 + 0.48 * sl) * (0.90 ** rank_l), f"rw [← {ln}]"))
        rw_items.append(((0.82 + 0.46 * sl) * (0.88 ** rank_l), f"simp [{ln}]"))
    if hyp_cands:
        sh, hn = hyp_cands[0]
        rw_items.append(((0.82 + 0.45 * sh), f"rw [{hn}]"))
        rw_items.append(((0.76 + 0.42 * sh), f"rw [← {hn}]"))
    _emit(p_rw + 0.35 * p_have, rw_items, decay=0.87)

    # 2. exact / apply / refine family (backward chaining over lemmas & hyps!)
    ex_items: List[Tuple[float, str]] = []
    for rank_l, (sl, ln) in enumerate(lem_cands[:4]):
        ex_items.append(((0.96 + 0.55 * sl) * (0.90 ** rank_l), f"apply {ln}"))
        ex_items.append(((0.88 + 0.50 * sl) * (0.88 ** rank_l), f"exact {ln}"))
        ex_items.append(((0.82 + 0.46 * sl) * (0.86 ** rank_l), f"exact {ln} _"))
        ex_items.append(((0.76 + 0.42 * sl) * (0.85 ** rank_l), f"exact {ln} _ _"))
        if hyp_cands:
            sh, hn = hyp_cands[0]
            ex_items.append(((0.84 + 0.48 * 0.5 * (sl + sh)) * (0.88 ** rank_l), f"exact {ln} {hn}"))
    for rank_h, (sh, hn) in enumerate(hyp_cands[:2]):
        ex_items.append(((0.92 + 0.45 * sh) * (0.90 ** rank_h), f"exact {hn}"))
        ex_items.append(((0.82 + 0.40 * sh) * (0.88 ** rank_h), f"apply {hn}"))
    ex_items.append((0.80, "assumption"))
    _emit(p_exact + 0.25 * p_have, ex_items, decay=0.86)

    # 3. simp / auto family (fast bounded tactics only; omit unbounded `aesop` to prevent kernel stalls)
    simp_items: List[Tuple[float, str]] = [
        (1.05, "simp"),
        (0.92, "rfl"),
        (0.82, "trivial"),
        (0.76, "tauto"),
        (0.72, "simp_all"),
    ]
    if top_all:
        s1, p1, _, _ = top_all[0]
        simp_items.append(((0.92 + 0.50 * s1), f"simp [{p1}]"))
        simp_items.append(((0.84 + 0.46 * s1), f"simpa using {p1}"))
        if len(top_all) >= 2:
            s2, p2, _, _ = top_all[1]
            simp_items.append(((0.90 + 0.48 * 0.5 * (s1 + s2)), f"simp [{p1}, {p2}]"))
            simp_items.append(((0.82 + 0.44 * 0.5 * (s1 + s2)), f"simpa [{p1}] using {p2}"))
    _emit(p_simp, simp_items, decay=0.85)

    # 4. arith / calc family (crucial for TwinGoldFqt bounds & positivity!)
    arith_items: List[Tuple[float, str]] = [
        (1.16, "positivity"),
        (1.14, "ring"),
        (1.12, "omega"),
        (1.08, "linarith"),
        (1.02, "norm_num"),
        (0.90, "gcongr"),
        (0.84, "nlinarith"),
        (0.80, "field_simp"),
        (0.74, "abel"),
    ]
    if "Finset.sum" in goal_target or "∑" in goal_target:
        arith_items.append((1.18, "exact Finset.sum_nonneg fun _ _ => by positivity"))
    if "derivative" in goal_target:
        arith_items.append((1.15, "simp [Polynomial.derivative_add, Polynomial.derivative_mul]"))
    _emit(p_arith, arith_items, decay=0.88)

    # 5. intro / structural family
    intro_items: List[Tuple[float, str]] = [
        (1.10, "constructor"),
        (1.04, "ext"),
        (0.98, "intro"),
        (0.92, "funext"),
        (0.86, "congr"),
        (0.78, "left"),
        (0.76, "right"),
    ]
    if "∀" in goal_target or "→" in goal_target:
        intro_items.append((1.22, "intro"))
    if "∧" in goal_target or "↔" in goal_target:
        intro_items.append((1.25, "constructor"))
    _emit(p_intro, intro_items, decay=0.86)

    # 6. case / classical family (`split_ifs` is huge in TwinGoldFqt!)
    case_items: List[Tuple[float, str]] = [
        (1.18, "split_ifs"),
        (1.05, "split_ifs <;> positivity"),
        (1.00, "split_ifs <;> simp"),
        (0.95, "split_ifs <;> norm_num"),
        (0.82, "push_neg"),
        (0.76, "by_contra"),
    ]
    if "if " in goal_target or "ite " in goal_target:
        case_items.append((1.30, "split_ifs"))
        case_items.append((1.22, "split_ifs <;> positivity"))
    _emit(p_case, case_items, decay=0.87)

    # Deduplicate keeping highest score, enforce AntiCheatFilter, convert to log-cost
    best_global: dict[str, float] = {}
    for sc, tac in scored:
        if tac in excl:
            continue
        if AntiCheatFilter.violation(tac) is not None:
            continue
        if tac not in best_global or sc > best_global[tac]:
            best_global[tac] = sc

    ranked = sorted(best_global.items(), key=lambda kv: -kv[1])[:beam]
    return [(tac, round(-math.log(max(sc, 1e-6)), 4)) for tac, sc in ranked]
