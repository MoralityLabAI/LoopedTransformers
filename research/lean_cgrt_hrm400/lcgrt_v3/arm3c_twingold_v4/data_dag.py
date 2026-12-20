"""Strictly causal 32-node multi-hop proof-DAG dataset builder for Arm 3C (LCGRT-v4).

Combines two live-certifiable research Lean 4 corpora (whole-module disjoint dev splits,
strictly `SealGuard`-checked):
  1. `patrickdugan/TwinGoldFqt` (Lean v4.35.0, 73 modules / 48 DAG layers, 583 tactic thms).
  2. Bhatt & Kollar `Resolutions` pure-leaf slice (Lean v4.33.1, 12 modules, 265 tactic thms).

For every theorem T at line L in module M (DAG layer d) and every proof step k in 0..len-1:
  - Zero-leakage causal context: only local binders + earlier bindings (< k), in-file
    declarations strictly `< L`, and upstream cross-module declarations (`dag_layer < d`).
  - True multi-hop DAG edges (`INFILE -> INFILE`, `CROSS_MOD -> INFILE`, `HYP -> PREM`,
    `GOAL -> HYP/INFILE/CROSS_MOD`, `STEP_CTX -> NODE`) computed strictly from upstream
    source bodies (never touching T's proof).
  - Step-level tactic family (7 classes), step-level positive premises + future-step
    unlabeled mask (for `NonNegativePUPolicyLoss`), remaining-step Lyapunov target
    `v_target = L - k`, and per-node trajectory event codes for `PerNodeOrthogonalCarry`.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from lcgrt_v3.leandojo_gym.bridge import SealGuard


# Graph geometry
MAX_NODES = 32
MAX_HYPS = 8       # slots 1..8
MAX_INFILE = 10    # slots 9..18
MAX_CROSS = 10     # slots 19..28
MAX_STEP_CTX = 3   # slots 29..31

NODE_TYPE_PAD = 0
NODE_TYPE_GOAL = 1
NODE_TYPE_HYP = 2
NODE_TYPE_INFILE = 3
NODE_TYPE_CROSS = 4
NODE_TYPE_STEP = 5
NUM_NODE_TYPES = 6

CAND_SRC_NONE = 0
CAND_SRC_HYP = 1
CAND_SRC_INFILE = 2
CAND_SRC_CROSS = 3

EDGE_SELF = 0
EDGE_GOAL_HYP = 1
EDGE_GOAL_INFILE = 2
EDGE_GOAL_CROSS = 3
EDGE_INFILE_DEP = 4
EDGE_CROSS_INFILE_DEP = 5
EDGE_HYP_PREM = 6
EDGE_STEP_LINK = 7
NUM_EDGE_TYPES = 8

# Per-node trajectory event codes (matching `PerNodeOrthogonalCarry(n_node_events=4)`)
EVT_UNTOUCHED = 0
EVT_USED_PREV = 1     # used in immediately preceding step k-1
EVT_USED_EARLIER = 2  # used in an earlier step < k-1
EVT_TRIED_ERR = 3     # tried and failed / decoy negative

# 7 research-Lean tactic families
TACTIC_FAMILIES = (
    "have_let_obtain",
    "rw_unfold",
    "exact_apply_refine",
    "simp_auto",
    "intro_struct",
    "case_classical",
    "arith_calc",
)
FAM_TO_ID = {name: i for i, name in enumerate(TACTIC_FAMILIES)}
NUM_FAMILIES = len(TACTIC_FAMILIES)

HASH_DIM = 24
FEAT_DIM = 40  # 16 structured scalar features + 24 signed hashed token features

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_']*")
_DECL_RE = re.compile(
    r"^(?:@\[[^\]]+\]\s*)*(?:(?:private|protected|noncomputable|local)\s+)*"
    r"(theorem|lemma|def|abbrev|structure|class|inductive|instance)\s+([A-Za-z0-9_'\.]+)"
)
_BINDER_RE = re.compile(r"\(([A-Za-z0-9_'\s]+)\s*:\s*([^()]+)\)")
_LOCAL_BIND_RE = re.compile(
    r"^\s*(?:have|let|letI|obtain|rcases|intro|rintro)\s+(?:⟨([^⟩]+)⟩|([A-Za-z_][A-Za-z0-9_']*))"
)
_STOP_TOKENS = frozenset({
    "theorem", "lemma", "def", "abbrev", "by", "fun", "let", "in", "have", "exact",
    "apply", "rw", "simp", "with", "where", "if", "then", "else", "match", "do",
    "Type", "Prop", "Sort", "Set", "true", "false", "and", "or", "not", "of", "for",
    "intro", "obtain", "refine", "calc", "unfold", "change", "classical", "show",
})

# High-value Mathlib tactic/lemma anchors used when a leaf module has few cross-module decls
_MATHLIB_ANCHOR_PREMS = (
    "Finset.sum_le_sum",
    "Finset.sum_mul",
    "Finset.mul_sum",
    "Finset.sum_sub_distrib",
    "Finset.card_le_card",
    "Finset.mem_filter",
    "Finset.mem_range",
    "Finset.sum_nonneg",
    "Polynomial.coeff_natDegree",
    "Polynomial.derivative_add",
    "Polynomial.derivative_mul",
    "Polynomial.natDegree_le_iff_coeff_eq_zero",
    "Nat.cast_nonneg",
    "Nat.cast_le",
    "Real.rpow_add",
    "Real.rpow_le_rpow",
    "mul_le_mul_of_nonneg_left",
    "mul_le_mul_of_nonneg_right",
    "add_le_add",
    "abs_add_le",
    "norm_sum_le",
    "pow_succ",
    "pow_nonneg",
    "div_le_div_of_nonneg_right",
    "sub_eq_zero",
    "mul_ne_zero",
)


def classify_tactic_family(tactic: str) -> int:
    s = tactic.strip()
    if not s:
        return FAM_TO_ID["simp_auto"]
    head = re.split(r"[\s(\[\{,:;]+", s)[0]
    if head in ("have", "let", "letI", "haveI", "obtain", "rcases", "rintro", "set", "generalize"):
        return FAM_TO_ID["have_let_obtain"]
    if head in ("rw", "simp_rw", "rwa", "unfold", "change", "dsimp", "erw", "conv", "subst", "push_cast", "norm_cast"):
        return FAM_TO_ID["rw_unfold"]
    if head in ("exact", "apply", "refine", "show", "convert", "assumption", "use", "exists", "specialize", "contradiction"):
        return FAM_TO_ID["exact_apply_refine"]
    if head in ("simp", "simpa", "simp_all", "aesop", "tauto", "trivial", "rfl", "decide", "infer_instance", "fun_prop"):
        return FAM_TO_ID["simp_auto"]
    if head in ("intro", "intros", "ext", "funext", "constructor", "congr", "induction", "cases", "left", "right", "refine'"):
        return FAM_TO_ID["intro_struct"]
    if head in ("classical", "by_cases", "split_ifs", "by_contra", "push_neg", "contrapose", "exfalso"):
        return FAM_TO_ID["case_classical"]
    if head in ("calc", "ring", "ring_nf", "linarith", "nlinarith", "omega", "norm_num", "positivity", "gcongr", "field_simp", "abel", "polyrith", "lia"):
        return FAM_TO_ID["arith_calc"]
    # Fallback by embedded keywords
    if "calc" in s[:16] or "ring" in s or "linarith" in s or "omega" in s or "positivity" in s:
        return FAM_TO_ID["arith_calc"]
    if "rw [" in s or "unfold " in s:
        return FAM_TO_ID["rw_unfold"]
    if "simp" in s:
        return FAM_TO_ID["simp_auto"]
    return FAM_TO_ID["exact_apply_refine"]


def _tokenize_identifiers(text: str) -> List[str]:
    toks = _IDENT_RE.findall(text)
    out: List[str] = []
    for t in toks:
        if len(t) >= 2 and t not in _STOP_TOKENS:
            out.append(t)
    return out


def _subword_tokens(text: str) -> List[str]:
    """Split camelCase and snake_case identifiers for rich structural hashing."""
    out: List[str] = []
    for tok in _tokenize_identifiers(text):
        out.append(tok.lower())
        for part in re.split(r"_|(?=[A-Z])", tok):
            pl = part.lower()
            if len(pl) >= 2 and pl not in _STOP_TOKENS:
                out.append(pl)
    return out


def _signed_hash_vec(text: str, dim: int = HASH_DIM) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    toks = _subword_tokens(text)
    if not toks:
        return v
    for tok in toks:
        h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).hexdigest(), 16)
        idx = h % dim
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        v[idx] += sign
    nrm = float(np.linalg.norm(v))
    if nrm > 1e-6:
        v /= nrm
    return v


@dataclass
class DeclRecord:
    module: str
    short_mod: str
    name: str
    short_name: str
    kind: str  # "def" | "theorem" | "lemma" | ...
    line: int
    header_text: str
    body_tokens: Set[str]
    subwords: Set[str]
    dag_layer: int
    hash_vec: np.ndarray


def _parse_module_decls(module: str, source_text: str, dag_layer: int) -> List[DeclRecord]:
    """Extract all top-level declaration headers + token sets from a module source."""
    lines = source_text.splitlines()
    short_mod = module.split(".")[-1]
    decls: List[DeclRecord] = []
    n = len(lines)
    i = 0
    while i < n:
        ln = lines[i]
        if ln.startswith(" ") or ln.startswith("\t"):
            i += 1
            continue
        m = _DECL_RE.match(ln)
        if not m:
            i += 1
            continue
        kind, name = m.group(1), m.group(2)
        start = i
        j = i + 1
        while j < n:
            if lines[j] and not lines[j].startswith(" ") and not lines[j].startswith("\t"):
                if _DECL_RE.match(lines[j]) or lines[j].startswith(("section", "end", "namespace", "#print")):
                    break
            j += 1
        chunk = "\n".join(lines[start:j])
        hdr = "\n".join(lines[start : min(j, start + 8)])
        short_name = name.split(".")[-1]
        decls.append(
            DeclRecord(
                module=module,
                short_mod=short_mod,
                name=name,
                short_name=short_name,
                kind=kind,
                line=start + 1,
                header_text=hdr,
                body_tokens=set(_tokenize_identifiers(chunk)),
                subwords=set(_subword_tokens(hdr)),
                dag_layer=dag_layer,
                hash_vec=_signed_hash_vec(hdr, HASH_DIM),
            )
        )
        i = j
    return decls


def _extract_theorem_header_and_binders(prefix_code: str, decl_name: str) -> Tuple[str, List[Tuple[str, str]]]:
    """Extract the target theorem's statement signature and explicit local binders `(x : T)`."""
    lines = prefix_code.splitlines()
    # Scan backwards for the declaration start line
    start = max(0, len(lines) - 25)
    for idx in range(len(lines) - 1, -1, -1):
        if re.search(rf"\b(theorem|lemma)\s+{re.escape(decl_name)}\b", lines[idx]):
            start = idx
            break
    header = "\n".join(lines[start:])
    binders: List[Tuple[str, str]] = []
    seen: Set[str] = set()
    for m in _BINDER_RE.finditer(header):
        names_part, ty_part = m.group(1).strip(), m.group(2).strip()
        for nm in names_part.split():
            if _IDENT_RE.fullmatch(nm) and nm not in seen and nm not in _STOP_TOKENS:
                seen.add(nm)
                binders.append((nm, ty_part[:120]))
    return header, binders


def _extract_step_introduced_hyps(prev_tactics: Sequence[str]) -> List[Tuple[str, str]]:
    """Extract local hypothesis names introduced by `have`/`let`/`obtain`/`intro` strictly before step k."""
    hyps: List[Tuple[str, str]] = []
    seen: Set[str] = set()
    for tac in prev_tactics:
        for line in tac.splitlines():
            m = _LOCAL_BIND_RE.match(line)
            if not m:
                continue
            raw = m.group(1) or m.group(2) or ""
            for nm in re.split(r"[\s,]+", raw):
                nm = nm.strip()
                if nm and _IDENT_RE.fullmatch(nm) and nm not in seen and nm not in _STOP_TOKENS and nm != "_":
                    seen.add(nm)
                    hyps.append((nm, line.strip()[:120]))
    return hyps


def _jaccard_overlap(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return float(inter) / float(math.sqrt(len(a) * len(b)))


@dataclass
class StepGraphSample:
    sample_id: str
    task_id: str
    corpus: str          # "twingold" | "resolutions"
    module: str
    full_name: str
    split: str           # "dev_train" | "dev_val"
    dag_layer: int
    step_idx: int
    total_steps: int
    node_feats: np.ndarray        # [32, FEAT_DIM] float32
    node_types: np.ndarray        # [32] int64
    edge_types: np.ndarray        # [32, 32] uint8 (255=nonedge)
    cand_mask: np.ndarray         # [32] bool (valid candidate premises/hyps in slots 1..28)
    cand_source: np.ndarray       # [32] int64 (CAND_SRC_*)
    cand_names: Tuple[str, ...]   # len 32
    y_fam: int                    # 0..NUM_FAMILIES-1
    y_prem_pos: np.ndarray        # [32] bool (premises used in THIS step k)
    y_prem_future: np.ndarray     # [32] bool (premises used in LATER steps > k -> unlabeled!)
    y_prem_neg: np.ndarray        # [32] bool (hard negatives: non-used candidates)
    v_target: float               # remaining steps L - k (>= 1.0)
    node_event: np.ndarray        # [32] int64 (causal history event entering step k)
    gt_tactic: str
    has_infile_pos: bool
    has_cross_pos: bool
    has_multihop_edge: bool


@dataclass
class ProofTrajectory:
    task_id: str
    corpus: str
    module: str
    full_name: str
    split: str
    dag_layer: int
    steps: List[StepGraphSample]


def build_arm3c_dataset(
    twingold_json: str | Path,
    resolutions_json: str | Path,
    *,
    max_steps_per_thm: int = 12,
    seal_guard: Optional[SealGuard] = None,
) -> Dict[str, Any]:
    """Build strictly causal step-level graphs + multi-step proof trajectories across both corpora."""
    guard = seal_guard or SealGuard()
    tg_path = Path(twingold_json)
    rs_path = Path(resolutions_json)
    guard.assert_allowed_path(tg_path)
    guard.assert_allowed_path(rs_path)

    tg = json.loads(tg_path.read_text(encoding="utf-8"))
    rs = json.loads(rs_path.read_text(encoding="utf-8"))

    # Parse all module declarations strictly for causal indexing
    tg_mod_layer: Dict[str, int] = {m["module"]: int(m["dag_layer"]) for m in tg.get("modules", [])}
    tg_local_deps: Dict[str, Tuple[str, ...]] = {
        m["module"]: tuple(m.get("local_imports", ())) for m in tg.get("modules", [])
    }

    def _trans_upstream(mod: str) -> List[str]:
        seen: Set[str] = set()
        order: List[str] = []

        def dfs(cur: str) -> None:
            for dep in tg_local_deps.get(cur, ()):
                if dep in tg_local_deps and dep not in seen:
                    seen.add(dep)
                    dfs(dep)
                    order.append(dep)

        dfs(mod)
        return order

    mod_decls: Dict[str, List[DeclRecord]] = {}
    for rel, txt in (tg.get("module_sources") or {}).items():
        mod = rel[:-5].replace("/", ".")
        mod_decls[mod] = _parse_module_decls(mod, txt, tg_mod_layer.get(mod, 0))
    for rel, txt in (rs.get("module_sources") or {}).items():
        mod = rel[:-5].replace("/", ".")
        mod_decls[mod] = _parse_module_decls(mod, txt, 0)

    # Global subword IDF computed strictly on `dev_train` modules (zero val leakage!)
    train_mods: Set[str] = {t["module"] for t in tg["tasks"] if t["split"] == "dev_train"} | {
        t["module"] for t in rs["tasks"] if t["split"] == "dev_train"
    }
    df_counts: Counter[str] = Counter()
    n_train_decls = 0
    for mod in train_mods:
        for dec in mod_decls.get(mod, []):
            n_train_decls += 1
            for sw in dec.subwords:
                df_counts[sw] += 1
    idf: Dict[str, float] = {
        tok: math.log((n_train_decls + 1.0) / (cnt + 1.0)) + 1.0 for tok, cnt in df_counts.items()
    }
    idf_sq: Dict[str, float] = {tok: val * val for tok, val in idf.items()}
    norm_cache: Dict[int, float] = {}

    def _sw_norm(sw: Set[str]) -> float:
        k_id = id(sw)
        v = norm_cache.get(k_id)
        if v is None:
            v = math.sqrt(sum(idf_sq.get(w, 2.25) for w in sw)) if sw else 1.0
            if len(norm_cache) < 20000:
                norm_cache[k_id] = v
        return v

    def _idf_sim(q_sw: Set[str], c_sw: Set[str], q_norm: Optional[float] = None) -> float:
        inter = q_sw & c_sw
        if not inter:
            return 0.0
        num = sum(idf.get(w, 1.5) for w in inter)
        qn = q_norm if q_norm is not None else _sw_norm(q_sw)
        cn = _sw_norm(c_sw)
        return float(num / max(1e-6, qn * cn))

    trajectories: List[ProofTrajectory] = []
    all_samples: List[StepGraphSample] = []

    corpus_specs = [
        ("twingold", tg, True),
        ("resolutions", rs, False),
    ]

    for corpus_name, payload, has_cross_dag in corpus_specs:
        mod_lines = {rel: txt.splitlines() for rel, txt in (payload.get("module_sources") or {}).items()}
        for rec in payload.get("tasks", []):
            split = rec.get("split", "dev_val")
            mod = rec["module"]
            rel = rec["rel_path"]
            full_name = rec["full_name"]
            decl_name = rec["decl_name"]
            guard.assert_allowed_task(full_name=full_name, file_path=rel, split=split)

            gt_tactics = [t for t in rec["ground_truth_tactics"] if t.strip()]
            if not gt_tactics:
                continue
            dag_layer = int(rec.get("dag_layer", 0))
            line_num = int(rec["line"])

            # Reconstruct strictly causal prefix_code
            lines = mod_lines[rel]
            end_ln = int(rec["prefix_end_line"])
            prefix_lines = list(lines[:end_ln])
            if "inline_header_line" in rec:
                prefix_lines.append(rec["inline_header_line"])
            prefix_code = "\n".join(prefix_lines)
            header_text, header_binders = _extract_theorem_header_and_binders(prefix_code, decl_name)

            # Strictly causal in-file candidate declarations (< line_num)
            infile_pool = [d for d in mod_decls.get(mod, []) if d.line < line_num]
            # Strictly causal upstream cross-module candidate declarations (dag_layer < d)
            cross_pool: List[DeclRecord] = []
            direct_deps = set(rec.get("local_imports", ()))
            if has_cross_dag:
                for umod in _trans_upstream(mod):
                    cross_pool.extend(mod_decls.get(umod, []))

            # Pre-rank candidate pools using ONLY causal theorem header + direct imports
            hdr_sw = set(_subword_tokens(header_text))
            hdr_ids = set(_tokenize_identifiers(header_text))
            if len(cross_pool) > 80:
                hdr_norm = _sw_norm(hdr_sw)
                pre = []
                for d in cross_pool:
                    s0 = _idf_sim(hdr_sw, d.subwords, hdr_norm)
                    b0 = (1.0 if d.short_name in hdr_ids else 0.0) + (0.45 if d.module in direct_deps else 0.0)
                    pre.append((s0 + b0, d))
                pre.sort(key=lambda x: -x[0])
                cross_pool = [d for _, d in pre[:80]]

            # Build per-step graphs along the theorem trajectory (capped at max_steps_per_thm)
            L_total = len(gt_tactics)
            n_steps = min(L_total, max_steps_per_thm)
            step_samples: List[StepGraphSample] = []

            # Track causal history of premise usage across steps 0..k-1
            used_at_step: Dict[str, int] = {}

            for k in range(n_steps):
                tac_k = gt_tactics[k]
                prev_tacs = gt_tactics[:k]
                future_tacs = gt_tactics[k + 1 :]
                tac_k_ids = set(_tokenize_identifiers(tac_k))
                future_ids = set(_tokenize_identifiers("\n".join(future_tacs))) if future_tacs else set()

                # Query text at step k = theorem header + last 2 executed tactics (100% causal!)
                step_query_text = header_text + ("\n" + "\n".join(prev_tacs[-2:]) if prev_tacs else "")
                q_sw = set(_subword_tokens(step_query_text))
                q_ids = set(_tokenize_identifiers(step_query_text))

                # 1. Local hypotheses: header binders + earlier `have`/`let`/`obtain` bindings
                step_hyps = list(header_binders) + _extract_step_introduced_hyps(prev_tacs)
                # Deduplicate preserving most recent binding
                seen_h: Set[str] = set()
                uniq_hyps: List[Tuple[str, str]] = []
                for nm, ty in reversed(step_hyps):
                    if nm not in seen_h:
                        seen_h.add(nm)
                        uniq_hyps.append((nm, ty))
                uniq_hyps.reverse()
                # Prefer hypotheses whose name/type overlaps query or were recently introduced
                scored_hyps = []
                for idx_h, (nm, ty) in enumerate(uniq_hyps):
                    recency = (idx_h + 1.0) / max(1.0, len(uniq_hyps))
                    ov = _idf_sim(q_sw, set(_subword_tokens(f"{nm} {ty}")))
                    exact_hit = 1.0 if nm in q_ids else 0.0
                    scored_hyps.append((ov + 0.35 * recency + 0.25 * exact_hit, nm, ty, recency, ov))
                scored_hyps.sort(key=lambda x: -x[0])
                chosen_hyps = scored_hyps[:MAX_HYPS]

                # 2. Causal in-file lemmas (top MAX_INFILE by TF-IDF + recency + exact header mention)
                scored_inf = []
                for d in infile_pool:
                    sim = _idf_sim(q_sw, d.subwords)
                    recency = max(0.0, 1.0 - (line_num - d.line) / max(100.0, float(line_num)))
                    in_hdr = 1.0 if d.short_name in hdr_ids else 0.0
                    in_prev = 1.0 if d.short_name in q_ids else 0.0
                    is_def = 1.0 if d.kind in ("def", "abbrev", "structure") else 0.0
                    sc = 1.4 * sim + 0.9 * in_hdr + 0.45 * in_prev + 0.30 * recency + 0.15 * is_def
                    scored_inf.append((sc, sim, recency, in_hdr, d))
                scored_inf.sort(key=lambda x: -x[0])
                chosen_inf = scored_inf[:MAX_INFILE]

                # 3. Causal upstream cross-module lemmas (or Mathlib anchors for pure-leaf modules)
                scored_cross: List[Tuple[float, float, float, float, Optional[DeclRecord], str]] = []
                if cross_pool:
                    for d in cross_pool:
                        sim = _idf_sim(q_sw, d.subwords)
                        in_hdr = 1.0 if d.short_name in hdr_ids else 0.0
                        in_prev = 1.0 if d.short_name in q_ids else 0.0
                        is_direct = 1.0 if d.module in direct_deps else 0.0
                        layer_prox = max(0.0, 1.0 - (dag_layer - d.dag_layer) / max(8.0, float(dag_layer + 1)))
                        is_def = 1.0 if d.kind in ("def", "abbrev", "structure") else 0.0
                        sc = 1.45 * sim + 1.05 * in_hdr + 0.55 * in_prev + 0.35 * is_direct + 0.20 * layer_prox + 0.10 * is_def
                        scored_cross.append((sc, sim, layer_prox, is_direct, d, d.short_name))
                    scored_cross.sort(key=lambda x: -x[0])
                    chosen_cross = scored_cross[:MAX_CROSS]
                else:
                    for aname in _MATHLIB_ANCHOR_PREMS:
                        asw = set(_subword_tokens(aname))
                        sim = _idf_sim(q_sw, asw)
                        short_a = aname.split(".")[-1]
                        in_q = 1.0 if (short_a in q_ids or aname in step_query_text) else 0.0
                        sc = 1.2 * sim + 0.8 * in_q
                        scored_cross.append((sc, sim, 0.0, 0.0, None, aname))
                    scored_cross.sort(key=lambda x: -x[0])
                    chosen_cross = scored_cross[:MAX_CROSS]

                # Assemble 32-node feature matrix + typed causal edge matrix
                feats = np.zeros((MAX_NODES, FEAT_DIM), dtype=np.float32)
                ntypes = np.zeros(MAX_NODES, dtype=np.int64)
                edges = np.full((MAX_NODES, MAX_NODES), 255, dtype=np.uint8)
                cand_mask = np.zeros(MAX_NODES, dtype=bool)
                cand_src = np.zeros(MAX_NODES, dtype=np.int64)
                cand_names: List[str] = [""] * MAX_NODES
                y_pos = np.zeros(MAX_NODES, dtype=bool)
                y_fut = np.zeros(MAX_NODES, dtype=bool)
                node_evt = np.zeros(MAX_NODES, dtype=np.int64)

                # Slot 0: GOAL node
                ntypes[0] = NODE_TYPE_GOAL
                edges[0, 0] = EDGE_SELF
                prev_fam = classify_tactic_family(prev_tacs[-1]) if prev_tacs else -1
                goal_scalars = np.array([
                    1.0,
                    float(k) / 10.0,
                    1.0 if k == 0 else 0.0,
                    float(dag_layer) / 48.0,
                    1.0 if corpus_name == "twingold" else 0.0,
                    min(1.0, len(header_text) / 600.0),
                    1.0 if "≤" in header_text or "<" in header_text else 0.0,
                    1.0 if "=" in header_text else 0.0,
                    1.0 if "↔" in header_text or "∧" in header_text else 0.0,
                    1.0 if "∑" in header_text or "sum" in header_text else 0.0,
                    1.0 if "Polynomial" in header_text or "monics" in header_text else 0.0,
                    1.0 if "∀" in header_text or "∃" in header_text else 0.0,
                    min(1.0, len(chosen_hyps) / float(MAX_HYPS)),
                    min(1.0, len(chosen_inf) / float(MAX_INFILE)),
                    min(1.0, len(chosen_cross) / float(MAX_CROSS)),
                    float(prev_fam + 1) / float(NUM_FAMILIES + 1),
                ], dtype=np.float32)
                feats[0, :16] = goal_scalars
                feats[0, 16:] = _signed_hash_vec(step_query_text, HASH_DIM)

                # Keep record objects by slot for building multi-hop edges
                slot_decls: Dict[int, DeclRecord] = {}
                slot_sw: Dict[int, Set[str]] = {0: q_sw}

                # Slots 1..8: Local hypotheses
                for i_h, (sc, nm, ty, recency, ov) in enumerate(chosen_hyps):
                    slot = 1 + i_h
                    ntypes[slot] = NODE_TYPE_HYP
                    cand_mask[slot] = True
                    cand_src[slot] = CAND_SRC_HYP
                    cand_names[slot] = nm
                    edges[slot, slot] = EDGE_SELF
                    edges[0, slot] = EDGE_GOAL_HYP
                    edges[slot, 0] = EDGE_GOAL_HYP
                    sw_h = set(_subword_tokens(f"{nm} {ty}"))
                    slot_sw[slot] = sw_h

                    prev_u = used_at_step.get(nm, -1)
                    if prev_u == k - 1 and k > 0:
                        node_evt[slot] = EVT_USED_PREV
                    elif prev_u >= 0:
                        node_evt[slot] = EVT_USED_EARLIER

                    y_pos[slot] = nm in tac_k_ids
                    y_fut[slot] = (not y_pos[slot]) and (nm in future_ids)

                    feats[slot, :16] = np.array([
                        0.0, 1.0, 0.0, 0.0,
                        sc, ov, recency,
                        1.0 if nm in hdr_ids else 0.0,
                        1.0 if prev_u >= 0 else 0.0,
                        1.0 if (prev_u == k - 1 and k > 0) else 0.0,
                        1.0 if ("=" in ty) else 0.0,
                        1.0 if ("≤" in ty or "<" in ty) else 0.0,
                        1.0 if ("≠" in ty or "¬" in ty) else 0.0,
                        1.0 if ("∈" in ty or "∣" in ty) else 0.0,
                        min(1.0, len(ty) / 100.0),
                        float(i_h) / float(MAX_HYPS),
                    ], dtype=np.float32)
                    feats[slot, 16:] = _signed_hash_vec(f"{nm} {ty}", HASH_DIM)

                # Slots 9..18: In-file preceding declarations
                for i_inf, (sc, sim, recency, in_hdr, dec) in enumerate(chosen_inf):
                    slot = 9 + i_inf
                    ntypes[slot] = NODE_TYPE_INFILE
                    cand_mask[slot] = True
                    cand_src[slot] = CAND_SRC_INFILE
                    cand_names[slot] = dec.short_name
                    slot_decls[slot] = dec
                    slot_sw[slot] = dec.subwords
                    edges[slot, slot] = EDGE_SELF
                    edges[0, slot] = EDGE_GOAL_INFILE
                    edges[slot, 0] = EDGE_GOAL_INFILE

                    prev_u = used_at_step.get(dec.short_name, -1)
                    if prev_u == k - 1 and k > 0:
                        node_evt[slot] = EVT_USED_PREV
                    elif prev_u >= 0:
                        node_evt[slot] = EVT_USED_EARLIER

                    y_pos[slot] = dec.short_name in tac_k_ids
                    y_fut[slot] = (not y_pos[slot]) and (dec.short_name in future_ids)

                    feats[slot, :16] = np.array([
                        0.0, 0.0, 1.0, 0.0,
                        sc, sim, recency, in_hdr,
                        1.0 if prev_u >= 0 else 0.0,
                        1.0 if (prev_u == k - 1 and k > 0) else 0.0,
                        1.0 if dec.kind in ("def", "abbrev", "structure") else 0.0,
                        1.0 if dec.kind in ("theorem", "lemma") else 0.0,
                        1.0 if ("=" in dec.header_text) else 0.0,
                        1.0 if ("≤" in dec.header_text or "<" in dec.header_text) else 0.0,
                        min(1.0, (line_num - dec.line) / 200.0),
                        float(i_inf) / float(MAX_INFILE),
                    ], dtype=np.float32)
                    feats[slot, 16:] = dec.hash_vec

                # Slots 19..28: Upstream cross-module declarations (or Mathlib anchors)
                for i_cr, (sc, sim, lprox, is_dir, dec_opt, nm_cr) in enumerate(chosen_cross):
                    slot = 19 + i_cr
                    ntypes[slot] = NODE_TYPE_CROSS
                    cand_mask[slot] = True
                    cand_src[slot] = CAND_SRC_CROSS
                    cand_names[slot] = nm_cr
                    edges[slot, slot] = EDGE_SELF
                    edges[0, slot] = EDGE_GOAL_CROSS
                    edges[slot, 0] = EDGE_GOAL_CROSS

                    if dec_opt is not None:
                        slot_decls[slot] = dec_opt
                        slot_sw[slot] = dec_opt.subwords
                        hdr_cr = dec_opt.header_text
                        is_def_cr = 1.0 if dec_opt.kind in ("def", "abbrev", "structure") else 0.0
                        l_diff = float(dag_layer - dec_opt.dag_layer) / 48.0
                    else:
                        slot_sw[slot] = set(_subword_tokens(nm_cr))
                        hdr_cr = nm_cr
                        is_def_cr = 0.0
                        l_diff = 1.0

                    short_cr = nm_cr.split(".")[-1]
                    prev_u = used_at_step.get(short_cr, -1)
                    if prev_u == k - 1 and k > 0:
                        node_evt[slot] = EVT_USED_PREV
                    elif prev_u >= 0:
                        node_evt[slot] = EVT_USED_EARLIER

                    y_pos[slot] = (short_cr in tac_k_ids) or (nm_cr in tac_k)
                    y_fut[slot] = (not y_pos[slot]) and ((short_cr in future_ids) or (nm_cr in "\n".join(future_tacs)))

                    feats[slot, :16] = np.array([
                        0.0, 0.0, 0.0, 1.0,
                        sc, sim, lprox, is_dir,
                        1.0 if prev_u >= 0 else 0.0,
                        1.0 if (prev_u == k - 1 and k > 0) else 0.0,
                        is_def_cr,
                        1.0 if dec_opt is not None else 0.0,
                        1.0 if ("=" in hdr_cr) else 0.0,
                        1.0 if ("≤" in hdr_cr or "<" in hdr_cr) else 0.0,
                        l_diff,
                        float(i_cr) / float(MAX_CROSS),
                    ], dtype=np.float32)
                    feats[slot, 16:] = dec_opt.hash_vec if dec_opt is not None else _signed_hash_vec(hdr_cr, HASH_DIM)

                # Slots 29..31: Recent step history context (strictly `< k`)
                recent_prev = list(reversed(prev_tacs[-MAX_STEP_CTX:]))
                for i_st, ptac in enumerate(recent_prev):
                    slot = 29 + i_st
                    ntypes[slot] = NODE_TYPE_STEP
                    edges[slot, slot] = EDGE_SELF
                    edges[0, slot] = EDGE_STEP_LINK
                    edges[slot, 0] = EDGE_STEP_LINK
                    pfam = classify_tactic_family(ptac)
                    ptac_ids = set(_tokenize_identifiers(ptac))
                    # Link step context node to every candidate premise/hyp it invoked!
                    for c_slot in range(1, 29):
                        if cand_mask[c_slot]:
                            cname = cand_names[c_slot].split(".")[-1]
                            if cname in ptac_ids:
                                edges[slot, c_slot] = EDGE_STEP_LINK
                                edges[c_slot, slot] = EDGE_STEP_LINK
                    fam_oh = [1.0 if pfam == fi else 0.0 for fi in range(NUM_FAMILIES)]
                    feats[slot, :16] = np.array([
                        *fam_oh,
                        float(i_st + 1) / float(MAX_STEP_CTX),
                        min(1.0, len(ptac) / 160.0),
                        float(k - i_st) / 10.0,
                        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                    ], dtype=np.float32)
                    feats[slot, 16:] = _signed_hash_vec(ptac, HASH_DIM)

                # Multi-hop causal DAG edges strictly from upstream bodies (ZERO target proof leakage!)
                has_multihop = False
                infile_slots = [s for s in range(9, 19) if s in slot_decls]
                cross_slots = [s for s in range(19, 29) if s in slot_decls]
                hyp_slots = [s for s in range(1, 9) if cand_mask[s]]

                # INFILE <-> INFILE causal dependency edges
                for si in infile_slots:
                    di = slot_decls[si]
                    for sj in infile_slots:
                        if si == sj:
                            continue
                        dj = slot_decls[sj]
                        if dj.line < di.line and dj.short_name in di.body_tokens:
                            edges[si, sj] = EDGE_INFILE_DEP
                            edges[sj, si] = EDGE_INFILE_DEP
                            has_multihop = True

                # CROSS_MOD <-> INFILE causal DAG edges (2-hop: CROSS_MOD -> INFILE -> GOAL!)
                for si in infile_slots:
                    di = slot_decls[si]
                    for sc_s in cross_slots:
                        dc = slot_decls[sc_s]
                        if dc.short_name in di.body_tokens or _jaccard_overlap(di.subwords, dc.subwords) >= 0.35:
                            edges[si, sc_s] = EDGE_CROSS_INFILE_DEP
                            edges[sc_s, si] = EDGE_CROSS_INFILE_DEP
                            has_multihop = True

                # HYP <-> PREMISE lexical/type overlap edges
                for sh in hyp_slots:
                    swh = slot_sw.get(sh, set())
                    for sp in infile_slots + cross_slots:
                        if _jaccard_overlap(swh, slot_sw.get(sp, set())) >= 0.25:
                            edges[sh, sp] = EDGE_HYP_PREM
                            edges[sp, sh] = EDGE_HYP_PREM

                # Hard negatives for nnPU: valid candidates neither used at step k nor used in future steps!
                # (Future-step premises stay in U_t so nnPU never falsely punishes them!)
                y_neg = cand_mask & (~y_pos) & (~y_fut)

                sample = StepGraphSample(
                    sample_id=f"{rec['task_id']}_s{k}",
                    task_id=rec["task_id"],
                    corpus=corpus_name,
                    module=mod,
                    full_name=full_name,
                    split=split,
                    dag_layer=dag_layer,
                    step_idx=k,
                    total_steps=L_total,
                    node_feats=feats,
                    node_types=ntypes,
                    edge_types=edges,
                    cand_mask=cand_mask,
                    cand_source=cand_src,
                    cand_names=tuple(cand_names),
                    y_fam=classify_tactic_family(tac_k),
                    y_prem_pos=y_pos,
                    y_prem_future=y_fut,
                    y_prem_neg=y_neg,
                    v_target=float(L_total - k),
                    node_event=node_evt,
                    gt_tactic=tac_k,
                    has_infile_pos=bool(y_pos[9:19].any()),
                    has_cross_pos=bool(y_pos[19:29].any()),
                    has_multihop_edge=has_multihop,
                )
                step_samples.append(sample)
                all_samples.append(sample)

                # Update causal usage history AFTER building step k
                for c_slot in range(1, 29):
                    if y_pos[c_slot]:
                        used_at_step[cand_names[c_slot].split(".")[-1]] = k

            trajectories.append(
                ProofTrajectory(
                    task_id=rec["task_id"],
                    corpus=corpus_name,
                    module=mod,
                    full_name=full_name,
                    split=split,
                    dag_layer=dag_layer,
                    steps=step_samples,
                )
            )

    train_steps = [s for s in all_samples if s.split == "dev_train"]
    val_steps = [s for s in all_samples if s.split == "dev_val"]
    train_trajs = [t for t in trajectories if t.split == "dev_train"]
    val_trajs = [t for t in trajectories if t.split == "dev_val"]

    # Sanity check: zero module overlap between train and val
    tr_mods = {t.module for t in train_trajs}
    va_mods = {t.module for t in val_trajs}
    assert tr_mods.isdisjoint(va_mods), f"Module leak between train/val: {tr_mods & va_mods}"

    stats = {
        "n_train_trajs": len(train_trajs),
        "n_val_trajs": len(val_trajs),
        "n_train_steps": len(train_steps),
        "n_val_steps": len(val_steps),
        "n_train_modules": len(tr_mods),
        "n_val_modules": len(va_mods),
        "val_step_has_any_prem_pos_rate": round(sum(1 for s in val_steps if s.y_prem_pos.any()) / max(1, len(val_steps)), 4),
        "val_step_has_infile_pos_rate": round(sum(1 for s in val_steps if s.has_infile_pos) / max(1, len(val_steps)), 4),
        "val_step_has_cross_pos_rate": round(sum(1 for s in val_steps if s.has_cross_pos) / max(1, len(val_steps)), 4),
        "val_step_has_multihop_edge_rate": round(sum(1 for s in val_steps if s.has_multihop_edge) / max(1, len(val_steps)), 4),
        "val_step_has_future_unlabeled_rate": round(sum(1 for s in val_steps if s.y_prem_future.any()) / max(1, len(val_steps)), 4),
    }
    return {
        "train_steps": train_steps,
        "val_steps": val_steps,
        "train_trajs": train_trajs,
        "val_trajs": val_trajs,
        "stats": stats,
    }


def build_live_pantograph_graph(
    *,
    goal_target: str,
    goal_vars: Sequence[Tuple[str, str]],
    infile_decls: Sequence[DeclRecord],
    cross_decls: Sequence[DeclRecord],
    prev_tactics: Sequence[str],
    used_at_step: Dict[str, int],
    tried_err_names: Set[str],
    dag_layer: int,
    line_num: int,
    corpus_name: str,
    step_idx: int,
) -> Dict[str, Any]:
    """Construct a live 32-node causal proof graph directly from a Pantograph `ProofState`."""
    query_text = goal_target + " " + " ".join(f"{v} {ty}" for v, ty in goal_vars)
    if prev_tactics:
        query_text += "\n" + "\n".join(prev_tactics[-2:])
    q_sw = set(_subword_tokens(query_text))
    q_ids = set(_tokenize_identifiers(query_text))

    # 1. Local hypotheses from live Pantograph Goal variables
    scored_hyps = []
    for idx_h, (nm, ty) in enumerate(goal_vars):
        if not nm or "✝" in nm:
            continue
        recency = (idx_h + 1.0) / max(1.0, len(goal_vars))
        ov = _jaccard_overlap(q_sw, set(_subword_tokens(f"{nm} {ty}")))
        scored_hyps.append((ov + 0.35 * recency, nm, ty, recency, ov))
    scored_hyps.sort(key=lambda x: -x[0])
    chosen_hyps = scored_hyps[:MAX_HYPS]

    # 2. Causal in-file declarations (< line_num)
    scored_inf = []
    for d in infile_decls:
        if d.line >= line_num:
            continue
        sim = _jaccard_overlap(q_sw, d.subwords)
        recency = max(0.0, 1.0 - (line_num - d.line) / max(100.0, float(line_num)))
        in_q = 1.0 if d.short_name in q_ids else 0.0
        is_def = 1.0 if d.kind in ("def", "abbrev", "structure") else 0.0
        sc = 1.4 * sim + 1.1 * in_q + 0.30 * recency + 0.15 * is_def
        scored_inf.append((sc, sim, recency, in_q, d))
    scored_inf.sort(key=lambda x: -x[0])
    chosen_inf = scored_inf[:MAX_INFILE]

    # 3. Upstream cross-module declarations (or Mathlib anchors)
    scored_cross = []
    if cross_decls:
        for d in cross_decls:
            sim = _jaccard_overlap(q_sw, d.subwords)
            in_q = 1.0 if d.short_name in q_ids else 0.0
            lprox = max(0.0, 1.0 - (dag_layer - d.dag_layer) / max(8.0, float(dag_layer + 1)))
            is_def = 1.0 if d.kind in ("def", "abbrev", "structure") else 0.0
            sc = 1.45 * sim + 1.15 * in_q + 0.25 * lprox + 0.12 * is_def
            scored_cross.append((sc, sim, lprox, 0.0, d, d.short_name))
        scored_cross.sort(key=lambda x: -x[0])
        chosen_cross = scored_cross[:MAX_CROSS]
    else:
        for aname in _MATHLIB_ANCHOR_PREMS:
            sim = _jaccard_overlap(q_sw, set(_subword_tokens(aname)))
            in_q = 1.0 if aname.split(".")[-1] in q_ids else 0.0
            scored_cross.append((1.2 * sim + 0.8 * in_q, sim, 0.0, 0.0, None, aname))
        scored_cross.sort(key=lambda x: -x[0])
        chosen_cross = scored_cross[:MAX_CROSS]

    feats = np.zeros((MAX_NODES, FEAT_DIM), dtype=np.float32)
    ntypes = np.zeros(MAX_NODES, dtype=np.int64)
    edges = np.full((MAX_NODES, MAX_NODES), 255, dtype=np.uint8)
    cand_mask = np.zeros(MAX_NODES, dtype=bool)
    cand_src = np.zeros(MAX_NODES, dtype=np.int64)
    cand_names: List[str] = [""] * MAX_NODES
    cand_is_def = np.zeros(MAX_NODES, dtype=bool)
    node_evt = np.zeros(MAX_NODES, dtype=np.int64)

    ntypes[0] = NODE_TYPE_GOAL
    edges[0, 0] = EDGE_SELF
    prev_fam = classify_tactic_family(prev_tactics[-1]) if prev_tactics else -1
    feats[0, :16] = np.array([
        1.0, float(step_idx) / 10.0, 1.0 if step_idx == 0 else 0.0, float(dag_layer) / 48.0,
        1.0 if corpus_name == "twingold" else 0.0, min(1.0, len(goal_target) / 600.0),
        1.0 if "≤" in goal_target or "<" in goal_target else 0.0,
        1.0 if "=" in goal_target else 0.0,
        1.0 if "↔" in goal_target or "∧" in goal_target else 0.0,
        1.0 if "∑" in goal_target or "sum" in goal_target else 0.0,
        1.0 if "Polynomial" in goal_target or "monics" in goal_target else 0.0,
        1.0 if "∀" in goal_target or "∃" in goal_target else 0.0,
        min(1.0, len(chosen_hyps) / float(MAX_HYPS)),
        min(1.0, len(chosen_inf) / float(MAX_INFILE)),
        min(1.0, len(chosen_cross) / float(MAX_CROSS)),
        float(prev_fam + 1) / float(NUM_FAMILIES + 1),
    ], dtype=np.float32)
    feats[0, 16:] = _signed_hash_vec(query_text, HASH_DIM)

    slot_decls: Dict[int, DeclRecord] = {}
    slot_sw: Dict[int, Set[str]] = {0: q_sw}

    for i_h, (sc, nm, ty, recency, ov) in enumerate(chosen_hyps):
        slot = 1 + i_h
        ntypes[slot] = NODE_TYPE_HYP
        cand_mask[slot] = True
        cand_src[slot] = CAND_SRC_HYP
        cand_names[slot] = nm
        edges[slot, slot] = EDGE_SELF
        edges[0, slot] = EDGE_GOAL_HYP
        edges[slot, 0] = EDGE_GOAL_HYP
        slot_sw[slot] = set(_subword_tokens(f"{nm} {ty}"))
        if nm in tried_err_names:
            node_evt[slot] = EVT_TRIED_ERR
        elif used_at_step.get(nm, -1) == step_idx - 1 and step_idx > 0:
            node_evt[slot] = EVT_USED_PREV
        elif nm in used_at_step:
            node_evt[slot] = EVT_USED_EARLIER
        feats[slot, :16] = np.array([
            0.0, 1.0, 0.0, 0.0, sc, ov, recency, 1.0 if nm in q_ids else 0.0,
            1.0 if nm in used_at_step else 0.0, 1.0 if node_evt[slot] == EVT_USED_PREV else 0.0,
            1.0 if "=" in ty else 0.0, 1.0 if ("≤" in ty or "<" in ty) else 0.0,
            1.0 if ("≠" in ty or "¬" in ty) else 0.0, 1.0 if ("∈" in ty or "∣" in ty) else 0.0,
            min(1.0, len(ty) / 100.0), float(i_h) / float(MAX_HYPS),
        ], dtype=np.float32)
        feats[slot, 16:] = _signed_hash_vec(f"{nm} {ty}", HASH_DIM)

    for i_inf, (sc, sim, recency, in_q, dec) in enumerate(chosen_inf):
        slot = 9 + i_inf
        ntypes[slot] = NODE_TYPE_INFILE
        cand_mask[slot] = True
        cand_src[slot] = CAND_SRC_INFILE
        cand_names[slot] = dec.short_name
        cand_is_def[slot] = dec.kind in ("def", "abbrev", "structure")
        slot_decls[slot] = dec
        slot_sw[slot] = dec.subwords
        edges[slot, slot] = EDGE_SELF
        edges[0, slot] = EDGE_GOAL_INFILE
        edges[slot, 0] = EDGE_GOAL_INFILE
        if dec.short_name in tried_err_names:
            node_evt[slot] = EVT_TRIED_ERR
        elif used_at_step.get(dec.short_name, -1) == step_idx - 1 and step_idx > 0:
            node_evt[slot] = EVT_USED_PREV
        elif dec.short_name in used_at_step:
            node_evt[slot] = EVT_USED_EARLIER
        feats[slot, :16] = np.array([
            0.0, 0.0, 1.0, 0.0, sc, sim, recency, in_q,
            1.0 if dec.short_name in used_at_step else 0.0, 1.0 if node_evt[slot] == EVT_USED_PREV else 0.0,
            1.0 if cand_is_def[slot] else 0.0, 1.0 if dec.kind in ("theorem", "lemma") else 0.0,
            1.0 if "=" in dec.header_text else 0.0, 1.0 if ("≤" in dec.header_text or "<" in dec.header_text) else 0.0,
            min(1.0, (line_num - dec.line) / 200.0), float(i_inf) / float(MAX_INFILE),
        ], dtype=np.float32)
        feats[slot, 16:] = dec.hash_vec

    for i_cr, (sc, sim, lprox, is_dir, dec_opt, nm_cr) in enumerate(chosen_cross):
        slot = 19 + i_cr
        ntypes[slot] = NODE_TYPE_CROSS
        cand_mask[slot] = True
        cand_src[slot] = CAND_SRC_CROSS
        cand_names[slot] = nm_cr
        edges[slot, slot] = EDGE_SELF
        edges[0, slot] = EDGE_GOAL_CROSS
        edges[slot, 0] = EDGE_GOAL_CROSS
        if dec_opt is not None:
            cand_is_def[slot] = dec_opt.kind in ("def", "abbrev", "structure")
            slot_decls[slot] = dec_opt
            slot_sw[slot] = dec_opt.subwords
            hdr_cr = dec_opt.header_text
            l_diff = float(dag_layer - dec_opt.dag_layer) / 48.0
        else:
            slot_sw[slot] = set(_subword_tokens(nm_cr))
            hdr_cr = nm_cr
            l_diff = 1.0
        short_cr = nm_cr.split(".")[-1]
        if short_cr in tried_err_names:
            node_evt[slot] = EVT_TRIED_ERR
        elif used_at_step.get(short_cr, -1) == step_idx - 1 and step_idx > 0:
            node_evt[slot] = EVT_USED_PREV
        elif short_cr in used_at_step:
            node_evt[slot] = EVT_USED_EARLIER
        feats[slot, :16] = np.array([
            0.0, 0.0, 0.0, 1.0, sc, sim, lprox, is_dir,
            1.0 if short_cr in used_at_step else 0.0, 1.0 if node_evt[slot] == EVT_USED_PREV else 0.0,
            1.0 if cand_is_def[slot] else 0.0, 1.0 if dec_opt is not None else 0.0,
            1.0 if "=" in hdr_cr else 0.0, 1.0 if ("≤" in hdr_cr or "<" in hdr_cr) else 0.0,
            l_diff, float(i_cr) / float(MAX_CROSS),
        ], dtype=np.float32)
        feats[slot, 16:] = dec_opt.hash_vec if dec_opt is not None else _signed_hash_vec(hdr_cr, HASH_DIM)

    # Multi-hop edges
    infile_slots = [s for s in range(9, 19) if s in slot_decls]
    cross_slots = [s for s in range(19, 29) if s in slot_decls]
    hyp_slots = [s for s in range(1, 9) if cand_mask[s]]
    for si in infile_slots:
        di = slot_decls[si]
        for sj in infile_slots:
            if si != sj and slot_decls[sj].line < di.line and slot_decls[sj].short_name in di.body_tokens:
                edges[si, sj] = EDGE_INFILE_DEP
                edges[sj, si] = EDGE_INFILE_DEP
        for sc_s in cross_slots:
            dc = slot_decls[sc_s]
            if dc.short_name in di.body_tokens or _jaccard_overlap(di.subwords, dc.subwords) >= 0.35:
                edges[si, sc_s] = EDGE_CROSS_INFILE_DEP
                edges[sc_s, si] = EDGE_CROSS_INFILE_DEP
    for sh in hyp_slots:
        swh = slot_sw.get(sh, set())
        for sp in infile_slots + cross_slots:
            if _jaccard_overlap(swh, slot_sw.get(sp, set())) >= 0.25:
                edges[sh, sp] = EDGE_HYP_PREM
                edges[sp, sh] = EDGE_HYP_PREM

    return {
        "node_feats": feats,
        "node_types": ntypes,
        "edge_types": edges,
        "cand_mask": cand_mask,
        "cand_source": cand_src,
        "cand_names": cand_names,
        "cand_lines": {slot: dec.line for slot, dec in slot_decls.items()},
        "cand_is_def": cand_is_def,
        "node_event": node_evt,
    }
