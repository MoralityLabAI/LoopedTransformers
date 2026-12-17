"""Strict-seal Mathlib streaming loader, causal in-file declaration retriever, train-only global retriever,
and typed 28-node proof-state graph builder for Arm 3B.

SEAL DISCIPLINE:
  - Only `train.jsonl.gz` and `val.jsonl.gz` may ever be opened (`assert_sealed_split_path`).
  - In-file retrieval parses ONLY lines strictly `< row["line"]` from Mathlib `.lean` source files
    and strictly excludes `row["decl"]` (full name, short suffix, enclosing declaration header) and
    any declaration at or after `row["line"]`, computing BM25 IDF strictly over legal preceding decls.
"""
from __future__ import annotations

import collections
import gc
import gzip
import hashlib
import heapq
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ALLOWED_SPLITS = frozenset({"train.jsonl.gz", "val.jsonl.gz"})
SKIP_KINDS = frozenset({"Lean.cdot"})

TACTIC_FAMILIES = (
    "simp_auto",      # 0: plain simp / simp_all / dsimp / tauto / aesop (no explicit args)
    "simp_prem",      # 1: simp [...] / simp only [...] / simpa / simp_rw (premise-bearing)
    "rw",             # 2: rw / rwa / erw / nth_rw
    "exact_apply",    # 3: exact / apply / convert / assumption / exact? / apply?
    "rfl_trivial",    # 4: rfl / trivial / decide
    "arith_alg",      # 5: omega / linarith / ring / norm_num / positivity / field_simp / abel / gcongr / module
    "instance_prop",  # 6: infer_instance / fun_prop / continuity / measurability / aesop_cat
    "structural",     # 7: cases / rcases / obtain / intro / rintro / constructor / ext / refine / congr / use
    "other",          # 8: have / let / calc / change / classical / push_neg / etc.
)
FAM_TO_ID = {name: idx for idx, name in enumerate(TACTIC_FAMILIES)}
NUM_FAMILIES = len(TACTIC_FAMILIES)
AUTO_EASY_FAMS = frozenset({FAM_TO_ID["simp_auto"], FAM_TO_ID["rfl_trivial"]})

# Node layout: [TARGET(1), HYP(8), INST(3), INFILE_PREMISE(8), GLOBAL_PREMISE(8)] = 28 nodes
MAX_HYPS = 8
MAX_INSTS = 3
MAX_INFILE = 8
MAX_GLOBAL = 8
N_NODES = 1 + MAX_HYPS + MAX_INSTS + MAX_INFILE + MAX_GLOBAL  # 28
HYP_START = 1
INST_START = HYP_START + MAX_HYPS        # 9
INFILE_START = INST_START + MAX_INSTS    # 12
GLOBAL_START = INFILE_START + MAX_INFILE # 20

NODE_TYPE_TARGET = 0
NODE_TYPE_HYP = 1
NODE_TYPE_INST = 2
NODE_TYPE_INFILE = 3
NODE_TYPE_GLOBAL = 4
NODE_TYPE_PAD = 5
NUM_NODE_TYPES = 6

CAND_SRC_NONE = 0
CAND_SRC_LOCAL = 1
CAND_SRC_INFILE = 2
CAND_SRC_GLOBAL = 3

# Typed edges (10 types):
# 0: self-loop (all slots, incl. pad for safe softmax)
# 1: TARGET <-> HYP (shared symbols)
# 2: HYP <-> HYP (multi-hop hypothesis chains)
# 3: TARGET <-> INFILE_PREMISE (direct symbol/sig match)
# 4: HYP/INST <-> INFILE_PREMISE (2-hop context bridge)
# 5: INFILE <-> INFILE (shared symbols or same-namespace locality)
# 6: TARGET <-> GLOBAL_PREMISE (direct lemma-name symbol match)
# 7: HYP/INST/INFILE <-> GLOBAL_PREMISE (2-hop structural/symbol bridge)
# 8: GLOBAL <-> GLOBAL (train co-occurrence or shared rare lemma tokens)
# 9: TARGET <-> INST + fallback TARGET <-> isolated valid node
EDGE_SELF = 0
EDGE_TGT_HYP = 1
EDGE_HYP_HYP = 2
EDGE_TGT_INFILE = 3
EDGE_CTX_INFILE = 4
EDGE_INFILE_INFILE = 5
EDGE_TGT_GLOBAL = 6
EDGE_CTX_GLOBAL = 7
EDGE_GLOBAL_GLOBAL = 8
EDGE_STRUCT = 9
NUM_EDGE_TYPES = 10

HASH_DIM = 92
STRUCT_DIM = 28
FEAT_DIM = HASH_DIM + STRUCT_DIM  # 120

UNICODE_TOKENS = {
    "•": "smul", "⊔": "sup", "⊓": "inf", "≤": "le", "≥": "ge", "≠": "ne",
    "↔": "iff", "¬": "not", "∧": "and", "∨": "or", "∈": "mem", "∉": "not_mem",
    "⊆": "subset", "∪": "union", "∩": "inter", "⁻¹": "inv", "∘": "comp",
    "∑": "sum", "∏": "prod", "∫": "integral", "∀": "forall", "∃": "exists",
    "ℕ": "nat", "ℤ": "int", "ℝ": "real", "ℂ": "complex", "ℚ": "rat",
    "→": "arrow", "↦": "map", "×": "prod", "⊕": "sum", "⊗": "tensor",
    "∅": "empty", "⊤": "top", "⊥": "bot", "∞": "top", "≃": "equiv",
    "≅": "iso", "≈": "equiv", "⟶": "hom", "𝟙": "id", "≫": "comp",
    "⁻¹'": "preimage", "''": "image", "^[": "iterate", "<$>": "map", "<*>": "seq",
}
ASCII_OPS = (
    (" = ", "eq"), (" < ", "lt"), (" > ", "gt"), (" + ", "add"), (" - ", "sub"),
    (" * ", "mul"), (" / ", "div"), (" ^ ", "pow"), (" 0", "zero"), (" 1", "one"),
    ("0 ", "zero"), ("1 ", "one"),
)
PROP_MARKERS = (
    "=", "≤", "<", "≥", ">", "≠", "↔", "→", "∧", "∨", "¬", "∈", "⊆", "∃", "∀",
    "Continuous", "Injective", "Surjective", "Bijective", "Monotone", "StrictMono",
    "Measurable", "Disjoint", "Sub", "Is", "Mem", "Ne", "Eq", "Tendsto", "Filter",
)
INST_PROP_MARKERS = (
    "Continuous", "Measurable", "Differentiable", "Smooth", "ContDiff", "Integrable",
    "AEMeasurable", "AEStronglyMeasurable", "StronglyMeasurable", "IsOpen", "IsClosed",
    "Monoid", "Group", "Ring", "Field", "Module", "Algebra", "Topological", "Metric",
    "LinearMap", "FunLike", "Equiv", "Decidable", "Fintype", "Finite", "Subsingleton",
    "Inhabited", "Nonempty", "Order", "Lattice", "Category", "Functor", "HasLimit",
)
STOP_GRAPH_SYMS = frozenset({
    "type", "prop", "sort", "fun", "let", "in", "by", "forall", "arrow", "u_1", "u_2", "u_3",
    "u", "v", "w", "inst", "to", "of", "the", "theorem", "lemma", "def", "where",
})
TACTIC_KEYWORDS = frozenset({
    "simp", "simpa", "simp_all", "simp_rw", "dsimp", "only", "using", "at", "with",
    "rw", "rwa", "erw", "nth_rw", "exact", "refine", "apply", "rfl", "trivial", "decide",
    "omega", "linarith", "nlinarith", "ring", "ring_nf", "norm_num", "positivity", "abel",
    "group", "field_simp", "gcongr", "module", "cases", "rcases", "obtain", "intro", "rintro",
    "constructor", "induction", "by_cases", "use", "have", "let", "calc", "change",
    "classical", "push_neg", "ext", "funext", "congr", "convert", "assumption",
    "infer_instance", "fun_prop", "continuity", "measurability", "aesop_cat",
    "tauto", "aesop", "fun", "if", "then", "else", "match", "in",
    "by", "from", "show", "where", "do", "return", "this", "true", "false", "and", "or",
    "not", "forall", "exists", "Type", "Prop", "Sort", "Nat", "Int", "Set",
    "symm", "trans", "refl", "left", "right", "mp", "mpr", "inl", "inr", "fst", "snd",
    "val", "coe", "cast", "succ", "zero", "one",
})

SPLIT_RE = re.compile(r"[A-Za-z][A-Za-z0-9']*")
CAMEL_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|[0-9]+")
IDENT_RE = re.compile(r"(?<![.\w])[A-Za-z_][A-Za-z0-9_'.₀₁₂₃₄₅₆₇₈₉]*")
VAR_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_'✝]*\b")

# Top-level Lean 4 declaration / namespace parser regexes
_ATTR_PREFIX = r"(?:@\[[^\]]*\]\s*)*"
_MODS_PREFIX = r"(?P<mods>(?:(?:private|protected|noncomputable|local|scoped|unsafe|partial|meta)\s+)*)"
DECL_HEADER_RE = re.compile(
    r"^" + _ATTR_PREFIX + _MODS_PREFIX
    + r"(?P<kw>theorem|lemma|def|abbrev|instance|structure|class|inductive|example|opaque|axiom|alias)\b"
    + r"(?:\s*\(priority\s*:=\s*[^)]+\))?"
    + r"(?:\s+(?P<name>[A-Za-z_][A-Za-z0-9_'.₀₁₂₃₄₅₆₇₈₉]*))?"
)
NS_DIR_RE = re.compile(
    r"^(?P<kw>namespace|section|end)\b(?:\s+(?P<name>[A-Za-z_][A-Za-z0-9_'.]*))?"
)
BAD_DECL_NAMES = frozenset({":", "where", "extends", "by", "with", "of", "do", "fun", "match"})
RETRIEVABLE_KWS = frozenset({"theorem", "lemma", "def", "abbrev", "instance"})


def default_mathlib_dir() -> Path:
    return Path(os.environ.get("LCGRT_MATHLIB_DIR", r"D:\lean_cgrt\mathlib4-v4.19.0"))


def assert_sealed_split_path(path: str | Path) -> Path:
    """Enforce strict seal: only train.jsonl.gz and val.jsonl.gz may ever be opened."""
    p = Path(path)
    if p.name not in ALLOWED_SPLITS:
        raise PermissionError(
            f"SEAL VIOLATION: Refused to open {p.name!r}. "
            f"Arm 3B is strictly development_only and may open only {sorted(ALLOWED_SPLITS)}."
        )
    return p


def is_atom_row(row: dict) -> bool:
    k = row.get("kind", "")
    return k.startswith("«") and k.endswith("»") and k[1:-1] == row.get("tactic", "").strip()


def norm_tactic(t: str) -> str:
    return re.sub(r"\s+", " ", t).strip()


def usable_row(row: dict) -> bool:
    if (
        row.get("checker") != "certified"
        or not row.get("goals_before")
        or row.get("kind") in SKIP_KINDS
        or is_atom_row(row)
    ):
        return False
    t = norm_tactic(row.get("tactic", ""))
    return 0 < len(t.encode("utf-8")) < 160


def classify_tactic(tac: str) -> int:
    t = norm_tactic(tac)
    parts = t.split()
    head = parts[0] if parts else ""
    if head in ("simp", "simp_all", "dsimp", "tauto", "aesop"):
        has_args = ("[" in t) or ("using" in parts)
        return FAM_TO_ID["simp_prem" if has_args else "simp_auto"]
    if head in ("simpa", "simp_rw"):
        return FAM_TO_ID["simp_prem"]
    if head in ("rw", "rwa", "erw", "nth_rw"):
        return FAM_TO_ID["rw"]
    if head in ("exact", "apply", "convert", "assumption", "exact?", "apply?"):
        return FAM_TO_ID["exact_apply"]
    if head in ("rfl", "trivial", "decide"):
        return FAM_TO_ID["rfl_trivial"]
    if head in (
        "omega", "linarith", "nlinarith", "ring", "ring_nf", "norm_num",
        "positivity", "field_simp", "abel", "group", "gcongr", "module",
    ):
        return FAM_TO_ID["arith_alg"]
    if head in ("infer_instance", "fun_prop", "continuity", "measurability", "aesop_cat"):
        return FAM_TO_ID["instance_prop"]
    if head in (
        "cases", "rcases", "obtain", "intro", "rintro", "constructor",
        "induction", "by_cases", "use", "ext", "funext", "refine", "congr",
    ):
        return FAM_TO_ID["structural"]
    return FAM_TO_ID["other"]


def parse_goal(goal_str: str) -> tuple[list[tuple[str, str]], list[tuple[str, str]], str]:
    """Parse Lean pretty-printed goal into (local_hyps, typeclass_insts, target_expr)."""
    lines = goal_str.splitlines()
    t_idx = None
    for idx, line in enumerate(lines):
        if line.lstrip().startswith("⊢"):
            t_idx = idx
            break
    if t_idx is None:
        return [], [], goal_str.strip()
    target = " ".join(l.strip() for l in lines[t_idx:]).lstrip("⊢").strip()
    raw_entries: list[str] = []
    for line in lines[:t_idx]:
        if not line.strip() or line.lstrip().startswith("case "):
            continue
        if line[0].isspace() and raw_entries:
            raw_entries[-1] += " " + line.strip()
        else:
            raw_entries.append(line.strip())
    hyps: list[tuple[str, str]] = []
    insts: list[tuple[str, str]] = []
    for ent in raw_entries:
        if ":" not in ent:
            continue
        lhs, rhs = ent.split(":", 1)
        rhs = rhs.strip()
        names = [n for n in lhs.strip().split() if n not in {"(", ")", "{", "}", "[", "]"}]
        for nm in names:
            if nm.startswith("inst"):
                insts.append((nm, rhs))
            else:
                hyps.append((nm, rhs))
    return hyps, insts, target


def is_prop_like_hyp(name: str, rhs: str) -> bool:
    if name.startswith(("h", "ih", "this", "eq", "ne", "le", "lt", "mem", "sub")):
        if not rhs.startswith(("Type", "Sort")):
            return True
    if rhs.startswith(("Type", "Sort")):
        return False
    return any(m in rhs for m in PROP_MARKERS)


def expr_tokens(text: str) -> set[str]:
    toks: set[str] = set()
    for sym, name in UNICODE_TOKENS.items():
        if sym in text:
            toks.add(name)
    for pat, name in ASCII_OPS:
        if pat in text:
            toks.add(name)
            if name == "sub":
                toks.add("tsub")
    for w in SPLIT_RE.findall(text):
        wl = w.lower()
        if len(wl) >= 2:
            toks.add(wl)
        for part in w.split("_"):
            for c in CAMEL_RE.findall(part):
                cl = c.lower()
                if len(cl) >= 2:
                    toks.add(cl)
    return toks


def graph_symbols(name: str, expr: str) -> set[str]:
    syms = set()
    if name and not name.startswith("inst") and "✝" not in name:
        syms.add(name)
    for v in VAR_RE.findall(expr):
        if len(v) >= 1 and v.lower() not in STOP_GRAPH_SYMS and "✝" not in v:
            syms.add(v)
    for tk in expr_tokens(expr):
        if tk not in STOP_GRAPH_SYMS and len(tk) >= 2:
            syms.add(tk)
    return syms


def lemma_name_tokens(lemma: str) -> set[str]:
    toks: set[str] = set()
    for seg in lemma.replace(".", "_").split("_"):
        if len(seg) >= 2:
            toks.add(seg.lower())
        for c in CAMEL_RE.findall(seg):
            if len(c) >= 2:
                toks.add(c.lower())
    return toks


def extract_premises(tac: str, hyp_names: set[str]) -> tuple[list[str], list[str]]:
    """Extract cited (local_hyps, external_lemmas) from a Lean tactic string."""
    t = norm_tactic(tac)
    toks = IDENT_RE.findall(t)
    loc: list[str] = []
    ext: list[str] = []
    seen: set[str] = set()
    for tok in toks[1:]:
        base = tok.split(".")[0]
        if tok in hyp_names or base in hyp_names:
            nm = tok if tok in hyp_names else base
            if nm not in seen:
                loc.append(nm)
                seen.add(nm)
        elif tok not in TACTIC_KEYWORDS and len(tok) >= 3 and not tok.isdigit():
            clean = re.sub(r"\.(1|2|mp|mpr|symm|trans|le|lt|eq|ne|inl|inr|val|coe)$", "", tok)
            if clean not in TACTIC_KEYWORDS and len(clean) >= 3 and clean not in seen:
                ext.append(clean)
                seen.add(clean)
    return loc, ext


def hash_tokens_vec(tokens: set[str] | list[str], dim: int = HASH_DIM) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    for tk in tokens:
        h = int.from_bytes(hashlib.blake2b(tk.encode("utf-8"), digest_size=4).digest(), "little")
        idx = h % dim
        sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
        vec[idx] += sign
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec /= norm
    return vec


# ---------------------------------------------------------------------------
# Causal In-File Preceding-Declaration Parser & BM25 Retriever
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class InFileDecl:
    line: int
    kw: str
    raw_name: str
    full_name: str
    short_name: str
    ns: tuple[str, ...]
    is_root: bool
    protected: bool
    sig: str
    name_tokens: frozenset[str]
    sig_tokens: frozenset[str]


@dataclass
class _ParsedLeanFile:
    all_headers: list[InFileDecl]
    ns_events: list[tuple[int, tuple[str, ...]]]  # (line, active_ns_after_line)


def parse_lean_source_lines(lines: list[str]) -> _ParsedLeanFile:
    """Parse top-level declarations and namespace stack transitions from Lean 4 source lines."""
    blocks: list[tuple[str, list[str]]] = []
    ns_events: list[tuple[int, tuple[str, ...]]] = [(0, ())]
    all_headers: list[InFileDecl] = []
    in_block_comment = 0
    n_lines = len(lines)

    for idx, raw in enumerate(lines, start=1):
        stripped = raw.lstrip()
        if in_block_comment > 0:
            in_block_comment += raw.count("/-") - raw.count("-/")
            if in_block_comment < 0:
                in_block_comment = 0
            continue
        if stripped.startswith("/-"):
            c_open = raw.count("/-")
            c_close = raw.count("-/")
            if c_open > c_close:
                in_block_comment = c_open - c_close
            continue
        if stripped.startswith("--") or not stripped:
            continue
        # Only inspect top-level (column 0) directives & declarations
        if raw[0].isspace():
            continue

        m_ns = NS_DIR_RE.match(raw)
        if m_ns:
            kw = m_ns.group("kw")
            nm = m_ns.group("name") or ""
            if kw == "namespace" and nm:
                blocks.append(("namespace", nm.split(".")))
            elif kw == "section":
                blocks.append(("section", nm.split(".") if nm else []))
            elif kw == "end":
                if nm:
                    segs = nm.split(".")
                    for bi in range(len(blocks) - 1, -1, -1):
                        if blocks[bi][1] == segs:
                            blocks = blocks[:bi]
                            break
                elif blocks:
                    blocks.pop()
            cur_ns = tuple(s for bk, segs in blocks if bk == "namespace" for s in segs)
            ns_events.append((idx, cur_ns))
            continue

        m = DECL_HEADER_RE.match(raw)
        if not m:
            continue
        kw = m.group("kw")
        mods = (m.group("mods") or "").split()
        raw_nm = m.group("name") or ""
        if raw_nm in BAD_DECL_NAMES:
            raw_nm = ""
        is_root = raw_nm.startswith("_root_.")
        clean_raw = raw_nm[len("_root_."):] if is_root else raw_nm
        cur_ns = tuple(s for bk, segs in blocks if bk == "namespace" for s in segs)
        if clean_raw:
            full_name = clean_raw if is_root else ".".join((*cur_ns, clean_raw))
            short_name = clean_raw.split(".")[-1]
        else:
            full_name = ""
            short_name = ""

        # Extract signature text (up to 6 lines before ':=' or 'where')
        sig_parts = [raw.strip()]
        for j in range(idx, min(n_lines, idx + 5)):
            prev = sig_parts[-1]
            if ":=" in prev or prev.endswith(" where") or " where " in prev:
                break
            nxt = lines[j].strip()
            if not nxt or nxt.startswith("--"):
                break
            sig_parts.append(nxt)
        sig_text = " ".join(sig_parts)
        if ":=" in sig_text:
            sig_text = sig_text.split(":=", 1)[0].strip()
        elif " where" in sig_text:
            sig_text = sig_text.split(" where", 1)[0].strip()

        ntoks = frozenset(lemma_name_tokens(clean_raw)) if clean_raw else frozenset()
        stoks = frozenset(expr_tokens(sig_text)) - STOP_GRAPH_SYMS
        all_headers.append(
            InFileDecl(
                line=idx,
                kw=kw,
                raw_name=clean_raw,
                full_name=full_name,
                short_name=short_name,
                ns=cur_ns,
                is_root=is_root,
                protected=("protected" in mods),
                sig=sig_text,
                name_tokens=ntoks,
                sig_tokens=stoks,
            )
        )
    return _ParsedLeanFile(all_headers=all_headers, ns_events=ns_events)


def _decl_matches_target(d: InFileDecl, row_decl: str, row_short: str) -> bool:
    if not row_decl or not d.raw_name:
        return False
    if d.full_name == row_decl or d.raw_name == row_decl:
        return True
    if row_short and d.short_name == row_short:
        return True
    if row_decl.startswith(d.full_name + "."):
        return True
    if d.full_name.endswith("." + row_decl) or row_decl.endswith("." + d.raw_name):
        return True
    return False


def compute_usable_in_scope_name(d: InFileDecl, cur_ns: tuple[str, ...]) -> str:
    """Compute the shortest valid Lean 4 in-scope identifier for `d` given active namespace `cur_ns`."""
    if d.is_root:
        return d.full_name
    lcp = 0
    while lcp < len(cur_ns) and lcp < len(d.ns) and cur_ns[lcp] == d.ns[lcp]:
        lcp += 1
    if d.protected and lcp == len(d.ns) and len(d.ns) > 0:
        return f"{d.ns[-1]}.{d.raw_name}"
    rem = d.ns[lcp:]
    return ".".join((*rem, d.raw_name)) if rem else d.raw_name


class InFileDeclIndex:
    """Causally strict per-file preceding-declaration index over Mathlib `.lean` source files."""

    def __init__(self, mathlib_dir: str | Path | None = None):
        self.mathlib_dir = Path(mathlib_dir) if mathlib_dir is not None else default_mathlib_dir()
        self._cache: dict[str, _ParsedLeanFile] = {}

    def register_synthetic_source(self, rel_path: str, source_text: str) -> None:
        """Register an in-memory Lean source (for unit tests)."""
        self._cache[rel_path] = parse_lean_source_lines(source_text.splitlines())

    def _get_parsed(self, rel_path: str) -> _ParsedLeanFile:
        cached = self._cache.get(rel_path)
        if cached is not None:
            return cached
        full_p = self.mathlib_dir / rel_path
        if not full_p.exists():
            parsed = _ParsedLeanFile(all_headers=[], ns_events=[(0, ())])
        else:
            parsed = parse_lean_source_lines(full_p.read_text(encoding="utf-8", errors="replace").splitlines())
        self._cache[rel_path] = parsed
        return parsed

    def active_namespace_before(self, rel_path: str, row_line: int) -> tuple[str, ...]:
        parsed = self._get_parsed(rel_path)
        cur: tuple[str, ...] = ()
        for ln, ns in parsed.ns_events:
            if ln < row_line:
                cur = ns
            else:
                break
        return cur

    def get_legal_preceding(
        self,
        rel_path: str,
        row_line: int,
        row_decl: str = "",
    ) -> tuple[list[tuple[InFileDecl, str]], tuple[str, ...]]:
        """Return strictly causally legal preceding declarations (< row_line, excluding row_decl & enclosing decl)."""
        parsed = self._get_parsed(rel_path)
        cur_ns = self.active_namespace_before(rel_path, row_line)
        row_short = row_decl.split(".")[-1] if row_decl else ""

        # Identify enclosing declaration header line (must be <= row_line)
        cutoff = row_line
        enclosing: InFileDecl | None = None
        for h in parsed.all_headers:
            if h.line <= row_line:
                enclosing = h
            else:
                break
        if enclosing is not None:
            if enclosing.line == row_line:
                cutoff = row_line
            elif (
                _decl_matches_target(enclosing, row_decl, row_short)
                or (not enclosing.raw_name)
                or enclosing.kw in ("instance", "example", "structure", "class")
            ):
                cutoff = enclosing.line

        legal: list[tuple[InFileDecl, str]] = []
        for d in parsed.all_headers:
            if d.line >= row_line or d.line >= cutoff:
                break
            if d.kw not in RETRIEVABLE_KWS or not d.raw_name:
                continue
            if _decl_matches_target(d, row_decl, row_short):
                continue
            usable = compute_usable_in_scope_name(d, cur_ns)
            if not usable:
                continue
            legal.append((d, usable))
        return legal, cur_ns

    def retrieve(
        self,
        rel_path: str,
        row_line: int,
        row_decl: str,
        target: str,
        hyps: list[tuple[str, str]],
        insts: list[tuple[str, str]],
        k: int = MAX_INFILE,
    ) -> list[tuple[InFileDecl, str, float, bool]]:
        """BM25 + token-overlap + locality scoring strictly over legal preceding declarations.

        Returns list of `(InFileDecl, usable_name, score, same_ns)` up to `k` distinct usable names.
        """
        legal, cur_ns = self.get_legal_preceding(rel_path, row_line, row_decl)
        if not legal:
            return []

        tgt_toks = expr_tokens(target) - STOP_GRAPH_SYMS
        ctx_toks: set[str] = set()
        for _, rhs in insts[-MAX_INSTS:]:
            ctx_toks |= expr_tokens(rhs)
        for nm, rhs in hyps[-6:]:
            if is_prop_like_hyp(nm, rhs):
                ctx_toks |= expr_tokens(rhs)
        ctx_only = (ctx_toks - tgt_toks) - STOP_GRAPH_SYMS

        # Compute IDF strictly over legal preceding declarations (zero future-line statistics!)
        n_docs = len(legal)
        df: collections.Counter[str] = collections.Counter()
        doc_lens: list[int] = []
        for d, _ in legal:
            u = d.name_tokens | d.sig_tokens
            doc_lens.append(max(1, len(u)))
            for tk in u:
                df[tk] += 1
        avg_dl = sum(doc_lens) / max(1, n_docs)

        def _idf(tk: str) -> float:
            f_t = df.get(tk, 0)
            return math.log(1.0 + (n_docs - f_t + 0.5) / (f_t + 0.5))

        k1, b = 1.2, 0.75
        scored: list[tuple[float, int, InFileDecl, str, bool]] = []
        for idx, (d, usable) in enumerate(legal):
            dl = doc_lens[idx]
            norm_len = 1.0 - b + b * (dl / max(1.0, avg_dl))
            bm25 = 0.0
            # Direct name-token match with target (highest signal)
            for tk in tgt_toks & d.name_tokens:
                bm25 += 2.3 * _idf(tk) * (1.0 + k1) / (1.0 + k1 * norm_len)
            # Signature-token match with target
            for tk in (tgt_toks & d.sig_tokens) - d.name_tokens:
                bm25 += 1.4 * _idf(tk) * (1.0 + k1) / (1.0 + k1 * norm_len)
            # Context match (local prop hyps + instances)
            for tk in ctx_only & (d.name_tokens | d.sig_tokens):
                bm25 += 0.55 * _idf(tk) * (1.0 + k1) / (1.0 + k1 * norm_len)
            # Locality / recency prior (nearby preceding lemmas in the same namespace)
            line_gap = max(1, row_line - d.line)
            recency = 0.90 / (1.0 + 0.025 * line_gap)
            same_ns = (d.ns == cur_ns)
            ns_bonus = 0.40 if same_ns else 0.0
            kw_bonus = 0.25 if d.kw in ("theorem", "lemma") else 0.0
            total_sc = bm25 + recency + ns_bonus + kw_bonus
            scored.append((total_sc, d.line, d, usable, same_ns))

        scored.sort(key=lambda x: (-x[0], -x[1]))
        out: list[tuple[InFileDecl, str, float, bool]] = []
        seen_names: set[str] = set()
        for sc, _, d, usable, same_ns in scored:
            if usable in seen_names:
                continue
            seen_names.add(usable)
            out.append((d, usable, float(sc), same_ns))
            if len(out) >= k:
                break
        return out


def infile_decl_matches_cited(d: InFileDecl, usable_name: str, ext_set: set[str]) -> bool:
    if not ext_set:
        return False
    if usable_name in ext_set or d.raw_name in ext_set or d.full_name in ext_set or d.short_name in ext_set:
        return True
    if len(d.short_name) >= 4:
        for g in ext_set:
            if g.split(".")[-1] == d.short_name:
                return True
    return False


# ---------------------------------------------------------------------------
# Train-Only Global Mathlib Premise Retriever (Expanded 10,000-Lemma Vocab)
# ---------------------------------------------------------------------------

class TrainPremiseRetriever:
    """Deterministic lexical + goal-signature TF-IDF retriever fit strictly on train.jsonl.gz."""

    def __init__(self, max_vocab: int = 10000, max_postings_per_tok: int = 240):
        self.max_vocab = max_vocab
        self.max_postings_per_tok = max_postings_per_tok
        self.lemmas: list[str] = []
        self.lemma_to_id: dict[str, int] = {}
        self.lemma_prior: np.ndarray = np.zeros(0, dtype=np.float32)
        self.lemma_tokens: list[set[str]] = []
        self.lemma_sig_tokens: list[set[str]] = []
        self.inv_index: dict[str, list[tuple[int, float]]] = {}
        self.cooc_edges: dict[int, set[int]] = {}
        self.train_rows_indexed: int = 0

    def fit_stream(self, train_path: str | Path, stride: int = 3) -> dict:
        p = assert_sealed_split_path(train_path)
        assert p.name == "train.jsonl.gz", "Retriever must be fit strictly on train.jsonl.gz"
        lemma_cnt: collections.Counter[str] = collections.Counter()
        lemma_tok_cnt: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
        cooc_cnt: collections.Counter[tuple[str, str]] = collections.Counter()
        tok_df: collections.Counter[str] = collections.Counter()
        n_rows = 0
        with gzip.open(p, "rt", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if stride > 1 and (idx % stride != 0):
                    continue
                r = json.loads(line)
                if not usable_row(r):
                    continue
                n_rows += 1
                hyps, insts, target = parse_goal(r["goals_before"][0])
                hnames = {h[0] for h in hyps}
                _, globs = extract_premises(r["tactic"], hnames)
                if not globs:
                    continue
                gtoks = expr_tokens(target)
                for _, rhs in insts[-MAX_INSTS:]:
                    gtoks |= expr_tokens(rhs)
                for g in globs:
                    lemma_cnt[g] += 1
                    tc = lemma_tok_cnt[g]
                    for tk in gtoks:
                        tc[tk] += 1
                if len(globs) >= 2:
                    uniq_g = sorted(set(globs))[:6]
                    for i in range(len(uniq_g)):
                        for j in range(i + 1, len(uniq_g)):
                            cooc_cnt[(uniq_g[i], uniq_g[j])] += 1
                for tk in gtoks:
                    tok_df[tk] += 1

        self.train_rows_indexed = n_rows
        self.lemmas = [lem for lem, c in lemma_cnt.most_common(self.max_vocab) if c >= 2]
        self.lemma_to_id = {lem: i for i, lem in enumerate(self.lemmas)}
        n_docs = max(1, len(self.lemmas))
        self.lemma_prior = np.array([0.14 * math.log1p(lemma_cnt[l]) for l in self.lemmas], dtype=np.float32)

        raw_inv: dict[str, list[tuple[int, float]]] = collections.defaultdict(list)
        self.lemma_tokens = []
        self.lemma_sig_tokens = []
        for lid, lem in enumerate(self.lemmas):
            c = lemma_cnt[lem]
            ntoks = lemma_name_tokens(lem)
            self.lemma_tokens.append(ntoks)
            for tk in ntoks:
                idf = math.log(1.0 + n_docs / (1.0 + tok_df.get(tk, 1)))
                raw_inv[tk].append((lid, 2.35 * idf / math.sqrt(max(1, len(ntoks)))))
            sig = lemma_tok_cnt[lem].most_common(16)
            self.lemma_sig_tokens.append({tk for tk, _ in sig[:10]})
            norm_s = math.sqrt(sum((v / c) ** 2 for _, v in sig) + 1e-6)
            for tk, v in sig:
                idf = math.log(1.0 + n_docs / (1.0 + tok_df.get(tk, 1)))
                raw_inv[tk].append((lid, 1.35 * (v / c) * idf / norm_s))

        self.inv_index = {}
        for tk, postings in raw_inv.items():
            merged: dict[int, float] = {}
            for lid, w in postings:
                merged[lid] = merged.get(lid, 0.0) + w
            items = sorted(merged.items(), key=lambda kv: -kv[1])[: self.max_postings_per_tok]
            self.inv_index[tk] = items

        self.cooc_edges = collections.defaultdict(set)
        for (a, b), c in cooc_cnt.items():
            if c >= 2 and a in self.lemma_to_id and b in self.lemma_to_id:
                ia, ib = self.lemma_to_id[a], self.lemma_to_id[b]
                self.cooc_edges[ia].add(ib)
                self.cooc_edges[ib].add(ia)

        raw_unique = len(lemma_cnt)
        del lemma_cnt, lemma_tok_cnt, cooc_cnt, raw_inv, tok_df
        gc.collect()
        return {
            "train_rows_indexed": n_rows,
            "vocab_size": len(self.lemmas),
            "raw_unique_lemmas": raw_unique,
            "cooc_pairs": sum(len(v) for v in self.cooc_edges.values()) // 2,
        }

    def retrieve(
        self,
        target: str,
        hyps: list[tuple[str, str]],
        insts: list[tuple[str, str]],
        k: int = MAX_GLOBAL,
        exclude_names: set[str] | None = None,
    ) -> list[tuple[int, str, float]]:
        scores: dict[int, float] = {}
        tgt_toks = expr_tokens(target)
        for tk in tgt_toks:
            for lid, w in self.inv_index.get(tk, ()):
                scores[lid] = scores.get(lid, 0.0) + w
        ctx_toks: set[str] = set()
        for _, rhs in insts[-MAX_INSTS:]:
            ctx_toks |= expr_tokens(rhs)
        for nm, rhs in hyps[-6:]:
            if is_prop_like_hyp(nm, rhs):
                ctx_toks |= expr_tokens(rhs)
        for tk in ctx_toks - tgt_toks:
            for lid, w in self.inv_index.get(tk, ()):
                scores[lid] = scores.get(lid, 0.0) + 0.55 * w
        excl = exclude_names or set()
        if not scores:
            out = []
            for i in range(len(self.lemmas)):
                if self.lemmas[i] not in excl:
                    out.append((i, self.lemmas[i], float(self.lemma_prior[i])))
                    if len(out) >= k:
                        break
            return out
        ranked = sorted(scores.items(), key=lambda kv: -(kv[1] + float(self.lemma_prior[kv[0]])))
        out = []
        for lid, sc in ranked:
            nm = self.lemmas[lid]
            if nm in excl or nm.split(".")[-1] in excl:
                continue
            out.append((lid, nm, float(sc + self.lemma_prior[lid])))
            if len(out) >= k:
                break
        return out


def select_local_hyps(
    hyps: list[tuple[str, str]],
    target_syms: set[str],
    max_hyps: int = MAX_HYPS,
) -> list[tuple[str, str, int]]:
    n = len(hyps)
    if n <= max_hyps:
        return [(nm, rhs, idx) for idx, (nm, rhs) in enumerate(hyps)]
    scored = []
    for idx, (nm, rhs) in enumerate(hyps):
        prop = 1.0 if is_prop_like_hyp(nm, rhs) else 0.0
        hs = graph_symbols(nm, rhs)
        ov = len(hs & target_syms)
        name_in_tgt = 1.0 if nm in target_syms else 0.0
        recency = idx / max(1, n - 1)
        sc = 2.5 * prop + 1.5 * name_in_tgt + 0.4 * min(ov, 5) + 1.2 * recency
        scored.append((sc, idx, nm, rhs))
    top = sorted(scored, key=lambda x: -x[0])[:max_hyps]
    top.sort(key=lambda x: x[1])
    return [(nm, rhs, idx) for _, idx, nm, rhs in top]


def shortest_hop_distances(adj_bool: np.ndarray, src: int = 0) -> np.ndarray:
    n = adj_bool.shape[0]
    dist = np.full(n, 99, dtype=np.int16)
    dist[src] = 0
    q = collections.deque([src])
    while q:
        u = q.popleft()
        d_next = dist[u] + 1
        for v in np.flatnonzero(adj_bool[u]):
            if dist[v] > d_next:
                dist[v] = d_next
                q.append(int(v))
    return dist


@dataclass
class GraphBatchArrays:
    """Memory-compact NumPy store for 28-node structured Mathlib proof-state graphs."""
    node_feats: np.ndarray        # [M, N_NODES, FEAT_DIM] float16
    node_types: np.ndarray        # [M, N_NODES] uint8
    edge_types: np.ndarray        # [M, N_NODES, N_NODES] uint8 (255 = nonedge)
    cand_mask: np.ndarray         # [M, N_NODES] bool (HYP + INFILE + GLOBAL slots)
    cand_source: np.ndarray       # [M, N_NODES] uint8 (0=none,1=local,2=infile,3=global)
    y_fam: np.ndarray             # [M] int64
    y_prem: np.ndarray            # [M, N_NODES] float32 (multi-label binary over candidate slots)
    has_vis_prem: np.ndarray      # [M] bool (any visible premise)
    has_vis_infile: np.ndarray    # [M] bool (at least 1 visible INFILE preceding lemma positive)
    has_vis_no_infile: np.ndarray # [M] bool (Arm 3 ablation: visible using local+global ONLY)
    is_non_simp_prem: np.ndarray  # [M] bool (y_fam != simp_auto and >=1 visible cited premise)
    is_hard_multihop: np.ndarray  # [M] bool (>=2 visible premises OR max positive hop dist >= 2)
    is_plain_auto: np.ndarray     # [M] bool (y_fam in AUTO_EASY_FAMS and 0 cited premises)
    cand_names: list[list[str]]   # [M][N_NODES] candidate Lean identifiers
    meta: list[dict]              # compact row metadata

    def __len__(self) -> int:
        return int(self.y_fam.shape[0])


def _expr_struct_flags(text: str) -> tuple[float, ...]:
    has_eq = float("=" in text)
    has_iff = float("↔" in text)
    has_ineq = float(any(c in text for c in ("≤", "<", "≥", ">")))
    has_quant = float(("∀" in text) or ("∃" in text))
    has_arrow = float("→" in text)
    has_and_or = float(("∧" in text) or ("∨" in text))
    has_neg_ne = float(("¬" in text) or ("≠" in text))
    has_mem_sub = float(any(c in text for c in ("∈", "⊆", "∪", "∩", "Set")))
    has_arith = float(any(c in text for c in (" + ", " - ", " * ", " / ", "ℕ", "ℤ", "ℝ", " 0", " 1")))
    has_inst_prop = float(any(m in text for m in INST_PROP_MARKERS))
    return (
        has_eq, has_iff, has_ineq, has_quant, has_arrow,
        has_and_or, has_neg_ne, has_mem_sub, has_arith, has_inst_prop,
    )


def _lhs_rhs_sim(expr: str) -> float:
    for sep in (" ↔ ", " = ", " ≤ ", " < "):
        if sep in expr:
            a, b = expr.split(sep, 1)
            ta, tb = expr_tokens(a), expr_tokens(b)
            if ta or tb:
                return len(ta & tb) / max(1, len(ta | tb))
    return 0.0


def build_single_graph(
    row: dict,
    retriever: TrainPremiseRetriever,
    infile_index: InFileDeclIndex | None = None,
) -> dict:
    """Parse one Mathlib state into a 28-node typed graph (target, hyps, insts, in-file, global)."""
    goal_str = row["goal0"] if "goal0" in row else row["goals_before"][0]
    hyps_all, insts_all, target = parse_goal(goal_str)
    all_hyp_names = {h[0] for h in hyps_all}
    y_fam = classify_tactic(row["tactic"])
    loc_cited, ext_cited = extract_premises(row["tactic"], all_hyp_names)
    loc_set = set(loc_cited)
    ext_set = set(ext_cited)

    tgt_toks = expr_tokens(target)
    tgt_syms = graph_symbols("", target)
    sel_hyps = select_local_hyps(hyps_all, tgt_syms, MAX_HYPS)
    sel_insts = insts_all[-MAX_INSTS:]

    # 1. Causally legal in-file preceding declarations (strictly < row["line"], excl row["decl"])
    row_file = row["file"]
    row_line = int(row.get("line", 0))
    row_decl = row.get("decl", "")
    infile_cands = (
        infile_index.retrieve(row_file, row_line, row_decl, target, hyps_all, insts_all, k=MAX_INFILE)
        if infile_index is not None and row_line > 0
        else []
    )
    excl_for_global = set()
    for d, usable, _, _ in infile_cands:
        excl_for_global.add(usable)
        excl_for_global.add(d.short_name)
        excl_for_global.add(d.full_name)
    # Also strictly exclude row["decl"] and its short suffix from global retrieval
    if row_decl:
        excl_for_global.add(row_decl)
        excl_for_global.add(row_decl.split(".")[-1])

    # 2. Expanded train-only global Mathlib retrieval (deduplicated against in-file)
    global_cands = retriever.retrieve(target, hyps_all, insts_all, k=MAX_GLOBAL, exclude_names=excl_for_global)

    feats = np.zeros((N_NODES, FEAT_DIM), dtype=np.float32)
    ntypes = np.full(N_NODES, NODE_TYPE_PAD, dtype=np.uint8)
    edge_mat = np.full((N_NODES, N_NODES), 255, dtype=np.uint8)
    for i in range(N_NODES):
        edge_mat[i, i] = EDGE_SELF

    cand_mask = np.zeros(N_NODES, dtype=bool)
    cand_source = np.zeros(N_NODES, dtype=np.uint8)
    y_prem = np.zeros(N_NODES, dtype=np.float32)
    cand_names = [""] * N_NODES

    node_syms: list[set[str]] = [set() for _ in range(N_NODES)]
    valid_nodes = [0]

    n_prop_hyps = sum(1 for nm, rhs, _ in sel_hyps if is_prop_like_hyp(nm, rhs))
    prop_frac = n_prop_hyps / max(1, len(sel_hyps))
    tgt_flags = _expr_struct_flags(target)  # 10 flags
    tgt_lr_sim = _lhs_rhs_sim(target)
    max_inf_sc_raw = max((sc for _, _, sc, _ in infile_cands), default=0.0)
    max_glb_sc_raw = max((sc for _, _, sc in global_cands), default=0.0)

    # Slot 0: TARGET (28 structural features)
    ntypes[0] = NODE_TYPE_TARGET
    node_syms[0] = tgt_syms
    feats[0, :HASH_DIM] = hash_tokens_vec(tgt_toks, dim=HASH_DIM)
    feats[0, HASH_DIM:] = np.array([
        1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        math.log1p(len(target)) / 6.0,
        1.0, min(len(sel_insts) / MAX_INSTS, 1.0), min(len(sel_hyps) / MAX_HYPS, 1.0),
        min(max_glb_sc_raw / 15.0, 1.0), min(max_inf_sc_raw / 12.0, 1.0),
        float(len(sel_hyps) == 0), float(target.startswith(("∀", "∃"))),
        *tgt_flags,  # 10
        tgt_lr_sim, prop_frac, min(len(infile_cands) / MAX_INFILE, 1.0),
    ], dtype=np.float32)

    # INST slots
    inst_syms_union: set[str] = set()
    for k, (inm, irhs) in enumerate(sel_insts):
        slot = INST_START + k
        valid_nodes.append(slot)
        ntypes[slot] = NODE_TYPE_INST
        itoks = expr_tokens(irhs)
        isyms = graph_symbols(inm, irhs)
        node_syms[slot] = isyms
        inst_syms_union |= isyms
        feats[slot, :HASH_DIM] = hash_tokens_vec(itoks, dim=HASH_DIM)
        ov_t = len(isyms & tgt_syms) / max(1.0, math.sqrt(max(1, len(isyms) * len(tgt_syms))))
        iflags = _expr_struct_flags(irhs)
        feats[slot, HASH_DIM:] = np.array([
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            math.log1p(len(irhs)) / 6.0,
            ov_t, 1.0, 0.0, 0.0, 0.0,
            (k + 1) / max(1, len(sel_insts)), 0.0,
            *iflags,
            0.0, min(len(sel_insts) / MAX_INSTS, 1.0), 0.0,
        ], dtype=np.float32)
        edge_mat[0, slot] = EDGE_STRUCT
        edge_mat[slot, 0] = EDGE_STRUCT

    # Local HYP slots
    hyp_syms_union: set[str] = set()
    total_hyps = max(1, len(hyps_all))
    for k, (hnm, hrhs, orig_idx) in enumerate(sel_hyps):
        slot = HYP_START + k
        valid_nodes.append(slot)
        ntypes[slot] = NODE_TYPE_HYP
        cand_mask[slot] = True
        cand_source[slot] = CAND_SRC_LOCAL
        cand_names[slot] = hnm
        if hnm in loc_set:
            y_prem[slot] = 1.0
        htoks = expr_tokens(hrhs) | {hnm.lower()}
        hsyms = graph_symbols(hnm, hrhs)
        node_syms[slot] = hsyms
        hyp_syms_union |= hsyms
        prop_f = 1.0 if is_prop_like_hyp(hnm, hrhs) else 0.0
        ov_t = len(hsyms & tgt_syms) / max(1.0, math.sqrt(max(1, len(hsyms) * len(tgt_syms))))
        ov_i = len(hsyms & inst_syms_union) / max(1.0, len(hsyms))
        jacc_t = len(htoks & tgt_toks) / max(1, len(htoks | tgt_toks))
        name_in_tgt = 1.0 if (hnm in tgt_syms) else 0.0
        hflags = _expr_struct_flags(hrhs)
        is_decomp = float(any(c in hrhs for c in ("∧", "∨", "∃", "×")))
        feats[slot, :HASH_DIM] = hash_tokens_vec(htoks, dim=HASH_DIM)
        feats[slot, HASH_DIM:] = np.array([
            1.0, 1.0, prop_f, 1.0, 0.0, 0.0, 0.0,
            math.log1p(len(hrhs)) / 6.0,
            ov_t, ov_i, 0.0, 0.0, 0.0,
            (orig_idx + 1) / total_hyps, name_in_tgt,
            *hflags,
            jacc_t, is_decomp, 0.0,
        ], dtype=np.float32)

    # INFILE preceding declaration slots
    max_inf_sc = max(max_inf_sc_raw, 1e-4)
    infile_decls_by_slot: dict[int, InFileDecl] = {}
    for k, (decl, usable, isc, same_ns) in enumerate(infile_cands[:MAX_INFILE]):
        slot = INFILE_START + k
        valid_nodes.append(slot)
        ntypes[slot] = NODE_TYPE_INFILE
        cand_mask[slot] = True
        cand_source[slot] = CAND_SRC_INFILE
        cand_names[slot] = usable
        infile_decls_by_slot[slot] = decl
        if infile_decl_matches_cited(decl, usable, ext_set):
            y_prem[slot] = 1.0
        ptoks = set(decl.name_tokens) | set(decl.sig_tokens)
        psyms = {t for t in ptoks if t not in STOP_GRAPH_SYMS}
        node_syms[slot] = psyms
        ov_t = len(psyms & tgt_syms) / max(1.0, math.sqrt(max(1, len(psyms) * len(tgt_syms))))
        ov_i = len(psyms & inst_syms_union) / max(1.0, len(psyms))
        ov_h = len(psyms & hyp_syms_union) / max(1.0, len(psyms))
        name_jacc = len(decl.name_tokens & tgt_toks) / max(1, len(decl.name_tokens | tgt_toks))
        line_prox = 1.0 / (1.0 + 0.03 * max(1, row_line - decl.line))
        sflags = _expr_struct_flags(decl.sig)
        feats[slot, :HASH_DIM] = hash_tokens_vec(ptoks, dim=HASH_DIM)
        feats[slot, HASH_DIM:] = np.array([
            1.0, 1.0, 0.0, 0.0, 1.0, 0.0, float(same_ns),
            math.log1p(len(decl.sig)) / 6.0,
            ov_t, ov_i, ov_h,
            min(isc / max_inf_sc, 1.0), 1.0 / (k + 1.0),
            line_prox, float(bool(decl.name_tokens & tgt_syms)),
            *sflags,
            name_jacc, float(decl.kw in ("theorem", "lemma")), float(decl.kw in ("def", "abbrev")),
        ], dtype=np.float32)

    # GLOBAL Mathlib premise slots
    max_glb_sc = max(max_glb_sc_raw, 1e-4)
    cand_lids: dict[int, int] = {}
    ret_lid_set = {lid for lid, _, _ in global_cands[:MAX_GLOBAL]}
    for k, (lid, lname, rsc) in enumerate(global_cands[:MAX_GLOBAL]):
        slot = GLOBAL_START + k
        valid_nodes.append(slot)
        ntypes[slot] = NODE_TYPE_GLOBAL
        cand_mask[slot] = True
        cand_source[slot] = CAND_SRC_GLOBAL
        cand_names[slot] = lname
        cand_lids[slot] = lid
        if lname in ext_set:
            y_prem[slot] = 1.0
        ptoks = retriever.lemma_tokens[lid] | retriever.lemma_sig_tokens[lid]
        psyms = {t for t in ptoks if t not in STOP_GRAPH_SYMS}
        node_syms[slot] = psyms
        ov_t = len(psyms & tgt_syms) / max(1.0, math.sqrt(max(1, len(psyms) * len(tgt_syms))))
        ov_i = len(psyms & inst_syms_union) / max(1.0, len(psyms))
        ov_h = len(psyms & hyp_syms_union) / max(1.0, len(psyms))
        name_jacc = len(retriever.lemma_tokens[lid] & tgt_toks) / max(1, len(retriever.lemma_tokens[lid] | tgt_toks))
        has_cooc = float(bool(retriever.cooc_edges.get(lid, set()) & ret_lid_set))
        lt = retriever.lemma_tokens[lid]
        pflags = (
            float("eq" in lt), float("iff" in lt), float(bool({"le", "lt", "ge", "gt"} & lt)),
            float(bool({"forall", "exists"} & lt)), float("imp" in lt or "arrow" in lt),
            float(bool({"and", "or"} & lt)), float(bool({"not", "ne"} & lt)),
            float(bool({"mem", "subset", "union", "inter", "set"} & lt)),
            float(bool({"add", "sub", "mul", "div", "zero", "one", "nat", "int", "real"} & lt)),
            float(bool({"continuous", "measurable", "monoid", "group", "ring", "equiv", "linear"} & lt)),
        )
        feats[slot, :HASH_DIM] = hash_tokens_vec(ptoks, dim=HASH_DIM)
        feats[slot, HASH_DIM:] = np.array([
            1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0,
            math.log1p(len(lname)) / 6.0,
            ov_t, ov_i, ov_h,
            min(rsc / max_glb_sc, 1.0), 1.0 / (k + 1.0),
            0.0, float(bool(retriever.lemma_tokens[lid] & tgt_syms)),
            *pflags,
            name_jacc, has_cooc, 0.0,
        ], dtype=np.float32)

    # Build sparse typed edges
    hyp_slots = [HYP_START + k for k in range(len(sel_hyps))]
    inst_slots = [INST_START + k for k in range(len(sel_insts))]
    inf_slots = [INFILE_START + k for k in range(min(len(infile_cands), MAX_INFILE))]
    glb_slots = [GLOBAL_START + k for k in range(min(len(global_cands), MAX_GLOBAL))]

    # 1. TARGET <-> HYP
    for hs in hyp_slots:
        if node_syms[hs] & tgt_syms:
            edge_mat[0, hs] = EDGE_TGT_HYP
            edge_mat[hs, 0] = EDGE_TGT_HYP

    # 2. HYP <-> HYP and HYP <-> INST
    for i_idx, h1 in enumerate(hyp_slots):
        s1 = node_syms[h1]
        for h2 in hyp_slots[i_idx + 1:]:
            if s1 & node_syms[h2]:
                edge_mat[h1, h2] = EDGE_HYP_HYP
                edge_mat[h2, h1] = EDGE_HYP_HYP
        for ins in inst_slots:
            if s1 & node_syms[ins]:
                edge_mat[h1, ins] = EDGE_STRUCT
                edge_mat[ins, h1] = EDGE_STRUCT

    # 3. TARGET <-> INFILE (direct name-token overlap; sig-only bridges via HYP/INST/INFILE!)
    for inf_s in inf_slots:
        decl = infile_decls_by_slot[inf_s]
        name_syms = set(decl.name_tokens) - STOP_GRAPH_SYMS
        if name_syms & tgt_syms:
            edge_mat[0, inf_s] = EDGE_TGT_INFILE
            edge_mat[inf_s, 0] = EDGE_TGT_INFILE

    # 4. HYP/INST <-> INFILE
    for inf_s in inf_slots:
        ps = node_syms[inf_s]
        for hs in hyp_slots:
            if ps & node_syms[hs]:
                edge_mat[hs, inf_s] = EDGE_CTX_INFILE
                edge_mat[inf_s, hs] = EDGE_CTX_INFILE
        for ins in inst_slots:
            if ps & node_syms[ins]:
                edge_mat[ins, inf_s] = EDGE_CTX_INFILE
                edge_mat[inf_s, ins] = EDGE_CTX_INFILE

    # 5. INFILE <-> INFILE (shared symbols or close in same namespace)
    for i_idx, f1 in enumerate(inf_slots):
        d1 = infile_decls_by_slot[f1]
        nt1 = set(d1.name_tokens) - STOP_GRAPH_SYMS
        for f2 in inf_slots[i_idx + 1:]:
            d2 = infile_decls_by_slot[f2]
            if (nt1 & (set(d2.name_tokens) - STOP_GRAPH_SYMS)) or (
                d1.ns == d2.ns and abs(d1.line - d2.line) <= 25
            ):
                edge_mat[f1, f2] = EDGE_INFILE_INFILE
                edge_mat[f2, f1] = EDGE_INFILE_INFILE

    # 6. TARGET <-> GLOBAL (direct lemma-name overlap)
    for gs in glb_slots:
        lid = cand_lids[gs]
        name_syms = {t for t in retriever.lemma_tokens[lid] if t not in STOP_GRAPH_SYMS}
        if name_syms & tgt_syms:
            edge_mat[0, gs] = EDGE_TGT_GLOBAL
            edge_mat[gs, 0] = EDGE_TGT_GLOBAL

    # 7. HYP/INST/INFILE <-> GLOBAL
    for gs in glb_slots:
        ps = node_syms[gs]
        for hs in hyp_slots:
            if ps & node_syms[hs]:
                edge_mat[hs, gs] = EDGE_CTX_GLOBAL
                edge_mat[gs, hs] = EDGE_CTX_GLOBAL
        for ins in inst_slots:
            if ps & node_syms[ins]:
                edge_mat[ins, gs] = EDGE_CTX_GLOBAL
                edge_mat[gs, ins] = EDGE_CTX_GLOBAL
        for inf_s in inf_slots:
            if ps & node_syms[inf_s]:
                edge_mat[inf_s, gs] = EDGE_CTX_GLOBAL
                edge_mat[gs, inf_s] = EDGE_CTX_GLOBAL

    # 8. GLOBAL <-> GLOBAL (train co-occurrence or shared non-trivial name token)
    for i_idx, c1 in enumerate(glb_slots):
        l1 = cand_lids[c1]
        nt1 = retriever.lemma_tokens[l1] - STOP_GRAPH_SYMS
        co1 = retriever.cooc_edges.get(l1, ())
        for c2 in glb_slots[i_idx + 1:]:
            l2 = cand_lids[c2]
            if (l2 in co1) or (nt1 & (retriever.lemma_tokens[l2] - STOP_GRAPH_SYMS)):
                edge_mat[c1, c2] = EDGE_GLOBAL_GLOBAL
                edge_mat[c2, c1] = EDGE_GLOBAL_GLOBAL

    sym_adj = (edge_mat != 255) & (edge_mat != EDGE_SELF)
    hop_dist = shortest_hop_distances(sym_adj, src=0)

    # Fallback: connect any still-isolated valid node to TARGET via EDGE_STRUCT
    for v in valid_nodes:
        if v == 0:
            continue
        if not np.any(sym_adj[v]):
            edge_mat[0, v] = EDGE_STRUCT
            edge_mat[v, 0] = EDGE_STRUCT

    pos_slots = np.flatnonzero(y_prem > 0.5)
    n_vis_pos = int(len(pos_slots))
    has_vis_prem = n_vis_pos >= 1
    has_vis_infile = bool(np.any((y_prem > 0.5) & (cand_source == CAND_SRC_INFILE)))
    has_vis_no_infile = bool(np.any((y_prem > 0.5) & (cand_source != CAND_SRC_INFILE)))
    max_pos_hop = int(hop_dist[pos_slots].max()) if n_vis_pos > 0 else 0
    is_non_simp_prem = (y_fam != FAM_TO_ID["simp_auto"]) and has_vis_prem
    is_hard_multihop = has_vis_prem and ((n_vis_pos >= 2) or (max_pos_hop >= 2))
    is_plain_auto = (y_fam in AUTO_EASY_FAMS) and (len(loc_set) + len(ext_set) == 0)

    return {
        "node_feats": feats.astype(np.float16),
        "node_types": ntypes,
        "edge_types": edge_mat,
        "cand_mask": cand_mask,
        "cand_source": cand_source,
        "y_fam": y_fam,
        "y_prem": y_prem,
        "has_vis_prem": has_vis_prem,
        "has_vis_infile": has_vis_infile,
        "has_vis_no_infile": has_vis_no_infile,
        "is_non_simp_prem": is_non_simp_prem,
        "is_hard_multihop": is_hard_multihop,
        "is_plain_auto": is_plain_auto,
        "cand_names": cand_names,
        "meta": {
            "file": row_file,
            "decl": row_decl,
            "line": row_line,
            "col": int(row.get("col", 0)),
            "tactic": row["tactic"],
            "terminal": bool(row.get("terminal", False)),
            "n_cited_total": len(loc_set) + len(ext_set),
            "n_vis_pos": n_vis_pos,
            "max_pos_hop": max_pos_hop,
            "n_infile_cands": len(infile_cands),
        },
    }


def _pack_graphs(items: list[dict]) -> GraphBatchArrays:
    return GraphBatchArrays(
        node_feats=np.stack([x["node_feats"] for x in items], axis=0),
        node_types=np.stack([x["node_types"] for x in items], axis=0),
        edge_types=np.stack([x["edge_types"] for x in items], axis=0),
        cand_mask=np.stack([x["cand_mask"] for x in items], axis=0),
        cand_source=np.stack([x["cand_source"] for x in items], axis=0),
        y_fam=np.array([x["y_fam"] for x in items], dtype=np.int64),
        y_prem=np.stack([x["y_prem"] for x in items], axis=0),
        has_vis_prem=np.array([x["has_vis_prem"] for x in items], dtype=bool),
        has_vis_infile=np.array([x["has_vis_infile"] for x in items], dtype=bool),
        has_vis_no_infile=np.array([x["has_vis_no_infile"] for x in items], dtype=bool),
        is_non_simp_prem=np.array([x["is_non_simp_prem"] for x in items], dtype=bool),
        is_hard_multihop=np.array([x["is_hard_multihop"] for x in items], dtype=bool),
        is_plain_auto=np.array([x["is_plain_auto"] for x in items], dtype=bool),
        cand_names=[x["cand_names"] for x in items],
        meta=[x["meta"] for x in items],
    )


def _slim_row(r: dict) -> dict:
    return {
        "file": r["file"],
        "decl": r.get("decl", ""),
        "line": int(r.get("line", 0)),
        "col": int(r.get("col", 0)),
        "tactic": r["tactic"],
        "terminal": bool(r.get("terminal", False)),
        "goal0": r["goals_before"][0],
    }


def _file_is_adapt_bucket(rel_path: str, seed: int) -> bool:
    """Deterministically assign ~14% of train files to the file-disjoint `train_hard_adapt` split."""
    h = int(hashlib.sha1(f"adapt:{seed}:{rel_path}".encode()).hexdigest()[:8], 16)
    return (h % 100) < 14


def stream_sample_train_and_adapt(
    train_path: str | Path,
    n_train: int = 10000,
    n_adapt: int = 1500,
    seed: int = 17,
) -> tuple[list[dict], list[dict]]:
    """Sample file-disjoint `train` and `train_hard_adapt` subsets from `train.jsonl.gz` in one pass."""
    p = assert_sealed_split_path(train_path)
    assert p.name == "train.jsonl.gz"
    heap_tr: list[tuple[str, int, dict]] = []
    heap_ad: list[tuple[str, int, dict]] = []

    with gzip.open(p, "rt", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            r = json.loads(line)
            if not usable_row(r):
                continue
            key_str = hashlib.sha1(f"{seed}:{r.get('state_id', idx)}".encode()).hexdigest()
            inv_key = "".join(f"{15 - int(c, 16):x}" for c in key_str[:12])
            if _file_is_adapt_bucket(r["file"], seed):
                if len(heap_ad) < n_adapt:
                    heapq.heappush(heap_ad, (inv_key, idx, _slim_row(r)))
                elif inv_key > heap_ad[0][0]:
                    heapq.heapreplace(heap_ad, (inv_key, idx, _slim_row(r)))
            else:
                if len(heap_tr) < n_train:
                    heapq.heappush(heap_tr, (inv_key, idx, _slim_row(r)))
                elif inv_key > heap_tr[0][0]:
                    heapq.heapreplace(heap_tr, (inv_key, idx, _slim_row(r)))

    tr_rows = [r for _, _, r in sorted(heap_tr, key=lambda t: t[1])]
    ad_rows = [r for _, _, r in sorted(heap_ad, key=lambda t: t[1])]
    return tr_rows, ad_rows


def stream_sample_val_and_terminal(
    val_path: str | Path,
    n_val: int = 1200,
    seed: int = 118,
) -> tuple[list[dict], dict[str, list[dict]]]:
    """Sample `n_val` rows from `val.jsonl.gz` and collect all terminal certified rows grouped by file."""
    p = assert_sealed_split_path(val_path)
    assert p.name == "val.jsonl.gz"
    heap_v: list[tuple[str, int, dict]] = []
    term_by_file: dict[str, list[dict]] = collections.defaultdict(list)
    seen_pos: set[tuple[str, int, int]] = set()

    with gzip.open(p, "rt", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            r = json.loads(line)
            if not usable_row(r):
                continue
            slim = _slim_row(r)
            if slim["terminal"]:
                pk = (slim["file"], slim["line"], slim["col"])
                if pk not in seen_pos:
                    seen_pos.add(pk)
                    term_by_file[slim["file"]].append(slim)
            key_str = hashlib.sha1(f"{seed}:{r.get('state_id', idx)}".encode()).hexdigest()
            inv_key = "".join(f"{15 - int(c, 16):x}" for c in key_str[:12])
            if len(heap_v) < n_val:
                heapq.heappush(heap_v, (inv_key, idx, slim))
            elif inv_key > heap_v[0][0]:
                heapq.heapreplace(heap_v, (inv_key, idx, slim))

    val_rows = [r for _, _, r in sorted(heap_v, key=lambda t: t[1])]
    return val_rows, dict(term_by_file)


def load_dev_datasets(
    data_dir: str | Path,
    *,
    mathlib_dir: str | Path | None = None,
    n_train: int = 10000,
    n_adapt: int = 1500,
    n_val: int = 1200,
    retriever_stride: int = 3,
    global_vocab: int = 10000,
    seed: int = 17,
) -> tuple[
    TrainPremiseRetriever,
    InFileDeclIndex,
    GraphBatchArrays,
    GraphBatchArrays,
    GraphBatchArrays,
    dict[str, list[dict]],
    dict,
]:
    """Fit train-only global retriever + causal in-file parser and pack file-disjoint dev splits."""
    root = Path(data_dir)
    train_path = assert_sealed_split_path(root / "train.jsonl.gz")
    val_path = assert_sealed_split_path(root / "val.jsonl.gz")

    retriever = TrainPremiseRetriever(max_vocab=global_vocab, max_postings_per_tok=240)
    ret_stats = retriever.fit_stream(train_path, stride=retriever_stride)
    gc.collect()

    infile_index = InFileDeclIndex(mathlib_dir=mathlib_dir)

    tr_rows, ad_rows = stream_sample_train_and_adapt(
        train_path, n_train=n_train, n_adapt=n_adapt, seed=seed
    )
    train_ds = _pack_graphs([build_single_graph(r, retriever, infile_index) for r in tr_rows])
    adapt_ds = _pack_graphs([build_single_graph(r, retriever, infile_index) for r in ad_rows])
    del tr_rows, ad_rows
    gc.collect()

    val_rows, term_by_file = stream_sample_val_and_terminal(val_path, n_val=n_val, seed=seed + 101)
    val_ds = _pack_graphs([build_single_graph(r, retriever, infile_index) for r in val_rows])
    del val_rows
    gc.collect()

    # Verify strict 3-way file disjointness
    tr_files = {m["file"] for m in train_ds.meta}
    ad_files = {m["file"] for m in adapt_ds.meta}
    va_files = {m["file"] for m in val_ds.meta}
    assert len(tr_files & ad_files) == 0, "train vs adapt file overlap!"
    assert len(tr_files & va_files) == 0, "train vs val file overlap!"
    assert len(ad_files & va_files) == 0, "adapt vs val file overlap!"

    # Also measure exact Arm-3 baseline global-only visibility (without in-file) vs Arm-3B full visibility
    val_vis_full = float(val_ds.has_vis_prem.mean())
    val_vis_no_inf = float(val_ds.has_vis_no_infile.mean())
    val_vis_inf = float(val_ds.has_vis_infile.mean())

    stats = {
        "split_policy": "development_only (train.jsonl.gz + val.jsonl.gz ONLY; all test_* splits sealed & untouched)",
        "retriever": ret_stats,
        "train_n": len(train_ds),
        "train_unique_files": len(tr_files),
        "train_hard_adapt_n": len(adapt_ds),
        "train_hard_adapt_unique_files": len(ad_files),
        "val_n": len(val_ds),
        "val_unique_files": len(va_files),
        "train_adapt_file_overlap": 0,
        "train_val_file_overlap": 0,
        "adapt_val_file_overlap": 0,
        "train_vis_prem_rate": round(float(train_ds.has_vis_prem.mean()), 4),
        "train_vis_infile_rate": round(float(train_ds.has_vis_infile.mean()), 4),
        "val_vis_prem_rate_arm3b_full": round(val_vis_full, 4),
        "val_vis_prem_rate_local_plus_global_only": round(val_vis_no_inf, 4),
        "val_vis_infile_rate": round(val_vis_inf, 4),
        "val_vis_jump_from_infile_pp": round((val_vis_full - val_vis_no_inf) * 100.0, 2),
        "val_vis_jump_vs_arm3_52p4_pp": round((val_vis_full - 0.5240) * 100.0, 2),
        "val_non_simp_prem_n": int(val_ds.is_non_simp_prem.sum()),
        "val_infile_prem_n": int(val_ds.has_vis_infile.sum()),
        "val_hard_multihop_n": int(val_ds.is_hard_multihop.sum()),
        "val_plain_auto_n": int(val_ds.is_plain_auto.sum()),
        "val_mean_edge_density": round(
            float(((val_ds.edge_types != 255) & (val_ds.edge_types != EDGE_SELF)).mean()), 4
        ),
        "val_family_counts": {
            TACTIC_FAMILIES[i]: int((val_ds.y_fam == i).sum()) for i in range(NUM_FAMILIES)
        },
    }
    return retriever, infile_index, train_ds, adapt_ds, val_ds, term_by_file, stats
