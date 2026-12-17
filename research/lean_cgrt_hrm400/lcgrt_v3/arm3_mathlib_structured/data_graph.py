"""Strict-seal Mathlib streaming loader, goal parser, train-only premise retriever, and typed graph builder.

SEAL DISCIPLINE: Only `train.jsonl.gz` and `val.jsonl.gz` may ever be opened.
Any attempt to open a `test_*` split raises PermissionError immediately.
"""
from __future__ import annotations

import collections
import gc
import gzip
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ALLOWED_SPLITS = frozenset({"train.jsonl.gz", "val.jsonl.gz"})
SKIP_KINDS = frozenset({"Lean.cdot"})

TACTIC_FAMILIES = (
    "simp_auto",     # 0: plain simp / simp_all / dsimp / tauto / aesop (no explicit args)
    "simp_args",     # 1: simp [...] / simp only [...] / simpa / simp_rw (premise-bearing)
    "rw",            # 2: rw / rwa / erw / nth_rw
    "exact_apply",   # 3: exact / refine / apply / convert / assumption
    "rfl_trivial",   # 4: rfl / trivial / decide / infer_instance
    "arith_alg",     # 5: omega / linarith / ring / norm_num / abel / positivity / gcongr
    "struct_intro",  # 6: cases / rcases / obtain / intro / rintro / constructor / ext / use
    "other",         # 7: have / let / calc / change / classical / push_neg / etc.
)
FAM_TO_ID = {name: idx for idx, name in enumerate(TACTIC_FAMILIES)}
NUM_FAMILIES = len(TACTIC_FAMILIES)
AUTO_EASY_FAMS = frozenset({FAM_TO_ID["simp_auto"], FAM_TO_ID["rfl_trivial"], FAM_TO_ID["arith_alg"]})

# Node layout: [TARGET(1), HYP(8), INST(3), GLOBAL_PREMISE(10)] = 22 nodes
MAX_HYPS = 8
MAX_INSTS = 3
MAX_CANDS = 10
N_NODES = 1 + MAX_HYPS + MAX_INSTS + MAX_CANDS  # 22
HYP_START = 1
INST_START = HYP_START + MAX_HYPS               # 9
CAND_START = INST_START + MAX_INSTS             # 12

NODE_TYPE_TARGET = 0
NODE_TYPE_HYP = 1
NODE_TYPE_INST = 2
NODE_TYPE_PREMISE = 3
NODE_TYPE_PAD = 4
NUM_NODE_TYPES = 5

# Typed edges (7 types):
# 0: self-loop (all slots, incl. pad for safe softmax)
# 1: TARGET <-> HYP (shared math/variable symbols)
# 2: HYP <-> HYP (shared symbols -> multi-hop hypothesis chains)
# 3: TARGET <-> GLOBAL_PREMISE (shared math/name symbols)
# 4: HYP/INST <-> GLOBAL_PREMISE (2-hop structural/symbol bridge)
# 5: GLOBAL_PREMISE <-> GLOBAL_PREMISE (train co-occurrence or shared rare lemma tokens)
# 6: TARGET <-> INST + fallback TARGET <-> isolated valid node
EDGE_SELF = 0
EDGE_TGT_HYP = 1
EDGE_HYP_HYP = 2
EDGE_TGT_PREM = 3
EDGE_CTX_PREM = 4
EDGE_PREM_PREM = 5
EDGE_STRUCT = 6
NUM_EDGE_TYPES = 7

HASH_DIM = 88
STRUCT_DIM = 24
FEAT_DIM = HASH_DIM + STRUCT_DIM  # 112

UNICODE_TOKENS = {
    "•": "smul", "⊔": "sup", "⊓": "inf", "≤": "le", "≥": "ge", "≠": "ne",
    "↔": "iff", "¬": "not", "∧": "and", "∨": "or", "∈": "mem", "∉": "not_mem",
    "⊆": "subset", "∪": "union", "∩": "inter", "⁻¹": "inv", "∘": "comp",
    "∑": "sum", "∏": "prod", "∫": "integral", "∀": "forall", "∃": "exists",
    "ℕ": "nat", "ℤ": "int", "ℝ": "real", "ℂ": "complex", "ℚ": "rat",
    "→": "arrow", "↦": "map", "×": "prod", "⊕": "sum", "⊗": "tensor",
    "∅": "empty", "⊤": "top", "⊥": "bot", "∞": "top", "≃": "equiv",
    "≅": "iso", "≈": "equiv", "⟶": "hom", "𝟙": "id", "≫": "comp",
    "⁻¹'": "preimage", "''": "image", "^[": "iterate",
}
ASCII_OPS = (
    (" = ", "eq"), (" < ", "lt"), (" > ", "gt"), (" + ", "add"), (" - ", "sub"),
    (" * ", "mul"), (" / ", "div"), (" ^ ", "pow"), (" 0", "zero"), (" 1", "one"),
    ("0 ", "zero"), ("1 ", "one"),
)
PROP_MARKERS = ("=", "≤", "<", "≥", ">", "≠", "↔", "→", "∧", "∨", "¬", "∈", "⊆", "∃", "∀",
                "Continuous", "Injective", "Surjective", "Bijective", "Monotone", "StrictMono",
                "Measurable", "Disjoint", "Sub", "Is", "Mem", "Ne", "Eq", "Tendsto", "Filter")
STOP_GRAPH_SYMS = frozenset({
    "type", "prop", "sort", "fun", "let", "in", "by", "forall", "arrow", "u_1", "u_2", "u_3",
    "u", "v", "w", "inst", "to", "of", "the",
})
TACTIC_KEYWORDS = frozenset({
    "simp", "simpa", "simp_all", "simp_rw", "dsimp", "only", "using", "at", "with",
    "rw", "rwa", "erw", "nth_rw", "exact", "refine", "apply", "rfl", "trivial", "decide",
    "omega", "linarith", "nlinarith", "ring", "ring_nf", "norm_num", "positivity", "abel",
    "group", "field_simp", "gcongr", "cases", "rcases", "obtain", "intro", "rintro",
    "constructor", "induction", "by_cases", "use", "have", "let", "calc", "change",
    "classical", "push_neg", "ext", "funext", "congr", "convert", "assumption",
    "infer_instance", "tauto", "aesop", "fun", "if", "then", "else", "match", "in",
    "by", "from", "show", "where", "do", "return", "this", "true", "false", "and", "or",
    "not", "forall", "exists", "Type", "Prop", "Sort", "Nat", "Int", "Set",
    "symm", "trans", "refl", "left", "right", "mp", "mpr", "inl", "inr", "fst", "snd",
    "val", "coe", "cast", "succ", "zero", "one",
})

SPLIT_RE = re.compile(r"[A-Za-z][A-Za-z0-9']*")
CAMEL_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|[0-9]+")
IDENT_RE = re.compile(r"(?<![.\w])[A-Za-z_][A-Za-z0-9_'.]*")
VAR_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_'✝]*\b")


def assert_sealed_split_path(path: str | Path) -> Path:
    """Enforce strict seal: only train.jsonl.gz and val.jsonl.gz may ever be opened."""
    p = Path(path)
    if p.name not in ALLOWED_SPLITS:
        raise PermissionError(
            f"SEAL VIOLATION: Refused to open {p.name!r}. "
            f"Arm 3 is strictly development_only and may open only {sorted(ALLOWED_SPLITS)}."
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
        return FAM_TO_ID["simp_args" if has_args else "simp_auto"]
    if head in ("simpa", "simp_rw"):
        return FAM_TO_ID["simp_args"]
    if head in ("rw", "rwa", "erw", "nth_rw"):
        return FAM_TO_ID["rw"]
    if head in ("exact", "refine", "apply", "convert", "assumption", "exact?"):
        return FAM_TO_ID["exact_apply"]
    if head in ("rfl", "trivial", "decide", "infer_instance"):
        return FAM_TO_ID["rfl_trivial"]
    if head in ("omega", "linarith", "nlinarith", "ring", "ring_nf", "norm_num",
                "positivity", "abel", "group", "field_simp", "gcongr"):
        return FAM_TO_ID["arith_alg"]
    if head in ("cases", "rcases", "obtain", "intro", "rintro", "constructor",
                "induction", "by_cases", "use", "ext", "funext"):
        return FAM_TO_ID["struct_intro"]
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
    """Symbols used to build sparse symbol-incidence edges between proof-state nodes."""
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
    """Extract cited (local_hyps, global_lemmas) from a Lean tactic string."""
    t = norm_tactic(tac)
    toks = IDENT_RE.findall(t)
    loc: list[str] = []
    glob: list[str] = []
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
                glob.append(clean)
                seen.add(clean)
    return loc, glob


def hash_tokens_vec(tokens: set[str] | list[str], dim: int = HASH_DIM) -> np.ndarray:
    """Fast signed feature hashing into R^dim (L2-normalized)."""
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


class TrainPremiseRetriever:
    """Deterministic lexical + goal-signature TF-IDF retriever fit strictly on train.jsonl.gz."""

    def __init__(self, max_vocab: int = 5000, max_postings_per_tok: int = 240):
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

    def fit_stream(self, train_path: str | Path, stride: int = 4) -> dict:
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
        self.lemma_prior = np.array([0.15 * math.log1p(lemma_cnt[l]) for l in self.lemmas], dtype=np.float32)

        raw_inv: dict[str, list[tuple[int, float]]] = collections.defaultdict(list)
        self.lemma_tokens = []
        self.lemma_sig_tokens = []
        for lid, lem in enumerate(self.lemmas):
            c = lemma_cnt[lem]
            ntoks = lemma_name_tokens(lem)
            self.lemma_tokens.append(ntoks)
            for tk in ntoks:
                idf = math.log(1.0 + n_docs / (1.0 + tok_df.get(tk, 1)))
                raw_inv[tk].append((lid, 2.3 * idf / math.sqrt(max(1, len(ntoks)))))
            sig = lemma_tok_cnt[lem].most_common(16)
            self.lemma_sig_tokens.append({tk for tk, _ in sig[:10]})
            norm_s = math.sqrt(sum((v / c) ** 2 for _, v in sig) + 1e-6)
            for tk, v in sig:
                idf = math.log(1.0 + n_docs / (1.0 + tok_df.get(tk, 1)))
                raw_inv[tk].append((lid, 1.35 * (v / c) * idf / norm_s))

        # Prune posting lists for speed and precision (WAND-style top-K per token)
        self.inv_index = {}
        for tk, postings in raw_inv.items():
            # Merge duplicates if a token is in both name and signature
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
        k: int = MAX_CANDS,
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
        if not scores:
            return [(i, self.lemmas[i], float(self.lemma_prior[i])) for i in range(min(k, len(self.lemmas)))]
        ranked = sorted(scores.items(), key=lambda kv: -(kv[1] + float(self.lemma_prior[kv[0]])))[:k]
        return [(lid, self.lemmas[lid], float(sc + self.lemma_prior[lid])) for lid, sc in ranked]


def select_local_hyps(hyps: list[tuple[str, str]], target_syms: set[str], max_hyps: int = MAX_HYPS) -> list[tuple[str, str, int]]:
    """Select up to max_hyps local hypotheses prioritizing Prop-like, target-overlapping, and recent hyps."""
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
    top.sort(key=lambda x: x[1])  # preserve declaration order
    return [(nm, rhs, idx) for _, idx, nm, rhs in top]


def shortest_hop_distances(adj_bool: np.ndarray, src: int = 0) -> np.ndarray:
    """BFS shortest path distances from `src` in unweighted undirected graph `adj_bool` [N, N]."""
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
    """Memory-compact NumPy store for structured Mathlib proof-state graphs."""
    node_feats: np.ndarray      # [M, N_NODES, FEAT_DIM] float16
    node_types: np.ndarray      # [M, N_NODES] uint8
    edge_types: np.ndarray      # [M, N_NODES, N_NODES] uint8 (255 = nonedge)
    cand_mask: np.ndarray       # [M, N_NODES] bool (True for valid HYP + GLOBAL_PREMISE slots)
    y_fam: np.ndarray           # [M] int64
    y_prem: np.ndarray          # [M, N_NODES] float32 (multi-label binary over candidate slots)
    has_vis_prem: np.ndarray    # [M] bool (at least 1 cited premise visible in candidate pool)
    is_non_simp_prem: np.ndarray  # [M] bool (y_fam != simp_auto and >=1 visible cited premise)
    is_hard_multihop: np.ndarray  # [M] bool (>=2 visible premises OR min/max positive hop dist >= 2)
    is_plain_auto: np.ndarray     # [M] bool (y_fam in AUTO_EASY_FAMS and 0 cited premises)
    cand_names: list[list[str]]   # [M][N_NODES] candidate Lean identifiers (empty for non-cand/pad)
    cand_is_local: np.ndarray     # [M, N_NODES] bool
    meta: list[dict]              # compact row metadata (file, decl, line, col, tactic, terminal)

    def __len__(self) -> int:
        return int(self.y_fam.shape[0])


def _expr_struct_flags(text: str) -> tuple[float, float, float, float, float, float, float, float, float]:
    has_eq = float("=" in text)
    has_iff = float("↔" in text)
    has_ineq = float(any(c in text for c in ("≤", "<", "≥", ">")))
    has_quant = float(("∀" in text) or ("∃" in text))
    has_arrow = float("→" in text)
    has_and_or = float(("∧" in text) or ("∨" in text))
    has_neg_ne = float(("¬" in text) or ("≠" in text))
    has_mem_sub = float(any(c in text for c in ("∈", "⊆", "∪", "∩", "Set")))
    has_arith = float(any(c in text for c in (" + ", " - ", " * ", " / ", "ℕ", "ℤ", "ℝ", " 0", " 1")))
    return (has_eq, has_iff, has_ineq, has_quant, has_arrow, has_and_or, has_neg_ne, has_mem_sub, has_arith)


def _lhs_rhs_sim(expr: str) -> float:
    for sep in (" ↔ ", " = ", " ≤ ", " < "):
        if sep in expr:
            a, b = expr.split(sep, 1)
            ta, tb = expr_tokens(a), expr_tokens(b)
            if ta or tb:
                return len(ta & tb) / max(1, len(ta | tb))
    return 0.0


def build_single_graph(row: dict, retriever: TrainPremiseRetriever) -> dict:
    """Parse one Mathlib state into node features, sparse typed adjacency, and premise/tactic labels."""
    goal_str = row["goal0"] if "goal0" in row else row["goals_before"][0]
    hyps_all, insts_all, target = parse_goal(goal_str)
    all_hyp_names = {h[0] for h in hyps_all}
    y_fam = classify_tactic(row["tactic"])
    loc_cited, glob_cited = extract_premises(row["tactic"], all_hyp_names)
    loc_set = set(loc_cited)
    glob_set = set(glob_cited)

    tgt_toks = expr_tokens(target)
    tgt_syms = graph_symbols("", target)
    sel_hyps = select_local_hyps(hyps_all, tgt_syms, MAX_HYPS)
    sel_insts = insts_all[-MAX_INSTS:]
    retrieved = retriever.retrieve(target, hyps_all, insts_all, MAX_CANDS)

    feats = np.zeros((N_NODES, FEAT_DIM), dtype=np.float32)
    ntypes = np.full(N_NODES, NODE_TYPE_PAD, dtype=np.uint8)
    edge_mat = np.full((N_NODES, N_NODES), 255, dtype=np.uint8)
    for i in range(N_NODES):
        edge_mat[i, i] = EDGE_SELF  # always keep self-loop for finite softmax

    cand_mask = np.zeros(N_NODES, dtype=bool)
    cand_is_local = np.zeros(N_NODES, dtype=bool)
    y_prem = np.zeros(N_NODES, dtype=np.float32)
    cand_names = [""] * N_NODES

    node_syms: list[set[str]] = [set() for _ in range(N_NODES)]
    valid_nodes = [0]

    # Precompute summary stats for TARGET node
    n_prop_hyps = sum(1 for nm, rhs, _ in sel_hyps if is_prop_like_hyp(nm, rhs))
    prop_frac = n_prop_hyps / max(1, len(sel_hyps))
    tgt_flags = _expr_struct_flags(target)
    tgt_lr_sim = _lhs_rhs_sim(target)
    max_ret_sc_raw = max((sc for _, _, sc in retrieved), default=0.0)

    # Slot 0: TARGET
    ntypes[0] = NODE_TYPE_TARGET
    node_syms[0] = tgt_syms
    feats[0, :HASH_DIM] = hash_tokens_vec(tgt_toks, dim=HASH_DIM)
    feats[0, HASH_DIM:] = np.array([
        1.0, 0.0, 0.0, 0.0, 0.0,
        math.log1p(len(target)) / 6.0,
        1.0, min(len(sel_insts) / MAX_INSTS, 1.0), min(len(sel_hyps) / MAX_HYPS, 1.0),
        min(max_ret_sc_raw / 15.0, 1.0), float(len(sel_hyps) == 0), 1.0, float(target.startswith(("∀", "∃"))),
        *tgt_flags,
        tgt_lr_sim, prop_frac,
    ], dtype=np.float32)

    # Inst symbols for cross-overlap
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
            1.0, 0.0, 0.0, 0.0, 0.0,
            math.log1p(len(irhs)) / 6.0,
            ov_t, 1.0, 0.0, 0.0, 0.0,
            (k + 1) / max(1, len(sel_insts)),
            0.0,
            *iflags,
            0.0, min(len(sel_insts) / MAX_INSTS, 1.0),
        ], dtype=np.float32)
        edge_mat[0, slot] = EDGE_STRUCT
        edge_mat[slot, 0] = EDGE_STRUCT

    # Local HYPs
    hyp_syms_union: set[str] = set()
    total_hyps = max(1, len(hyps_all))
    for k, (hnm, hrhs, orig_idx) in enumerate(sel_hyps):
        slot = HYP_START + k
        valid_nodes.append(slot)
        ntypes[slot] = NODE_TYPE_HYP
        cand_mask[slot] = True
        cand_is_local[slot] = True
        cand_names[slot] = hnm
        if hnm in loc_set:
            y_prem[slot] = 1.0
        htoks = expr_tokens(hrhs) | {hnm.lower()}
        hsyms = graph_symbols(hnm, hrhs)
        node_syms[slot] = hsyms
        hyp_syms_union |= hsyms
        prop_f = 1.0 if is_prop_like_hyp(hnm, hrhs) else 0.0
        ov_t_norm = len(hsyms & tgt_syms) / max(1.0, math.sqrt(max(1, len(hsyms) * len(tgt_syms))))
        ov_i_norm = len(hsyms & inst_syms_union) / max(1.0, len(hsyms))
        jacc_tgt = len(htoks & tgt_toks) / max(1, len(htoks | tgt_toks))
        name_in_tgt = 1.0 if (hnm in tgt_syms) else 0.0
        hflags = _expr_struct_flags(hrhs)
        is_decomp = float(any(c in hrhs for c in ("∧", "∨", "∃", "×")))
        feats[slot, :HASH_DIM] = hash_tokens_vec(htoks, dim=HASH_DIM)
        feats[slot, HASH_DIM:] = np.array([
            1.0, 1.0, prop_f, 1.0, 0.0,
            math.log1p(len(hrhs)) / 6.0,
            ov_t_norm, ov_i_norm, 0.0,
            0.0, 0.0,
            (orig_idx + 1) / total_hyps,
            name_in_tgt,
            *hflags,
            jacc_tgt, is_decomp,
        ], dtype=np.float32)

    # Retrieved GLOBAL_PREMISE candidates
    max_ret_sc = max(max_ret_sc_raw, 1e-4)
    cand_lids: dict[int, int] = {}
    ret_lid_set = {lid for lid, _, _ in retrieved[:MAX_CANDS]}
    for k, (lid, lname, rsc) in enumerate(retrieved[:MAX_CANDS]):
        slot = CAND_START + k
        valid_nodes.append(slot)
        ntypes[slot] = NODE_TYPE_PREMISE
        cand_mask[slot] = True
        cand_names[slot] = lname
        cand_lids[slot] = lid
        if lname in glob_set:
            y_prem[slot] = 1.0
        ptoks = retriever.lemma_tokens[lid] | retriever.lemma_sig_tokens[lid]
        psyms = {t for t in ptoks if t not in STOP_GRAPH_SYMS}
        node_syms[slot] = psyms
        ov_t_norm = len(psyms & tgt_syms) / max(1.0, math.sqrt(max(1, len(psyms) * len(tgt_syms))))
        ov_i_norm = len(psyms & inst_syms_union) / max(1.0, len(psyms))
        ov_h_norm = len(psyms & hyp_syms_union) / max(1.0, len(psyms))
        name_jacc = len(retriever.lemma_tokens[lid] & tgt_toks) / max(1, len(retriever.lemma_tokens[lid] | tgt_toks))
        has_cooc = float(bool(retriever.cooc_edges.get(lid, set()) & ret_lid_set))
        lt = retriever.lemma_tokens[lid]
        pflags = (
            float("eq" in lt), float("iff" in lt), float(bool({"le", "lt", "ge", "gt"} & lt)),
            float(bool({"forall", "exists"} & lt)), float("imp" in lt or "arrow" in lt),
            float(bool({"and", "or"} & lt)), float(bool({"not", "ne"} & lt)),
            float(bool({"mem", "subset", "union", "inter", "set"} & lt)),
            float(bool({"add", "sub", "mul", "div", "zero", "one", "nat", "int", "real"} & lt)),
        )
        feats[slot, :HASH_DIM] = hash_tokens_vec(ptoks, dim=HASH_DIM)
        feats[slot, HASH_DIM:] = np.array([
            1.0, 1.0, 0.0, 0.0, 1.0,
            math.log1p(len(lname)) / 6.0,
            ov_t_norm, ov_i_norm, ov_h_norm,
            min(rsc / max_ret_sc, 1.0),
            1.0 / (k + 1.0),
            0.0, float(bool(retriever.lemma_tokens[lid] & tgt_syms)),
            *pflags,
            name_jacc, has_cooc,
        ], dtype=np.float32)

    # Build sparse typed edges
    # 1. TARGET <-> HYP (direct symbol overlap)
    hyp_slots = [HYP_START + k for k in range(len(sel_hyps))]
    inst_slots = [INST_START + k for k in range(len(sel_insts))]
    cand_slots = [CAND_START + k for k in range(min(len(retrieved), MAX_CANDS))]

    for hs in hyp_slots:
        if node_syms[hs] & tgt_syms:
            edge_mat[0, hs] = EDGE_TGT_HYP
            edge_mat[hs, 0] = EDGE_TGT_HYP

    # 2. HYP <-> HYP (multi-hop hypothesis chain edges)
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

    # 3. TARGET <-> GLOBAL_PREMISE (direct symbol overlap with lemma name tokens!)
    # Keep direct target edge focused on lemma NAME tokens so signature-only premises bridge via INST/HYP/cooc!
    for cs in cand_slots:
        lid = cand_lids[cs]
        name_syms = {t for t in retriever.lemma_tokens[lid] if t not in STOP_GRAPH_SYMS}
        if name_syms & tgt_syms:
            edge_mat[0, cs] = EDGE_TGT_PREM
            edge_mat[cs, 0] = EDGE_TGT_PREM

    # 4. HYP/INST <-> GLOBAL_PREMISE (2-hop structural bridge)
    for cs in cand_slots:
        ps = node_syms[cs]
        for hs in hyp_slots:
            if ps & node_syms[hs]:
                edge_mat[hs, cs] = EDGE_CTX_PREM
                edge_mat[cs, hs] = EDGE_CTX_PREM
        for ins in inst_slots:
            if ps & node_syms[ins]:
                edge_mat[ins, cs] = EDGE_CTX_PREM
                edge_mat[cs, ins] = EDGE_CTX_PREM

    # 5. GLOBAL_PREMISE <-> GLOBAL_PREMISE (train co-occurrence or shared non-trivial name token)
    for i_idx, c1 in enumerate(cand_slots):
        l1 = cand_lids[c1]
        nt1 = retriever.lemma_tokens[l1] - STOP_GRAPH_SYMS
        co1 = retriever.cooc_edges.get(l1, ())
        for c2 in cand_slots[i_idx + 1:]:
            l2 = cand_lids[c2]
            if (l2 in co1) or (nt1 & (retriever.lemma_tokens[l2] - STOP_GRAPH_SYMS)):
                edge_mat[c1, c2] = EDGE_PREM_PREM
                edge_mat[c2, c1] = EDGE_PREM_PREM

    # Compute shortest hop distance from TARGET BEFORE fallback edges so multi-hop subset is genuine!
    sym_adj = (edge_mat != 255) & (edge_mat != EDGE_SELF)
    hop_dist = shortest_hop_distances(sym_adj, src=0)

    # Fallback: connect any still-isolated valid node to TARGET via EDGE_STRUCT so nothing is stranded
    for v in valid_nodes:
        if v == 0:
            continue
        if not np.any(sym_adj[v]):
            edge_mat[0, v] = EDGE_STRUCT
            edge_mat[v, 0] = EDGE_STRUCT

    pos_slots = np.flatnonzero(y_prem > 0.5)
    n_vis_pos = int(len(pos_slots))
    has_vis_prem = n_vis_pos >= 1
    max_pos_hop = int(hop_dist[pos_slots].max()) if n_vis_pos > 0 else 0
    is_non_simp_prem = (y_fam != FAM_TO_ID["simp_auto"]) and has_vis_prem
    is_hard_multihop = has_vis_prem and ((n_vis_pos >= 2) or (max_pos_hop >= 2))
    is_plain_auto = (y_fam in AUTO_EASY_FAMS) and (len(loc_set) + len(glob_set) == 0)

    return {
        "node_feats": feats.astype(np.float16),
        "node_types": ntypes,
        "edge_types": edge_mat,
        "cand_mask": cand_mask,
        "cand_is_local": cand_is_local,
        "y_fam": y_fam,
        "y_prem": y_prem,
        "has_vis_prem": has_vis_prem,
        "is_non_simp_prem": is_non_simp_prem,
        "is_hard_multihop": is_hard_multihop,
        "is_plain_auto": is_plain_auto,
        "cand_names": cand_names,
        "meta": {
            "file": row["file"],
            "decl": row.get("decl", ""),
            "line": int(row.get("line", 0)),
            "col": int(row.get("col", 0)),
            "tactic": row["tactic"],
            "terminal": bool(row.get("terminal", False)),
            "n_cited_total": len(loc_set) + len(glob_set),
            "n_vis_pos": n_vis_pos,
            "max_pos_hop": max_pos_hop,
        },
    }


def _pack_graphs(items: list[dict]) -> GraphBatchArrays:
    return GraphBatchArrays(
        node_feats=np.stack([x["node_feats"] for x in items], axis=0),
        node_types=np.stack([x["node_types"] for x in items], axis=0),
        edge_types=np.stack([x["edge_types"] for x in items], axis=0),
        cand_mask=np.stack([x["cand_mask"] for x in items], axis=0),
        y_fam=np.array([x["y_fam"] for x in items], dtype=np.int64),
        y_prem=np.stack([x["y_prem"] for x in items], axis=0),
        has_vis_prem=np.array([x["has_vis_prem"] for x in items], dtype=bool),
        is_non_simp_prem=np.array([x["is_non_simp_prem"] for x in items], dtype=bool),
        is_hard_multihop=np.array([x["is_hard_multihop"] for x in items], dtype=bool),
        is_plain_auto=np.array([x["is_plain_auto"] for x in items], dtype=bool),
        cand_names=[x["cand_names"] for x in items],
        cand_is_local=np.stack([x["cand_is_local"] for x in items], axis=0),
        meta=[x["meta"] for x in items],
    )


def _slim_row(r: dict) -> dict:
    """Keep only minimal fields to keep RAM strictly bounded."""
    return {
        "file": r["file"],
        "decl": r.get("decl", ""),
        "line": int(r.get("line", 0)),
        "col": int(r.get("col", 0)),
        "tactic": r["tactic"],
        "terminal": bool(r.get("terminal", False)),
        "goal0": r["goals_before"][0],
    }


def stream_sample_rows(
    split_path: str | Path,
    max_rows: int,
    seed: int = 17,
    must_include_files: set[str] | None = None,
    terminal_only_for_files: bool = False,
) -> list[dict]:
    """Deterministically sample up to `max_rows` usable certified rows across ALL files in a split."""
    p = assert_sealed_split_path(split_path)
    import heapq

    heap: list[tuple[str, int, dict]] = []
    forced: list[dict] = []
    seen_forced: set[tuple[str, int, int]] = set()
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            r = json.loads(line)
            if not usable_row(r):
                continue
            pos_key = (r["file"], int(r.get("line", 0)), int(r.get("col", 0)))
            if must_include_files and r["file"] in must_include_files:
                if (not terminal_only_for_files) or r.get("terminal"):
                    if pos_key not in seen_forced:
                        seen_forced.add(pos_key)
                        forced.append(_slim_row(r))
                        continue
            key_str = hashlib.sha1(f"{seed}:{r.get('state_id', idx)}".encode()).hexdigest()
            inv_key = "".join(f"{15 - int(c, 16):x}" for c in key_str[:12])
            if len(heap) < max_rows:
                heapq.heappush(heap, (inv_key, idx, _slim_row(r)))
            elif inv_key > heap[0][0]:
                heapq.heapreplace(heap, (inv_key, idx, _slim_row(r)))
    sampled = [r for _, _, r in sorted(heap, key=lambda t: t[1])]
    if forced:
        budget = max(0, max_rows - len(forced))
        return forced + sampled[:budget]
    return sampled


def load_dev_datasets(
    data_dir: str | Path,
    n_train: int = 8000,
    n_val: int = 1000,
    retriever_stride: int = 6,
    seed: int = 17,
    live_val_files: set[str] | None = None,
) -> tuple[TrainPremiseRetriever, GraphBatchArrays, GraphBatchArrays, list[dict], dict]:
    """Fit train-only retriever and build bounded CPU-safe GraphBatchArrays for train and file-disjoint val."""
    root = Path(data_dir)
    train_path = assert_sealed_split_path(root / "train.jsonl.gz")
    val_path = assert_sealed_split_path(root / "val.jsonl.gz")

    retriever = TrainPremiseRetriever(max_vocab=4500, max_postings_per_tok=200)
    ret_stats = retriever.fit_stream(train_path, stride=retriever_stride)
    gc.collect()

    train_rows = stream_sample_rows(train_path, max_rows=n_train, seed=seed)
    train_graphs = _pack_graphs([build_single_graph(r, retriever) for r in train_rows])
    del train_rows
    gc.collect()

    val_rows = stream_sample_rows(val_path, max_rows=n_val, seed=seed + 101)
    val_graphs = _pack_graphs([build_single_graph(r, retriever) for r in val_rows])
    del val_rows
    gc.collect()

    # Also collect clean terminal states for the compact live Lean 4.19.0 certification slice from val
    live_rows: list[dict] = []
    if live_val_files:
        seen_pos: set[tuple[str, int, int]] = set()
        with gzip.open(val_path, "rt", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["file"] in live_val_files and r.get("terminal") and usable_row(r):
                    pk = (r["file"], int(r["line"]), int(r["col"]))
                    if pk not in seen_pos:
                        seen_pos.add(pk)
                        live_rows.append(_slim_row(r))

    # Verify strict file disjointness between train and val
    train_files = {m["file"] for m in train_graphs.meta}
    val_files = {m["file"] for m in val_graphs.meta}
    overlap = train_files & val_files
    assert len(overlap) == 0, f"File overlap detected between train and val: {overlap}"

    stats = {
        "split_policy": "development_only (train.jsonl.gz + val.jsonl.gz ONLY; all test_* splits sealed & untouched)",
        "retriever": ret_stats,
        "train_n": len(train_graphs),
        "train_unique_files": len(train_files),
        "val_n": len(val_graphs),
        "val_unique_files": len(val_files),
        "train_val_file_overlap": len(overlap),
        "train_vis_prem_rate": round(float(train_graphs.has_vis_prem.mean()), 4),
        "val_vis_prem_rate": round(float(val_graphs.has_vis_prem.mean()), 4),
        "val_non_simp_prem_n": int(val_graphs.is_non_simp_prem.sum()),
        "val_hard_multihop_n": int(val_graphs.is_hard_multihop.sum()),
        "val_plain_auto_n": int(val_graphs.is_plain_auto.sum()),
        "val_mean_edge_density": round(
            float(((val_graphs.edge_types != 255) & (val_graphs.edge_types != EDGE_SELF)).mean()), 4
        ),
        "live_val_candidates_n": len(live_rows),
    }
    return retriever, train_graphs, val_graphs, live_rows, stats
