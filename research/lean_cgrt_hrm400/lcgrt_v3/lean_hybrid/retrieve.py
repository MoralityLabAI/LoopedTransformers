"""Sparse type matching and leave-one-module-out votes from real training proofs."""

import json
import math
import re
from collections import Counter
from functools import lru_cache

import numpy as np
from scipy import sparse

from lcgrt_v3.lean_guidance.library import admitted
from lcgrt_v3.lean_mesh.context import SealGuard
from lcgrt_v3.lean_mesh.train import sha

SPLIT = re.compile(r"_+|(?<=[a-z])(?=[A-Z])")
TOKEN = re.compile(r"[a-zA-Z][a-zA-Z_0-9']*(?:\.[a-zA-Z][a-zA-Z_0-9']*)*|[=↔≠∀∃∈∉⊆≤≥<>⊥⊤⨅⨆∩∪∑∏≃≅→*+^/∧∨↥↑⇑⁻]")
STOP = {
    "theorem",
    "lemma",
    "private",
    "where",
    "fun",
    "let",
    "this",
    "inst",
    "have",
    "show",
    "false",
    "true",
    "using",
    "def",
    "type",
    "sort",
    "prop",
    "root",
    "noncomputable",
    "with",
    "only",
    "for",
    "forall",
    "exists",
    "class",
    "abbrev",
    "instance",
}
WIDTH = 96
DIM = 26


@lru_cache(maxsize=32768)
def terms(s):
    result = set()
    for ident in TOKEN.findall(s):
        if len(ident) == 1:
            if not ident.isascii() or not ident.isalpha():
                result.add(ident)
            continue
        bits = ident.split(".")
        if len(bits) >= 2:
            result.add(".".join(bits[-2:]).lower())
        for name in bits:
            if len(name) < 2 or name.startswith("inst") or name.lower() in STOP:
                continue
            result.add(name.lower())
            result.update(s.lower() for s in SPLIT.split(name) if len(s) >= 2 and s.lower() not in STOP)
    return frozenset(result)


def header(name, text):
    # Strip the declaration's own name. At inference this may be just a displayed goal.
    text = re.sub(r"^.*?\b(?:theorem|lemma)\s+\S+\s*", "", text, count=1)
    return terms(text), terms(name.split(".")[-1])


def rows(path):
    guard = SealGuard()
    seen = set()
    with path.open(encoding="utf8") as f:
        for line in f:
            name, (source, signature) = json.loads(line)
            if not admitted(name, source):
                continue
            guard.assert_allowed_task(name, source.replace(".", "/") + ".lean", "dev_train")
            if name in seen or not isinstance(signature, str) or not signature.strip():
                raise ValueError("Invalid type index")
            seen.add(name)
            yield name, source, " ".join(signature.split())


def normalized(a):
    norm = np.sqrt(a.multiply(a).sum(axis=1)).A1
    return sparse.diags(1 / np.maximum(norm, 1e-7)) @ a


class Space:
    def __init__(self):
        self.ids = {}

    def encode(self, docs):
        data = []
        idx = []
        offsets = [0]
        for parts in docs:
            doc = Counter()
            for tokens, weight in parts:
                for w in tokens:
                    doc[w] += weight
            for w in sorted(doc):
                idx.append(self.ids.setdefault(w, len(self.ids)))
                data.append(doc[w])
            offsets.append(len(data))
        return sparse.csr_matrix(
            (np.asarray(data, dtype=np.float32), idx, offsets), shape=(len(offsets) - 1, len(self.ids))
        )

    def fit(self, matrix):
        matrix.resize((matrix.shape[0], len(self.ids)))
        df = np.bincount(matrix.indices, minlength=len(self.ids))
        self.idf = np.log1p((1 + matrix.shape[0]) / (1 + df)).clip(0.1, 8).astype(np.float32)

    def vectors(self, matrix):
        matrix.resize((matrix.shape[0], len(self.ids)))
        return normalized(matrix.multiply(self.idf).tocsr()).T.tocsr()

    def query(self, items):
        weights = Counter()
        for sources, w in items:
            for term in sources:
                if term in self.ids:
                    weights[self.ids[term]] += w
        ind = sorted(weights)
        vec = np.asarray([weights[j] * self.idf[j] for j in ind], dtype=np.float32)
        vec /= max(float(np.linalg.norm(vec)), 1e-7)
        return sparse.csr_matrix((vec, ind, [0, len(ind)]), shape=(1, len(self.ids)))


def top(a, k):
    ix = np.flatnonzero(a > 0)
    if len(ix) > k:
        minimum = np.partition(a[ix], -k)[-k]
        ix = ix[a[ix] >= minimum]
    return ix[np.argsort(-a[ix], kind="stable")[:k]]


def training(panel):
    plan = json.loads((panel / "split.json").read_bytes())
    if sha(panel / "training.json") != plan["training_sha"]:
        raise ValueError("Training data changed")
    records = json.loads((panel / "training.json").read_bytes())
    forbidden = set(plan["query_modules"] + plan["excluded_prior_modules"])
    if len({r["key"] for r in records}) != len(records) or any(r["module"] in forbidden for r in records):
        raise ValueError("Duplicate or overlapping data")
    return [r for r in records if r["references"]]


def prior_features(slot, value, maxscore):
    return [float(value), float(value / max(maxscore, 1e-7)), 1 / (slot + 1) if slot is not None else 0.0]


class Index:
    def __init__(self, path, records):
        self.names, self.sources, self.types = zip(*rows(path))
        self.lookup = {v: i for i, v in enumerate(self.names)}
        self.space = Space()
        types = self.space.encode(
            ((terms(sig), 1.0), (terms(n), 0.36)) for n, sig in zip(self.names, self.types)
        )
        names = self.space.encode(((terms(n), 1.0),) for n in self.names)
        self.train = records
        self.modules = np.array([r["module"] for r in records], dtype=object)
        self.labels = [[self.lookup[n] for n in t["references"] if n in self.lookup] for t in records]

        def samples():
            for r in records:
                body, title = header(r["name"], r["header"])
                yield ((body, 1.0), (title, 0.7))

        memory = self.space.encode(samples())
        self.space.fit(types)
        self.math = self.space.vectors(types)
        self.symbols = self.space.vectors(names)
        self.memory = self.space.vectors(memory)
        self.link = sparse.csr_matrix(
            (
                np.ones(sum(map(len, self.labels)), dtype=np.float32),
                [j for ll in self.labels for j in ll],
                np.cumsum([0] + list(map(len, self.labels))),
            ),
            shape=(len(records), len(self.names)),
        )

    def scores(self, title, goal, variables=(), exclude=None):
        goal_terms, title_terms = header(title, goal)
        ctx = terms(" ".join(t for _, t in variables))
        q = self.space.query(((goal_terms, 1.0), (title_terms, 0.7), (ctx - goal_terms, 0.33)))
        typ = (q @ self.math).toarray()[0]
        lexical = (q @ self.symbols).toarray()[0]
        sims = (q @ self.memory).toarray()[0]
        allowed = np.ones(len(sims), dtype=np.bool_) if exclude is None else self.modules != exclude
        sims[~allowed] = 0
        near = top(sims, 48)
        value = np.zeros_like(sims)
        value[near] = sims[near] ** 3
        vote = np.asarray(value @ self.link).ravel()
        freq = np.asarray(allowed.astype(np.float32) @ self.link).ravel()
        density = np.log1p(freq) / 5
        semantic = typ + 0.32 * lexical
        # Use the mass of similar statements to calibrate a vote. Rare remote examples get little weight.
        prior = vote / (0.18 + value.sum())
        combined = semantic + 0.55 * np.sqrt(prior) + 0.19 * density
        return (lexical, typ, prior, density, combined), (goal_terms, title_terms, ctx)

    def candidates(self, title, goal, variables=(), exclude=None):
        channels, query = self.scores(title, goal, variables, exclude)
        lexical, typ, prior, density, combined = channels
        seeds = [top(s, k) for s, k in zip((combined, prior, typ, lexical), (48, 20, 16, 12))]
        ids = list(dict.fromkeys(int(i) for group in seeds for i in group))
        ranks = [{int(x): j for j, x in enumerate(group)} for group in seeds]
        values = [combined, prior, typ, lexical]
        maxima = [float(v.max()) for v in values]
        feat = np.zeros((len(ids), DIM), dtype=np.float32)
        for j, i in enumerate(ids):
            name = self.names[i]
            t = self.types[i]
            row = []
            for v, mx, r in zip(values, maxima, ranks):
                row += prior_features(r.get(i), v[i], mx)
            row += [float(density[i]), math.log1p(len(t)) / 7, len(name) / 100, name.count(".") / 5]
            whole, suffix, statement = terms(name), terms(name.split(".")[-1]), terms(t)
            for group in query:
                for terms_ in (whole, suffix, statement):
                    row.append(len(terms_ & group) / max(1, len(terms_ | group)))
            row.append(float(bool(suffix) and suffix == query[1]))
            feat[j] = row
        return ids, feat
