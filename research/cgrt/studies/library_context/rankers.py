"""Two trainable proposals. Inputs contain the admitted graph only."""
from __future__ import annotations

import sys

import torch
from torch import nn

from library import HERE, encode, leaves

sys.path.insert(0, str(HERE.parents[2] / "lean_cgrt_hrm400"))
from lcgrt import encode as gym
from lcgrt.model import ModelConfig, ProofNet

SEED = 4921
CFG = ModelConfig(width=32, heads=4, fast_steps=4, slow_every=2, slots=2, mlp_ratio=2)


def premises_of(p):
    """The Nat grammar uses three leaves. Mathlib emits one slot per binder plus the result."""
    return p["obligations"] if "obligations" in p else leaves(p)


def lattice(q, p):
    """Meet the outstanding obligations with evidence at successive depths."""
    terms = premises_of(p)
    open_set = frozenset(range(len(terms)))
    trace = []
    for depth, visible in enumerate(((0,), range(1, len(terms)))):
        supported = {i for i in visible if terms[i] in q["facts"]}
        open_set = open_set.difference(supported)
        trace.append([[float(i in open_set), float(i in visible), float(depth)]
                      for i in range(len(terms))])
    return trace


class LatticeRanker(nn.Module):
    """A tied transformer over the finite lattice trace. No learned hard pruning."""
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(3, 16)
        self.block = nn.TransformerEncoderLayer(16, 2, 32, dropout=0.0, batch_first=True)
        self.out = nn.Linear(16, 1)

    def forward(self, batch):
        trace = batch["trace"].flatten(0, 1)
        if "lengths" in batch:
            # Group by arity so that padding never participates in attention or pooling.
            lengths = batch["lengths"].flatten()
            values = trace.new_zeros(len(trace))
            for length in lengths.unique().tolist():
                if length:
                    keep = lengths == length
                    values[keep] = self.score(trace[keep, :, :length])
            return values.view_as(batch["lengths"])
        return self.score(trace).reshape(batch["trace"].shape[:2])

    def score(self, trace):
        x = self.block(self.input(trace[:, 0]))
        x = self.block(x + self.input(trace[:, 1]))
        return self.out(x.mean(dim=1)).squeeze(-1)


class GraphRanker(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = ProofNet(CFG)

    def forward(self, batch):
        return self.net(batch)[-1]["logits"].gather(1, batch["choices"])


def features(q, packets, arm):
    if arm == "ldt":
        return dict(trace=torch.tensor([lattice(q, p) for p in packets]))
    if arm not in ("cgrt", "scaffold"):
        raise ValueError(arm)
    # Canonical gym graph with proposition strings as opaque atom keys.
    facts = [("f" + str(i), encode(e)) for i, e in enumerate(q["facts"])]
    rules, choices, allowed = [], [], {}
    for p in packets:
        for role in (("top",) if arm == "scaffold" else ("top", "bridge")):
            c = p[role]
            name = "r" + str(c["key"])
            premises = premises_of(p) if arm == "scaffold" else [c["left"], c["right"]]
            pre = list(map(encode, premises))
            rules.append((name, pre, encode(c["head"])))
            if role == "top":
                choices.append(name)
                allowed["apply " + name] = pre
    goal = encode(q["goal"])
    atoms = sorted({goal} | {e for _, e in facts} |
                   {e for _, pre, head in rules for e in pre + [head]})
    g = gym.build_graph(dict(root=goal, context=dict(atoms=atoms, facts=facts, rules=rules)))
    x, main = gym.state_features(g, [goal], set(), allowed, set())
    indices = torch.tensor([g.hyp_index[name] for name in choices])
    legal = torch.zeros(g.n_tok, dtype=torch.bool)
    legal[indices] = True
    etype = torch.eye(g.n_tok, dtype=torch.long)
    i, j, kind = torch.tensor(g.edges, dtype=torch.long).T
    etype[i, j] = kind
    return dict(x=torch.from_numpy(x), main=torch.tensor(main), legal=legal, choices=indices,
                ttype=torch.tensor(g.tok_type, dtype=torch.long), etype=etype,
                tok_mask=torch.ones(g.n_tok, dtype=torch.bool))


def collate(rows):
    """Pad with self-edges only. Candidate padding never participates in loss."""
    if "trace" in rows[0]:
        lengths = [r["trace"].shape[2] for r in rows]
        if min(lengths) != max(lengths):
            n = max(len(r["trace"]) for r in rows)
            batch = torch.zeros(len(rows), n, 2, max(lengths), 3)
            sizes = torch.zeros(len(rows), n, dtype=torch.long)
            for i, (row, length) in enumerate(zip(rows, lengths)):
                k = len(row["trace"])
                batch[i, :k, :, :length] = row["trace"]
                sizes[i, :k] = length
            return dict(trace=batch, lengths=sizes)
        return {"trace": nn.utils.rnn.pad_sequence([r["trace"] for r in rows], batch_first=True)}
    n = max(len(r["ttype"]) for r in rows)
    batch = {"main": torch.stack([r["main"] for r in rows]),
             "etype": torch.eye(n, dtype=torch.long).repeat(len(rows), 1, 1)}
    for i, row in enumerate(rows):
        size = len(row["ttype"])
        batch["etype"][i, :size, :size] = row["etype"]
    for key in ("x", "ttype", "legal", "choices", "tok_mask"):
        batch[key] = nn.utils.rnn.pad_sequence([r[key] for r in rows], batch_first=True)
    return batch


def new_model(arm):
    return {"ldt": LatticeRanker, "cgrt": GraphRanker, "scaffold": GraphRanker}[arm]()


def fit(arm, training):
    torch.manual_seed(SEED)
    model = new_model(arm)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    encoded = [(features(q, ps, arm), torch.tensor(y, dtype=torch.float))
               for q, ps, y in training if ps]
    if not encoded or not any(t.any() for _, t in encoded):
        raise ValueError("training needs positive examples")
    losses = []
    for _ in range(16):
        order = torch.randperm(len(encoded)).tolist()
        total, count = 0.0, 0
        for start in range(0, len(order), 24):
            inputs, targets = zip(*(encoded[i] for i in order[start:start+24]))
            y = nn.utils.rnn.pad_sequence(targets, batch_first=True, padding_value=-1)
            mask = y >= 0
            logits = model(collate(inputs))
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits[mask], y[mask], pos_weight=torch.tensor(4.0))
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite loss")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * int(mask.sum())
            count += int(mask.sum())
        losses.append(total / count)
    return model.eval(), losses


@torch.no_grad()
def predict(model, arm, q, packets):
    if not packets:
        return None, []
    logits = model(collate([features(q, packets, arm)]))[0]
    if not torch.isfinite(logits).all():
        raise ValueError("non-finite scores")
    ranking = sorted([(p["top"]["key"], float(logit))
                      for p, logit in zip(packets, logits, strict=True)],
                     key=lambda x: (-x[1], x[0]))
    return ranking[0][0] if ranking[0][1] >= 0 else None, ranking
