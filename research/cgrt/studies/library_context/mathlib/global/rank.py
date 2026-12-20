"""Fit full-catalog likelihoods by grouping indistinguishable candidate graphs."""
from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import random
import sqlite3
import sys
from time import perf_counter_ns

from index import ARMS, METHODS, digest_order, encode, ordered, read, vector
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rankers import SEED, collate, features, new_model
import torch


def pattern(arity, mask, arm):
    # One candidate per graph. Identity and module names never reach a tensor.
    facts = [(i, True) for i in range(arity + 1)]
    required = [(i, bool(mask & (1 << i))) for i in range(arity + 1)]
    q = dict(goal="application", facts=facts)
    packet = dict(top=dict(head=q["goal"], key=0), obligations=required)
    return features(q, [packet], arm)


def listwise(logits, log_counts, goal):
    # Each multiplicity contributes that many terms to the full softmax.
    return (torch.logsumexp(log_counts + logits, dim=1) - logits[goal]).mean()


def train_rows(db, training):
    result = []
    for idx, in db.execute("SELECT id FROM sites WHERE split='train' ORDER BY id"):
        arity, names, masks = vector(db, idx)
        y = names.index(training[idx])
        result.append((arity, Counter(masks), masks[y]))
    return result


def fit(arm, rows, root):
    torch.manual_seed(SEED)
    model = new_model(arm)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    groups = {}
    for arity, counts, goal in rows:
        groups.setdefault(arity, []).append((counts, goal))
    batches = []
    for arity, group in sorted(groups.items()):
        keys = sorted(set().union(*(c.keys() for c, _ in group)))
        inputs = collate([pattern(arity, k, arm) for k in keys])
        log_counts = torch.tensor([[c[k] for k in keys] for c, _ in group], dtype=torch.float).log()
        goals = torch.tensor([keys.index(y) for _, y in group])
        batches.append((inputs, log_counts, goals))
    losses = []
    for _ in range(16):
        total = 0
        for i in torch.randperm(len(batches)).tolist():
            inputs, counts, goals = batches[i]
            opt.zero_grad()
            loss = listwise(model(inputs)[:, 0], counts, goals)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * len(goals)
        losses.append(total/len(rows))
    path = root/f"{arm}.pt"
    torch.save(model.state_dict(), path)
    reloaded = new_model(arm)
    reloaded.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return reloaded.eval(), losses


@torch.no_grad()
def compile_scores(model, arm):
    """Tabulate all possible patterns before reading any development features."""
    before = perf_counter_ns()
    tables = {}
    for n in range(1, 9):
        scores = []
        for i in range(0, 2**(n+1), 64):
            batch = collate([pattern(n, k, arm) for k in range(i, min(i+64, 2**(n+1)))])
            scores.extend(model(batch)[:, 0].tolist())
        if not all(map(math.isfinite, scores)):
            raise ValueError("invalid score")
        # Suppress near-ties from floating point permutation noise.
        tables[n] = [round(v, 4) for v in scores]
    return tables, perf_counter_ns()-before


def freeze(db, tables, dest):
    rng = random.Random(SEED)
    with dest.open("w", encoding="utf8", newline="\n") as out:
        for idx, in db.execute("SELECT id FROM sites WHERE split='dev' ORDER BY id"):
            arity, names, masks = vector(db, idx)
            item = dict(idx=idx, size=len(names), digests={}, ranking_ns={}, sham={}, tie_change={})
            for arm in METHODS:
                scores = tables[arm][arity]
                start = perf_counter_ns()
                order = ordered(names, masks, scores)
                item["ranking_ns"][arm] = perf_counter_ns()-start
                rev = ordered(names, masks, scores, reverse=True)
                if rev != order:
                    raise RuntimeError("enumeration changed order")
                item["sham"][arm] = names[rev[0]]
                item["digests"][arm] = digest_order(names, order)
                ties = [k for k in order if scores[masks[k]] == scores[masks[order[0]]]]
                item["tie_change"][arm] = rng.choice(ties) != order[0]
            out.write(encode(item)+"\n")


def plan(db, root, tables):
    """Only after freezing full orders, bound the verification work by a known proof."""
    sites = list(read(root/"sites.jsonl"))
    if len({s["label"] for s in sites}) != len(sites):
        raise ValueError("repeated witness")
    required, ranks = set(), []
    with (root/"plan.jsonl").open("w", encoding="utf8", newline="\n") as f:
        for r in read(root/"frozen.jsonl"):
            idx = r["idx"]
            s = sites[idx]
            arity, names, masks = vector(db, idx)
            module = dict(db.execute("SELECT name,module FROM cards WHERE u=? AND arity=?",
                                     (s["universes"], arity)))
            witness = names.index(s["label"])
            orders = []
            for arm in METHODS:
                order = ordered(names, masks, tables[arm][arity])
                if digest_order(names, order) != r["digests"][arm]:
                    raise ValueError("order changed before verification")
                prefix = [names[k] for k in order[:order.index(witness)+1]]
                required.update(module[k] for k in prefix)
                orders.append(prefix)
            ranks.append([len(o) for o in orders])
            f.write(encode(dict(caller=s["caller"], source=s["source"], position=s["position"],
                                orders=orders))+"\n")
    (root/"required.txt").write_text("\n".join(sorted(required))+"\n", encoding="utf8")
    print("prefix modules", len(required), "witness checks", list(map(sum, zip(*ranks))),
          "max", list(map(max, zip(*ranks))))


def train(root):
    torch.set_num_threads(1)
    db = sqlite3.connect((root/"global.sqlite").resolve().as_uri()+"?mode=ro", uri=True)
    db.execute("PRAGMA cache_size=-100000")
    train_ids = {i for i, in db.execute("SELECT id FROM sites WHERE split='train'")}
    labels = {i: s["label"] for i, s in enumerate(read(root/"sites.jsonl")) if i in train_ids}
    rows = train_rows(db, labels)
    tables = {"symbolic": {n: [k.bit_count() for k in range(2**(n+1))] for n in range(1, 9)}}
    timings, losses = {}, {}
    for arm in ARMS:
        model, losses[arm] = fit(arm, rows, root)
        tables[arm], timings[arm] = compile_scores(model, arm)
        print(arm, losses[arm][0], losses[arm][-1], flush=True)
    (root/"scores.json").write_text(encode(tables)+"\n", encoding="utf8")
    (root/"fit.json").write_text(encode(dict(losses=losses, compile_ns=timings,
                                             torch=torch.__version__))+"\n", encoding="utf8")
    freeze(db, tables, root/"frozen.jsonl")
    plan(db, root, tables)
    db.close()


if __name__ == "__main__":
    train(Path(sys.argv[1]))
