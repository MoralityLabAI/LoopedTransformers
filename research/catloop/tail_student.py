"""Bounded learned alias-search qualification of CATLOOP-TG-01.

Only train graphs supply exact distance labels. The search algorithms never
call a distance oracle; the verifier scores their final JSON actions.
"""

from __future__ import annotations

import argparse
import heapq
import itertools
import json
from collections import deque
from pathlib import Path

import numpy as np

from . import tail_gym as gym

BUDGETS = (128, 512, 2048)
POLICIES = ("fifo", "local_flow", "learned_value")
PER_FAMILY = 64
ALPHA = 1.0


def pair(a, b):
    return (a, b) if a <= b else (b, a)


def tasks(split):
    return [t for t in gym.make_tasks(split, PER_FAMILY * len(gym.FAMILIES))
            if t["family"] == "alias_witness"]


def context(p):
    """Two-hop bit-flow features, using only table probes on basis states.

    This is a grammar-aware feature extractor, not an assertion of an
    exact affine model for arbitrary transition tables.
    """
    n, ops, obs = p["width"], p["transitions"], p["observation"]
    visible = np.array([obs[1 << i] ^ obs[0] for i in range(n)], dtype=np.float64)
    matrix = np.zeros((n, n), dtype=np.float64)
    for op in ops:
        base = op[0]
        for i in range(n):
            delta = op[1 << i] ^ base
            for j in range(n):
                matrix[i, j] += (delta >> j) & 1
    matrix /= len(ops)
    direct = matrix @ visible
    second = matrix @ direct
    return direct, second, (n + 1) * len(ops), n + 1


def features(p, states, ctx):
    a, b = states
    n = p["width"]
    indices = [i for i in range(n) if ((a ^ b) >> i) & 1]
    direct, second, _, _ = ctx
    d, s = direct[indices], second[indices]
    return np.array([
        1.0,
        len(indices) / n,
        float(p["observation"][a] != p["observation"][b]),
        float(d.max()) if len(d) else 0.0,
        float(d.mean()) if len(d) else 0.0,
        float(s.max()) if len(s) else 0.0,
        float(s.mean()) if len(s) else 0.0,
        float(np.count_nonzero(d)) / n,
        float(np.count_nonzero(s)) / n,
    ])


def reverse_distances(p):
    """Independent reverse BFS on the finite unordered product graph."""
    states = list(itertools.combinations(range(len(p["observation"])), 2))
    reverse = {x: [] for x in states}
    for a, b in states:
        for op in p["transitions"]:
            q = pair(op[a], op[b])
            if q[0] != q[1]:
                reverse[q].append((a, b))
    result = {x: 0 for x in states if p["observation"][x[0]] != p["observation"][x[1]]}
    queue = deque(result)
    while queue:
        q = queue.popleft()
        for pred in reverse[q]:
            if pred not in result:
                result[pred] = result[q] + 1
                queue.append(pred)
    return result


def fit(train):
    rows, targets, roots = [], [], []
    basis_reads = pair_label_checks = reachable = 0
    for task in train:
        if task["split"] != "train" or task["family"] != "alias_witness":
            raise ValueError("nontrain or wrong family")
        if not gym.verify(task, gym.oracle(task))["passed"]:
            raise ValueError("train root oracle rejected")
        p = task["problem"]
        distances = gym.pair_distances(p)
        if distances != reverse_distances(p):
            raise ValueError("distance label disagreement")
        ctx = context(p)
        basis_reads += ctx[2]
        n = p["width"]
        for q in itertools.combinations(range(len(p["observation"])), 2):
            rows.append(features(p, q, ctx))
            # Predict a normalized distance with an explicit unreachable sentinel.
            targets.append(distances.get(q, n + 1) / (n + 1))
            pair_label_checks += 1
            reachable += int(q in distances)
        roots.append(task["root_id"])
    x, y = np.asarray(rows), np.asarray(targets)
    if len(roots) != len(set(roots)):
        raise ValueError("duplicate train root")
    penalty = np.eye(x.shape[1]) * ALPHA
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(x.T @ x + penalty, x.T @ y)
    return coefficients, {
        "roots": roots, "label_rows": len(y), "reachable_labels": reachable,
        "verified_pair_labels": pair_label_checks, "basis_table_reads": basis_reads,
        "parameters": len(coefficients), "alpha": ALPHA,
        "train_mse": float(np.mean((x @ coefficients - y)**2)),
        "coefficients": coefficients.tolist(),
    }


def search(p, policy, budget, coefficients):
    """BFS, with optional within-depth ranking; budget counts table reads.

    A null witness is returned only after exhaustive reachable-pair search
    (or immediate equality). An exhausted budget produces an abstention.
    """
    if policy not in POLICIES or type(budget) is not int or budget < 0:
        raise ValueError("search policy/budget")
    a, b = pair(*p["pair"])
    obs, ops = p["observation"], p["transitions"]
    reads = obs_reads = expansions = rank_calls = 0
    basis_reads = 0

    def finish(status, word=None):
        return {
            "status": status, "proposal": {"word": word} if status != "budget" else None,
            "transition_table_reads": reads, "basis_table_reads": basis_reads,
            "observation_reads": obs_reads, "expansions": expansions, "rank_calls": rank_calls,
        }

    if a == b:
        return finish("equivalent")
    obs_reads += 2
    if obs[a] != obs[b]:
        return finish("witness", [])
    ctx = None
    if policy != "fifo":
        required = (p["width"] + 1) * len(ops)
        if required > budget:
            return finish("budget")
        ctx = context(p)
        basis_reads = ctx[2]
        reads += ctx[2]
        obs_reads += ctx[3]

    def rank(q):
        nonlocal rank_calls, obs_reads
        if ctx is None:
            return 0.0
        rank_calls += 1
        obs_reads += 2
        f = features(p, q, ctx)
        if policy == "local_flow":
            return -float(f[3] + 0.5 * f[5])
        return float(f @ coefficients)

    serial = 0
    frontier = [(0, rank((a, b)), serial, (a, b), [])]
    seen = {(a, b)}
    while frontier:
        depth, _, _, (a, b), word = heapq.heappop(frontier)
        expansions += 1
        for o, op in enumerate(ops):
            if reads + 2 > budget:
                return finish("budget")
            reads += 2
            q = pair(op[a], op[b])
            if q[0] == q[1] or q in seen:
                continue
            seen.add(q)
            next_word = [*word, o]
            obs_reads += 2
            if obs[q[0]] != obs[q[1]]:
                return finish("witness", next_word)
            serial += 1
            heapq.heappush(frontier, (depth + 1, rank(q), serial, q, next_word))
    return finish("equivalent")


def score(task, result):
    proposed = result["proposal"]
    passed = proposed is not None and gym.verify(task, proposed)["passed"]
    if proposed is not None and not passed:
        raise ValueError("completed search failed exact verifier")
    return {**result, "root_id": task["root_id"], "split": task["split"], "passed": passed}


def summarize(rows):
    n = len(rows)
    return {
        "roots": n, "verified": sum(r["passed"] for r in rows),
        "witnesses": sum(r["status"] == "witness" for r in rows),
        "equivalent": sum(r["status"] == "equivalent" for r in rows),
        "abstentions": sum(r["status"] == "budget" for r in rows),
        "mean_transition_reads": sum(r["transition_table_reads"] for r in rows) / n,
        "mean_basis_reads": sum(r["basis_table_reads"] for r in rows) / n,
        "mean_observation_reads": sum(r["observation_reads"] for r in rows) / n,
        "mean_expansions": sum(r["expansions"] for r in rows) / n,
        "mean_rank_calls": sum(r["rank_calls"] for r in rows) / n,
    }


def run():
    partitions = {s: tasks(s) for s in gym.WIDTH}
    root_sets = {s: {t["root_id"] for t in a} for s, a in partitions.items()}
    if any(len(a) != PER_FAMILY for a in root_sets.values()):
        raise ValueError("alias root count")
    if len(set.union(*root_sets.values())) != PER_FAMILY * 3:
        raise ValueError("root collision")
    weights, training = fit(partitions["train"])
    results, summaries, exact = [], [], []
    for split in ("dev", "test"):
        for t in partitions[split]:
            p = t["problem"]
            n = len(p["observation"])
            ceiling = n * (n - 1) * len(p["transitions"])
            r = score(t, search(p, "fifo", ceiling, weights))
            if not r["passed"]:
                raise ValueError("unbounded reference failed")
            exact.append(r)
        for budget in BUDGETS:
            for policy in POLICIES:
                group = [score(t, search(t["problem"], policy, budget, weights))
                         for t in partitions[split]]
                if any(r["transition_table_reads"] > budget for r in group):
                    raise ValueError("budget exceeded")
                summaries.append({"split": split, "policy": policy, "budget": budget, **summarize(group)})
                results.extend({"policy": policy, "budget": budget, **r} for r in group)
    return {
        "schema": "catloop.tail.alias_student.v1",
        "verifier_source_sha256": gym.source_sha256(),
        "training": training,
        "summaries": summaries, "results": results,
        "exact_reference": exact,
        "train_only": True, "training_ready": False, "model_calls": 0,
        "evidence_class": "public_synthetic_development_fixture",
        "scope": "Nine-coefficient ridge value model over exact train-only pair distances. "
                 "One alias family; grammar-aware features; no language-model fit. "
                 "Finite readout, no inference or timing claim; derived pair labels correlated within root.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    receipt = run()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n",
                                          encoding="utf-8")
    print(json.dumps({k: v for k, v in receipt.items() if k not in {"results", "exact_reference"}},
                     sort_keys=True))


if __name__ == "__main__":
    main()
