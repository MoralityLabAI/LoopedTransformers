"""CATLOOP tail gym: finite goal relevance, quotients, invariants and budgets.

Every task is deterministic and replayable from public split/index custody.
Proposals are bounded JSON data. No model-generated code is executed.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
from collections import Counter, deque
from pathlib import Path

FAMILIES = (
    "goal_budget", "alias_witness", "observable_quotient",
    "rounded_invariant", "depth_boundary", "horizon_budget",
)
WIDTH = {"train": 4, "dev": 5, "test": 6}
MAX_INDEX = 12000
MAX_PER_FAMILY = 128
SCHEMA = "catloop.trajectory.v1"


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(x):
    return hashlib.sha256(canonical(x).encode()).hexdigest()


def source_sha256():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def parity(x):
    return x.bit_count() % 2


def goal_problem(r, n):
    b, c, d = r.sample([1 << i for i in range(1, n)], 3)
    masks = [b, c, b ^ c, d, b ^ d]
    r.shuffle(masks)
    return {"width": n, "visible": 1, "masks": masks,
            "costs": [r.randint(1, 7) for _ in masks],
            "goals": [b, c, b ^ c, c ^ d], "weights": [r.randint(1, 9) for _ in range(4)],
            "budget": r.randint(2, 12)}


def system_problem(r, n, family):
    order = list(range(n))
    r.shuffle(order)
    reach = r.randint(2, n)
    swaps = [(order[i], order[i + 1]) for i in range(reach - 1)]
    size = 1 << n
    ops = []
    for a, b in swaps:
        ops.append([s ^ (((((s >> a) ^ (s >> b)) & 1) << a) |
                         ((((s >> a) ^ (s >> b)) & 1) << b)) for s in range(size)])
    for a in order:
        ops.append([s ^ (1 << a) for s in range(size)])
        if r.randrange(2):
            ops.append([s & ~(1 << a) for s in range(size)])
    r.shuffle(ops)
    p = {"width": n, "observation": [(s >> order[0]) & 1 for s in range(size)],
         "transitions": ops}
    if family == "alias_witness":
        s = r.randrange(size)
        # Includes invisible disconnected differences and already-visible differences.
        delta = 1 << r.choice(order)
        if r.randrange(3) == 0:
            delta ^= 1 << r.choice(order)
        p["pair"] = [s, s ^ delta]
    return p


def endpoint_problem(r, n, family):
    m = 4 * (32 * n + r.randrange(24))
    q = []
    # Keep, flip, reset zero, reset one. Perturb endpoints to include valid
    # instances and failures at different depths and margins.
    ideal = [[0, m], [m, 0], [0, 0], [m, m]]
    severity = r.choice([m // 40, m // 12, m // 3, m // 2])
    for pair in ideal:
        q.append([max(0, min(m, x + r.randint(-severity, severity))) for x in pair])
    if r.randrange(5) == 0:
        j, k = r.randrange(4), r.randrange(2)
        q[j][k] = r.randrange(m + 1)
    p = {"width": n, "scale": m, "endpoints": q,
         "destinations": [[0, 1], [1, 0], [0, 0], [1, 1]]}
    if family == "rounded_invariant":
        p["restore"] = bool(r.randrange(2))
    else:
        p["cap"] = 2 * n + r.randrange(5)
    return p


def horizon_problem(r, n):
    options = []
    for _ in range(n + 2):
        options.append({"lower": r.randint(-20, 100), "retention": r.randint(0, 25),
                        "forward": r.randint(1, 20), "reverse": r.randint(1, 20),
                        "calibration": r.randint(0, 20)})
    return {"width": n, "options": options, "budget": r.randint(15, 75),
            "retention_cap": r.randint(4, 20), "price": r.randint(1, 3)}


INSTRUCTIONS = {
    "goal_budget": (
        "States 0..2^width-1 are uniform. A mask observes parity(state & mask). "
        "Select any subset of signal indices under budget; current visible mask is free. "
        "For each goal, Bayes-optimal accuracy uses majority goal bit per observed signature. "
        "Maximize the sum of weighted correct STATE COUNTS, then minimize cost, then lexicographic index list. "
        "Return {selected: sorted index list, weighted_correct: integer, cost: integer}."
    ),
    "alias_witness": (
        "Transitions[o][s] gives next state; observation[s] is its visible bit. "
        "Return {word: list of operator indices} of minimum length that distinguishes the pair's observations, "
        "including empty word if already distinct; {word: null} if no finite word distinguishes them. "
        "Any shortest word is accepted."
    ),
    "observable_quotient": (
        "Compute the coarsest partition of all states refining observation and closed under every transition. "
        "Return {partition: list of nonempty sorted state lists, ordered lexicographically}."
    ),
    "rounded_invariant": (
        "Integer states range 0..scale. Regions I0=[0,scale/4], I1=[3*scale/4,scale]. "
        "For op endpoints a,b update p to round((a*(scale-p)+b*p)/scale), ties upward. "
        "If restore, then round((3*p*p*scale-2*p*p*p)/scale^2), ties upward. "
        "For each op then bit 0,1 give exact image minimum and maximum over source region. "
        "Return {images: [[lo,hi],...], failed_cell: null or [op,bit] for first image outside destination}."
    ),
    "depth_boundary": (
        "Start probability zero, oracle bit zero. At each op apply the exact rational affine map "
        "p'=(a*(1-p)+b*p)/scale, oracle bit follows destinations[op][bit]. "
        "Prediction is 1 iff p>=1/2. Find greatest contiguous universally correct depth through cap. "
        "Return {safe_through: integer, word: null if at cap, else any failing word at safe_through+1}."
    ),
    "horizon_budget": (
        "Each forecast option has conservative lower gain, retention bound and work counts. "
        "Cost=forward+2*reverse+calibration; feasible if cost<=budget and retention<=retention_cap. "
        "Utility=lower-price*cost. Abstain with utility=cost=0 if no strictly positive utility. "
        "Otherwise maximize utility then minimize cost then smallest index. "
        "Return {selected: index or null, utility: integer, cost: integer}."
    ),
}


def make_task(split, index):
    if split not in WIDTH or type(index) is not int or not 0 <= index < MAX_INDEX:
        raise ValueError("split/index bound")
    family = FAMILIES[index % len(FAMILIES)]
    n = WIDTH[split]
    r = random.Random(int(digest(["tail-v1", split, index])[:16], 16))
    if family == "goal_budget":
        problem = goal_problem(r, n)
    elif family in ("alias_witness", "observable_quotient"):
        problem = system_problem(r, n, family)
    elif family in ("rounded_invariant", "depth_boundary"):
        problem = endpoint_problem(r, n, family)
    else:
        problem = horizon_problem(r, n)
    root = digest({"family": family, "problem": problem})
    task = {"schema": "catloop.tail.task.v1", "split": split, "index": index, "family": family,
            "root_id": "catloop-tail:" + root, "problem": problem,
            "instruction": INSTRUCTIONS[family],
            "evidence_class": "public_synthetic_development_fixture"}
    task["task_sha256"] = digest(task)
    return task


def make_tasks(split, count):
    if type(count) is not int or not 1 <= count <= MAX_PER_FAMILY * len(FAMILIES):
        raise ValueError("count bound")
    quota = {f: count // len(FAMILIES) + int(i < count % len(FAMILIES))
             for i, f in enumerate(FAMILIES)}
    tasks, seen, taken = [], set(), Counter()
    for index in range(MAX_INDEX):
        task = make_task(split, index)
        f, root = task["family"], task["root_id"]
        if taken[f] >= quota[f] or root in seen:
            continue
        tasks.append(task)
        seen.add(root)
        taken[f] += 1
        if len(tasks) == count:
            return tasks
    raise ValueError("unique task generation exhausted")


def subsets(n):
    for k in range(n + 1):
        yield from itertools.combinations(range(n), k)


def span_score(p, selected):
    span = {0}
    for mask in [p["visible"], *[p["masks"][i] for i in selected]]:
        span |= {x ^ mask for x in span}
    size = 1 << p["width"]
    return sum(w * (size if g in span else size // 2)
               for g, w in zip(p["goals"], p["weights"], strict=True))


def enumerated_score(p, selected):
    groups = {}
    for s in range(1 << p["width"]):
        key = tuple(parity(s & m) for m in [p["visible"], *[p["masks"][i] for i in selected]])
        groups.setdefault(key, []).append(s)
    score = 0
    for goal, weight in zip(p["goals"], p["weights"], strict=True):
        for group in groups.values():
            ones = sum(parity(s & goal) for s in group)
            score += weight * max(ones, len(group) - ones)
    return score


def choose_goal(p, scorer):
    best = None
    for selected in subsets(len(p["masks"])):
        cost = sum(p["costs"][i] for i in selected)
        if cost > p["budget"]:
            continue
        value = scorer(p, selected)
        key = (-value, cost, selected)
        if best is None or key < best:
            best = key
    value, cost, selected = best
    return {"selected": list(selected), "weighted_correct": -value, "cost": cost}


def shortest_word(p):
    a, b = p["pair"]
    obs, ops = p["observation"], p["transitions"]
    queue, seen = deque([(a, b, [])]), {(a, b)}
    while queue:
        a, b, word = queue.popleft()
        if obs[a] != obs[b]:
            return word
        for o, op in enumerate(ops):
            pair = (op[a], op[b])
            if pair not in seen:
                seen.add(pair)
                queue.append((*pair, [*word, o]))
    return None


def pair_distances(p):
    obs, ops = p["observation"], p["transitions"]
    pairs = list(itertools.combinations(range(len(obs)), 2))
    distance = {pair: 0 for pair in pairs if obs[pair[0]] != obs[pair[1]]}
    depth = 0
    while True:
        new = {}
        for a, b in pairs:
            if (a, b) in distance:
                continue
            for op in ops:
                next_pair = tuple(sorted((op[a], op[b])))
                if next_pair in distance:
                    new[a, b] = depth + 1
                    break
        if not new:
            return distance
        distance.update(new)
        depth += 1


def partition(p):
    colors = p["observation"].copy()
    while True:
        table, new = {}, []
        for s in range(len(colors)):
            key = (colors[s], *(colors[op[s]] for op in p["transitions"]))
            new.append(table.setdefault(key, len(table)))
        if len(set(new)) == len(set(colors)):
            groups = {}
            for s, color in enumerate(new):
                groups.setdefault(color, []).append(s)
            return sorted(groups.values())
        colors = new


def partition_by_pairs(p):
    distinct = pair_distances(p)
    remaining = set(range(len(p["observation"])))
    groups = []
    while remaining:
        a = min(remaining)
        group = [b for b in sorted(remaining) if tuple(sorted((a, b))) not in distinct]
        groups.append(group)
        remaining.difference_update(group)
    return groups


def rounded_step(p, op, x):
    m = p["scale"]
    a, b = p["endpoints"][op]
    y = (2 * (a * (m - x) + b * x) + m) // (2 * m)
    if p["restore"]:
        y = (2 * (3 * y * y * m - 2 * y**3) + m * m) // (2 * m * m)
    return y


def invariant(p, exhaustive):
    m = p["scale"]
    regions = [(0, m // 4), (3 * m // 4, m)]
    images, failed = [], None
    for o, dest in enumerate(p["destinations"]):
        for bit, (lo, hi) in enumerate(regions):
            values = [rounded_step(p, o, x) for x in (range(lo, hi + 1) if exhaustive else (lo, hi))]
            image = [min(values), max(values)]
            images.append(image)
            l, h = regions[dest[bit]]
            if failed is None and (image[0] < l or image[1] > h):
                failed = [o, bit]
    return {"images": images, "failed_cell": failed}


def depth_witness(p):
    m, denominator = p["scale"], 1
    states = {0: [(0, []), (0, [])]}
    for depth in range(1, p["cap"] + 1):
        next_states = {0: [], 1: []}
        for bit, extrema in states.items():
            for o, (a, b) in enumerate(p["endpoints"]):
                for x, word in extrema:
                    next_states[p["destinations"][o][bit]].append(
                        (a * denominator + (b - a) * x, [*word, o]))
        denominator *= m
        states = {b: [min(rows), max(rows)] for b, rows in next_states.items() if rows}
        if 0 in states and 2 * states[0][1][0] >= denominator:
            return {"safe_through": depth - 1, "word": states[0][1][1]}
        if 1 in states and 2 * states[1][0][0] < denominator:
            return {"safe_through": depth - 1, "word": states[1][0][1]}
    return {"safe_through": p["cap"], "word": None}


def depth_bound(p):
    # Independent interval propagation without witnesses. Integers are exact.
    m, denominator, states = p["scale"], 1, {0: (0, 0)}
    for depth in range(1, p["cap"] + 1):
        pools = {0: [], 1: []}
        for bit, (lo, hi) in states.items():
            for o, (a, b) in enumerate(p["endpoints"]):
                pools[p["destinations"][o][bit]].extend(
                    [a * denominator + (b - a) * lo, a * denominator + (b - a) * hi])
        states = {bit: (min(v), max(v)) for bit, v in pools.items() if v}
        denominator *= m
        if ((0 in states and 2 * states[0][1] >= denominator) or
                (1 in states and 2 * states[1][0] < denominator)):
            return depth - 1
    return p["cap"]


def replay_depth(p, word):
    num, den, bit = 0, 1, 0
    for o in word:
        a, b = p["endpoints"][o]
        num, den = a * den + (b - a) * num, den * p["scale"]
        bit = p["destinations"][o][bit]
    return int(2 * num >= den) != bit


def horizon(p):
    candidates = [(0, 0, -1)]
    for i, x in enumerate(p["options"]):
        cost = x["forward"] + 2 * x["reverse"] + x["calibration"]
        value = x["lower"] - p["price"] * cost
        if cost <= p["budget"] and x["retention"] <= p["retention_cap"] and value > 0:
            candidates.append((-value, cost, i))
    value, cost, i = min(candidates)
    return {"selected": None if i == -1 else i, "utility": -value, "cost": cost}


def oracle(task):
    p, family = task["problem"], task["family"]
    if family == "goal_budget":
        return choose_goal(p, span_score)
    if family == "alias_witness":
        return {"word": shortest_word(p)}
    if family == "observable_quotient":
        return {"partition": partition(p)}
    if family == "rounded_invariant":
        return invariant(p, False)
    if family == "depth_boundary":
        return depth_witness(p)
    return horizon(p)


def valid_word(word, n, max_length):
    return (isinstance(word, list) and len(word) <= max_length and
            all(type(x) is int and 0 <= x < n for x in word))


def verify(task, proposal):
    failure = {"passed": False, "evidence_class": "rejected", "reward": 0.0}
    try:
        if len(canonical(task).encode()) > 65536 or len(canonical(proposal).encode()) > 8192:
            raise ValueError("payload bound")
        if canonical(task) != canonical(make_task(task["split"], task["index"])):
            raise ValueError("fixture custody/hash mismatch")
        if not isinstance(proposal, dict):
            raise TypeError("proposal must be object")
        p, family = task["problem"], task["family"]
        if family == "goal_budget":
            good = canonical(proposal) == canonical(choose_goal(p, enumerated_score))
        elif family == "alias_witness":
            if set(proposal) != {"word"}:
                raise ValueError("word schema")
            word = proposal["word"]
            a, b = p["pair"]
            distance = pair_distances(p).get(tuple(sorted((a, b))))
            good = word is None if distance is None else False
            if distance is not None and valid_word(word, len(p["transitions"]), distance):
                for o in word:
                    a, b = p["transitions"][o][a], p["transitions"][o][b]
                good = len(word) == distance and p["observation"][a] != p["observation"][b]
        elif family == "observable_quotient":
            good = canonical(proposal) == canonical({"partition": partition_by_pairs(p)})
        elif family == "rounded_invariant":
            good = canonical(proposal) == canonical(invariant(p, True))
        elif family == "depth_boundary":
            if set(proposal) != {"safe_through", "word"}:
                raise ValueError("depth schema")
            depth, word = proposal["safe_through"], proposal["word"]
            good = type(depth) is int and depth == depth_bound(p)
            if good and depth == p["cap"]:
                good = word is None
            elif good:
                good = (valid_word(word, len(p["endpoints"]), depth + 1) and
                        len(word) == depth + 1 and replay_depth(p, word))
        else:
            # Recompute feasibility and reject any strictly better/tie-preferred option.
            if set(proposal) != {"selected", "utility", "cost"}:
                raise ValueError("horizon schema")
            selected = proposal["selected"]
            good = type(proposal["utility"]) is int and type(proposal["cost"]) is int
            key = (0, 0, -1)
            for i, x in enumerate(p["options"]):
                cost = sum([x["forward"], x["reverse"], x["reverse"], x["calibration"]])
                net = x["lower"] - cost * p["price"]
                if cost <= p["budget"] and x["retention"] <= p["retention_cap"] and net > 0:
                    if (-net, cost, i) < key:
                        key = (-net, cost, i)
            expected = None if key[2] < 0 else key[2]
            good = good and canonical(selected) == canonical(expected)
            good = good and proposal["utility"] == -key[0] and proposal["cost"] == key[1]
        if not good:
            raise ValueError("exact verifier rejected")
        return {"passed": True, "reason": "exact_finite_replay", "evidence_class": "exact_finite_instance",
                "reward": 1.0, "family": family}
    except (ValueError, TypeError, KeyError, IndexError, RecursionError, OverflowError) as exc:
        return {**failure, "reason": str(exc)[:200]}


def near_miss(task, answer):
    bad = json.loads(canonical(answer))
    f = task["family"]
    if f == "goal_budget":
        bad["weighted_correct"] += 1
    elif f == "alias_witness":
        bad["word"] = [] if bad["word"] is None else [0, *bad["word"]]
    elif f == "observable_quotient":
        bad["partition"][0].append(bad["partition"][0][0])
    elif f == "rounded_invariant":
        bad["images"][0][0] += 1
    elif f == "depth_boundary":
        bad["safe_through"] += 1
    else:
        bad["utility"] += 1
    return bad


def make_record(task, proposal, *, origin, attempt=0):
    record = {"schema": SCHEMA, "episode_id": f"{task['root_id']}:{attempt}",
              "root_id": task["root_id"], "split": task["split"], "family": task["family"],
              "origin": origin, "task": task, "proposal": proposal, "verification": verify(task, proposal),
              "verifier_source_sha256": source_sha256(), "training_ready": False}
    record["record_sha256"] = digest(record)
    return record


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(canonical(row) + "\n")


def fixture(per_family):
    records, roots = [], set()
    for split in WIDTH:
        for task in make_tasks(split, per_family * len(FAMILIES)):
            root = task["root_id"]
            if root in roots:
                raise ValueError("split collision")
            roots.add(root)
            gold = oracle(task)
            for attempt, (proposal, origin) in enumerate(
                [(gold, "structural_oracle"), (near_miss(task, gold), "negative_control"),
                 ({"kind": "unsupported", "claimed_passed": True}, "negative_control")]
            ):
                record = make_record(task, proposal, origin=origin, attempt=attempt)
                if record["verification"]["passed"] != (attempt == 0):
                    raise ValueError("gold/control disagreement")
                records.append(record)
    return records


def read_rows(path, limit):
    if path.stat().st_size > 100 * 1024**2:
        raise ValueError("file byte bound")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) > limit or any(not isinstance(x, dict) for x in rows):
        raise ValueError("row bound/schema")
    return rows


def score_responses(tasks, responses):
    if len(tasks) > MAX_PER_FAMILY * len(FAMILIES):
        raise ValueError("task bound")
    mapping = {}
    for task in tasks:
        if canonical(task) != canonical(make_task(task["split"], task["index"])):
            raise ValueError("task custody")
        root = task["root_id"]
        if root in mapping:
            raise ValueError("duplicate staged root")
        mapping[root] = task
    records, seen = [], set()
    for row in responses:
        root, attempt = row["root_id"], row.get("attempt", 0)
        if root not in mapping or type(attempt) is not int or attempt not in (0, 1) or (root, attempt) in seen:
            raise ValueError("response custody")
        seen.add((root, attempt))
        # Imported replies do not self-attest a teacher identity.
        records.append(make_record(mapping[root], row["proposal"], origin="external_unattested", attempt=attempt))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("fixture")
    p.add_argument("--per-family", type=int, default=64)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("stage")
    p.add_argument("--split", choices=tuple(WIDTH), default="train")
    p.add_argument("--count", type=int, default=24)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("score")
    p.add_argument("--tasks", type=Path, required=True)
    p.add_argument("--responses", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "stage":
        tasks = make_tasks(args.split, args.count)
        args.out.mkdir(parents=True, exist_ok=False)
        write_jsonl(args.out / "tasks.jsonl", tasks)
        summary = {"tasks": len(tasks), "split": args.split, "model_calls": 0,
                   "verifier_source_sha256": source_sha256(), "training_ready": False}
    else:
        if args.command == "fixture":
            if not 1 <= args.per_family <= MAX_PER_FAMILY:
                raise ValueError("per-family bound")
            records = fixture(args.per_family)
        else:
            tasks = read_rows(args.tasks, MAX_PER_FAMILY * len(FAMILIES))
            records = score_responses(tasks, read_rows(args.responses, 2 * len(tasks)))
        args.out.mkdir(parents=True, exist_ok=False)
        write_jsonl(args.out / "trajectories.jsonl", records)
        accepted = [r for r in records if r["verification"]["passed"]]
        summary = {"schema": "catloop.tail.receipt.v1", "records": len(records), "accepted": len(accepted),
                   "rejected": len(records) - len(accepted),
                   "fixture_roots": len({r["root_id"] for r in records}),
                   "counts_by_split": dict(Counter(r["split"] for r in accepted)),
                   "counts_by_family": dict(Counter(r["family"] for r in accepted)),
                   "verifier_source_sha256": source_sha256(), "training_ready": False,
                   "model_calls": 0, "evidence_class": "public_synthetic_development_fixture"}
    (args.out / "summary.json").write_text(canonical(summary) + "\n", encoding="utf-8")
    print(canonical(summary))


if __name__ == "__main__":
    main()
