"""Replay all schedules and prepare independent Lean checks for every distinct successful route."""

import json
import sys
from collections import Counter
from pathlib import Path

from .emit import HEAD, TAIL, checked, dump, save, theorem
from .fit import Models
from .graph import oracle
from .search import Search
from .trial import interpret, prompts, protocol, read, targets

METHODS = {
    "first": ("first", True, "alternate"),
    "area": ("weak", True, "alternate"),
    "linear": ("linear", True, "alternate"),
    "single": ("single", True, "alternate"),
    "double": ("double", True, "alternate"),
    "raw": ("double", False, "alternate"),
    "forward": ("double", True, "forward"),
    "backward": ("double", True, "backward"),
    "narrow": ("double", True, "narrow"),
    "planner": ("double", True, None),
}


def same(a, b):
    return json.loads(json.dumps(a)) == b


def emit(root):
    panel = targets(root)
    models = Models(root)
    controller = read(root, "controller.jsonl")
    p = protocol(root)
    if len(panel) != 48 or len(set(panel)) != len(panel):
        raise ValueError("Incomplete or duplicate cases")
    rows = []
    scripts = []
    for i, (t, r) in enumerate(zip(panel, controller, strict=True)):
        if r["i"] != i or r["protocol"] != p:
            raise ValueError("Protocol mismatch")
        runs = {}
        ids = {}

        def store(path, ids=ids, t=t):
            if path is None:
                return None
            if path not in ids:
                ids[path] = len(scripts)
                scripts.append(theorem(t, path, len(scripts)))
            return ids[path]

        for name, (kind, prune, mode) in METHODS.items():
            s = Search(t, models, kind, prune).initial()
            if not mode:
                if not same(prompts(t, s.context()), r["prompt"]):
                    raise ValueError("Planner context changed")
                mode = interpret(r["raw"]) or "alternate"
            result = s.finish(mode, t.dst + 2)
            path = result["path"]
            if name == "planner":
                expected = {
                    "solved": path is not None,
                    "path": path,
                    "expanded": len(result["steps"]),
                    "lean": HEAD + theorem(t, path, 0) + TAIL if path is not None else None,
                }
                if not same(expected, r["reply"]):
                    raise ValueError("Controller result changed")
            result["certificate"] = store(path)
            result["tight"] = path is not None and len(result["steps"]) <= t.dst
            runs[name] = result
        full = oracle(t)
        if full is None or len(full) != t.dst:
            raise ValueError("Uncertified task")
        rows.append({"case": i, "depth": t.dst, "runs": runs, "reference": store(full)})
    save(root / "paths.jsonl", dump(rows))
    save(root / "Found.lean", HEAD + "\n".join(scripts) + TAIL)
    print(len(rows), "tasks", len(scripts), "distinct proofs to check")


def summarize(root):
    rows = read(root, "paths.jsonl")
    numbers = {r["reference"] for r in rows}
    numbers.update(a["certificate"] for r in rows for a in r["runs"].values() if a["solved"])
    if numbers != set(range(len(numbers))):
        raise ValueError("Incomplete proof coverage")
    checked(root, "Found", len(numbers))
    records = read(root, "controller.jsonl")
    results = {}
    for name in METHODS:
        runs = [r["runs"][name] for r in rows]
        results[name] = {
            "tight": sum(r["tight"] for r in runs),
            "extra": sum(r["solved"] for r in runs),
            "expanded": sum(len(r["steps"]) for r in runs),
            "branches": sum(s["raw"] for r in runs for s in r["steps"]),
            "retained": sum(len(s["kept"]) for r in runs for s in r["steps"]),
            "tight_by_depth": [
                sum(r["runs"][name]["tight"] for r in rows if r["depth"] == d) for d in (5, 7)
            ],
        }
    pairs = [
        {
            "case_id": str(r["case"]),
            "root_id": "nested-operators",
            "candidate_correct": int(r["runs"]["double"]["tight"]),
            "control_correct": int(r["runs"]["area"]["tight"]),
        }
        for r in rows
    ]

    def delta(a, b, k="tight"):
        return [sum(r["runs"][x][k] and not r["runs"][y][k] for r in rows) for x, y in ((a, b), (b, a))]

    info = {
        "protocol": protocol(root),
        "methods": results,
        "certificates": len(numbers),
        "double_vs_area": delta("double", "area"),
        "double_vs_single": delta("double", "single"),
        "planner_vs_alternate": delta("planner", "double"),
        "planner_vs_alternate_extra": delta("planner", "double", "solved"),
        "directions": dict(Counter(interpret(r["raw"]) or "invalid" for r in records)),
        "tokens": {k: sum(r["usage"][k] for r in records) for k in ("prompt_tokens", "completion_tokens")},
        "seconds": {k: round(sum(r[k] for r in records), 4) for k in ("generate_s", "context_s", "proof_s")},
    }
    save(root / "report.json", json.dumps(info, indent=2) + "\n")
    save(root / "paired.jsonl", dump(pairs))
    print(json.dumps(info))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    emit(root)
    if (root / "Found.txt").exists():
        summarize(root)
