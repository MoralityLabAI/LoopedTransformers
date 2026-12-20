"""Replay checked local traces and build the Lean proof using loop choices and order duality."""

import json
import sys
from collections import Counter
from pathlib import Path

from .batch import dual
from .director import prompt, stalls
from .emit import HERE, certificate, route, save, term
from .graph import LAWS, bfs, table, targets, valid
from .service import METHODS, check
from .sharp import append


def read(root):
    rows = [json.loads(s) for s in (root / "routes.jsonl").read_text().splitlines()]
    goals = targets()
    if [(r["start"], r["goal"]) for r in rows] != list(goals):
        raise ValueError("Wrong routes")
    for r in rows:
        u, v = r["start"], r["goal"]
        if r["views"] != goals[u, v]:
            raise ValueError("Wrong view")
        check(u, v, {**r, "plans": {k: r["plans"][k] for k in METHODS}})
        for mode, p in r["plans"].items():
            if mode in ("bfs", "bfs8"):
                if (p["path"], p["nodes"]) != bfs(u, v, 8 if mode == "bfs8" else None):
                    raise ValueError("Changed baseline")
            elif mode not in METHODS or p["nodes"] != len(p["path"]) - 1:
                raise ValueError("Unexpected worker or node count")
            if p["ok"] != valid(u, v, p["path"]):
                raise ValueError("Wrong solution status")
    return rows


def audit_director(root, rows):
    cases = stalls(rows)
    logs = [json.loads(line) for line in (root / "director.jsonl").read_text().splitlines()]
    fixed = {k: 0 for k in (*METHODS, "bfs8", "director", "dual", "unique")}
    for r, t in zip(cases, logs, strict=True):
        u, v = r["start"], r["goal"]
        if (
            (t["start"], t["goal"]) != (u, v)
            or t["messages"] != prompt(u, v, r["plans"]["loop"]["path"])
            or t["ok"] != valid(u, v, t["content"].split())
        ):
            raise ValueError("Invalid escalation trace")
        cheap = [k for k in (*METHODS, "bfs8") if r["plans"][k]["ok"]]
        for k in cheap:
            fixed[k] += 1
        fixed["director"] += int(t["ok"])
        fixed["unique"] += int(t["ok"] and not cheap)
        other = next(x for x in rows if (x["start"], x["goal"]) == (v.swapcase(), u.swapcase()))
        fixed["dual"] += int(other["plans"]["loop"]["ok"])
    return {
        "count": len(logs),
        "repairs": fixed,
        "tokens": sum(t["usage"]["total_tokens"] for t in logs),
        "startup": logs[0]["startup"] if logs else 0,
        "seconds": sum(t["seconds"] for t in logs),
        "keep": fixed["unique"] > 0
        and fixed["director"] >= 2 + max(fixed[k] for k in ("edit", "linear", "bfs8")),
    }


def compile_routes(rows):
    index = {(r["start"], r["goal"]): r["plans"] for r in rows}
    routes = {}
    kinds = {}
    for (u, v), p in index.items():
        q = index[v.swapcase(), u.swapcase()]["loop"]
        if p["loop"]["ok"]:
            path, source = p["loop"]["path"], "loop"
        elif q["ok"]:
            path, source = dual(q["path"]), "dual"
        else:
            path, source = p["bfs"]["path"], "bfs"
        if not valid(u, v, path):
            raise ValueError("Invalid replay")
        routes[u, v] = path
        kinds[u, v] = source
    return routes, kinds


def compress(u, v, routes):
    """Reuse a local lemma with a suffix. Join at most two such paths."""
    if len(u) < len(v):
        return dual(compress(v.swapcase(), u.swapcase(), routes))
    expected, steps = table()[1][u[0], u[1:]]
    if expected != v:
        raise ValueError("Not an oriented transition")
    path = [u]
    for pre, r, tail in steps:
        if pre or path[-1] != r + tail:
            raise ValueError("Unexpected reduction")
        path.extend(w + tail for w in routes[r, LAWS[r]][1:])
    return path


def stats(rows):
    result = {}
    for view in ("laws", "table"):
        data = [r for r in rows if view in r["views"]]
        result[view] = {"count": len(data), "rpc": sum(r["rpc"] for r in data)}
        for mode in (*METHODS, "bfs8", "bfs"):
            paths = [r["plans"][mode] for r in data]
            result[view][mode] = {k: sum(p[k] for p in paths) for k in ("ok", "nodes", "seconds")}
            # Greedy traces count edges. Reaching a dead end before the cap costs one last expansion.
            dead_ends = sum(not p["ok"] and p["nodes"] < 8 for p in paths) if mode in METHODS else 0
            result[view][mode]["expansions"] = result[view][mode]["nodes"] + dead_ends
    return result


def solve(root):
    rows = read(root)
    result = stats(rows)
    if (root / "director.jsonl").exists():
        result["escalation"] = audit_director(root, rows)
    routes, kinds = compile_routes(rows)
    selected = {p: routes[p] for p, views in targets().items() if "laws" in views}
    result["local_sources"] = dict(Counter(kinds[p] for p in selected))
    result["direct_sources"] = dict(Counter(kinds.values()))
    result["local_edits"] = sum(len(p) - 1 for p in selected.values())
    result["composed_edits"] = 0
    for u, v in routes:
        path = compress(u, v, selected)
        if not valid(u, v, path):
            raise ValueError("Invalid composed proof")
        result["composed_edits"] += len(path) - 1
    certificate(root, selected)
    append(root)
    parts = [(HERE / "Core.lean").read_text(encoding="utf8")]
    for i, ((u, v), path) in enumerate(routes.items()):
        parts.append(f"theorem direct{i} (x : X) : {term(u)} ≤ {term(v)} :=\n  {route(path)}")
    save(root, "Direct.lean", parts + ["end TwoClosures"])
    save(root, "summary.json", [json.dumps(result, indent=2)])
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    solve(Path(sys.argv[1]))
