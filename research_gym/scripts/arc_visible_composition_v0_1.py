"""Bounded composition on permitted visible ARC fit demonstrations only."""
import argparse
from collections import Counter, deque
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def freeze(grids, config):
    frozen = []
    for grid in grids:
        if not isinstance(grid, (list, tuple)) or not 1 <= len(grid) <= config["maximum_grid_height"]:
            raise ValueError("Invalid height")
        width = len(grid[0])
        if not 1 <= width <= config["maximum_grid_width"] or any(len(r) != width for r in grid):
            raise ValueError("Invalid width")
        if any(type(c) is not int or not 0 <= c <= 9 for r in grid for c in r):
            raise ValueError("Invalid color")
        frozen.append(tuple(tuple(row) for row in grid))
    return tuple(frozen)

def thaw(states):
    return [[list(row) for row in grid] for grid in states]

def decode_grid(value):
    if isinstance(value, dict):
        grid = value["colors"]
        height, width = value["height"], value["width"]
        if len(grid) != height or any(len(row) != width for row in grid):
            raise ValueError("Grid metadata disagrees with colors")
        if value["row_indices"] != list(range(height)) or value["column_indices"] != list(range(width)):
            raise ValueError("Unsupported grid coordinate ordering")
        return [list(row) for row in grid]
    return value

def select_rows(records, failure_indices):
    selected, seen = [], set()
    for row in records:
        if row["split"] != "fit" or row["is_augmented"] or row["label"] != "REFUSE":
            continue
        sources = row.get("source_indices", [row["source_index"]])
        if not set(sources) & failure_indices: continue
        key = row["canonical_sha256"]
        if key in seen: continue
        seen.add(key)
        # Only public demonstration pairs are handed to search.
        selected.append({"canonical_sha256": key, "source_indices": sources,
                         "pairs": [{"input": decode_grid(p["input"]), "output": decode_grid(p["output"])}
                                   for p in row["pairs"]]})
    return sorted(selected, key=lambda r: (min(r["source_indices"]), r["canonical_sha256"]))

def search(pairs, operators, config):
    start = freeze([p["input"] for p in pairs], config)
    goal = freeze([p["output"] for p in pairs], config)
    queue = deque([(start, (), (start,))])
    seen = {start}
    attempts = 0
    errors = Counter()
    state_cap_hit = False
    while queue and attempts < config["maximum_operator_attempts_per_task"]:
        state, program, trace = queue.popleft()
        if state == goal:
            return {"status": "visible_exact_match", "program": list(program),
                    "attempts": attempts, "retained_states": len(seen),
                    "trace": [thaw(s) for s in trace], "operator_errors": dict(errors),
                    "state_cap_hit": state_cap_hit}
        if len(program) >= config["maximum_depth"]: continue
        for name, fn in operators:
            if attempts >= config["maximum_operator_attempts_per_task"]: break
            attempts += 1
            try:
                # Every operator gets independent copies; no mutation leaks between branches.
                updated = freeze([fn(grid) for grid in thaw(state)], config)
            except (ValueError, TypeError, IndexError, KeyError, ZeroDivisionError, RuntimeError) as exc:
                errors[type(exc).__name__] += 1
                continue
            if updated in seen: continue
            next_program = program + (name,)
            if updated == goal:
                return {"status": "visible_exact_match", "program": list(next_program),
                        "attempts": attempts, "retained_states": len(seen),
                        "trace": [thaw(s) for s in trace + (updated,)],
                        "operator_errors": dict(errors), "state_cap_hit": state_cap_hit}
            if len(seen) >= config["maximum_retained_states"]:
                state_cap_hit = True
                continue
            seen.add(updated)
            queue.append((updated, next_program, trace + (updated,)))
    return {"status": "no_match_within_budget", "program": None, "attempts": attempts,
            "retained_states": len(seen), "state_cap_hit": state_cap_hit,
            "attempt_cap_hit": attempts >= config["maximum_operator_attempts_per_task"],
            "operator_errors": dict(errors)}

def replay(pairs, program, operators, config):
    state = freeze([p["input"] for p in pairs], config)
    trace = [thaw(state)]
    fns = dict(operators)
    for instruction in program:
        state = freeze([fns[instruction](grid) for grid in thaw(state)], config)
        trace.append(thaw(state))
    return trace

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/arc_visible_composition_v0_1.json"))
    parser.add_argument("--source-root", type=Path, default=Path("C:/projects/LoopedTransformers"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    output = Path(config["outputs"]["result"])
    if output.exists(): raise RuntimeError("Refusing to overwrite diagnostic result")
    paths = {k: args.source_root / config[k]["path"] for k in ("source", "baseline", "catalog")}
    for key, path in paths.items():
        if sha(path) != config[key]["sha256"]: raise RuntimeError("Frozen input mismatch: " + key)
    baseline = json.loads(paths["baseline"].read_text())
    assert baseline["split"] == "training" and not baseline["evaluation_target_leakage"]
    failures = {r["source_index"] for r in baseline["failures"]}
    with paths["source"].open(encoding="utf-8") as source:
        rows = select_rows((json.loads(line) for line in source if line.strip()), failures)
    # Load the byte-exact canonical catalog: worktree checkout line endings may differ.
    spec = importlib.util.spec_from_file_location("arc_composition_frozen_catalog", paths["catalog"])
    catalog = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = catalog
    spec.loader.exec_module(catalog)
    operators = [(name, getattr(catalog, name)) for name in config["operators"]]
    results = []
    for index, row in enumerate(rows):
        result = search(row["pairs"], operators, config["search"])
        result.update(canonical_sha256=row["canonical_sha256"], source_indices=row["source_indices"])
        if result["program"] is not None:
            trace = replay(row["pairs"], result["program"], operators, config["search"])
            assert trace == result["trace"]
            assert trace[-1] == [p["output"] for p in row["pairs"]]
            result["independent_replay_exact"] = True
        results.append(result)
        if (index + 1) % 10 == 0:
            print(json.dumps({"processed": index+1, "total": len(rows)}), flush=True)
    for key, path in paths.items():
        assert sha(path) == config[key]["sha256"]
    matches = [r for r in results if r["program"] is not None]
    multi = [r for r in matches if len(r["program"]) > 1]
    payload = {"schema": config["schema"], "status": "diagnostic_complete",
               "registration_sha256": sha(args.config),
               "inputs": {k: {"path":str(p), "sha256":sha(p)} for k,p in paths.items()},
               "selected_original_fit_tasks": len(rows),
               "baseline_failure_rows": len(failures),
               "visible_exact_matches": len(matches), "multistep_matches": len(multi),
               "results": results, "boundaries": config["boundaries"],
               "official_rows_evaluated": 0, "protected_evaluation_accessed": False,
               "decision": "candidate_trace_data_available" if multi else "no_multistep_trace_recovery_in_registered_search"}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as out:
        json.dump(payload, out, indent=2, sort_keys=True)
        out.write("\n")
    print(json.dumps({k:v for k,v in payload.items() if k not in ("inputs","results","boundaries")}), flush=True)

if __name__ == "__main__":
    main()
