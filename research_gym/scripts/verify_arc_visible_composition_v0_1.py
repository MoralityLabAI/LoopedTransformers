"""Read-only replay audit of registered fit-only composition results."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
from research_gym.scripts.arc_visible_composition_v0_1 import sha, select_rows


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(config_path, result_path, source_root):
    config = json.loads(config_path.read_text())
    result = json.loads(result_path.read_text())
    require(result["status"] == "diagnostic_complete", "Incomplete result")
    require(result["registration_sha256"] == sha(config_path), "Registration mismatch")
    paths = {key: source_root / config[key]["path"] for key in ("source", "baseline", "catalog")}
    for key, path in paths.items():
        require(sha(path) == config[key]["sha256"] == result["inputs"][key]["sha256"], "Input mismatch: " + key)
    baseline = json.loads(paths["baseline"].read_text())
    require(baseline["split"] == "training" and not baseline["evaluation_target_leakage"], "Baseline boundary violation")
    failures = {row["source_index"] for row in baseline["failures"]}
    with paths["source"].open(encoding="utf-8") as source:
        rows = select_rows((json.loads(line) for line in source if line.strip()), failures)
    require(len(rows) == result["selected_original_fit_tasks"] == len(result["results"]), "Task count mismatch")
    require(len(failures) == result["baseline_failure_rows"], "Failure count mismatch")
    require(result["official_rows_evaluated"] == 0 and result["protected_evaluation_accessed"] is False, "Boundary declaration mismatch")
    require(result["boundaries"] == config["boundaries"], "Changed boundaries")
    spec = importlib.util.spec_from_file_location("arc_replay_frozen_catalog", paths["catalog"])
    catalog = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = catalog
    spec.loader.exec_module(catalog)
    limits = config["search"]
    matches = multi = states_replayed = 0
    for row, recorded in zip(rows, result["results"]):
        require(row["canonical_sha256"] == recorded["canonical_sha256"] and row["source_indices"] == recorded["source_indices"], "Task identity mismatch")
        require(0 <= recorded["attempts"] <= limits["maximum_operator_attempts_per_task"], "Attempt cap violation")
        require(1 <= recorded["retained_states"] <= limits["maximum_retained_states"], "State cap violation")
        program = recorded["program"]
        if program is None:
            require(recorded["status"] == "no_match_within_budget", "Invalid negative status")
            continue
        require(recorded["status"] == "visible_exact_match", "Invalid match status")
        require(len(program) <= limits["maximum_depth"], "Depth violation")
        state = [[list(r) for r in pair["input"]] for pair in row["pairs"]]
        trace = [state]
        for name in program:
            require(name in config["operators"], "Unregistered operator")
            fn = getattr(catalog, name)
            state = [fn([list(r) for r in grid]) for grid in state]
            for grid in state:
                require(1 <= len(grid) <= limits["maximum_grid_height"], "Height violation")
                require(1 <= len(grid[0]) <= limits["maximum_grid_width"] and all(len(r) == len(grid[0]) for r in grid), "Width violation")
                require(all(type(c) is int and 0 <= c <= 9 for r in grid for c in r), "Color violation")
            trace.append(state)
        require(trace == recorded["trace"], "Intermediate replay mismatch")
        require(state == [pair["output"] for pair in row["pairs"]], "Final demonstration mismatch")
        require(recorded["independent_replay_exact"] is True, "Missing replay declaration")
        matches += 1
        multi += len(program) > 1
        states_replayed += len(trace) * len(row["pairs"])
    require(matches == result["visible_exact_matches"] and multi == result["multistep_matches"], "Aggregate mismatch")
    decision = "candidate_trace_data_available" if multi else "no_multistep_trace_recovery_in_registered_search"
    require(result["decision"] == decision, "Decision mismatch")
    return {"schema": "arc-visible-composition-replay-v0.1", "status": "passed",
            "result_sha256": sha(result_path), "registration_sha256": sha(config_path),
            "tasks_checked": len(rows), "visible_matches_replayed": matches,
            "multistep_matches_replayed": multi, "demonstration_states_replayed": states_replayed,
            "search_reexecuted": False, "official_rows_evaluated": 0,
            "limitation": "Audits provenance, recorded bounds and exact positive traces; does not establish search completeness or generalization."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/arc_visible_composition_v0_1.json"))
    parser.add_argument("--result", type=Path, default=Path("experiments/arc_visible_composition_v0_1/result.json"))
    parser.add_argument("--source-root", type=Path, default=Path("C:/projects/LoopedTransformers"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    receipt = verify(args.config, args.result, args.source_root)
    if args.output:
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(receipt, out, indent=2, sort_keys=True)
            out.write("\n")
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
