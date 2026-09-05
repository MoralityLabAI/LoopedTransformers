"""Learn bounded symbolic object-color rules on permitted ARC fit demonstrations."""
import argparse
from collections import Counter
import json
from pathlib import Path

from research_gym.scripts.arc_visible_composition_v0_1 import freeze, select_rows, sha

LIMITS = {"maximum_grid_height": 30, "maximum_grid_width": 30}


class Unsupported(ValueError):
    pass


def objects(grid):
    freeze([grid], LIMITS)
    height, width = len(grid), len(grid[0])
    counts = Counter(c for row in grid for c in row)
    background = min(counts, key=lambda c: (-counts[c], c))
    seen, found = set(), []
    for r in range(height):
        for c in range(width):
            if (r, c) in seen or grid[r][c] == background:
                continue
            color, todo, cells = grid[r][c], [(r, c)], []
            seen.add((r, c))
            while todo:
                y, x = todo.pop()
                cells.append((y, x))
                for yy, xx in ((y-1,x), (y,x-1), (y,x+1), (y+1,x)):
                    if 0 <= yy < height and 0 <= xx < width and (yy,xx) not in seen and grid[yy][xx] == color:
                        seen.add((yy,xx))
                        todo.append((yy,xx))
            cells.sort()
            ys, xs = zip(*cells)
            h, w = max(ys)-min(ys)+1, max(xs)-min(xs)+1
            features = dict(height=h, width=w, area=len(cells), square=h == w,
                            tall=h > w, solid=len(cells) == h*w,
                            touches_border=min(ys) == 0 or min(xs) == 0 or max(ys) == height-1 or max(xs) == width-1)
            found.append({"cells": cells, "features": features, "input_color": color})
    return background, found


def training_objects(pairs):
    examples = []
    for pair in pairs:
        source, target = pair["input"], pair["output"]
        freeze([target], LIMITS)
        if len(source) != len(target) or len(source[0]) != len(target[0]):
            raise Unsupported("shape_change")
        background, parts = objects(source)
        if any(target[r][c] != background for r in range(len(source)) for c in range(len(source[0])) if source[r][c] == background):
            raise Unsupported("background_change")
        for part in parts:
            colors = {target[r][c] for r,c in part["cells"]}
            if len(colors) != 1:
                raise Unsupported("nonuniform_object_recolor")
            examples.append((part["features"], next(iter(colors))))
    if not examples:
        raise Unsupported("no_foreground_objects")
    return examples


def predicates(config):
    spec = config["predicates"]
    result = [{"feature": name, "operator": "is_true"} for name in spec["boolean_order"]]
    for feature in spec["threshold_feature_order"]:
        thresholds = list(spec["dimension_thresholds"])
        if feature == "area":
            thresholds += spec["extra_area_thresholds"]
        result += [{"feature": feature, "operator": "le", "threshold": t} for t in thresholds]
    return result


def branch(features, predicate):
    value = features[predicate["feature"]]
    if predicate["operator"] == "is_true":
        return bool(value)
    if predicate["operator"] == "le":
        return value <= predicate["threshold"]
    raise ValueError("Unknown predicate")


def fit(pairs, config):
    try:
        examples = training_objects(pairs)
    except Unsupported as exc:
        return None, str(exc)
    labels = {color for _, color in examples}
    if len(labels) == 1:
        return {"kind": "constant", "color": next(iter(labels))}, None
    for predicate in predicates(config):
        branches = {False: set(), True: set()}
        for features, color in examples:
            branches[branch(features, predicate)].add(color)
        if all(len(colors) == 1 for colors in branches.values()):
            return {"kind": "stump", "predicate": predicate,
                    "false_color": next(iter(branches[False])),
                    "true_color": next(iter(branches[True]))}, None
    return None, "no_consistent_registered_rule"


def execute(source, rule):
    _, parts = objects(source)
    output = [list(row) for row in source]
    events = []
    for index, part in enumerate(parts):
        test = branch(part["features"], rule["predicate"]) if rule["kind"] == "stump" else None
        color = rule["color"] if rule["kind"] == "constant" else rule["true_color" if test else "false_color"]
        if type(color) is not int or not 0 <= color <= 9:
            raise ValueError("Invalid learned color")
        for r,c in part["cells"]:
            output[r][c] = color
        events.append({"object_index": index, "features": part["features"],
                       "cells": [list(cell) for cell in part["cells"]],
                       "predicate_result": test, "predicted_color": color})
    return output, events


def evaluate(pairs, config):
    rule, reason = fit(pairs, config)
    traces = []
    if rule is not None:
        for pair in pairs:
            output, events = execute(pair["input"], rule)
            if output != pair["output"]:
                raise RuntimeError("Learned full-fit rule did not replay exactly")
            traces.append({"events": events, "output": output})
    folds = []
    for omitted in range(len(pairs)):
        # The omitted target is not passed to fitting or candidate selection.
        training = pairs[:omitted] + pairs[omitted+1:]
        fold_rule, fold_reason = fit(training, config)
        predicted = execute(pairs[omitted]["input"], fold_rule)[0] if fold_rule is not None else None
        folds.append({"omitted_pair_index": omitted, "rule": fold_rule, "refusal_reason": fold_reason,
                      "exact": predicted is not None and predicted == pairs[omitted]["output"]})
    return {"rule": rule, "refusal_reason": reason, "full_fit_exact": rule is not None,
            "full_fit_traces": traces, "omitted_demo_folds": folds,
            "all_omitted_demonstrations_exact": len(pairs) >= 2 and all(fold["exact"] for fold in folds)}


def run(config_path, evaluator=None):
    evaluator = evaluator or evaluate
    config = json.loads(config_path.read_text())
    prior_path = Path(config["prior_registration"])
    if sha(prior_path) != config["prior_registration_sha256"]:
        raise RuntimeError("Prior registration changed")
    prior = json.loads(prior_path.read_text())
    root = Path(config["source_root"])
    paths = {key: root / prior[key]["path"] for key in ("source", "baseline")}
    for key, path in paths.items():
        if sha(path) != prior[key]["sha256"]:
            raise RuntimeError("Frozen input changed: " + key)
    baseline = json.loads(paths["baseline"].read_text())
    if baseline["split"] != "training" or baseline["evaluation_target_leakage"]:
        raise RuntimeError("Invalid baseline boundary")
    with paths["source"].open(encoding="utf-8") as source:
        rows = select_rows((json.loads(line) for line in source if line.strip()),
                           {row["source_index"] for row in baseline["failures"]})
    results = []
    for row in rows:
        result = evaluator(row["pairs"], config)
        result.update(canonical_sha256=row["canonical_sha256"], source_indices=row["source_indices"])
        results.append(result)
    for key, path in paths.items():
        if sha(path) != prior[key]["sha256"]:
            raise RuntimeError("Input changed during evaluation")
    full = [r for r in results if r["full_fit_exact"]]
    robust = [r for r in full if r["all_omitted_demonstrations_exact"]]
    nonconstant = [r for r in robust if r["rule"]["kind"] != "constant"]
    return {"schema": config["schema"], "status": "complete", "registration_sha256": sha(config_path),
            "inputs": {key: {"path": str(path), "sha256": sha(path)} for key,path in paths.items()},
            "selected_tasks": len(rows), "full_fit_exact_tasks": len(full),
            "all_omitted_demonstrations_exact_tasks": len(robust),
            "nonconstant_crossvalidated_teacher_candidates": len(nonconstant),
            "refusal_reasons": dict(Counter(r["refusal_reason"] for r in results if not r["full_fit_exact"])),
            "results": results, "official_rows_evaluated": 0, "protected_evaluation_accessed": False,
            "decision": "exploratory_teacher_candidates_available" if nonconstant else "no_nonconstant_crossvalidated_teacher_candidates",
            "interpretation": "Symbolic supervised fit-data research, not neural training or unseen-task/official evaluation."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/arc_object_rules_v0_1.json"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    path = Path(config["outputs"]["result"])
    if not args.verify and path.exists():
        raise RuntimeError("Refusing to overwrite existing results")
    result = run(args.config)
    if args.verify:
        if json.loads(path.read_text()) != result:
            raise RuntimeError("Full deterministic rerun differs")
        print(json.dumps({"status": "full_rerun_exact", "result_sha256": sha(path)}))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as output:
            json.dump(result, output, indent=2, sort_keys=True)
            output.write("\n")
        print(json.dumps({key:value for key,value in result.items() if key not in ("results", "inputs")}))


if __name__ == "__main__":
    main()
