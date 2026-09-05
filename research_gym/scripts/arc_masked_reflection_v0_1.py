"""Colored rectangular occluder repair with explicit mirror-write certificates."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

from research_gym.scripts import arc_object_count_bar_v0_1 as base


def mirror(row, col, orientation, axis2):
    if orientation == "reflect_columns":
        return row, axis2 - col
    if orientation == "reflect_rows":
        return axis2 - row, col
    raise ValueError("Unknown reflection orientation")


def reconstruct(grid, mask_color, orientation, axis2):
    """Input-only candidate check. Outside the canvas is registered background zero."""
    height, width = len(grid), len(grid[0])
    for row in range(height):
        for col in range(width):
            value = grid[row][col]
            if value == mask_color:
                continue
            other_row, other_col = mirror(row, col, orientation, axis2)
            inside = 0 <= other_row < height and 0 <= other_col < width
            other = grid[other_row][other_col] if inside else 0
            if inside and other == mask_color:
                continue
            if value != other:
                return None
    output = [list(row) for row in grid]
    writes = []
    for row in range(height):
        for col in range(width):
            if grid[row][col] != mask_color:
                continue
            other_row, other_col = mirror(row, col, orientation, axis2)
            inside = 0 <= other_row < height and 0 <= other_col < width
            value = grid[other_row][other_col] if inside else 0
            if inside and value == mask_color:
                return None
            output[row][col] = value
            writes.append((row, col, other_row, other_col, value, not inside))
    return tuple(tuple(row) for row in output), tuple(writes)


@lru_cache(maxsize=2048)
def search(grid, orientation, minimum_area, mask_colors, maximum_attempts):
    """Cache only immutable inputs and grammar: never targets or learned programs."""
    height, width = len(grid), len(grid[0])
    if orientation not in ("reflect_columns", "reflect_rows"):
        raise ValueError("Unknown reflection orientation")
    extent = width if orientation == "reflect_columns" else height
    candidates = []
    attempts = 0
    for mask_color in mask_colors:
        cells = [(r, c) for r in range(height) for c in range(width) if grid[r][c] == mask_color]
        if len(cells) < minimum_area:
            continue
        ys, xs = zip(*cells)
        if len(cells) != (max(ys) - min(ys) + 1) * (max(xs) - min(xs) + 1):
            continue
        if not any(value not in (0, mask_color) for row in grid for value in row):
            continue
        for axis2 in range(2 * extent - 1):
            if attempts >= maximum_attempts:
                raise base.Unsupported("axis_mask_budget_exceeded")
            attempts += 1
            candidate = reconstruct(grid, mask_color, orientation, axis2)
            if candidate is not None:
                output, writes = candidate
                candidates.append((mask_color, axis2, output, writes))
    return tuple(candidates), attempts


def draw(grid, program, config, with_trace=False):
    grammar = config["grammar"]
    limits = {key: grammar[key] for key in ("maximum_grid_height", "maximum_grid_width")}
    frozen = base.freeze([grid], limits)[0]
    candidates, attempts = search(
        frozen, program["orientation"], grammar["minimum_mask_area"],
        tuple(grammar["mask_colors"]), grammar["maximum_axis_mask_attempts"])
    if not candidates:
        raise base.Unsupported("no_supported_reflection")
    output = candidates[0][2]
    if any(candidate[2] != output for candidate in candidates[1:]):
        raise base.Unsupported("axis_mask_prediction_disagreement")
    trace = None
    if with_trace:
        trace = [{
            "orientation": program["orientation"], "mask_color": mask_color,
            "axis2": axis2, "axis_mask_attempts": attempts,
            "writes": [{"destination": [r, c], "mirror": [mr, mc],
                        "value": value, "outside_background": outside}
                       for r, c, mr, mc, value, outside in writes]
        } for mask_color, axis2, _, writes in candidates]
    return [list(row) for row in output], trace


def fit(pairs, config):
    if not pairs:
        return None, "no_training_demonstrations", 0
    for pair in pairs:
        base.freeze([pair["input"], pair["output"]], base.LIMITS)
        if (len(pair["input"]), len(pair["input"][0])) != (len(pair["output"]), len(pair["output"][0])):
            return None, "shape_change_unsupported", 0
    retained = []
    attempts = 0
    for orientation in config["grammar"]["orientations"]:
        attempts += 1
        program = {"orientation": orientation}
        try:
            exact = all(draw(pair["input"], program, config)[0] == pair["output"] for pair in pairs)
        except base.Unsupported:
            exact = False
        if exact:
            retained.append(program)
    return ({"programs": retained}, None, attempts) if retained else (None, "no_consistent_program", attempts)


def execute(grid, rule, config):
    if not rule["programs"]:
        return None, "empty_version_space"
    consensus = None
    for program in rule["programs"]:
        try:
            output, _ = draw(grid, program, config)
        except base.Unsupported as exc:
            return None, str(exc)
        if consensus is None:
            consensus = output
        elif output != consensus:
            return None, "program_prediction_disagreement"
    return consensus, None


def evaluate(pairs, config, baseline_synthesizer=None):
    return base.evaluate(pairs, config, baseline_synthesizer, learner=fit, executor=execute, tracer=draw)


def run(config_path):
    config = json.loads(config_path.read_text())
    entry = config["implementation_reuse"]
    if base.sha(Path(entry["path"])) != entry["sha256"]:
        raise RuntimeError("Frozen evaluator changed")
    result = base.run(config_path, evaluator=evaluate)
    if result["selected_tasks"] != 90:
        raise RuntimeError("Registered denominator changed")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/arc_masked_reflection_v0_1.json"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    path = Path(json.loads(args.config.read_text())["outputs"]["result"])
    if not args.verify and path.exists():
        raise RuntimeError("Refusing to overwrite result")
    result = run(args.config)
    if args.verify:
        if json.loads(path.read_text()) != result:
            raise RuntimeError("Full rerun differs")
        print(json.dumps({"status": "full_rerun_exact", "result_sha256": base.sha(path)}))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as output:
            json.dump(result, output, indent=2, sort_keys=True)
            output.write("\n")
        print(json.dumps({k: v for k, v in result.items() if k not in ("inputs", "results", "boundaries")}))


if __name__ == "__main__":
    main()
