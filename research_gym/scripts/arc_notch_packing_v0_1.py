"""Bounded input-only exact-cover search for translating pieces into host notches.

Search proves footprint consensus; a separate checker verifies each saved
placement certificate, but does not certify search exhaustiveness.
"""
import argparse
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path

from research_gym.scripts import arc_object_count_bar_v0_1 as base

BUDGET_REASONS = {"placement_budget_exceeded", "search_budget_exceeded"}
LIMIT_KEYS = ("maximum_pieces", "maximum_piece_area", "maximum_holes",
              "maximum_placement_attempts_per_piece", "maximum_search_nodes")


def prepare(grid, host, piece, limits):
    height, width = len(grid), len(grid[0])
    if {v for row in grid for v in row if v} != {host, piece}:
        raise base.Unsupported("unsupported_input_palette")
    components = base.selected(grid, "all")
    hosts = [p for p in components if p.color == host]
    pieces = [p for p in components if p.color == piece]
    if len(hosts) != 1:
        raise base.Unsupported("host_not_connected")
    host_cells = set(hosts[0].cells)
    edges = ({(0, c) for c in range(width)}, {(height-1, c) for c in range(width)},
             {(r, 0) for r in range(height)}, {(r, width-1) for r in range(height)})
    if not any(edge <= host_cells for edge in edges):
        raise base.Unsupported("host_not_edge_anchored")
    ys, xs = zip(*host_cells)
    box = (min(ys), max(ys), min(xs), max(xs))
    top, bottom, left, right = box
    holes = {(r, c) for r in range(top, bottom+1) for c in range(left, right+1)
             if grid[r][c] == 0}
    if not 1 <= len(holes) <= limits["maximum_holes"]:
        raise base.Unsupported("unsupported_hole_count")
    if not 1 <= len(pieces) <= limits["maximum_pieces"]:
        raise base.Unsupported("unsupported_piece_count")
    if any(p.area > limits["maximum_piece_area"] for p in pieces):
        raise base.Unsupported("unsupported_piece_area")
    if any(top <= r <= bottom and left <= c <= right for p in pieces for r, c in p.cells):
        raise base.Unsupported("piece_inside_host_box")
    return height, width, host_cells, holes, pieces, box


def mask(cells, width):
    return sum(1 << (r*width+c) for r, c in cells)


def placement_candidates(height, width, host_cells, holes, pieces, budget):
    host_bits, hole_bits = mask(host_cells, width), mask(holes, width)
    found, attempts = [], []
    for part in pieces:
        top, left = min(r for r, _ in part.cells), min(c for _, c in part.cells)
        candidates, count = [], 0
        for r in range(height-part.height+1):
            for c in range(width-part.width+1):
                if count >= budget:
                    return found, attempts+[count], "placement_budget_exceeded"
                count += 1
                dr, dc = r-top, c-left
                cells = tuple((y+dr, x+dc) for y, x in part.cells)
                bits = mask(cells, width)
                covered = bits & hole_bits
                if covered and not bits & host_bits:
                    candidates.append({"bits":bits, "covered":covered,
                                       "translation":[dr, dc], "cells":[list(p) for p in cells]})
        attempts.append(count)
        found.append(candidates)
    return found, attempts, None


def search(candidates, hole_bits, node_budget):
    stats = {"entered_nodes":0, "complete_assignments":0, "dead_end_prunes":0,
             "coverage_prunes":0, "search_complete":False}
    witnesses = []
    footprints = set()
    stopped = None

    def visit(remaining, occupied, covered, assignment):
        nonlocal stopped
        if stopped:
            return
        if stats["entered_nodes"] >= node_budget:
            stopped = "search_budget_exceeded"
            return
        stats["entered_nodes"] += 1
        if not remaining:
            if covered == hole_bits:
                stats["complete_assignments"] += 1
                if occupied not in footprints:
                    footprints.add(occupied)
                    witnesses.append([{"piece_id":i, "translation":p["translation"],
                                       "destination_cells":p["cells"]}
                                      for i, p in sorted(assignment.items())])
                    if len(footprints) == 2:
                        stopped = "ambiguous_placement"
            return
        legal = {i:[p for p in candidates[i] if not p["bits"] & occupied] for i in remaining}
        if any(not values for values in legal.values()):
            stats["dead_end_prunes"] += 1
            return
        possible = covered
        for values in legal.values():
            for p in values:
                possible |= p["covered"]
        if possible != hole_bits:
            stats["coverage_prunes"] += 1
            return
        chosen = min(remaining, key=lambda i:(len(legal[i]), i))
        for placement in legal[chosen]:
            assignment[chosen] = placement
            visit(tuple(i for i in remaining if i != chosen),
                  occupied | placement["bits"], covered | placement["covered"], assignment)
            del assignment[chosen]
            if stopped:
                return

    visit(tuple(range(len(candidates))), 0, 0, {})
    stats["search_complete"] = stopped is None
    stats["distinct_footprints_observed"] = len(footprints)
    reason = stopped or (None if footprints else "no_complete_placement")
    return {"reason":reason, "stats":stats, "witnesses":witnesses}


@lru_cache(maxsize=4096)
def _plan(grid, host, piece, limit_values):
    limits = dict(zip(LIMIT_KEYS, limit_values))
    try:
        height, width, host_cells, holes, pieces, box = prepare(grid, host, piece, limits)
    except base.Unsupported as exc:
        return {"reason":str(exc), "stats":None, "witnesses":[]}
    candidates, attempts, reason = placement_candidates(
        height, width, host_cells, holes, pieces, limits["maximum_placement_attempts_per_piece"])
    geometry = {"host_box":list(box), "host_cells":[list(p) for p in sorted(host_cells)],
                "hole_cells":[list(p) for p in sorted(holes)],
                "pieces":[{"piece_id":i, "input_cells":[list(p) for p in part.cells]}
                          for i, part in enumerate(pieces)],
                "placement_attempts":attempts,
                "candidate_counts":[len(values) for values in candidates]}
    if reason:
        return dict(geometry, reason=reason, stats=None, witnesses=[])
    return dict(geometry, **search(candidates, mask(holes, width), limits["maximum_search_nodes"]))


def plan(grid, host, piece, config):
    frozen = base.freeze([grid], base.LIMITS)[0]
    values = tuple(config["grammar"][key] for key in LIMIT_KEYS)
    return deepcopy(_plan(frozen, host, piece, values))


def validate_program(program):
    if set(program) != {"host_color", "piece_color", "placed_color"}:
        raise ValueError("Invalid program fields")
    if any(type(v) is not int or not 1 <= v <= 9 for v in program.values()):
        raise ValueError("Invalid program colors")
    if program["host_color"] == program["piece_color"]:
        raise ValueError("Host and piece colors must differ")


def render(grid, program, certificate):
    output = [[0]*len(grid[0]) for _ in grid]
    for r, row in enumerate(grid):
        for c, value in enumerate(row):
            if value == program["host_color"]:
                output[r][c] = value
    for placement in certificate:
        for r, c in placement["destination_cells"]:
            output[r][c] = program["placed_color"]
    return output


def verify_certificate(grid, program, output, certificate, config):
    """Replay a single assignment independently of candidate enumeration/DFS."""
    validate_program(program)
    frozen = base.freeze([grid], base.LIMITS)[0]
    height, width, host_cells, holes, pieces, _ = prepare(
        frozen, program["host_color"], program["piece_color"], config["grammar"])
    if len(certificate) != len(pieces):
        raise ValueError("Certificate must use every piece once")
    seen, occupied = set(), set()
    for placement in certificate:
        index = placement["piece_id"]
        if type(index) is not int or not 0 <= index < len(pieces) or index in seen:
            raise ValueError("Invalid or duplicate piece identity")
        seen.add(index)
        delta = placement["translation"]
        if len(delta) != 2 or any(type(v) is not int for v in delta):
            raise ValueError("Invalid translation")
        dr, dc = delta
        expected = {(r+dr, c+dc) for r, c in pieces[index].cells}
        raw = placement["destination_cells"]
        if any(len(p) != 2 or any(type(v) is not int for v in p) for p in raw):
            raise ValueError("Invalid destination coordinates")
        actual = {tuple(p) for p in raw}
        if actual != expected or len(raw) != len(actual):
            raise ValueError("Translated shape mismatch")
        if any(not (0 <= r < height and 0 <= c < width) for r, c in actual):
            raise ValueError("Out of bounds")
        if actual & (host_cells | occupied) or not actual & holes:
            raise ValueError("Overlap or no hole covered")
        occupied |= actual
    if not holes <= occupied:
        raise ValueError("Uncovered host holes")
    expected_output = [[0]*width for _ in range(height)]
    for r, c in host_cells:
        expected_output[r][c] = program["host_color"]
    for r, c in occupied:
        expected_output[r][c] = program["placed_color"]
    if expected_output != output:
        raise ValueError("Certificate output mismatch")
    return True


def draw(grid, program, config, with_trace=False):
    validate_program(program)
    planned = plan(grid, program["host_color"], program["piece_color"], config)
    if planned["reason"]:
        raise base.Unsupported(planned["reason"])
    certificate = planned["witnesses"][0]
    output = render(grid, program, certificate)
    verify_certificate(grid, program, output, certificate, config)
    return output, planned if with_trace else None


def fit_audited(pairs, config):
    audit = []
    if not pairs:
        return None, "no_training_demonstrations", 0, audit
    palettes, inks = [], set()
    for pair in pairs:
        inp, out = base.freeze([pair["input"], pair["output"]], base.LIMITS)
        if (len(inp), len(inp[0])) != (len(out), len(out[0])):
            return None, "shape_change_unsupported", 0, audit
        palettes.append({v for row in inp for v in row if v})
        inks.update(v for row in out for v in row if v)
    colors = sorted(set.intersection(*palettes))
    attempts, retained = 0, []
    for host in colors:
        for piece in colors:
            if host == piece:
                continue
            # Evaluate all supplied inputs before targets: no target-based pruning
            # may hide an unresolved search interpretation.
            plans = []
            for index, pair in enumerate(pairs):
                planned = plan(pair["input"], host, piece, config)
                audit.append({"host_color":host, "piece_color":piece,
                              "pair_index":index, "search":planned})
                plans.append(planned)
                if planned["reason"] in BUDGET_REASONS:
                    return None, planned["reason"], attempts, audit
            for ink in sorted(inks):
                if attempts >= config["grammar"]["maximum_program_attempts"]:
                    return None, "program_budget_exceeded", attempts, audit
                attempts += 1
                program = {"host_color":host, "piece_color":piece, "placed_color":ink}
                if all(p["reason"] is None and
                       render(pair["input"], program, p["witnesses"][0]) == pair["output"]
                       for pair, p in zip(pairs, plans)):
                    retained.append(program)
    return (({"programs":retained}, None, attempts, audit) if retained
            else (None, "no_consistent_program", attempts, audit))


def fit(pairs, config):
    return fit_audited(pairs, config)[:3]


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
        elif consensus != output:
            return None, "program_prediction_disagreement"
    return consensus, None


def evaluate(pairs, config, baseline_synthesizer=None):
    result = base.evaluate(pairs, config, baseline_synthesizer,
                           learner=fit, executor=execute, tracer=draw)
    result["full_fit_search_audit"] = fit_audited(pairs, config)[3]
    for omitted, fold in enumerate(result["omitted_demo_folds"]):
        fold["fit_search_audit"] = fit_audited(pairs[:omitted]+pairs[omitted+1:], config)[3]
        fold["inference_search_audit"] = [
            {"program":program, "search":plan(pairs[omitted]["input"],
             program["host_color"], program["piece_color"], config)}
            for program in (fold["rule"] or {}).get("programs", [])]
    return result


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
    parser.add_argument("--config", type=Path, default=Path("configs/arc_notch_packing_v0_1.json"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    path = Path(json.loads(args.config.read_text())["outputs"]["result"])
    if not args.verify and path.exists():
        raise RuntimeError("Refusing to overwrite result")
    result = run(args.config)
    if args.verify:
        if json.loads(path.read_text()) != result:
            raise RuntimeError("Full rerun differs")
        print(json.dumps({"status":"full_rerun_exact", "result_sha256":base.sha(path)}))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as output:
            json.dump(result, output, indent=2, sort_keys=True)
            output.write("\n")
        print(json.dumps({k:v for k,v in result.items() if k not in ("inputs","results","boundaries")}))


if __name__ == "__main__":
    main()

