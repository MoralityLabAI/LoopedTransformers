"""Independent registered inputs/references; never imported by neural execution."""
import random

from research_gym.scripts import arc_neural_cyclic_broadcast_v0_1 as compiler


def blank(code, height, separator=5):
    return [list(code), [separator] * len(code)] + [[0] * len(code) for _ in range(height - 2)]


def reference_render(canonical):
    """Direct modular row addressing, not the tested stateful phase controller."""
    width = len(canonical[0])
    return [row[:] for row in canonical[:2]] + [
        [canonical[0][(row - 2) % width]] * width for row in range(2, len(canonical))]


class ExactTeacher(compiler.ProgramFamily):
    def draw(self, grid, program, unused_config=None, with_trace=False):
        canonical = compiler.parse(grid, program)
        output = reference_render(canonical)
        trace = {"backend": "independent_direct_modular_reference",
                 "logical_semantic_steps": 0,
                 "phase_trajectory": [row % len(canonical[0]) for row in range(len(canonical) - 2)]}
        return compiler.orient(output, program["orientation"], inverse=True), trace if with_trace else None


def fixtures():
    def pair(code, height):
        grid = blank(code, height)
        return {"input": grid, "output": reference_render(grid)}
    return {
        "extent": {"pairs": [pair([1, 2, 4], 8), pair([3, 7], 6)],
                   "query": blank([1, 2, 4, 7], 7),
                   "expected_refusal": "unsupported_two_cycle_extent"},
        "orientation": {"pairs": [pair([1, 2, 1], 9), pair([3, 4, 3], 9)],
                        "query": blank([1, 4, 2], 9),
                        "expected_refusal": "program_prediction_disagreement"},
        "intervention": {"input": blank([1, 2, 4], 7),
                         "program": {"orientation": 0, "extent_mode": "fill_available"},
                         "normal_phases": [0, 1, 2, 0, 1],
                         "force_advance_indices": [0, 2], "force_step": 24}}


def generate(config):
    spec = config["synthetic"]
    rng = random.Random(spec["seed"])
    positives, negatives = [], []
    base_index = 0
    for width in spec["widths"]:
        for height in spec["heights"]:
            for variant in spec["code_variants"]:
                colors = list(range(1, 10))
                rng.shuffle(colors)
                separator, palette = colors[0], colors[1:]
                code = ([palette[i % 8] for i in range(width)] if variant == "cycle" else
                        palette[:2] + [rng.choice(palette) for _ in range(width - 2)])
                canonical = blank(code, height, separator)
                target = reference_render(canonical)
                for orientation in config["grammar"]["orientations"]:
                    positives.append({
                        "case_id": f"positive_{base_index:03d}_pose{orientation}",
                        "canonical_base": base_index, "width": width, "height": height,
                        "variant": variant, "wrap_required": height - 2 > width,
                        "program": {"orientation": orientation, "extent_mode": "fill_available"},
                        "input": compiler.orient(canonical, orientation, inverse=True),
                        "output": compiler.orient(target, orientation, inverse=True)})
                base_index += 1
    palette = [1, 2, 3, 4, 6, 7, 8, 9]
    for shape_index, (height, width) in enumerate(spec["negative_shapes"]):
        for kind in spec["negative_kinds"]:
            canonical = blank([palette[i % 8] for i in range(width)], height)
            if kind == "all_masked":
                canonical = [[0] * width for _ in range(height)]
            elif kind == "zero_in_header":
                canonical[0][0] = 0
            elif kind == "uniform_header":
                canonical[0] = [1] * width
            elif kind == "nonuniform_separator":
                canonical[1][0] = 9
            elif kind == "zero_separator":
                canonical[1] = [0] * width
            elif kind == "separator_shares_code_color":
                canonical[1] = [1] * width
            elif kind == "nonzero_suffix":
                canonical[2][0] = 9
            else:
                raise ValueError("Unregistered corruption")
            for orientation in config["grammar"]["orientations"]:
                negatives.append({
                    "case_id": f"negative_{shape_index}_{kind}_pose{orientation}",
                    "shape_index": shape_index, "kind": kind, "orientation": orientation,
                    "input": compiler.orient(canonical, orientation, inverse=True)})
    return {"positives": positives, "negatives": negatives, "fixtures": fixtures(),
            "references": {
                "equalities": [{"left": left, "right": right, "expected": int(left == right)}
                               for left in range(32) for right in range(32)],
                "phases": [{"width": width, "phase": phase, "expected": (phase + 1) % width}
                           for width in range(2, 31) for phase in range(width)]}}
