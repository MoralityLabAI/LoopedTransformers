"""Registered cyclic-address execution using frozen predicted finite-cell symbols.

No model loading, reference semantics, optimization or artifact scoring occurs here.
"""
from pathlib import Path
import json

from research_gym.scripts import arc_neural_multiplicity_transfer_v0_1 as transfer

base = transfer.base
DEFAULT_CONFIG = Path("configs/arc_neural_cyclic_broadcast_v0_1.json")


class Refusal(base.Unsupported):
    """Keep actual partial state for diagnostics, never return a partial grid."""
    def __init__(self, reason, trace=None):
        super().__init__(reason)
        self.trace = trace


def checked_grid(grid):
    try:
        return [list(row) for row in base.freeze([grid], base.LIMITS)[0]]
    except (ValueError, TypeError, IndexError) as exc:
        raise Refusal("invalid_grid") from exc


def orient(grid, orientation, inverse=False):
    if type(orientation) is not int or not 0 <= orientation < 8:
        raise Refusal("invalid_orientation")
    result = [list(row) for row in grid]
    turns = orientation % 4
    if inverse:
        if orientation >= 4:
            result = [row[::-1] for row in result]
        turns = (-turns) % 4
    for _ in range(turns):
        result = [list(row) for row in zip(*result[::-1])]
    if not inverse and orientation >= 4:
        result = [row[::-1] for row in result]
    return result


def parse(grid, program):
    if (not isinstance(program, dict)
            or set(program) != {"orientation", "extent_mode"}
            or program["extent_mode"] not in ("fill_available", "two_cycles_only")):
        raise Refusal("invalid_program")
    canonical = orient(checked_grid(grid), program["orientation"])
    height, width = len(canonical), len(canonical[0])
    if not 4 <= height <= 30 or not 2 <= width <= 30:
        raise Refusal("unsupported_canonical_shape")
    code = canonical[0]
    if 0 in code or len(set(code)) < 2:
        raise Refusal("invalid_code_strip")
    separator = canonical[1][0]
    if (separator == 0 or separator in code
            or any(value != separator for value in canonical[1])):
        raise Refusal("invalid_separator")
    if any(value != 0 for row in canonical[2:] for value in row):
        raise Refusal("nonzero_suffix")
    if program["extent_mode"] == "two_cycles_only" and height != 2 + 2 * width:
        raise Refusal("unsupported_two_cycle_extent")
    return canonical


def bits(value):
    if type(value) is not int or not 0 <= value < 32:
        raise Refusal("invalid_five_bit_operand")
    return tuple((value >> index) & 1 for index in range(5))


class ProgramFamily:
    """Shared finite version-space handling, with backend-specific execution."""
    def __init__(self, config):
        self.config = config

    def programs(self):
        return [{"orientation": orientation, "extent_mode": mode}
                for orientation in self.config["grammar"]["orientations"]
                for mode in self.config["grammar"]["extent_modes"]]

    def fit(self, pairs, unused_config=None):
        if not pairs:
            return None, "no_training_demonstrations", 0
        try:
            for pair in pairs:
                if not isinstance(pair, dict) or "input" not in pair or "output" not in pair:
                    raise Refusal("incomplete_demonstration")
                checked_grid(pair["input"])
                checked_grid(pair["output"])
        except Refusal as exc:
            return None, str(exc), 0
        programs = self.programs()
        if len(programs) > self.config["grammar"]["maximum_program_candidates"]:
            return None, "program_budget_exceeded", 0
        retained = []
        for program in programs:
            try:
                # The actual backend is used during fitting; no teacher shortlist.
                if all(self.draw(pair["input"], program)[0] == pair["output"] for pair in pairs):
                    retained.append(program)
            except base.Unsupported:
                pass
        if not retained:
            return None, "no_consistent_program", len(programs)
        return {"programs": retained}, None, len(programs)

    def predict_trace(self, grid, rule):
        traces = []
        if not isinstance(rule, dict) or not rule.get("programs"):
            return None, "empty_version_space", traces
        if len(rule["programs"]) > self.config["grammar"]["maximum_program_candidates"]:
            return None, "program_budget_exceeded", traces
        total = 0
        consensus = None
        for program in rule["programs"]:
            try:
                output, trace = self.draw(grid, program, with_trace=True)
            except Refusal as exc:
                traces.append({"program": program, "trace": exc.trace, "refusal": str(exc)})
                return None, str(exc), traces
            steps = trace["logical_semantic_steps"]
            total += steps
            traces.append({"program": program, "trace": trace, "refusal": None})
            if total > self.config["runtime"]["maximum_semantic_steps_per_inference"]:
                return None, "inference_semantic_step_budget_exceeded", traces
            if consensus is None:
                consensus = output
            elif output != consensus:
                return None, "program_prediction_disagreement", traces
        return consensus, None, traces

    def execute(self, grid, rule, unused_config=None):
        output, reason, _ = self.predict_trace(grid, rule)
        return output, reason

    def evaluate(self, pairs, config, baseline_synthesizer=None):
        return base.evaluate(pairs, config, baseline_synthesizer,
                             learner=self.fit, executor=self.execute, tracer=self.draw)


class LearnedCyclicBroadcast(ProgramFamily):
    def __init__(self, runtime, config):
        super().__init__(config)
        self.runtime = runtime

    def advance(self, phase, width, force_step=None):
        if (type(width) is not int or not 2 <= width <= 30
                or type(phase) is not int or not 0 <= phase < width):
            raise Refusal("phase_out_of_bounds")
        incremented = phase + 1
        event = {"phase": phase, "width": width, "left_integer": incremented,
                 "right_integer": width, "left_bits": list(bits(incremented)),
                 "right_bits": list(bits(width)), "force_step": force_step,
                 "logical_semantic_steps": 25}
        try:
            comparison = self.runtime.compare(bits(incremented), bits(width),
                                              force_step=force_step)
        except base.Unsupported as exc:
            event["refusal"] = str(exc)
            raise Refusal(str(exc), event) from exc
        event["comparison"] = dict(comparison)
        decision = comparison["prediction"]
        if type(decision) is not int or decision not in (0, 1):
            raise Refusal("invalid_predicted_wrap_bit", event)
        if comparison["semantic_steps"] != 25:
            raise RuntimeError("Registered comparison must execute 25 logical transitions")
        # The only semantic branch is the predicted bit, including when it is wrong.
        event["next_phase"] = 0 if decision else incremented
        if not 0 <= event["next_phase"] < width:
            raise Refusal("phase_out_of_bounds", event)
        return event

    def draw(self, grid, program, unused_config=None, with_trace=False, force_advance=None):
        canonical = parse(grid, program)
        height, width = len(canonical), len(canonical[0])
        if force_advance is not None and (type(force_advance) is not int
                                          or not 0 <= force_advance < height - 3):
            raise ValueError("Intervention must name an executed between-row advance")
        steps = (height - 3) * 25
        if steps > self.config["runtime"]["maximum_semantic_steps_per_program"]:
            raise Refusal("program_semantic_step_budget_exceeded")
        trace = {"phase_trajectory": [], "advances": [], "logical_semantic_steps": 0,
                 "scheduled_semantic_steps": steps, "written_rows": []}
        output = [row[:] for row in canonical]
        phase = 0
        for row in range(2, height):
            if not 0 <= phase < width:
                raise Refusal("phase_out_of_bounds", trace)
            trace["phase_trajectory"].append(phase)
            color = canonical[0][phase]
            output[row] = [color] * width
            trace["written_rows"].append({"row": row, "phase": phase, "color": color})
            if row == height - 1:
                break
            advance_index = row - 2
            trace["logical_semantic_steps"] += 25
            try:
                event = self.advance(phase, width,
                                     force_step=24 if advance_index == force_advance else None)
            except Refusal as exc:
                trace["advances"].append({"advance_index": advance_index, **(exc.trace or {})})
                trace["refusal"] = str(exc)
                raise Refusal(str(exc), trace) from exc
            trace["advances"].append({"advance_index": advance_index, **event})
            phase = event["next_phase"]
        return orient(output, program["orientation"], inverse=True), trace if with_trace else None


def load_config(path=DEFAULT_CONFIG):
    return json.loads(Path(path).read_text(encoding="utf-8"))
