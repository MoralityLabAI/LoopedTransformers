"""Literal learned Boolean accumulation over equally sized occupancy panels."""
import hashlib
import json
from pathlib import Path

from research_gym.scripts import arc_neural_cyclic_broadcast_v0_1 as common

DEFAULT_CONFIG = Path("configs/arc_neural_panel_fold_v0_1.json")
MODES = {"AND": 0, "OR": 1, "XOR": 2}
Refusal = common.Refusal
BASE_KEYS = {"orientation", "panel_count", "operator"}


class LearnedPanelFold(common.ProgramFamily):
    def __init__(self, runtime, config):
        super().__init__(config)
        self.runtime = runtime
        self.fold_cache = {}

    def programs(self):
        return [{"orientation": orientation, "panel_count": count, "operator": operator}
                for orientation in self.config["grammar"]["orientations"]
                for count in self.config["grammar"]["panel_counts"]
                for operator in self.config["grammar"]["operators"]]

    def validate_spec(self, program, mapped=False):
        expected = BASE_KEYS | ({"mapping"} if mapped else set())
        if not isinstance(program, dict) or set(program) != expected:
            raise Refusal("invalid_program")
        if (type(program["orientation"]) is not int
                or program["orientation"] not in self.config["grammar"]["orientations"]
                or type(program["panel_count"]) is not int
                or program["panel_count"] not in self.config["grammar"]["panel_counts"]
                or program["operator"] not in self.config["grammar"]["operators"]):
            raise Refusal("invalid_program")
        if mapped:
            mapping = program["mapping"]
            if (not isinstance(mapping, dict) or set(mapping) != {"0", "1"}
                    or any(type(v) is not int or not 0 <= v <= 9 for v in mapping.values())
                    or mapping["0"] == mapping["1"]):
                raise Refusal("invalid_output_mapping")

    def frame(self, grid, program):
        canonical = common.orient(common.checked_grid(grid), program["orientation"])
        count = program["panel_count"]
        if len(canonical[0]) % count or len(canonical[0]) < count:
            raise Refusal("unequal_or_empty_panels")
        return canonical, len(canonical[0]) // count

    def fold(self, operand_bits, operator, force_step=None):
        bits = tuple(operand_bits)
        if (len(bits) not in self.config["grammar"]["panel_counts"]
                or any(type(bit) is not int or bit not in (0, 1) for bit in bits)
                or operator not in MODES):
            raise Refusal("invalid_fold_operands")
        count = 2 * len(bits)
        if force_step is not None and (type(force_step) is not int or not 0 <= force_step < count):
            raise ValueError("Force step must identify an executed transition")
        key = (operator, bits)
        if force_step is None and key in self.fold_cache:
            return self.fold_cache[key]
        instructions = [(2, 0, MODES[operator]), (0, bits[0], 0)]
        for bit in bits[1:]:
            instructions.extend([(1, bit, 0), (3, 0, 0)])
        state = 0
        states = bytearray([state])
        event = {"operand_bits": list(bits), "operator": operator, "force_step": force_step,
                 "scheduled_semantic_steps": count}
        for index, (op, bit, mode) in enumerate(instructions):
            try:
                state = self.runtime.step(state, op, bit, mode, force=index == force_step)
            except common.base.Unsupported as exc:
                event.update(states_hex=states.hex(), state_sha256=hashlib.sha256(states).hexdigest(),
                             logical_semantic_steps=index + 1, failed_step=index, refusal=str(exc))
                raise Refusal(str(exc), event) from exc
            states.append(state)
        event.update(states_hex=states.hex(), state_sha256=hashlib.sha256(states).hexdigest(),
                     logical_semantic_steps=count, final_state=state, prediction=state // 6)
        if force_step is None:
            self.fold_cache[key] = event
        return event

    def classes(self, grid, program, force_pixel=None, force_step=None):
        self.validate_spec(program)
        canonical, width = self.frame(grid, program)
        height, count = len(canonical), program["panel_count"]
        steps = height * width * 2 * count
        if steps > self.config["runtime"]["maximum_semantic_steps_per_program"]:
            raise Refusal("program_semantic_step_budget_exceeded")
        if ((force_pixel is None) != (force_step is None)
                or force_pixel is not None and (type(force_pixel) is not int
                                                or not 0 <= force_pixel < height * width)):
            raise ValueError("Intervention must identify a pixel and transition")
        trace = {"pixel_folds": [], "logical_semantic_steps": 0,
                 "scheduled_semantic_steps": steps, "canonical_output_shape": [height, width]}
        labels = []
        for row in range(height):
            label_row = []
            for column in range(width):
                bits = [int(canonical[row][panel * width + column] != 0) for panel in range(count)]
                try:
                    event = self.fold(bits, program["operator"],
                                      force_step if row * width + column == force_pixel else None)
                except Refusal as exc:
                    failed = exc.trace or {}
                    trace["pixel_folds"].append({"row": row, "column": column, **failed})
                    trace["logical_semantic_steps"] += failed.get("logical_semantic_steps", 0)
                    trace["refusal"] = str(exc)
                    raise Refusal(str(exc), trace) from exc
                trace["pixel_folds"].append({"row": row, "column": column, **event})
                trace["logical_semantic_steps"] += event["logical_semantic_steps"]
                label_row.append(event["prediction"])
            labels.append(label_row)
        return labels, trace

    def draw(self, grid, program, unused_config=None, with_trace=False,
             force_pixel=None, force_step=None):
        self.validate_spec(program, mapped=True)
        bare = {key: program[key] for key in BASE_KEYS}
        labels, trace = self.classes(grid, bare, force_pixel, force_step)
        # The predicted class, not requested exact Boolean semantics, selects each color.
        output = [[program["mapping"][str(label)] for label in row] for row in labels]
        return common.orient(output, program["orientation"], inverse=True), trace if with_trace else None

    def fit(self, pairs, unused_config=None):
        if not pairs:
            return None, "no_training_demonstrations", 0
        try:
            for pair in pairs:
                if not isinstance(pair, dict) or "input" not in pair or "output" not in pair:
                    raise Refusal("incomplete_demonstration")
                common.checked_grid(pair["input"])
                common.checked_grid(pair["output"])
        except Refusal as exc:
            return None, str(exc), 0
        candidates = self.programs()
        if len(candidates) > self.config["grammar"]["maximum_program_candidates"]:
            return None, "program_budget_exceeded", 0
        retained = []
        for bare in candidates:
            mapping = {}
            consistent = True
            try:
                for pair in pairs:
                    canonical, width = self.frame(pair["input"], bare)
                    target = common.orient(pair["output"], bare["orientation"])
                    if len(target) != len(canonical) or len(target[0]) != width:
                        consistent = False
                        break
                    labels, _ = self.classes(pair["input"], bare)
                    for label_row, target_row in zip(labels, target):
                        for label, color in zip(label_row, target_row):
                            key = str(label)
                            if key in mapping and mapping[key] != color:
                                consistent = False
                            mapping[key] = color
            except Refusal:
                consistent = False
            if (consistent and set(mapping) == {"0", "1"} and mapping["0"] != mapping["1"]):
                retained.append({**bare, "mapping": mapping})
        if not retained:
            return None, "no_consistent_program", len(candidates)
        return {"programs": retained}, None, len(candidates)


def load_config(path=DEFAULT_CONFIG):
    return json.loads(Path(path).read_text(encoding="utf-8"))
