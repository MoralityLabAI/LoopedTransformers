"""Relational recoloring by within-input shape multiplicity, with version-space refusal."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

from research_gym.scripts import arc_object_count_bar_v0_1 as base


def normalized(cells):
    top = min(r for r,c in cells)
    left = min(c for r,c in cells)
    return tuple(sorted((r-top,c-left) for r,c in cells))


@lru_cache(maxsize=4096)
def shape_signature(cells, equivalence):
    if equivalence == "translation":
        return normalized(cells)
    if equivalence != "dihedral":
        raise ValueError("Unknown shape equivalence")
    variants = []
    for swap in (False,True):
        for row_sign in (-1,1):
            for col_sign in (-1,1):
                transformed = [(row_sign*(c if swap else r),col_sign*(r if swap else c))
                               for r,c in cells]
                variants.append(normalized(transformed))
    return min(variants)


def features(grid, program, config):
    parts = base.selected(grid,"all")
    if not parts:
        raise base.Unsupported("no_foreground_objects")
    if len(parts) > config["grammar"]["maximum_objects"]:
        raise base.Unsupported("object_budget_exceeded")
    signatures = [(shape_signature(normalized(part.cells),program["equivalence"]),
                   part.color if program["color_sensitive"] else None) for part in parts]
    groups = {}
    for index,signature in enumerate(signatures):
        groups.setdefault(signature,[]).append(index)
    return [(part,signature,tuple(groups[signature]),
             "unique" if len(groups[signature]) == 1 else "repeated")
            for part,signature in zip(parts,signatures)]


def draw(grid, program, config, with_trace=False):
    objects = features(grid,program,config)
    output = [list(row) for row in grid]
    trace = [] if with_trace else None
    for index,(part,signature,matches,label) in enumerate(objects):
        if label not in program["mapping"]:
            raise base.Unsupported("unobserved_multiplicity_class")
        color = program["mapping"][label]
        if type(color) is not int or not 1 <= color <= 9:
            raise ValueError("Invalid target color")
        for r,c in part.cells:
            output[r][c] = color
        if with_trace:
            trace.append({"object_index":index, "cells":[list(cell) for cell in part.cells],
                          "shape_signature":[list(cell) for cell in signature[0]],
                          "signature_color":signature[1], "matching_object_indices":list(matches),
                          "multiplicity":len(matches), "class":label, "output_color":color})
    return output,trace


def training_labels(pairs, config):
    labels = []
    for pair in pairs:
        source,target = pair["input"],pair["output"]
        base.freeze([source,target],base.LIMITS)
        if (len(source),len(source[0])) != (len(target),len(target[0])):
            raise base.Unsupported("shape_change_unsupported")
        if any(target[r][c] != 0 for r in range(len(source)) for c in range(len(source[0]))
               if source[r][c] == 0):
            raise base.Unsupported("background_change")
        parts = base.selected(source,"all")
        if not parts:
            raise base.Unsupported("no_foreground_objects")
        if len(parts) > config["grammar"]["maximum_objects"]:
            raise base.Unsupported("object_budget_exceeded")
        colors = []
        for part in parts:
            values = {target[r][c] for r,c in part.cells}
            if len(values) != 1:
                raise base.Unsupported("nonuniform_object_recolor")
            value = next(iter(values))
            if value == 0:
                raise base.Unsupported("foreground_erasure")
            colors.append(value)
        labels.append(colors)
    return labels


def fit(pairs, config):
    if not pairs:
        return None,"no_training_demonstrations",0
    try:
        labels = training_labels(pairs,config)
    except base.Unsupported as exc:
        return None,str(exc),0
    retained = []
    attempts = 0
    grammar = config["grammar"]
    for equivalence in grammar["shape_equivalences"]:
        for color_sensitive in grammar["color_sensitive"]:
            if attempts >= grammar["maximum_program_attempts"]:
                return None,"program_budget_exceeded",attempts
            attempts += 1
            program = {"equivalence":equivalence,"color_sensitive":color_sensitive,"mapping":{}}
            consistent = True
            for pair,colors in zip(pairs,labels):
                for (_,_,_,label),color in zip(features(pair["input"],program,config),colors):
                    if label in program["mapping"] and program["mapping"][label] != color:
                        consistent = False
                    program["mapping"][label] = color
            if grammar["require_both_classes_observed"] and set(program["mapping"]) != set(grammar["classes"]):
                consistent = False
            if grammar["require_distinct_target_colors"] and len(set(program["mapping"].values())) != 2:
                consistent = False
            if consistent:
                if not all(draw(pair["input"],program,config)[0] == pair["output"] for pair in pairs):
                    raise RuntimeError("Learned multiplicity map did not replay")
                retained.append(program)
    return ({"programs":retained},None,attempts) if retained else (None,"no_consistent_program",attempts)


def execute(grid, rule, config):
    if not rule["programs"]:
        return None,"empty_version_space"
    consensus = None
    for program in rule["programs"]:
        try:
            output,_ = draw(grid,program,config)
        except base.Unsupported as exc:
            return None,str(exc)
        if consensus is None:
            consensus = output
        elif output != consensus:
            return None,"program_prediction_disagreement"
    return consensus,None


def evaluate(pairs, config, baseline_synthesizer=None):
    return base.evaluate(pairs,config,baseline_synthesizer,learner=fit,executor=execute,tracer=draw)


def run(config_path):
    config = json.loads(config_path.read_text())
    entry = config["implementation_reuse"]
    if base.sha(Path(entry["path"])) != entry["sha256"]:
        raise RuntimeError("Frozen evaluator changed")
    result = base.run(config_path,evaluator=evaluate)
    if result["selected_tasks"] != 90:
        raise RuntimeError("Registered denominator changed")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=Path("configs/arc_shape_multiplicity_v0_1.json"))
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    path = Path(json.loads(args.config.read_text())["outputs"]["result"])
    if not args.verify and path.exists():
        raise RuntimeError("Refusing to overwrite result")
    result = run(args.config)
    if args.verify:
        if json.loads(path.read_text()) != result:
            raise RuntimeError("Full rerun differs")
        print(json.dumps({"status":"full_rerun_exact","result_sha256":base.sha(path)}))
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("x",encoding="utf-8") as output:
            json.dump(result,output,indent=2,sort_keys=True)
            output.write("\n")
        print(json.dumps({k:v for k,v in result.items() if k not in ("inputs","results","boundaries")}))


if __name__ == "__main__":
    main()
