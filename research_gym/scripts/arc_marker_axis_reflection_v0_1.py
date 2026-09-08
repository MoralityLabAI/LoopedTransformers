"""Reflect a foreground across its marker boundary, with learned background fill."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
from research_gym.scripts import arc_object_count_bar_v0_1 as base


@lru_cache(maxsize=2048)
def geometry(grid, marker):
    height,width = len(grid),len(grid[0])
    markers = tuple((r,c) for r,row in enumerate(grid) for c,value in enumerate(row) if value == marker)
    foreground = tuple((r,c,value) for r,row in enumerate(grid) for c,value in enumerate(row)
                       if value not in (0,marker))
    if not markers:
        raise base.Unsupported("marker_absent")
    if not foreground:
        raise base.Unsupported("foreground_absent")
    candidates = []
    for orientation,index in (("row",0),("column",1)):
        coordinates = {point[index] for point in markers}
        if len(coordinates) != 1:
            continue
        line = next(iter(coordinates))
        along = sorted(point[1-index] for point in markers)
        if along != list(range(along[0],along[-1]+1)):
            continue
        values = [point[index] for point in foreground]
        if max(values) < line:
            side = -1
        elif min(values) > line:
            side = 1
        else:
            continue
        axis2 = 2*line+side
        writes = []
        valid = True
        for r,c,color in foreground:
            rr,cc = (axis2-r,c) if orientation == "row" else (r,axis2-c)
            if not (0 <= rr < height and 0 <= cc < width):
                valid = False
                break
            writes.append((r,c,rr,cc,color))
        if not valid or not set(markers) <= {(rr,cc) for _,_,rr,cc,_ in writes}:
            continue
        candidates.append((orientation,axis2,side,tuple(writes)))
    if not candidates:
        raise base.Unsupported("no_supported_marker_boundary")
    return foreground,markers,tuple(candidates)


def draw(grid, program, config, with_trace=False):
    frozen = base.freeze([grid],base.LIMITS)[0]
    marker,fill = program["marker_color"],program["fill_color"]
    if marker not in config["grammar"]["marker_colors"] or fill not in config["grammar"]["fill_colors"]:
        raise ValueError("Unregistered program colors")
    foreground,markers,candidates = geometry(frozen,marker)
    consensus = None
    traces = [] if with_trace else None
    for orientation,axis2,side,writes in candidates:
        output = [[fill]*len(frozen[0]) for _ in frozen]
        for r,c,color in foreground:
            output[r][c] = color
        for _,_,rr,cc,color in writes:
            output[rr][cc] = color
        if consensus is None:
            consensus = output
        elif consensus != output:
            raise base.Unsupported("boundary_prediction_disagreement")
        if with_trace:
            traces.append({"orientation":orientation,"axis2":axis2,"foreground_side":side,
                           "marker_color":marker,"fill_color":fill,"markers":[list(p) for p in markers],
                           "writes":[{"input_cell":[r,c],"reflected_cell":[rr,cc],"color":color}
                                     for r,c,rr,cc,color in writes]})
    return consensus,traces


def fit(pairs, config):
    if not pairs:
        return None,"no_training_demonstrations",0
    for pair in pairs:
        base.freeze([pair["input"],pair["output"]],base.LIMITS)
        if (len(pair["input"]),len(pair["input"][0])) != (len(pair["output"]),len(pair["output"][0])):
            return None,"shape_change_unsupported",0
    attempts = 0
    retained = []
    grammar = config["grammar"]
    for marker in grammar["marker_colors"]:
        for fill in grammar["fill_colors"]:
            if attempts >= grammar["maximum_program_attempts"]:
                return None,"program_budget_exceeded",attempts
            attempts += 1
            program = {"marker_color":marker,"fill_color":fill}
            try:
                exact = all(draw(pair["input"],program,config)[0] == pair["output"] for pair in pairs)
            except base.Unsupported:
                exact = False
            if exact:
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
        elif consensus != output:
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
    parser.add_argument("--config",type=Path,default=Path("configs/arc_marker_axis_reflection_v0_1.json"))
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
