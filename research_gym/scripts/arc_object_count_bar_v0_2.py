"""Fixed-capacity object-count bars, preserving every consistent explanation."""
import argparse
import itertools
import json
from pathlib import Path
from research_gym.scripts import arc_object_count_bar_v0_1 as base


def draw(grid,program,config,with_trace=False):
    parts=base.selected(grid,program["selector"])
    counted=tuple(p for p in parts if program["count_color"] is None or p.color==program["count_color"])
    count=len(counted)
    capacity=program["capacity"]
    if not 1<=capacity<=config["grammar"]["maximum_output_length"] or count>capacity:
        raise base.Unsupported("count_exceeds_capacity")
    if program["mark"]==program["pad"]:
        raise ValueError("Mark and padding must differ")
    if program["placement"]=="prefix":
        labels=[program["mark"]]*count+[program["pad"]]*(capacity-count)
    elif program["placement"]=="suffix":
        labels=[program["pad"]]*(capacity-count)+[program["mark"]]*count
    else:
        raise ValueError("Unknown placement")
    if program["orientation"]=="row":
        output=[labels]
    elif program["orientation"]=="column":
        output=[[value] for value in labels]
    else:
        raise ValueError("Unknown orientation")
    trace=None
    if with_trace:
        trace=[{"count":count,"capacity":capacity,
                "counted_components":[{"color":p.color,"cells":[list(cell) for cell in p.cells]} for p in counted]}]
        trace.extend({"output_index":i,"symbol":value} for i,value in enumerate(labels))
    return output,trace


def fit(pairs,config):
    if not pairs:
        return None,"no_training_demonstrations",0
    alphabet=set()
    capacities=set()
    for pair in pairs:
        target=pair["output"]
        base.freeze([pair["input"],target],base.LIMITS)
        if len(target)!=1 and len(target[0])!=1:
            return None,"target_not_bar",0
        alphabet.update(c for row in target for c in row)
        capacities.add(len(target)*len(target[0]))
    if len(capacities)!=1:
        return None,"nonconstant_capacity",0
    if len(alphabet)>config["grammar"]["maximum_output_symbols"]:
        return None,"too_many_output_symbols",0
    capacity=next(iter(capacities))
    if capacity>config["grammar"]["maximum_output_length"]:
        return None,"unsupported_capacity",0
    retained=[]
    attempts=0
    for selector in config["grammar"]["selectors"]:
        colors=sorted({p.color for pair in pairs for p in base.selected(pair["input"],selector)})
        count_colors=[None]+(colors if len(colors)<=config["grammar"]["maximum_group_colors"] else [])
        for orientation in config["grammar"]["orientations"]:
            for placement in config["grammar"]["placements"]:
                for color in count_colors:
                    for mark,pad in itertools.permutations(sorted(alphabet),2):
                        if attempts>=config["grammar"]["maximum_program_attempts"]:
                            return None,"program_budget_exceeded",attempts
                        attempts+=1
                        program={"selector":selector,"orientation":orientation,"placement":placement,
                                 "capacity":capacity,"count_color":color,"mark":mark,"pad":pad}
                        try:
                            exact=all(draw(pair["input"],program,config)[0]==pair["output"] for pair in pairs)
                        except base.Unsupported:
                            exact=False
                        if exact:
                            retained.append(program)
    return ({"programs":retained},None,attempts) if retained else (None,"no_consistent_program",attempts)


def execute(grid,rule,config):
    if not rule["programs"]:
        return None,"empty_version_space"
    consensus=None
    for program in rule["programs"]:
        try:
            output,_=draw(grid,program,config)
        except base.Unsupported as exc:
            return None,str(exc)
        if consensus is None:
            consensus=output
        elif consensus!=output:
            return None,"program_prediction_disagreement"
    return consensus,None


def evaluate(pairs,config,baseline_synthesizer=None):
    return base.evaluate(pairs,config,baseline_synthesizer,learner=fit,executor=execute,tracer=draw)


def run(config_path):
    config=json.loads(config_path.read_text())
    if base.sha(Path(config["predecessor"]["path"]))!=config["predecessor"]["sha256"]:
        raise RuntimeError("Predecessor registration changed")
    return base.run(config_path,evaluator=evaluate)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=Path("configs/arc_object_count_bar_v0_2.json"))
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    path=Path(json.loads(args.config.read_text())["outputs"]["result"])
    if not args.verify and path.exists():
        raise RuntimeError("Refusing to overwrite result")
    result=run(args.config)
    if args.verify:
        if json.loads(path.read_text())!=result:
            raise RuntimeError("Full rerun differs")
        print(json.dumps({"status":"full_rerun_exact","result_sha256":base.sha(path)}))
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("x",encoding="utf-8") as output:
            json.dump(result,output,indent=2,sort_keys=True)
            output.write("\n")
        print(json.dumps({k:v for k,v in result.items() if k not in ("inputs","results","boundaries")}))


if __name__=="__main__":
    main()
