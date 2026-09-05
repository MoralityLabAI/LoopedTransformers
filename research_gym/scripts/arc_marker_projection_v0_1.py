"""Bounded instruction induction for colored marker row/column projection."""
import argparse
from collections import Counter
import importlib.util
import itertools
import json
from pathlib import Path
import sys

from research_gym.scripts.arc_visible_composition_v0_1 import freeze, select_rows, sha

LIMITS={"maximum_grid_height":30,"maximum_grid_width":30}


class Unsupported(ValueError):
    pass


def anchors(grid,config):
    freeze([grid],LIMITS)
    height,width=len(grid),len(grid[0])
    points={(r,c):grid[r][c] for r in range(height) for c in range(width) if grid[r][c] != 0}
    spec=config["grammar"]
    if not points or len(points)>spec["maximum_input_markers"]:
        raise Unsupported("marker_count")
    if any((r+dr,c+dc) in points for r,c in points for dr,dc in ((1,0),(-1,0),(0,1),(0,-1))):
        raise Unsupported("nonisolated_markers")
    colors=sorted(set(points.values()))
    if len(colors)>spec["maximum_colors"]:
        raise Unsupported("too_many_colors")
    return {color:[(r,c) for (r,c),value in points.items() if value==color] for color in colors}


def programs(colors,config):
    for choices in itertools.product(config["grammar"]["modes"],repeat=len(colors)):
        modes=dict(zip(map(str,colors),choices))
        active=[color for color in colors if modes[str(color)] != "keep"]
        if not active:
            continue
        for order in itertools.permutations(active):
            yield {"modes":modes,"order":list(order)}


def draw(grid,program,config,with_trace=False):
    markers=anchors(grid,config)
    modes=program["modes"]
    if any(str(color) not in modes for color in markers):
        raise Unsupported("unknown_color")
    if any(mode not in config["grammar"]["modes"] for mode in modes.values()):
        raise ValueError("Invalid mode")
    active={int(color) for color,mode in modes.items() if mode != "keep"}
    if set(program["order"]) != active or len(program["order"]) != len(active):
        raise ValueError("Invalid priority permutation")
    output=[list(row) for row in grid]
    trace=[{"instruction":None,"state":[row[:] for row in output]}] if with_trace else None
    for color in program["order"]:
        mode=modes[str(color)]
        cells=set()
        # Addresses come from original observations, never from generated pixels.
        for r,c in markers.get(color,[]):
            if mode in ("row","both"):
                cells.update((r,x) for x in range(len(grid[0])))
            if mode in ("column","both"):
                cells.update((y,c) for y in range(len(grid)))
        for r,c in sorted(cells):
            output[r][c]=color
        if with_trace:
            trace.append({"instruction":{"color":color,"mode":mode},
                          "original_anchors":[list(cell) for cell in markers.get(color,[])],
                          "written_cells":[list(cell) for cell in sorted(cells)],
                          "state":[row[:] for row in output]})
    return output,trace


def fit(pairs,config):
    if not pairs:
        return None,"no_training_demonstrations",0
    colors=set()
    try:
        for pair in pairs:
            source,target=pair["input"],pair["output"]
            freeze([target],LIMITS)
            if len(source)!=len(target) or len(source[0])!=len(target[0]):
                raise Unsupported("shape_change")
            found=anchors(source,config)
            if {c for row in target for c in row} - set(found) - {0}:
                raise Unsupported("new_output_color")
            colors.update(found)
        if len(colors)>config["grammar"]["maximum_colors"]:
            raise Unsupported("too_many_union_colors")
    except Unsupported as exc:
        return None,str(exc),0
    retained=[]
    attempts=0
    for program in programs(sorted(colors),config):
        if attempts>=config["grammar"]["maximum_program_attempts"]:
            # Incomplete version spaces cannot authorize consensus predictions.
            return None,"program_budget_exceeded",attempts
        attempts+=1
        if all(draw(pair["input"],program,config)[0]==pair["output"] for pair in pairs):
            retained.append(program)
    if not retained:
        return None,"no_consistent_program",attempts
    return {"known_colors":sorted(colors),"programs":retained},None,attempts


def execute(grid,rule,config):
    if not rule["programs"]:
        return None,"empty_version_space"
    consensus=None
    try:
        colors=set(anchors(grid,config))
        if colors-set(rule["known_colors"]):
            return None,"unknown_color"
        for program in rule["programs"]:
            output,_=draw(grid,program,config)
            if consensus is None:
                consensus=output
            elif consensus != output:
                return None,"program_prediction_disagreement"
    except Unsupported as exc:
        return None,str(exc)
    return consensus,None


def evaluate(pairs,config,baseline_synthesizer=None):
    rule,reason,attempts=fit(pairs,config)
    traces=[]
    baseline={"status":"not_run_unaccepted"}
    if rule is not None:
        for pair in pairs:
            output,error=execute(pair["input"],rule,config)
            if output != pair["output"]:
                raise RuntimeError("Full-fit consensus failed:"+str(error))
            replay,trace=draw(pair["input"],rule["programs"][0],config,with_trace=True)
            if replay != output:
                raise RuntimeError("Canonical trace mismatch")
            traces.append(trace)
        if baseline_synthesizer:
            try:
                fn,trace=baseline_synthesizer([(pair["input"],pair["output"]) for pair in pairs])
                exact=all(fn([list(row) for row in pair["input"]])==pair["output"] for pair in pairs)
                if not exact:
                    raise RuntimeError("Baseline synthesis did not replay")
                baseline={"status":"exact_visible_fit","program_id":trace.program_id}
            except ValueError as exc:
                baseline={"status":"refused","error":str(exc)}
    folds=[]
    for omitted in range(len(pairs)):
        learned,fit_reason,fold_attempts=fit(pairs[:omitted]+pairs[omitted+1:],config)
        output,inference_reason=execute(pairs[omitted]["input"],learned,config) if learned else (None,None)
        folds.append({"omitted_pair_index":omitted,"rule":learned,"fit_refusal_reason":fit_reason,
                      "inference_refusal_reason":inference_reason,"program_attempts":fold_attempts,
                      "prediction":output,"exact":output is not None and output==pairs[omitted]["output"]})
    return {"rule":rule,"refusal_reason":reason,"program_attempts":attempts,"full_fit_exact":rule is not None,
            "canonical_traces":traces,"omitted_demo_folds":folds,
            "all_omitted_demonstrations_exact":len(pairs)>=2 and all(f["exact"] for f in folds),
            "current_catalog_baseline":baseline}


def run(config_path):
    config=json.loads(config_path.read_text())
    prior_path=Path(config["prior_registration"])
    if sha(prior_path)!=config["prior_registration_sha256"]:
        raise RuntimeError("Prior registration changed")
    prior=json.loads(prior_path.read_text())
    root=Path(config["source_root"])
    paths={key:root/prior[key]["path"] for key in ("source","baseline","catalog")}
    for key,path in paths.items():
        if sha(path)!=prior[key]["sha256"]:
            raise RuntimeError("Frozen input mismatch:"+key)
    baseline=json.loads(paths["baseline"].read_text())
    if baseline["split"]!="training" or baseline["evaluation_target_leakage"]:
        raise RuntimeError("Invalid baseline")
    with paths["source"].open(encoding="utf-8") as source:
        rows=select_rows((json.loads(line) for line in source if line.strip()),
                         {r["source_index"] for r in baseline["failures"]})
    spec=importlib.util.spec_from_file_location("arc_marker_frozen_catalog",paths["catalog"])
    catalog=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=catalog
    spec.loader.exec_module(catalog)
    results=[]
    for row in rows:
        result=evaluate(row["pairs"],config,catalog.synthesize_arc_with_trace)
        result.update(source_indices=row["source_indices"],canonical_sha256=row["canonical_sha256"])
        results.append(result)
    for key,path in paths.items():
        if sha(path)!=prior[key]["sha256"]:
            raise RuntimeError("Input changed:"+key)
    accepted=[r for r in results if r["full_fit_exact"] and r["all_omitted_demonstrations_exact"]]
    return {"schema":config["schema"],"status":"complete","registration_sha256":sha(config_path),
            "inputs":{key:{"path":str(path),"sha256":sha(path)} for key,path in paths.items()},
            "selected_tasks":len(rows),"full_fit_exact_tasks":sum(r["full_fit_exact"] for r in results),
            "all_omitted_demonstrations_exact_tasks":len(accepted),
            "accepted_source_indices":[r["source_indices"] for r in accepted],
            "accepted_not_replayed_by_current_catalog":[r["source_indices"] for r in accepted if r["current_catalog_baseline"]["status"]=="refused"],
            "refusal_reasons":dict(Counter(r["refusal_reason"] for r in results if not r["full_fit_exact"])),
            "results":results,"official_rows_evaluated":0,"protected_evaluation_accessed":False,
            "decision":"teacher_candidates_available" if accepted else "no_crossvalidated_teacher_candidates",
            "boundaries":config["boundaries"]}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=Path("configs/arc_marker_projection_v0_1.json"))
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    path=Path(json.loads(args.config.read_text())["outputs"]["result"])
    if not args.verify and path.exists():
        raise RuntimeError("Refusing to overwrite result")
    result=run(args.config)
    if args.verify:
        if json.loads(path.read_text())!=result:
            raise RuntimeError("Full rerun differs")
        print(json.dumps({"status":"full_rerun_exact","result_sha256":sha(path)}))
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("x",encoding="utf-8") as output:
            json.dump(result,output,indent=2,sort_keys=True)
            output.write("\n")
        print(json.dumps({k:v for k,v in result.items() if k not in ("inputs","results","boundaries")}))


if __name__=="__main__":
    main()
