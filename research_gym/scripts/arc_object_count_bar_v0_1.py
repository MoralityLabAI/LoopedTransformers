"""Ambiguity-aware object counting into a learned one-dimensional output."""
import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import importlib.util
import itertools
import json
from pathlib import Path
import sys

from research_gym.scripts.arc_visible_composition_v0_1 import freeze, select_rows, sha

LIMITS={"maximum_grid_height":30,"maximum_grid_width":30}


class Unsupported(ValueError):
    pass


@dataclass(frozen=True)
class Component:
    color: int
    cells: tuple
    height: int
    width: int

    @property
    def area(self):
        return len(self.cells)


@lru_cache(maxsize=2048)
def _components(grid):
    height,width=len(grid),len(grid[0])
    seen=set()
    found=[]
    for r in range(height):
        for c in range(width):
            if grid[r][c]==0 or (r,c) in seen:
                continue
            color=grid[r][c]
            todo=[(r,c)]
            seen.add((r,c))
            cells=[]
            while todo:
                y,x=todo.pop()
                cells.append((y,x))
                for yy,xx in ((y-1,x),(y+1,x),(y,x-1),(y,x+1)):
                    if 0<=yy<height and 0<=xx<width and (yy,xx) not in seen and grid[yy][xx]==color:
                        seen.add((yy,xx))
                        todo.append((yy,xx))
            ys,xs=zip(*cells)
            found.append(Component(color,tuple(sorted(cells)),max(ys)-min(ys)+1,max(xs)-min(xs)+1))
    return tuple(found)


def selected(grid,selector):
    frozen=freeze([grid],LIMITS)[0]
    predicates={"all":lambda p:True,
                "non_singleton":lambda p:p.area>1,
                "area_four":lambda p:p.area==4,
                "solid_rectangle":lambda p:p.area==p.height*p.width,
                "solid_square":lambda p:p.height==p.width and p.area==p.height*p.width,
                "two_by_two":lambda p:p.height==p.width==2 and p.area==4}
    if selector not in predicates:
        raise ValueError("Unknown selector")
    return tuple(p for p in _components(frozen) if predicates[selector](p))


def draw(grid,program,config,with_trace=False):
    parts=selected(grid,program["selector"])
    if not 1<=len(parts)<=config["grammar"]["maximum_output_length"]:
        raise Unsupported("unsupported_object_count")
    if program["kind"]=="uniform":
        ordered=parts
        labels=[program["symbol"]]*len(parts)
    elif program["kind"]=="by_color":
        if set(p.color for p in parts)-set(program["order"]):
            raise Unsupported("unknown_selected_color")
        ordered=tuple(p for color in program["order"] for p in parts if p.color==color)
        labels=[program["mapping"][str(p.color)] for p in ordered]
    else:
        raise ValueError("Unknown program kind")
    if any(type(value) is not int or not 0<=value<=9 for value in labels):
        raise ValueError("Invalid output symbol")
    if program["orientation"]=="row":
        output=[labels]
    elif program["orientation"]=="column":
        output=[[value] for value in labels]
    else:
        raise ValueError("Unknown output orientation")
    trace=[{"output_index":i,"input_color":part.color,"input_cells":[list(cell) for cell in part.cells],
            "symbol":label} for i,(part,label) in enumerate(zip(ordered,labels))] if with_trace else None
    return output,trace


def fit(pairs,config):
    if not pairs:
        return None,"no_training_demonstrations",0
    alphabet=set()
    lengths=[]
    for pair in pairs:
        target=pair["output"]
        freeze([pair["input"],target],LIMITS)
        if len(target)!=1 and len(target[0])!=1:
            return None,"target_not_bar",0
        alphabet.update(value for row in target for value in row)
        lengths.append(len(target)*len(target[0]))
    if len(alphabet)>config["grammar"]["maximum_output_symbols"]:
        return None,"too_many_output_symbols",0
    alphabet=sorted(alphabet)
    retained=[]
    attempts=0
    for selector in config["grammar"]["selectors"]:
        selections=[selected(pair["input"],selector) for pair in pairs]
        if any(len(parts)!=length or not 1<=length<=config["grammar"]["maximum_output_length"]
               for parts,length in zip(selections,lengths)):
            continue
        colors=sorted({p.color for parts in selections for p in parts})
        for orientation in config["grammar"]["orientations"]:
            candidates=[{"selector":selector,"orientation":orientation,"kind":"uniform","symbol":symbol}
                        for symbol in alphabet]
            if len(colors)<=config["grammar"]["maximum_group_colors"]:
                for order in itertools.permutations(colors):
                    for symbols in itertools.product(alphabet,repeat=len(colors)):
                        if len(set(symbols))<2:
                            continue
                        candidates.append({"selector":selector,"orientation":orientation,"kind":"by_color",
                                           "order":list(order),"mapping":dict(zip(map(str,colors),symbols))})
            for program in candidates:
                if attempts>=config["grammar"]["maximum_program_attempts"]:
                    return None,"program_budget_exceeded",attempts
                attempts+=1
                if all(draw(pair["input"],program,config)[0]==pair["output"] for pair in pairs):
                    retained.append(program)
    return ({"programs":retained},None,attempts) if retained else (None,"no_consistent_program",attempts)


def execute(grid,rule,config):
    if not rule["programs"]:
        return None,"empty_version_space"
    consensus=None
    for program in rule["programs"]:
        try:
            output,_=draw(grid,program,config)
        except Unsupported as exc:
            return None,str(exc)
        if consensus is None:
            consensus=output
        elif consensus!=output:
            return None,"program_prediction_disagreement"
    return consensus,None


def evaluate(pairs,config,baseline_synthesizer=None,learner=None,executor=None,tracer=None):
    learner,executor,tracer=learner or fit,executor or execute,tracer or draw
    rule,reason,attempts=learner(pairs,config)
    traces=[]
    baseline={"status":"not_run_unaccepted"}
    if rule is not None:
        for pair in pairs:
            output,error=executor(pair["input"],rule,config)
            if output!=pair["output"]:
                raise RuntimeError("Full-fit consensus failed:"+str(error))
            replay,trace=tracer(pair["input"],rule["programs"][0],config,True)
            if replay!=output:
                raise RuntimeError("Trace replay mismatch")
            traces.append({"output":output,"events":trace})
        if baseline_synthesizer:
            try:
                fn,trace=baseline_synthesizer([(pair["input"],pair["output"]) for pair in pairs])
                if not all(fn([row[:] for row in pair["input"]])==pair["output"] for pair in pairs):
                    raise RuntimeError("Catalog fit did not replay")
                baseline={"status":"exact_visible_fit","program_id":trace.program_id}
            except ValueError as exc:
                baseline={"status":"refused","error":str(exc)}
    folds=[]
    for omitted in range(len(pairs)):
        learned,fit_reason,fold_attempts=learner(pairs[:omitted]+pairs[omitted+1:],config)
        output,error=executor(pairs[omitted]["input"],learned,config) if learned else (None,None)
        folds.append({"omitted_pair_index":omitted,"rule":learned,"fit_refusal_reason":fit_reason,
                      "inference_refusal_reason":error,"program_attempts":fold_attempts,"prediction":output,
                      "exact":output is not None and output==pairs[omitted]["output"]})
    return {"rule":rule,"refusal_reason":reason,"program_attempts":attempts,"full_fit_exact":rule is not None,
            "canonical_traces":traces,"omitted_demo_folds":folds,
            "all_omitted_demonstrations_exact":len(pairs)>=2 and all(f["exact"] for f in folds),
            "current_catalog_baseline":baseline}


def run(config_path,evaluator=None):
    evaluator=evaluator or evaluate
    config=json.loads(config_path.read_text())
    prior_path=Path(config["prior_registration"])
    if sha(prior_path)!=config["prior_registration_sha256"]:
        raise RuntimeError("Prior registration changed")
    prior=json.loads(prior_path.read_text())
    paths={key:Path(config["source_root"])/prior[key]["path"] for key in ("source","baseline","catalog")}
    for key,path in paths.items():
        if sha(path)!=prior[key]["sha256"]:
            raise RuntimeError("Frozen input mismatch:"+key)
    baseline=json.loads(paths["baseline"].read_text())
    if baseline["split"]!="training" or baseline["evaluation_target_leakage"]:
        raise RuntimeError("Invalid training baseline")
    with paths["source"].open(encoding="utf-8") as source:
        rows=select_rows((json.loads(line) for line in source if line.strip()),
                         {r["source_index"] for r in baseline["failures"]})
    spec=importlib.util.spec_from_file_location("arc_count_bar_frozen_catalog",paths["catalog"])
    catalog=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=catalog
    spec.loader.exec_module(catalog)
    results=[]
    for row in rows:
        result=evaluator(row["pairs"],config,catalog.synthesize_arc_with_trace)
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
    parser.add_argument("--config",type=Path,default=Path("configs/arc_object_count_bar_v0_1.json"))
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
