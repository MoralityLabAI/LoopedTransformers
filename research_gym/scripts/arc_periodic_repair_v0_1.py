"""Input-only periodic reconstruction with supervised mask selection."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys

from research_gym.scripts.arc_visible_composition_v0_1 import freeze, select_rows, sha

LIMITS = {"maximum_grid_height":30,"maximum_grid_width":30}


def infer_mask(grid, mask, config):
    freeze([grid], LIMITS)
    height, width = len(grid), len(grid[0])
    missing = [(r,c) for r in range(height) for c in range(width) if grid[r][c] == mask]
    if not missing:
        return None, "mask_absent"
    spec = config["hypotheses"]
    observed = [(r,c,grid[r][c]) for r in range(height) for c in range(width) if grid[r][c] != mask]
    predictions = {}
    for ph in range(1,min(spec["maximum_period"],height//spec["minimum_repetitions_per_axis"])+1):
        for pw in range(1,min(spec["maximum_period"],width//spec["minimum_repetitions_per_axis"])+1):
            residues = {}
            valid = True
            for r,c,color in observed:
                key = (r%ph,c%pw)
                if key not in residues:
                    residues[key] = {"color":color,"cells":[]}
                elif residues[key]["color"] != color:
                    valid = False
                    break
                residues[key]["cells"].append([r,c])
            if not valid or len(residues) != ph*pw:
                continue
            if any(len(item["cells"]) < spec["minimum_known_support_per_residue"] for item in residues.values()):
                continue
            output = [list(row) for row in grid]
            events = []
            for r,c in missing:
                exemplar = residues[(r%ph,c%pw)]
                output[r][c] = exemplar["color"]
                events.append({"cell":[r,c],"predicted_color":exemplar["color"],
                               "support_cells":exemplar["cells"]})
            key = tuple(tuple(row) for row in output)
            if key not in predictions:
                predictions[key] = {"output":output,"mask_color":mask,"witness_periods":[],
                                    "trace_period":[ph,pw],"events":events}
            predictions[key]["witness_periods"].append([ph,pw])
    if not predictions:
        return None, "no_supported_period"
    if len(predictions) != 1:
        return None, "period_prediction_disagreement"
    return next(iter(predictions.values())), None


def fit(pairs, config):
    if not pairs:
        return None, "no_training_demonstrations"
    masks = []
    for mask in config["hypotheses"]["mask_colors"]:
        valid = True
        for pair in pairs:
            prediction, _ = infer_mask(pair["input"],mask,config)
            if prediction is None or prediction["output"] != pair["output"]:
                valid = False
                break
        if valid:
            masks.append(mask)
    if not masks:
        return None, "no_consistent_mask_rule"
    return {"algorithm":"supported_period_consensus","mask_colors":masks}, None


def execute(grid, rule, config):
    predictions = []
    for mask in rule["mask_colors"]:
        prediction, reason = infer_mask(grid,mask,config)
        if prediction is None:
            return None, "surviving_mask_refused:" + reason
        predictions.append(prediction)
    if not predictions:
        return None, "empty_rule"
    if any(p["output"] != predictions[0]["output"] for p in predictions[1:]):
        return None, "mask_prediction_disagreement"
    return {"output":predictions[0]["output"],"mask_certificates":predictions}, None


def verify_trace(grid, prediction, config):
    """Check each recorded write using input cells, without rerunning period search."""
    for certificate in prediction["mask_certificates"]:
        mask = certificate["mask_color"]
        ph,pw = certificate["trace_period"]
        spec = config["hypotheses"]
        if not (1 <= ph <= min(spec["maximum_period"],len(grid)//spec["minimum_repetitions_per_axis"])
                and 1 <= pw <= min(spec["maximum_period"],len(grid[0])//spec["minimum_repetitions_per_axis"])):
            raise ValueError("Invalid certificate period")
        expected = {(r,c) for r in range(len(grid)) for c in range(len(grid[0])) if grid[r][c] == mask}
        actual = set()
        output = [list(row) for row in grid]
        for event in certificate["events"]:
            r,c = event["cell"]
            if (r,c) not in expected or (r,c) in actual:
                raise ValueError("Unexpected or repeated write")
            actual.add((r,c))
            supports = {tuple(cell) for cell in event["support_cells"]}
            if len(supports) < spec["minimum_known_support_per_residue"]:
                raise ValueError("Insufficient independent support")
            for y,x in supports:
                if not (0 <= y < len(grid) and 0 <= x < len(grid[0])):
                    raise ValueError("Support out of bounds")
                if grid[y][x] == mask or grid[y][x] != event["predicted_color"] or (y%ph,x%pw) != (r%ph,c%pw):
                    raise ValueError("Invalid support")
            output[r][c] = event["predicted_color"]
        if not expected or actual != expected or output != certificate["output"] or output != prediction["output"]:
            raise ValueError("Incomplete or incorrect trace")
    if not prediction["mask_certificates"]:
        raise ValueError("No certificate")
    return True


def evaluate(pairs, config, baseline_fn):
    rule, reason = fit(pairs,config)
    traces = []
    if rule is not None:
        for pair in pairs:
            prediction, error = execute(pair["input"],rule,config)
            if prediction is None or prediction["output"] != pair["output"]:
                raise RuntimeError("Full-fit replay failed:" + str(error))
            verify_trace(pair["input"],prediction,config)
            traces.append(prediction)
    folds = []
    for omitted in range(len(pairs)):
        fold_rule, fit_reason = fit(pairs[:omitted]+pairs[omitted+1:],config)
        prediction, inference_reason = execute(pairs[omitted]["input"],fold_rule,config) if fold_rule else (None,None)
        if prediction:
            verify_trace(pairs[omitted]["input"],prediction,config)
        folds.append({"omitted_pair_index":omitted,"rule":fold_rule,"fit_refusal_reason":fit_reason,
                      "inference_refusal_reason":inference_reason,
                      "exact":prediction is not None and prediction["output"] == pairs[omitted]["output"]})
    baseline = []
    for pair in pairs:
        try:
            output = baseline_fn([list(row) for row in pair["input"]])
            baseline.append({"exact":output == pair["output"],"error":None})
        except (ValueError,TypeError,IndexError,KeyError,RuntimeError) as exc:
            baseline.append({"exact":False,"error":type(exc).__name__})
    return {"rule":rule,"refusal_reason":reason,"full_fit_exact":rule is not None,"traces":traces,
            "omitted_demo_folds":folds,
            "all_omitted_demonstrations_exact":len(pairs)>=2 and all(f["exact"] for f in folds),
            "baseline_all_demonstrations_exact":all(item["exact"] for item in baseline),"baseline_demonstrations":baseline}


def run(config_path):
    config = json.loads(config_path.read_text())
    prior_path = Path(config["prior_registration"])
    if sha(prior_path) != config["prior_registration_sha256"]:
        raise RuntimeError("Prior registration changed")
    prior = json.loads(prior_path.read_text())
    root = Path(config["source_root"])
    paths = {key:root/prior[key]["path"] for key in ("source","baseline","catalog")}
    for key,path in paths.items():
        if sha(path) != prior[key]["sha256"]:
            raise RuntimeError("Frozen input mismatch:"+key)
    baseline = json.loads(paths["baseline"].read_text())
    if baseline["split"] != "training" or baseline["evaluation_target_leakage"]:
        raise RuntimeError("Invalid training baseline")
    with paths["source"].open(encoding="utf-8") as source:
        rows = select_rows((json.loads(line) for line in source if line.strip()),
                           {r["source_index"] for r in baseline["failures"]})
    spec = importlib.util.spec_from_file_location("arc_periodic_frozen_catalog",paths["catalog"])
    catalog = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = catalog
    spec.loader.exec_module(catalog)
    results = []
    for row in rows:
        result = evaluate(row["pairs"],config,catalog._repair_large_grid_from_vertical_periodicity)
        result.update(canonical_sha256=row["canonical_sha256"],source_indices=row["source_indices"])
        results.append(result)
    for key,path in paths.items():
        if sha(path) != prior[key]["sha256"]:
            raise RuntimeError("Input changed during evaluation:"+key)
    accepted = [r for r in results if r["full_fit_exact"] and r["all_omitted_demonstrations_exact"]]
    return {"schema":config["schema"],"status":"complete","registration_sha256":sha(config_path),
            "inputs":{key:{"path":str(path),"sha256":sha(path)} for key,path in paths.items()},
            "selected_tasks":len(rows),"full_fit_exact_tasks":sum(r["full_fit_exact"] for r in results),
            "all_omitted_demonstrations_exact_tasks":len(accepted),
            "baseline_all_demonstrations_exact_tasks":sum(r["baseline_all_demonstrations_exact"] for r in results),
            "accepted_teacher_source_indices":[r["source_indices"] for r in accepted],
            "refusal_reasons":dict(Counter(r["refusal_reason"] for r in results if not r["full_fit_exact"])),
            "results":results,"official_rows_evaluated":0,"protected_evaluation_accessed":False,
            "decision":"fit_teacher_candidates_available" if accepted else "no_crossvalidated_teacher_candidates",
            "boundaries":config["boundaries"]}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=Path("configs/arc_periodic_repair_v0_1.json"))
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    path=Path(json.loads(args.config.read_text())["outputs"]["result"])
    if not args.verify and path.exists():
        raise RuntimeError("Refusing to overwrite results")
    result=run(args.config)
    if args.verify:
        if json.loads(path.read_text()) != result:
            raise RuntimeError("Full rerun differs")
        print(json.dumps({"status":"full_rerun_exact","result_sha256":sha(path)}))
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("x",encoding="utf-8") as output:
            json.dump(result,output,indent=2,sort_keys=True)
            output.write("\n")
        print(json.dumps({k:v for k,v in result.items() if k not in ("inputs","results","boundaries")}))


if __name__ == "__main__":
    main()
