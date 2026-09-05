"""Depth-bounded symbolic object-rule induction with literal tree execution."""
import argparse
import json
from pathlib import Path
from research_gym.scripts import arc_object_rules_v0_1 as base


class BudgetExceeded(Exception):
    pass


def fit(pairs, config):
    try:
        examples = base.training_objects(pairs)
    except base.Unsupported as exc:
        return None, str(exc), 0
    signatures = {}
    for features, color in examples:
        key = tuple(sorted(features.items()))
        if key in signatures and signatures[key] != color:
            return None, "contradictory_feature_labels", 0
        signatures[key] = color
    candidates = base.predicates(config)
    cache = {}
    states = 0

    def solve(indices, remaining):
        nonlocal states
        key = (indices, remaining)
        if key in cache:
            return cache[key]
        states += 1
        if states > config["tree_search"]["maximum_recursive_states"]:
            raise BudgetExceeded()
        labels = {examples[i][1] for i in indices}
        if len(labels) == 1:
            node = {"color": next(iter(labels))}
            cache[key] = node
            return node
        if remaining == 0:
            cache[key] = None
            return None
        partitions = set()
        for predicate in candidates:
            yes = tuple(i for i in indices if base.branch(examples[i][0], predicate))
            if not yes or len(yes) == len(indices):
                continue
            if yes in partitions:
                continue
            partitions.add(yes)
            yes_set = set(yes)
            no = tuple(i for i in indices if i not in yes_set)
            false_node = solve(no, remaining-1)
            if false_node is None:
                continue
            true_node = solve(yes, remaining-1)
            if true_node is not None:
                node = {"predicate": predicate, "false": false_node, "true": true_node}
                cache[key] = node
                return node
        cache[key] = None
        return None

    try:
        for depth in range(config["tree_search"]["maximum_depth"]+1):
            tree = solve(tuple(range(len(examples))), depth)
            if tree is not None:
                rule = {"kind": "constant", "color":tree["color"]} if "color" in tree else {"kind":"tree","root":tree}
                return rule, None, states
    except BudgetExceeded:
        return None, "recursive_state_budget", states-1
    return None, "no_consistent_registered_tree", states


def execute(source, rule):
    _, parts = base.objects(source)
    output = [list(row) for row in source]
    events = []
    for index, part in enumerate(parts):
        node = {"color":rule["color"]} if rule["kind"] == "constant" else rule["root"]
        decisions = []
        while "color" not in node:
            test = base.branch(part["features"], node["predicate"])
            decisions.append({"predicate":node["predicate"], "result":test})
            node = node["true" if test else "false"]
        color = node["color"]
        if type(color) is not int or not 0 <= color <= 9:
            raise ValueError("Invalid learned color")
        for r,c in part["cells"]:
            output[r][c] = color
        events.append({"object_index":index, "features":part["features"],
                       "cells":[list(cell) for cell in part["cells"]],
                       "decisions":decisions, "predicted_color":color})
    return output, events


def evaluate(pairs, config):
    rule, reason, states = fit(pairs, config)
    traces = []
    if rule is not None:
        for pair in pairs:
            output, events = execute(pair["input"], rule)
            if output != pair["output"]:
                raise RuntimeError("Full-fit tree replay failed")
            traces.append({"events":events,"output":output})
    folds = []
    for omitted in range(len(pairs)):
        fold_rule, fold_reason, fold_states = fit(pairs[:omitted]+pairs[omitted+1:], config)
        predicted = execute(pairs[omitted]["input"],fold_rule)[0] if fold_rule is not None else None
        folds.append({"omitted_pair_index":omitted,"rule":fold_rule,"refusal_reason":fold_reason,
                      "recursive_states":fold_states,
                      "exact":predicted is not None and predicted == pairs[omitted]["output"]})
    return {"rule":rule, "refusal_reason":reason, "recursive_states":states,
            "full_fit_exact":rule is not None, "full_fit_traces":traces,
            "omitted_demo_folds":folds,
            "all_omitted_demonstrations_exact":len(pairs)>=2 and all(f["exact"] for f in folds)}


def run(config_path):
    config = json.loads(config_path.read_text())
    if base.sha(Path(config["predecessor"]["registration"])) != config["predecessor"]["sha256"]:
        raise RuntimeError("Predecessor registration changed")
    return base.run(config_path, evaluator=evaluate)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=Path("configs/arc_object_rules_v0_2.json"))
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    path = Path(config["outputs"]["result"])
    if not args.verify and path.exists():
        raise RuntimeError("Refusing to overwrite existing results")
    result = run(args.config)
    if args.verify:
        if json.loads(path.read_text()) != result:
            raise RuntimeError("Full deterministic rerun differs")
        print(json.dumps({"status":"full_rerun_exact","result_sha256":base.sha(path)}))
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("x",encoding="utf-8") as output:
            json.dump(result,output,indent=2,sort_keys=True)
            output.write("\n")
        print(json.dumps({k:v for k,v in result.items() if k not in ("results","inputs")}))


if __name__ == "__main__":
    main()
