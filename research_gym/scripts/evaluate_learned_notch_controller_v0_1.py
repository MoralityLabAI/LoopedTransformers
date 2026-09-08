"""Frozen-matrix aggregation and fit-only ARC transfer for learned placement."""
import argparse
import json
from pathlib import Path
import statistics
import torch
from research_gym.scripts import learned_notch_controller_v0_1 as cell

CONFIG = cell.CONFIG


def execute(grid, rule, model, config, teacher_config):
    if not rule["programs"]:
        return None,"empty_version_space",[]
    consensus,traces = None,[]
    for program in rule["programs"]:
        try:
            prob = cell.problem(grid,program,teacher_config)
            result = cell.rollout(prob,program,teacher_config,config,model)
        except cell.teacher.base.Unsupported as exc:
            return None,str(exc),traces
        traces.append(result)
        output = result["prediction"]
        if output is None:
            return None,result["reason"],traces
        if consensus is None:
            consensus = output
        elif output != consensus:
            return None,"program_prediction_disagreement",traces
    return consensus,None,traces


def evaluate_pairs(pairs, teacher_config, model, config):
    rule,reason,attempts = cell.teacher.fit(pairs,teacher_config)
    full = []
    for pair in pairs:
        output,error,trace = execute(pair["input"],rule,model,config,teacher_config) if rule else (None,None,[])
        full.append({"prediction":output,"exact":output is not None and output==pair["output"],
                     "reason":error,"trace":trace})
    folds = []
    for omitted,pair in enumerate(pairs):
        learned,fit_reason,fold_attempts = cell.teacher.fit(pairs[:omitted]+pairs[omitted+1:],teacher_config)
        output,error,trace = execute(pair["input"],learned,model,config,teacher_config) if learned else (None,None,[])
        folds.append({"omitted_pair_index":omitted,"rule":learned,"program_attempts":fold_attempts,
                      "fit_refusal_reason":fit_reason,"inference_refusal_reason":error,
                      "prediction":output,"exact":output is not None and output==pair["output"],"trace":trace})
    full_exact = rule is not None and all(r["exact"] for r in full)
    return {"rule":rule,"full_fit_exact":full_exact,
            "refusal_reason":reason if not rule else None if full_exact else "neural_full_fit_failure",
            "program_attempts":attempts,"demonstrations":full,"omitted_demo_folds":folds,
            "all_omitted_demonstrations_exact":len(pairs)>=2 and all(f["exact"] for f in folds),
            "current_catalog_baseline":{"status":"not_rerun_in_neural_transfer"}}


def matrix(config, root):
    values = []
    for policy in config["policies"]:
        for seed in config["seeds"]:
            metrics_path,checkpoint_path = cell.artifact_paths(config,policy,seed)
            if not metrics_path.exists() or not checkpoint_path.exists():
                raise RuntimeError("Incomplete registered matrix")
            saved = json.loads(metrics_path.read_text())
            if saved["policy"] != policy or saved["seed"] != seed:
                raise RuntimeError("Run identity mismatch")
            values.append(saved)
    return values


def aggregate(config_path=CONFIG):
    config,teacher_config,corpus,probs,preparation = cell.prepared(config_path)
    root = Path(config["outputs"]["directory"])
    values = matrix(config,root)
    torch.set_num_threads(config["training"]["torch_threads"])
    torch.use_deterministic_algorithms(True)
    results = []
    for saved in values:
        policy,seed = saved["policy"],saved["seed"]
        replay = cell.verify(policy,seed,config_path)
        _,checkpoint_path = cell.artifact_paths(config,policy,seed)
        model = cell.Controller(config,policy)
        model.load_state_dict(torch.load(checkpoint_path,map_location="cpu",weights_only=True),strict=True)
        model.eval()
        transfer = cell.teacher.base.run(
            Path(config["components"]["teacher_config"]["path"]),
            evaluator=lambda pairs,tc,baseline:evaluate_pairs(pairs,tc,model,config))
        if transfer["selected_tasks"] != 90:
            raise RuntimeError("Transfer denominator changed")
        results.append({"policy":policy,"seed":seed,"checkpoint_replay":replay,
                        "summary":saved["result"]["summary"],"local_confusion":saved["result"]["local_confusion"],
                        "parameters":saved["parameters"],"optimizer_updates":saved["optimizer_updates"],
                        "arc_transfer":transfer})
        print(json.dumps({"policy":policy,"seed":seed,"arc_exact_tasks":
                          transfer["all_omitted_demonstrations_exact_tasks"]}),flush=True)
    summaries = {}
    for policy in config["policies"]:
        subset = [r for r in results if r["policy"]==policy]
        summaries[policy] = {split:statistics.mean(r["summary"][split]["valid_placement_rate"] for r in subset)
                            for split in ("train","test","extrapolation")}
    tied = [r for r in results if r["policy"]=="tied_transformer"]
    tied_gates = {
        "test_valid_placement":all(r["summary"]["test"]["valid_placement_rate"]>=
                                  config["gates"]["all_three_tied_seeds_test_valid_placement_rate"] for r in tied),
        "extrapolation_valid_placement":all(r["summary"]["extrapolation"]["valid_placement_rate"]>=
                                           config["gates"]["all_three_tied_seeds_extrapolation_valid_placement_rate"] for r in tied),
        "arc_2454_all_folds":all(any(2454 in ids for ids in r["arc_transfer"]["accepted_source_indices"]) for r in tied),
        "checkpoint_replay":all(r["checkpoint_replay"]["status"]=="checkpoint_replay_exact" for r in results)}
    def generalization_mean(policy):
        return (summaries[policy]["test"]*config["generator"]["test_cases"]+
                summaries[policy]["extrapolation"]*config["generator"]["extrapolation_cases"])/(
                    config["generator"]["test_cases"]+config["generator"]["extrapolation_cases"])
    advantage = all(generalization_mean("tied_transformer")-generalization_mean(p)>=0.05
                    for p in ("single_visit","pooled_mlp"))
    baselines = {}
    for split in ("train","test","extrapolation"):
        rows = [r for r in preparation["baselines"] if r["split"]==split]
        baselines[split] = {"cases":len(rows),"exact_valid_placement_rate":1.0,
                            "greedy_valid_placement_rate":sum(r["greedy"]["prediction"] is not None for r in rows)/len(rows),
                            "mean_exact_expanded_states":statistics.mean(r["exact_search_nodes"] for r in rows)}
    return {"schema":"learned-notch-controller-matched-v0.1","status":"complete",
            "registration_sha256":cell.teacher.base.sha(config_path),
            "aggregation_implementation_sha256":cell.teacher.base.sha(Path(__file__)),
            "corpus_sha256":preparation["corpus_sha256"],"run_count":len(results),
            "matched_updates":len({r["optimizer_updates"] for r in results})==1,
            "parameters_within_one_percent":max(r["parameters"] for r in results)/min(r["parameters"] for r in results)<=1.01,
            "policy_mean_valid_placement_rates":summaries,"baselines":baselines,"tied_gates":tied_gates,
            "registered_loop_advantage":advantage,"promote":all(tied_gates.values()),
            "results":results,"official_rows_evaluated":0,"protected_evaluation_accessed":False,
            "boundaries":config["boundaries"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=CONFIG)
    parser.add_argument("--verify",action="store_true")
    args = parser.parse_args()
    config,_ = cell.load_config(args.config)
    path = Path(config["outputs"]["directory"])/"matched_result.json"
    if not args.verify and path.exists():
        raise RuntimeError("Refusing to overwrite aggregate")
    result = aggregate(args.config)
    if args.verify:
        if json.loads(path.read_text()) != result:
            raise RuntimeError("Aggregate replay differs")
        print(json.dumps({"status":"aggregate_replay_exact","sha256":cell.teacher.base.sha(path)}))
    else:
        cell.write_json(path,result)
        print(json.dumps({k:v for k,v in result.items() if k not in ("results","boundaries")}))


if __name__ == "__main__":
    main()

