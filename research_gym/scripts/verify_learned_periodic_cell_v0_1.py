"""Verify all registered learned periodic checkpoints and aggregate without selection."""
import json
from pathlib import Path
import statistics
import torch

from research_gym.scripts import learned_periodic_cell_v0_1 as experiment


def main():
    config=json.loads(experiment.CONFIG_PATH.read_text())
    root=Path(config["outputs"]["directory"])
    output_path=root/"matched_result.json"
    if output_path.exists():
        raise RuntimeError("Refusing to overwrite aggregate")
    corpus=Path(config["outputs"]["corpus"])
    cases=[json.loads(line) for line in corpus.read_text().splitlines()]
    if cases != experiment.make_cases(config):
        raise RuntimeError("Corpus does not match registered generator")
    baseline_path=root/"exact_baseline.json"
    baseline=json.loads(baseline_path.read_text())
    hypotheses,rows,input_hashes=experiment.load_context(config)
    exact_table=[experiment.teacher(h) for h in experiment.all_histograms()]
    if experiment.evaluate(exact_table,cases,rows,hypotheses) != baseline["result"]:
        raise RuntimeError("Exact baseline does not reproduce")
    if baseline["registration_sha256"] != experiment.sha(experiment.CONFIG_PATH) or baseline["corpus_sha256"] != experiment.sha(corpus) or baseline["inputs"] != input_hashes:
        raise RuntimeError("Baseline provenance mismatch")
    receipts=[]
    grouped={}
    for policy in config["policies"]:
        results=[]
        for seed in config["seeds"]:
            metrics_path,checkpoint_path=experiment.paths(config,policy,seed)
            metrics=json.loads(metrics_path.read_text())
            if metrics["policy"] != policy or metrics["seed"] != seed:
                raise RuntimeError("Run identity mismatch")
            if metrics["source_sha256"] != experiment.sha(Path(experiment.__file__)) or metrics["baseline_sha256"] != experiment.sha(baseline_path):
                raise RuntimeError("Run source/baseline changed")
            x,_=experiment.training_rows(config)
            expected_steps=config["training"]["epochs"]*((len(x)+config["training"]["batch_size"]-1)//config["training"]["batch_size"])
            model=experiment.Cell(config,policy)
            if metrics["optimizer_steps"] != expected_steps or len(metrics["epoch_losses"]) != config["training"]["epochs"] or metrics["training_rows"] != len(x):
                raise RuntimeError("Registered training schedule mismatch")
            if metrics["parameters"] != sum(p.numel() for p in model.parameters()):
                raise RuntimeError("Parameter count mismatch")
            if metrics["official_rows_evaluated"] != 0 or metrics["protected_evaluation_accessed"] is not False:
                raise RuntimeError("Boundary declaration mismatch")
            receipt=experiment.verify(config,policy,seed)
            local=metrics["local"]
            evaluation=metrics["evaluation"]
            gates={"supported_color_accuracy":local["supported_color_accuracy"]==1,
                   "unseen_dense_false_accepts":local["unseen_dense_false_accepts"]==0,
                   "synthetic_complete_grid_accuracy":evaluation["synthetic_complete_grid_accuracy"]==1,
                   "synthetic_refusal_accuracy":evaluation["synthetic_refusal_accuracy"]==1,
                   "arc_not_worse_than_exact_periodic_baseline":evaluation["arc_all_demo_exact_tasks"]>=baseline["result"]["arc_all_demo_exact_tasks"]}
            if gates != metrics["gates"]:
                raise RuntimeError("Reported gates disagree with metrics")
            receipt.update(checkpoint_sha256=experiment.sha(checkpoint_path),
                           all_registered_gates_passed=all(gates.values()),
                           exhaustive_semantics_exact=local["exact_count"]==59049)
            receipts.append(receipt)
            results.append(metrics)
            print(json.dumps(receipt),flush=True)
        grouped[policy]={"seeds":config["seeds"],"parameters":results[0]["parameters"],
                         "supported_color_accuracy_mean":statistics.mean(r["local"]["supported_color_accuracy"] for r in results),
                         "unseen_dense_false_accepts":[r["local"]["unseen_dense_false_accepts"] for r in results],
                         "exhaustive_exact_counts":[r["local"]["exact_count"] for r in results],
                         "synthetic_complete_grid_accuracy_mean":statistics.mean(r["evaluation"]["synthetic_complete_grid_accuracy"] for r in results),
                         "synthetic_refusal_accuracy_mean":statistics.mean(r["evaluation"]["synthetic_refusal_accuracy"] for r in results),
                         "arc_all_demo_exact_tasks":[r["evaluation"]["arc_all_demo_exact_tasks"] for r in results],
                         "training_seconds_total":sum(r["training_seconds"] for r in results),
                         "maximum_peak_rss_bytes":max(r["peak_rss_bytes"] for r in results)}
    aggregate={"schema":config["schema"],"status":"all_six_runs_verified",
               "registration_sha256":experiment.sha(experiment.CONFIG_PATH),
               "corpus_sha256":experiment.sha(corpus),"exact_baseline_sha256":experiment.sha(baseline_path),
               "checkpoint_receipts":receipts,"policies":grouped,
               "all_registered_gates_passed":all(r["all_registered_gates_passed"] for r in receipts),
               "all_exhaustive_local_tables_exact":all(r["exhaustive_semantics_exact"] for r in receipts),
               "architecture_superiority_established":False,
               "official_rows_evaluated":0,"protected_evaluation_accessed":False,
               "boundaries":config["boundaries"]}
    with output_path.open("x",encoding="utf-8") as output:
        json.dump(aggregate,output,indent=2,sort_keys=True)
        output.write("\n")
    print(json.dumps({k:v for k,v in aggregate.items() if k not in ("checkpoint_receipts","boundaries")}),flush=True)


if __name__ == "__main__":
    main()
