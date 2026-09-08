"""Matched data-only training of the frozen relational placement architectures."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import statistics
import time
import torch
from torch import nn
from research_gym.scripts import relational_notch_interaction_data_v0_1 as data

parent,base,graph,teacher,forks = data.parent,data.base,data.graph,data.teacher,data.forks
CONFIG = data.CONFIG


def caches(cfg, old, old_probs, fitting, tc):
    new_probs = {c["id"]:base.problem(c["input"],c["program"],tc) for c in fitting["cases"]}
    probs = {**old_probs,**new_probs}
    mixed = [graph.labelled_graph(probs[r["case_id"]],r["state"],cfg) for r in fitting["rows"]]
    legacy = {s:parent.encoded_rows(parent.rows_for(old,s),old_probs,cfg) for s in parent.SPLITS}
    new_corpus = {"cases":fitting["cases"],"states":fitting["states"]}
    new_cache = {s:parent.encoded_rows(parent.rows_for(new_corpus,s),new_probs,cfg) for s in parent.SPLITS}
    return mixed,legacy,new_corpus,new_probs,new_cache


def confusion(model, cache, cfg):
    counts,guesses = Counter(),[]
    with torch.no_grad():
        for start in range(0,len(cache),cfg["training"]["batch_size"]):
            x,edges,pad,y = graph.batch(cache[start:start+cfg["training"]["batch_size"]])
            predicted = model(x,edges,pad)>=0
            for actual,guess in zip(y[y>=0].tolist(),predicted[y>=0].tolist()):
                counts[("tp" if guess else "fn") if actual else ("fp" if guess else "tn")] += 1
                guesses.append(int(guess))
    return {**{k:counts[k] for k in ("tp","tn","fp","fn")},"prediction_sha256":base.digest(guesses)}


def evaluate(model, values, cache):
    reg,cfg,raw,tc,old,old_probs,factors,fork_reg,fork_corpus,fitting,receipt = values
    mixed,legacy,new_corpus,new_probs,new_cache = cache
    model.eval()
    return {
        "mixed_fit_confusion":confusion(model,mixed,cfg),
        "new_fitting":parent.evaluate_synthetic(model,cfg,tc,new_corpus,new_probs,new_cache),
        "legacy":parent.evaluate(model,cfg,raw,tc,old,old_probs,factors,legacy),
        "collision_diagnostic":forks.evaluate(model,fork_reg,cfg,tc,fork_corpus)}


def train(policy,seed,path=CONFIG):
    values = data.prepared(path)
    reg,cfg,raw,tc,old,old_probs,factors,fork_reg,fork_corpus,fitting,receipt = values
    metrics,checkpoint = base.artifact_paths(cfg,policy,seed)
    if metrics.exists() or checkpoint.exists():
        raise RuntimeError("Refusing to overwrite run")
    parent.setup_torch(cfg)
    cache = caches(cfg,old,old_probs,fitting,tc)
    mixed = cache[0]
    torch.manual_seed(seed)
    model = graph.Controller(cfg,policy)
    if sum(p.numel() for p in model.parameters())!=31295:
        raise RuntimeError("Parameter count changed")
    optimizer = torch.optim.AdamW(model.parameters(),lr=cfg["training"]["learning_rate"],
                                 weight_decay=cfg["training"]["weight_decay"])
    weight = torch.tensor(cfg["training"]["positive_weight"])
    rng = random.Random(seed)
    updates,start = 0,time.perf_counter()
    for epoch in range(cfg["training"]["epochs"]):
        order = list(range(len(mixed)))
        rng.shuffle(order)
        model.train()
        for offset in range(0,len(order),cfg["training"]["batch_size"]):
            selected = [mixed[i] for i in order[offset:offset+cfg["training"]["batch_size"]]]
            x,edges,pad,y = graph.batch(selected)
            logits = model(x,edges,pad)
            active = y>=0
            loss = nn.functional.binary_cross_entropy_with_logits(logits[active],y[active],pos_weight=weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            updates += 1
        if (epoch+1)%10==0:
            print(json.dumps({"policy":policy,"seed":seed,"epoch":epoch+1,"updates":updates}),flush=True)
    if updates!=720 or len(mixed)!=190:
        raise RuntimeError("Training budget changed")
    with checkpoint.open("xb") as out:
        torch.save(model.state_dict(),out)
    print(json.dumps({"policy":policy,"seed":seed,"stage":"final_evaluation"}),flush=True)
    result = evaluate(model,values,cache)
    payload = {"policy":policy,"seed":seed,"parameters":31295,"optimizer_updates":updates,
               "training_rows":len(mixed),"train_labels":receipt["train_labels"],"positive_weight":float(weight),
               "registration_sha256":teacher.base.sha(path),"source_hashes":data.source_hashes(),
               "corpus_sha256":receipt["corpus_sha256"],"manifest_sha256":receipt["manifest_sha256"],
               "checkpoint_sha256":teacher.base.sha(checkpoint),"result":result,
               "wall_seconds":time.perf_counter()-start,"peak_rss_bytes":base.peak_rss_bytes(),
               "official_rows_evaluated":0,"protected_evaluation_accessed":False}
    base.write_json(metrics,payload)
    return payload


def verify(policy,seed,path=CONFIG):
    values = data.prepared(path)
    reg,cfg,raw,tc,old,old_probs,factors,fork_reg,fork_corpus,fitting,receipt = values
    metrics,checkpoint = base.artifact_paths(cfg,policy,seed)
    saved = json.loads(metrics.read_text())
    if (saved["policy"]!=policy or saved["seed"]!=seed or saved["optimizer_updates"]!=720
        or saved["training_rows"]!=190 or saved["parameters"]!=31295
        or saved["registration_sha256"]!=teacher.base.sha(path) or saved["source_hashes"]!=data.source_hashes()
        or saved["corpus_sha256"]!=receipt["corpus_sha256"] or saved["manifest_sha256"]!=receipt["manifest_sha256"]
        or saved["checkpoint_sha256"]!=teacher.base.sha(checkpoint) or saved["train_labels"]!=receipt["train_labels"]):
        raise RuntimeError("Run provenance mismatch")
    parent.setup_torch(cfg)
    model = graph.Controller(cfg,policy)
    model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True),strict=True)
    actual = evaluate(model,values,caches(cfg,old,old_probs,fitting,tc))
    if actual!=saved["result"]:
        raise RuntimeError("Checkpoint replay differs")
    return {"status":"checkpoint_replay_exact","policy":policy,"seed":seed,
            "checkpoint_sha256":saved["checkpoint_sha256"],"metrics_sha256":teacher.base.sha(metrics)}


def frozen_control(reg,policy,seed):
    parent_result = json.loads(Path(reg["components"]["parent_result"]["path"]).read_text())
    entry = next(r for r in parent_result["results"] if r["policy"]==policy and r["seed"]==seed)
    cfg = json.loads(Path(reg["components"]["parent_config"]["path"]).read_text())
    metrics,checkpoint = base.artifact_paths(cfg,policy,seed)
    if (teacher.base.sha(metrics)!=entry["replay"]["metrics_sha256"]
        or teacher.base.sha(checkpoint)!=entry["replay"]["checkpoint_sha256"]):
        raise RuntimeError("Frozen parent graph outcome changed")
    fork_result = json.loads(Path(reg["components"]["collision_result"]["path"]).read_text())
    fork_entry = next(r for r in fork_result["cells"] if r["policy"]==policy and r["seed"]==seed)
    fork_cfg = json.loads(Path(reg["components"]["collision_config"]["path"]).read_text())
    fork_metrics,_ = base.artifact_paths(fork_cfg,policy,seed)
    if teacher.base.sha(fork_metrics)!=fork_entry["sha256"]:
        raise RuntimeError("Frozen collision outcome changed")
    return json.loads(metrics.read_text())["result"],json.loads(fork_metrics.read_text())["result"]


def paired_cases(before,after,valid_key,exact_key):
    index = {r["id"]:r for r in before}
    if len(index)!=len(before) or set(index)!={r["id"] for r in after} or len(after)!=len(before):
        raise RuntimeError("Paired case identities changed")
    return {"cases":len(after),
            "valid_gained":sum(r[valid_key] and not index[r["id"]][valid_key] for r in after),
            "valid_lost":sum(not r[valid_key] and index[r["id"]][valid_key] for r in after),
            "exact_gained":sum(r[exact_key] and not index[r["id"]][exact_key] for r in after),
            "exact_lost":sum(not r[exact_key] and index[r["id"]][exact_key] for r in after)}


def aggregate(path=CONFIG):
    values = data.prepared(path)
    reg,cfg,raw,tc,old,old_probs,factors,fork_reg,fork_corpus,fitting,receipt = values
    results = []
    for policy in cfg["policies"]:
        for seed in cfg["seeds"]:
            replay = verify(policy,seed,path)
            metrics,_ = base.artifact_paths(cfg,policy,seed)
            saved = json.loads(metrics.read_text())
            r = saved["result"]
            control,old_forks = frozen_control(reg,policy,seed)
            legacy_pairs = {}
            for split in parent.SPLITS:
                before = [v for v in control["synthetic"]["cases"] if v["split"]==split]
                after = [v for v in r["legacy"]["synthetic"]["cases"] if v["split"]==split]
                legacy_pairs[split] = paired_cases(before,after,"valid_placement","exact_target")
            factor_deltas = {key:{m:r["legacy"]["probes"]["summary"][key][m]-v[m]
                                 for m in ("valid_placement_rate","exact_target_rate")}
                             for key,v in control["probes"]["summary"].items()}
            results.append({"policy":policy,"seed":seed,"replay":replay,
                            "legacy_summary":r["legacy"]["synthetic"]["summary"],
                            "new_fitting_summary":r["new_fitting"]["summary"],
                            "mixed_fit_confusion":r["mixed_fit_confusion"],
                            "legacy_confusion":r["legacy"]["synthetic"]["local_confusion"],
                            "new_fitting_confusion":r["new_fitting"]["local_confusion"],
                            "equivariance":r["legacy"]["equivariance"],
                            "factor_summary":r["legacy"]["probes"]["summary"],
                            "paired_legacy_cases":legacy_pairs,"factor_rate_deltas":factor_deltas,
                            "paired_factor_cases":paired_cases(control["probes"]["records"],
                                r["legacy"]["probes"]["records"],"valid_placement","exact_target"),
                            "collision_summary":r["collision_diagnostic"]["summary"],
                            "parent_collision_summary":old_forks["summary"],
                            "paired_collision_cases":paired_cases(old_forks["records"],r["collision_diagnostic"]["records"],
                                                                 "valid","exact"),
                            "arc_transfer":r["legacy"]["arc_transfer"],
                            "parent_arc_exact":control["arc_transfer"]["all_omitted_demonstrations_exact_tasks"]})
            print(json.dumps({"policy":policy,"seed":seed,"aggregate_replay":"exact"}),flush=True)
    means = {policy:{split:statistics.mean(r["legacy_summary"][split]["valid_placement_rate"]
                                           for r in results if r["policy"]==policy)
                    for split in parent.SPLITS} for policy in cfg["policies"]}
    combined = {p:(v["test"]*24+v["extrapolation"]*16)/40 for p,v in means.items()}
    collision_means = {p:statistics.mean(r["collision_summary"]["all"]["exact"]/92
                        for r in results if r["policy"]==p) for p in cfg["policies"]}
    tied = [r for r in results if r["policy"]=="tied_graph"]
    gates = {"legacy_test":all(r["legacy_summary"]["test"]["valid_placement_rate"]>=0.95 for r in tied),
             "legacy_extrapolation":all(r["legacy_summary"]["extrapolation"]["valid_placement_rate"]>=0.9 for r in tied),
             "arc_2454_full_and_all_folds":all(any(2454 in ids for ids in r["arc_transfer"]["accepted_source_indices"])
                                               for r in tied),
             "collision_exact":all(r["collision_summary"]["all"]["exact"]/92>=0.95 for r in tied),
             "equivariance":all(r["equivariance"]["passed"] for r in results),
             "replay":all(r["replay"]["status"]=="checkpoint_replay_exact" for r in results)}
    return {"schema":"relational-notch-interaction-training-matched-v0.1","status":"complete",
            "registration_sha256":teacher.base.sha(path),"source_hashes":data.source_hashes(),
            "corpus_sha256":receipt["corpus_sha256"],"manifest_sha256":receipt["manifest_sha256"],
            "run_count":len(results),"training_rows":receipt["training_rows"],"train_labels":receipt["train_labels"],
            "legacy_policy_mean_validity":means,"combined_legacy_test_extrapolation":combined,
            "collision_policy_mean_exactness":collision_means,
            "registered_loop_effect":combined["tied_graph"]-combined["single_visit_graph"]>=0.05,
            "registered_relation_effect":combined["tied_graph"]-combined["relation_masked_graph"]>=0.05,
            "promotion_gates":gates,"nominate_for_separate_compatibility_audit":all(gates.values()),
            "integrated":False,"environment_mastery_established":False,"results":results,
            "official_rows_evaluated":0,"protected_evaluation_accessed":False,"boundaries":reg["boundaries"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("prepare","verify-preparation","train","verify","aggregate","verify-aggregate"))
    parser.add_argument("--config",type=Path,default=CONFIG)
    parser.add_argument("--policy")
    parser.add_argument("--seed",type=int)
    args = parser.parse_args()
    if args.action=="prepare":
        result = data.prepare(args.config)
        print(json.dumps({k:v for k,v in result.items() if k!="new_case_audits"}))
    elif args.action=="verify-preparation":
        values = data.prepared(args.config)
        corpus,manifest,audit = data.build(values[:9])
        reg = values[0]
        root = Path(reg["outputs"]["directory"])
        if (corpus!=values[-2] or manifest!=json.loads((root/"graph_manifest.json").read_text())
            or any(values[-1][k]!=v for k,v in json.loads(json.dumps(audit)).items())):
            raise RuntimeError("Preparation replay differs")
        print(json.dumps({"status":"preparation_replay_exact","corpus_sha256":values[-1]["corpus_sha256"]}))
    elif args.action=="train":
        result = train(args.policy,args.seed,args.config)
        print(json.dumps({k:v for k,v in result.items() if k!="result"}))
        print(json.dumps({"legacy":result["result"]["legacy"]["synthetic"]["summary"],
                          "collision":result["result"]["collision_diagnostic"]["summary"]["all"]}))
    elif args.action=="verify":
        print(json.dumps(verify(args.policy,args.seed,args.config)))
    else:
        reg = json.loads(args.config.read_text())
        output = Path(reg["outputs"]["directory"])/"matched_result.json"
        if args.action=="aggregate" and output.exists():
            raise RuntimeError("Refusing to overwrite aggregate")
        result = aggregate(args.config)
        if args.action=="verify-aggregate":
            if result!=json.loads(output.read_text()):
                raise RuntimeError("Aggregate replay differs")
            print(json.dumps({"status":"aggregate_replay_exact","sha256":teacher.base.sha(output)}))
        else:
            base.write_json(output,result)
            print(json.dumps({k:v for k,v in result.items() if k not in ("results","boundaries")}))


if __name__=="__main__":
    main()
