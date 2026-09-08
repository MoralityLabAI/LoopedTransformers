"""Matched full-successful-path intervention; frozen v0.1 models and runtime."""
import argparse
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import random
import statistics
import time
import torch
from torch import nn
from research_gym.scripts import learned_notch_controller_v0_1 as base
from research_gym.scripts import evaluate_learned_notch_controller_v0_1 as transfer
from research_gym.scripts import audit_learned_notch_controller_v0_1 as coverage

teacher = base.teacher
Controller = base.Controller
batch = base.batch
evaluate_model = base.evaluate_model
artifact_paths = base.artifact_paths
write_json = base.write_json
peak_rss_bytes = base.peak_rss_bytes
CONFIG = Path("configs/learned_notch_controller_v0_2.json")


def registration(path=CONFIG):
    reg = json.loads(path.read_text())
    for name,entry in dict(reg["components"],parent_config=reg["parent_config"]).items():
        if teacher.base.sha(Path(entry["path"])) != entry["sha256"]:
            raise RuntimeError("Frozen parent mismatch: "+name)
    return reg


def inherited(path=CONFIG):
    reg = registration(path)
    config,tc,corpus,probs,receipt = base.prepared(Path(reg["parent_config"]["path"]))
    config = deepcopy(config)
    config["schema"] = reg["schema"]
    config["outputs"] = reg["outputs"]
    config["training"]["fixed_positive_weight"] = reg["training"]["positive_weight"]
    return reg,config,tc,corpus,probs,receipt


def state_key(state):
    return tuple(state["remaining"]),state["occupied"]


def replace_states(prob, certificate, original, budget, token_limit):
    path = coverage.path_coverage(prob,certificate,original)
    path_keys = {state_key(s) for s in path}
    old_keys = {state_key(s) for s in original}
    missing = [s for s in path if state_key(s) not in old_keys]
    slots = [i for i,s in enumerate(original) if state_key(s) not in path_keys]
    if len(missing) > len(slots):
        raise RuntimeError("Insufficient state slots for complete path")
    updated = deepcopy(original)
    oracle = base.Oracle(prob,budget)
    changes = []
    for slot,state in zip(slots,missing):
        remaining = tuple(state["remaining"])
        legal,chosen = base.legal_state(prob,remaining,state["occupied"])
        if chosen is None or sum(map(len,legal.values())) > token_limit:
            raise teacher.base.Unsupported("unsupported_path_state")
        rest = tuple(i for i in remaining if i!=chosen)
        labels = [[j,int(oracle.feasible(rest,state["occupied"]|p["bits"]))] for j,p in legal[chosen]]
        if not any(label for _,label in labels):
            raise RuntimeError("Successful path has no positive action")
        new = {"remaining":list(remaining),"occupied":state["occupied"],"chosen":chosen,"labels":labels}
        changes.append({"slot":slot,"old_state_sha256":base.digest(original[slot]),"new_state_sha256":base.digest(new)})
        updated[slot] = new
    if len({state_key(s) for s in updated}) != len(updated):
        raise RuntimeError("Duplicate replacement state")
    replay = coverage.path_coverage(prob,certificate,updated)
    if not all(s["state_present_in_sampled_corpus"] for s in replay):
        raise RuntimeError("Incomplete path replacement")
    return updated,{"replaced_slots":changes,"path_states":len(path),
                    "covered_before":sum(s["state_present_in_sampled_corpus"] for s in path),
                    "covered_after":len(replay),"teacher_expanded_states":oracle.nodes}


def prepare(path=CONFIG):
    reg,config,tc,parent,probs,old_receipt = inherited(path)
    root = Path(config["outputs"]["directory"])
    if (root/"corpus.json").exists() or (root/"preparation.json").exists():
        raise RuntimeError("Refusing to overwrite preparation")
    corpus = deepcopy(parent)
    certificates = {r["id"]:r["certificate"] for r in old_receipt["baselines"]}
    audits,failures = [],[]
    for case in corpus["cases"]:
        if case["split"] != "train":
            continue
        try:
            changed,audit = replace_states(probs[case["id"]],certificates[case["id"]],
                                          parent["states"][case["id"]],
                                          config["generator"]["teacher_node_budget_per_case"],
                                          config["generator"]["candidate_limit"])
            corpus["states"][case["id"]] = changed
            audits.append(dict(audit,id=case["id"]))
        except (ValueError,RuntimeError) as exc:
            failures.append({"id":case["id"],"reason":str(exc)})
    same_cases = corpus["cases"] == parent["cases"]
    same_eval = all(corpus["states"][c["id"]]==parent["states"][c["id"]]
                    for c in corpus["cases"] if c["split"]!="train")
    same_counts = all(len(corpus["states"][c["id"]])==len(parent["states"][c["id"]]) for c in corpus["cases"])
    train_states = sum(len(corpus["states"][c["id"]]) for c in corpus["cases"] if c["split"]=="train")
    labels = Counter(label for c in corpus["cases"] if c["split"]=="train"
                     for s in corpus["states"][c["id"]] for _,label in s["labels"])
    covered = sum(a["covered_after"] for a in audits)
    passed = (not failures and same_cases and same_eval and same_counts and train_states==190 and
              covered==96 and labels[0]>0 and labels[1]>0)
    write_json(root/"corpus.json",corpus)
    receipt = {"status":"passed" if passed else "failed","registration_sha256":teacher.base.sha(path),
               "implementation_sha256":teacher.base.sha(Path(__file__)),
               "corpus_sha256":teacher.base.sha(root/"corpus.json"),
               "parent_corpus_sha256":old_receipt["corpus_sha256"],
               "same_cases":same_cases,"same_evaluation_states":same_eval,"same_per_case_counts":same_counts,
               "training_states":train_states,"train_labels":dict(labels),
               "fixed_positive_weight":reg["training"]["positive_weight"],
               "successful_path_states":covered,"failures":failures,"case_audits":audits}
    write_json(root/"preparation.json",receipt)
    return receipt


def prepared(path=CONFIG):
    reg,config,tc,parent,probs,old_receipt = inherited(path)
    root = Path(config["outputs"]["directory"])
    receipt = json.loads((root/"preparation.json").read_text())
    if receipt["status"]!="passed" or receipt["registration_sha256"]!=teacher.base.sha(path):
        raise RuntimeError("Preparation gate or registration mismatch")
    if (receipt["implementation_sha256"]!=teacher.base.sha(Path(__file__)) or
        receipt["corpus_sha256"]!=teacher.base.sha(root/"corpus.json")):
        raise RuntimeError("Prepared source/corpus changed")
    corpus = json.loads((root/"corpus.json").read_text())
    if corpus["cases"] != parent["cases"]:
        raise RuntimeError("Problem cases changed")
    for case in corpus["cases"]:
        key = case["id"]
        if len(corpus["states"][key]) != len(parent["states"][key]):
            raise RuntimeError("Per-case budget changed")
        if case["split"]!="train" and corpus["states"][key]!=parent["states"][key]:
            raise RuntimeError("Evaluation states changed")
    return config,tc,corpus,probs,receipt


def train(policy,seed,config_path=CONFIG):
    config,teacher_config,corpus,probs,receipt = prepared(config_path)
    metrics_path,checkpoint_path = artifact_paths(config,policy,seed)
    if metrics_path.exists() or checkpoint_path.exists():
        raise RuntimeError("Refusing to overwrite run")
    torch.set_num_threads(config["training"]["torch_threads"])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    model = Controller(config,policy)
    optimizer = torch.optim.AdamW(model.parameters(),lr=config["training"]["learning_rate"],
                                 weight_decay=config["training"]["weight_decay"])
    rows = [(c["id"],s) for c in corpus["cases"] if c["split"]=="train" for s in corpus["states"][c["id"]]]
    labels = receipt["train_labels"]
    positive_weight = torch.tensor(config["training"]["fixed_positive_weight"])
    rng = random.Random(seed)
    updates = 0
    start = time.perf_counter()
    for epoch in range(config["training"]["epochs"]):
        order = list(range(len(rows)))
        rng.shuffle(order)
        model.train()
        for offset in range(0,len(order),config["training"]["batch_size"]):
            selected = [rows[i] for i in order[offset:offset+config["training"]["batch_size"]]]
            x,pad,y = batch(selected,probs,config)
            logits = model(x,pad)
            active = y>=0
            loss = nn.functional.binary_cross_entropy_with_logits(logits[active],y[active],
                                                                  pos_weight=positive_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            updates += 1
        if (epoch+1)%10 == 0:
            print(json.dumps({"policy":policy,"seed":seed,"epoch":epoch+1,"updates":updates}),flush=True)
    model.eval()
    with checkpoint_path.open("xb") as output:
        torch.save(model.state_dict(),output)
    result = evaluate_model(model,config,teacher_config,corpus,probs)
    payload = {"policy":policy,"seed":seed,"parameters":sum(p.numel() for p in model.parameters()),
               "optimizer_updates":updates,"training_states":len(rows),"positive_weight":float(positive_weight),
               "registration_sha256":teacher.base.sha(config_path),"corpus_sha256":receipt["corpus_sha256"],
               "checkpoint_sha256":teacher.base.sha(checkpoint_path),"result":result,
               "wall_seconds":time.perf_counter()-start,"peak_rss_bytes":peak_rss_bytes(),
               "official_rows_evaluated":0,"protected_evaluation_accessed":False}
    write_json(metrics_path,payload)
    return payload


def verify(policy,seed,config_path=CONFIG):
    config,teacher_config,corpus,probs,receipt = prepared(config_path)
    metrics_path,checkpoint_path = artifact_paths(config,policy,seed)
    saved = json.loads(metrics_path.read_text())
    if (saved["registration_sha256"] != teacher.base.sha(config_path) or
        saved["corpus_sha256"] != receipt["corpus_sha256"] or
        saved["checkpoint_sha256"] != teacher.base.sha(checkpoint_path)):
        raise RuntimeError("Run provenance mismatch")
    torch.set_num_threads(config["training"]["torch_threads"])
    torch.use_deterministic_algorithms(True)
    model = Controller(config,policy)
    model.load_state_dict(torch.load(checkpoint_path,map_location="cpu",weights_only=True),strict=True)
    result = evaluate_model(model,config,teacher_config,corpus,probs)
    if result != saved["result"]:
        raise RuntimeError("Checkpoint replay differs")
    return {"policy":policy,"seed":seed,"status":"checkpoint_replay_exact",
            "checkpoint_sha256":saved["checkpoint_sha256"]}



def aggregate(path=CONFIG):
    reg = registration(path)
    config,tc,corpus,probs,receipt = prepared(path)
    old = json.loads(Path(reg["components"]["parent_result"]["path"]).read_text())
    controls = {(r["policy"],r["seed"]):r for r in old["results"]}
    values = transfer.matrix(config,Path(config["outputs"]["directory"]))
    torch.set_num_threads(config["training"]["torch_threads"])
    torch.use_deterministic_algorithms(True)
    results = []
    for saved in values:
        policy,seed = saved["policy"],saved["seed"]
        replay = verify(policy,seed,path)
        control_replay = base.verify(policy,seed,Path(reg["parent_config"]["path"]))
        _,checkpoint = artifact_paths(config,policy,seed)
        model = Controller(config,policy)
        model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True),strict=True)
        model.eval()
        arc = teacher.base.run(Path(config["components"]["teacher_config"]["path"]),
                               evaluator=lambda pairs,teacher_config,baseline:
                                   transfer.evaluate_pairs(pairs,teacher_config,model,config))
        if arc["selected_tasks"]!=90:
            raise RuntimeError("ARC denominator changed")
        control = controls[policy,seed]
        deltas = {split:saved["result"]["summary"][split]["valid_placement_rate"]-
                  control["summary"][split]["valid_placement_rate"] for split in ("train","test","extrapolation")}
        results.append({"policy":policy,"seed":seed,"checkpoint_replay":replay,"control_replay":control_replay,
                        "summary":saved["result"]["summary"],"local_confusion":saved["result"]["local_confusion"],
                        "paired_rate_deltas":deltas,"arc_transfer":arc,"parameters":saved["parameters"],
                        "optimizer_updates":saved["optimizer_updates"]})
        print(json.dumps({"policy":policy,"seed":seed,"delta":deltas,
                          "arc_exact_tasks":arc["all_omitted_demonstrations_exact_tasks"]}),flush=True)
    means = {policy:{split:statistics.mean(r["summary"][split]["valid_placement_rate"]
                    for r in results if r["policy"]==policy) for split in ("train","test","extrapolation")}
             for policy in config["policies"]}
    tied = [r for r in results if r["policy"]=="tied_transformer"]
    hypothesis = (all(r["paired_rate_deltas"]["train"]>0 for r in tied) and
                  statistics.mean(r["paired_rate_deltas"]["train"] for r in tied)>=0.25)
    gates = {"test_valid_placement":all(r["summary"]["test"]["valid_placement_rate"]>=0.95 for r in tied),
             "extrapolation_valid_placement":all(r["summary"]["extrapolation"]["valid_placement_rate"]>=0.9 for r in tied),
             "arc_2454_all_folds":all(any(2454 in ids for ids in r["arc_transfer"]["accepted_source_indices"]) for r in tied),
             "checkpoint_replay":all(r["checkpoint_replay"]["status"]==r["control_replay"]["status"]==
                                     "checkpoint_replay_exact" for r in results)}
    def combined(policy):
        return (means[policy]["test"]*24+means[policy]["extrapolation"]*16)/40
    advantage = all(combined("tied_transformer")-combined(p)>=0.05 for p in ("single_visit","pooled_mlp"))
    return {"schema":"learned-notch-controller-matched-v0.2","status":"complete",
            "registration_sha256":teacher.base.sha(path),"implementation_sha256":teacher.base.sha(Path(__file__)),
            "corpus_sha256":receipt["corpus_sha256"],"run_count":len(results),
            "policy_mean_valid_placement_rates":means,"parent_policy_means":old["policy_mean_valid_placement_rates"],
            "matched_updates":all(r["optimizer_updates"]==controls[r["policy"],r["seed"]]["optimizer_updates"]==720
                                  for r in results),"training_states":receipt["training_states"],
            "train_labels":receipt["train_labels"],"fixed_positive_weight":receipt["fixed_positive_weight"],
            "successful_path_states":receipt["successful_path_states"],
            "path_coverage_hypothesis_supported":hypothesis,"registered_loop_advantage":advantage,
            "tied_gates":gates,"promote":all(gates.values()),"results":results,
            "official_rows_evaluated":0,"protected_evaluation_accessed":False,"boundaries":reg["boundaries"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("prepare","train","verify","aggregate","verify-aggregate"))
    parser.add_argument("--config",type=Path,default=CONFIG)
    parser.add_argument("--policy")
    parser.add_argument("--seed",type=int)
    args = parser.parse_args()
    if args.action=="prepare":
        result = prepare(args.config)
        print(json.dumps({k:v for k,v in result.items() if k!="case_audits"}))
    elif args.action=="train":
        result = train(args.policy,args.seed,args.config)
        print(json.dumps({k:v for k,v in result.items() if k!="result"}))
        print(json.dumps(result["result"]["summary"]))
    elif args.action=="verify":
        print(json.dumps(verify(args.policy,args.seed,args.config)))
    else:
        reg = registration(args.config)
        output = Path(reg["outputs"]["directory"])/"matched_result.json"
        if args.action=="aggregate" and output.exists():
            raise RuntimeError("Refusing to overwrite aggregate")
        result = aggregate(args.config)
        if args.action=="verify-aggregate":
            if json.loads(output.read_text()) != result:
                raise RuntimeError("Aggregate replay differs")
            print(json.dumps({"status":"aggregate_replay_exact","sha256":teacher.base.sha(output)}))
        else:
            write_json(output,result)
            print(json.dumps({k:v for k,v in result.items() if k not in ("results","boundaries")}))


if __name__=="__main__":
    main()

