"""Frozen nine-cell experiment for a coordinate-free relational notch controller."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import statistics
import time
import torch
from torch import nn
from research_gym.scripts import relational_notch_graph_v0_1 as graph
from research_gym.scripts import learned_notch_controller_v0_2 as prior
from research_gym.scripts import notch_transfer_factors_v0_1 as factors

base = graph.base
teacher = graph.teacher
CONFIG = Path("configs/relational_notch_controller_v0_1.json")
SPLITS = ("train","test","extrapolation")


def context(path=CONFIG):
    reg = json.loads(path.read_text())
    for key,entry in reg["components"].items():
        if teacher.base.sha(Path(entry["path"]))!=entry["sha256"]:
            raise RuntimeError("Frozen component mismatch: "+key)
    raw,tc,corpus,probs,parent_receipt = prior.prepared(Path(reg["components"]["parent_config"]["path"]))
    _,_,_,_,probes,probe_receipt = factors.prepared(Path(reg["components"]["probe_config"]["path"]))
    if len(corpus["cases"])!=72 or len(probes)!=600:
        raise RuntimeError("Frozen problem denominator changed")
    return reg,raw,tc,corpus,probs,probes


def source_hashes():
    return {"runner":teacher.base.sha(Path(__file__)),"graph":teacher.base.sha(Path(graph.__file__))}


def rows_for(corpus, split):
    return [(case["id"],state) for case in corpus["cases"] if case["split"]==split
            for state in corpus["states"][case["id"]]]


def encoded_rows(rows, probs, reg):
    return [graph.labelled_graph(probs[key],state,reg) for key,state in rows]


def root_variants(cases, probs, tc, reg):
    variants = []
    for case in cases:
        prob = probs[case["id"]]
        remaining = tuple(range(len(prob["pieces"])))
        original = graph.encode(prob,remaining,0,reg)
        rotated = []
        for turns in (1,2,3):
            p,r,bits = graph.rotated_state(prob,remaining,0,case["program"],tc,turns)
            other = graph.encode(p,r,bits,reg)
            order = graph.rotation_bijection(original,other,prob["height"],prob["width"],turns)
            rotated.append((other,order))
        variants.append((case["id"],original,rotated))
    return variants


def preparation_data(reg, tc, corpus, probs):
    manifest,failures = [],[]
    labels = Counter()
    split_counts = Counter()
    for case in corpus["cases"]:
        for index,state in enumerate(corpus["states"][case["id"]]):
            try:
                g,y = graph.labelled_graph(probs[case["id"]],state,reg)
                manifest.append({"id":case["id"],"split":case["split"],"state_index":index,
                                 "state_sha256":base.digest(state),"nodes":len(g.features),
                                 "candidates":len(g.entries),"features_sha256":base.digest(g.features.tolist()),
                                 "relations_sha256":base.digest(g.relations.tolist()),
                                 "label_sha256":base.digest(y.tolist())})
                split_counts[case["split"]] += 1
                if case["split"]=="train":
                    labels.update(map(int,y[y>=0].tolist()))
            except (RuntimeError,ValueError) as exc:
                failures.append({"id":case["id"],"state_index":index,"reason":str(exc)})
    isomorphisms = 0
    for case in corpus["cases"]:
        try:
            checks = root_variants([case],probs,tc,reg)
            isomorphisms += len(checks[0][2])
        except (RuntimeError,ValueError) as exc:
            failures.append({"id":case["id"],"stage":"root_rotation","reason":str(exc)})
    gates = {
        "unchanged_state_counts":dict(split_counts)=={"train":190,"test":142,"extrapolation":96},
        "unchanged_training_labels":dict(labels)=={0:1151,1:97},
        "root_rotation_isomorphisms":isomorphisms==216,
        "no_failures":not failures}
    return manifest,{"status":"passed" if all(gates.values()) else "failed","gates":gates,
                     "state_counts":dict(split_counts),"train_labels":dict(labels),
                     "root_rotation_isomorphisms":isomorphisms,"failures":failures,
                     "cases_sha256":base.digest(corpus["cases"]),"states_sha256":base.digest(corpus["states"])}


def prepare(path=CONFIG):
    reg,raw,tc,corpus,probs,probes = context(path)
    root = Path(reg["outputs"]["directory"])
    if (root/"graph_manifest.json").exists() or (root/"preparation.json").exists():
        raise RuntimeError("Refusing to overwrite preparation")
    manifest,receipt = preparation_data(reg,tc,corpus,probs)
    base.write_json(root/"graph_manifest.json",manifest)
    receipt.update(registration_sha256=teacher.base.sha(path),source_hashes=source_hashes(),
                   manifest_sha256=teacher.base.sha(root/"graph_manifest.json"),
                   parent_corpus_sha256=reg["components"]["parent_corpus"]["sha256"],
                   probe_corpus_sha256=reg["components"]["probe_corpus"]["sha256"])
    base.write_json(root/"preparation.json",receipt)
    return receipt


def prepared(path=CONFIG):
    values = context(path)
    reg,raw,tc,corpus,probs,probes = values
    root = Path(reg["outputs"]["directory"])
    receipt = json.loads((root/"preparation.json").read_text())
    if (receipt["status"]!="passed" or receipt["registration_sha256"]!=teacher.base.sha(path)
        or receipt["source_hashes"]!=source_hashes()
        or receipt["manifest_sha256"]!=teacher.base.sha(root/"graph_manifest.json")
        or receipt["cases_sha256"]!=base.digest(corpus["cases"])
        or receipt["states_sha256"]!=base.digest(corpus["states"])
        or receipt["parent_corpus_sha256"]!=reg["components"]["parent_corpus"]["sha256"]
        or receipt["probe_corpus_sha256"]!=reg["components"]["probe_corpus"]["sha256"]):
        raise RuntimeError("Preparation/source/corpus gate mismatch")
    return (*values,receipt)


def equivariance(model, variants):
    records = []
    for key,original,rotations in variants:
        logits = graph.scores(model,original)
        errors = [float((logits-graph.scores(model,g)[order]).abs().max()) for g,order in rotations]
        indices = list(range(len(original.features)))
        random.Random(0).shuffle(indices)
        permutation = torch.tensor(indices,dtype=torch.long)
        with torch.no_grad():
            permuted = model(original.features[permutation][None],
                             original.relations[permutation][:,permutation][None],
                             torch.zeros((1,len(indices)),dtype=torch.bool))[0]
        error = float((logits[permutation]-permuted).abs().max())
        records.append({"id":key,"rotation_max_errors":errors,"permutation_max_error":error})
    maximum = max(max(*r["rotation_max_errors"],r["permutation_max_error"]) for r in records)
    return {"rotation_checks":sum(len(r["rotation_max_errors"]) for r in records),
            "permutation_checks":len(records),"maximum_error":maximum,
            "passed":maximum<=0.0001,"records":records}


def summarize_cases(records):
    return {split:{"cases":len(values),
                   "valid_placement_rate":sum(r["valid_placement"] for r in values)/len(values),
                   "exact_target_rate":sum(r["exact_target"] for r in values)/len(values),
                   "refusal_reasons":dict(Counter(r["reason"] for r in values if r["reason"]))}
            for split in SPLITS if (values:=[r for r in records if r["split"]==split])}


def evaluate_synthetic(model, reg, tc, corpus, probs, cache):
    records = []
    for case in corpus["cases"]:
        result = graph.rollout(probs[case["id"]],case["program"],tc,reg,model)
        result.update(id=case["id"],split=case["split"],valid_placement=result["prediction"] is not None,
                      exact_target=result["prediction"]==case["target"])
        records.append(result)
    confusion = {}
    for split in SPLITS:
        counts,raw = Counter(),[]
        with torch.no_grad():
            for start in range(0,len(cache[split]),reg["training"]["batch_size"]):
                x,edges,pad,y = graph.batch(cache[split][start:start+reg["training"]["batch_size"]])
                guesses = model(x,edges,pad)>=0
                for actual,guess in zip(y[y>=0].tolist(),guesses[y>=0].tolist()):
                    counts[("tp" if guess else "fn") if actual else ("fp" if guess else "tn")] += 1
                    raw.append(int(guess))
        confusion[split] = {**{k:counts[k] for k in ("tp","tn","fp","fn")},
                            "prediction_sha256":base.digest(raw)}
    return {"summary":summarize_cases(records),"local_confusion":confusion,"cases":records}


def execute(grid, rule, model, reg, tc):
    if not rule["programs"]:
        return None,"empty_version_space",[]
    consensus,traces = None,[]
    for program in rule["programs"]:
        try:
            prob = base.problem(grid,program,tc)
            result = graph.rollout(prob,program,tc,reg,model)
        except teacher.base.Unsupported as exc:
            return None,str(exc),traces
        traces.append(result)
        output = result["prediction"]
        if output is None:
            return None,result["reason"],traces
        if consensus is None:
            consensus = output
        elif output!=consensus:
            return None,"program_prediction_disagreement",traces
    return consensus,None,traces


def evaluate_pairs(pairs, tc, model, reg):
    rule,reason,attempts = teacher.fit(pairs,tc)
    full,folds = [],[]
    for pair in pairs:
        output,error,trace = execute(pair["input"],rule,model,reg,tc) if rule else (None,None,[])
        full.append({"prediction":output,"exact":output is not None and output==pair["output"],
                     "reason":error,"trace":trace})
    for omitted,pair in enumerate(pairs):
        learned,fit_reason,fold_attempts = teacher.fit(pairs[:omitted]+pairs[omitted+1:],tc)
        output,error,trace = execute(pair["input"],learned,model,reg,tc) if learned else (None,None,[])
        folds.append({"omitted_pair_index":omitted,"rule":learned,"program_attempts":fold_attempts,
                      "fit_refusal_reason":fit_reason,"inference_refusal_reason":error,
                      "prediction":output,"exact":output is not None and output==pair["output"],"trace":trace})
    full_exact = rule is not None and all(r["exact"] for r in full)
    return {"rule":rule,"full_fit_exact":full_exact,
            "refusal_reason":reason if not rule else None if full_exact else "neural_full_fit_failure",
            "program_attempts":attempts,"demonstrations":full,"omitted_demo_folds":folds,
            "all_omitted_demonstrations_exact":len(pairs)>=2 and all(f["exact"] for f in folds),
            "current_catalog_baseline":{"status":"not_rerun_in_neural_transfer"}}


def evaluate_probes(model, reg, tc, probes, synthetic):
    controls = {r["id"]:r for r in synthetic["cases"]}
    records,identities = [],0
    for case in probes:
        prob = base.problem(case["input"],case["program"],tc)
        result = graph.rollout(prob,case["program"],tc,reg,model)
        if case["identity_control"]:
            expected = {k:v for k,v in controls[case["origin"]].items()
                        if k in ("prediction","reason","decisions","certificate")}
            if result!=expected:
                raise RuntimeError("Graph identity probe changed: "+case["id"])
            identities += 1
        result.update({k:case[k] for k in ("id","family","origin","split","level","reference_level")})
        if "pool" in case:
            result["pool"] = case["pool"]
        result.update(valid_placement=result["prediction"] is not None,exact_target=result["prediction"]==case["target"])
        records.append(result)
    if len(records)!=600 or identities!=144:
        raise RuntimeError("Probe/identity denominator changed")
    return {"cases":len(records),"identity_replays":identities,"summary":factors.summary(records),
            "paired":factors.paired(records),"records":records}


def evaluate(model, reg, raw, tc, corpus, probs, probes, cache):
    model.eval()
    synthetic = evaluate_synthetic(model,reg,tc,corpus,probs,cache)
    equiv = equivariance(model,root_variants(corpus["cases"],probs,tc,reg))
    probe_result = evaluate_probes(model,reg,tc,probes,synthetic)
    arc = teacher.base.run(Path(raw["components"]["teacher_config"]["path"]),
                           evaluator=lambda pairs,tc,baseline:evaluate_pairs(pairs,tc,model,reg))
    if arc["selected_tasks"]!=90:
        raise RuntimeError("ARC denominator changed")
    return {"synthetic":synthetic,"equivariance":equiv,"probes":probe_result,"arc_transfer":arc}


def setup_torch(reg):
    torch.set_num_threads(reg["training"]["torch_threads"])
    torch.use_deterministic_algorithms(True)


def train(policy, seed, path=CONFIG):
    reg,raw,tc,corpus,probs,probes,receipt = prepared(path)
    metrics_path,checkpoint_path = base.artifact_paths(reg,policy,seed)
    if metrics_path.exists() or checkpoint_path.exists():
        raise RuntimeError("Refusing to overwrite run")
    setup_torch(reg)
    cache = {split:encoded_rows(rows_for(corpus,split),probs,reg) for split in SPLITS}
    torch.manual_seed(seed)
    model = graph.Controller(reg,policy)
    if sum(p.numel() for p in model.parameters())!=reg["architecture"]["expected_parameters"]:
        raise RuntimeError("Parameter count changed")
    optimizer = torch.optim.AdamW(model.parameters(),lr=reg["training"]["learning_rate"],
                                 weight_decay=reg["training"]["weight_decay"])
    weight = torch.tensor(reg["training"]["positive_weight"])
    rng = random.Random(seed)
    updates,start = 0,time.perf_counter()
    for epoch in range(reg["training"]["epochs"]):
        order = list(range(len(cache["train"])))
        rng.shuffle(order)
        model.train()
        for offset in range(0,len(order),reg["training"]["batch_size"]):
            selected = [cache["train"][i] for i in order[offset:offset+reg["training"]["batch_size"]]]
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
    if updates!=reg["training"]["optimizer_updates"]:
        raise RuntimeError("Update count changed")
    with checkpoint_path.open("xb") as output:
        torch.save(model.state_dict(),output)
    print(json.dumps({"policy":policy,"seed":seed,"stage":"final_evaluation"}),flush=True)
    result = evaluate(model,reg,raw,tc,corpus,probs,probes,cache)
    payload = {"policy":policy,"seed":seed,"parameters":sum(p.numel() for p in model.parameters()),
               "optimizer_updates":updates,"training_states":len(cache["train"]),"positive_weight":float(weight),
               "registration_sha256":teacher.base.sha(path),"source_hashes":source_hashes(),
               "manifest_sha256":receipt["manifest_sha256"],"checkpoint_sha256":teacher.base.sha(checkpoint_path),
               "parent_corpus_sha256":receipt["parent_corpus_sha256"],"result":result,
               "wall_seconds":time.perf_counter()-start,"peak_rss_bytes":base.peak_rss_bytes(),
               "official_rows_evaluated":0,"protected_evaluation_accessed":False}
    base.write_json(metrics_path,payload)
    return payload


def verify(policy, seed, path=CONFIG):
    reg,raw,tc,corpus,probs,probes,receipt = prepared(path)
    metrics_path,checkpoint = base.artifact_paths(reg,policy,seed)
    saved = json.loads(metrics_path.read_text())
    if (saved["policy"]!=policy or saved["seed"]!=seed
        or saved["registration_sha256"]!=teacher.base.sha(path) or saved["source_hashes"]!=source_hashes()
        or saved["manifest_sha256"]!=receipt["manifest_sha256"]
        or saved["parent_corpus_sha256"]!=receipt["parent_corpus_sha256"]
        or saved["checkpoint_sha256"]!=teacher.base.sha(checkpoint)
        or saved["optimizer_updates"]!=720 or saved["training_states"]!=190 or saved["parameters"]!=31295):
        raise RuntimeError("Run provenance mismatch")
    setup_torch(reg)
    model = graph.Controller(reg,policy)
    model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True),strict=True)
    cache = {split:encoded_rows(rows_for(corpus,split),probs,reg) for split in SPLITS}
    result = evaluate(model,reg,raw,tc,corpus,probs,probes,cache)
    if result!=saved["result"]:
        raise RuntimeError("Checkpoint replay differs")
    return {"policy":policy,"seed":seed,"status":"checkpoint_replay_exact",
            "checkpoint_sha256":saved["checkpoint_sha256"],"metrics_sha256":teacher.base.sha(metrics_path)}


def comparisons(reg, results):
    parent = json.loads(Path(reg["components"]["parent_result"]["path"]).read_text())
    old = {(r["policy"],r["seed"]):r for r in parent["results"]}
    probe_parent = json.loads(Path(reg["components"]["probe_result"]["path"]).read_text())
    frozen_probes = {(r["policy"],r["seed"]):r for r in probe_parent["cells"]}
    policy_map = {"tied_graph":"tied_transformer","single_visit_graph":"single_visit"}
    paired = []
    for result in results:
        policy,seed = result["policy"],result["seed"]
        if policy not in policy_map:
            continue
        prior_policy = policy_map[policy]
        raw_config = json.loads(Path(reg["components"]["parent_config"]["path"]).read_text())
        metrics = json.loads(base.artifact_paths(
            {"policies":[prior_policy],"seeds":[seed],"outputs":raw_config["outputs"]},prior_policy,seed)[0].read_text())
        control_replay = prior.verify(prior_policy,seed,Path(reg["components"]["parent_config"]["path"]))
        if control_replay["checkpoint_sha256"]!=old[prior_policy,seed]["checkpoint_replay"]["checkpoint_sha256"]:
            raise RuntimeError("Frozen raw checkpoint changed")
        previous = {r["id"]:r for r in metrics["result"]["cases"]}
        by_split = {}
        for split in SPLITS:
            new = [r for r in result["synthetic_cases"] if r["split"]==split]
            by_split[split] = {"pairs":len(new),
                "gained":sum(r["valid_placement"] and not previous[r["id"]]["valid_placement"] for r in new),
                "lost":sum(not r["valid_placement"] and previous[r["id"]]["valid_placement"] for r in new),
                "valid_rate_delta":result["summary"][split]["valid_placement_rate"]-
                                   old[prior_policy,seed]["summary"][split]["valid_placement_rate"]}
        probe_reg = json.loads(Path(reg["components"]["probe_config"]["path"]).read_text())
        probe_path = Path(probe_reg["outputs"]["directory"])/(prior_policy+"_seed"+str(seed)+".json")
        if teacher.base.sha(probe_path)!=frozen_probes[prior_policy,seed]["sha256"]:
            raise RuntimeError("Frozen raw probe outcomes changed")
        previous_probes = json.loads(probe_path.read_text())
        previous_index = {r["id"]:r for r in previous_probes["records"]}
        probe_groups = {}
        for row in result["probe_records"]:
            key = row["family"]+"/"+row["split"]+"/"+str(row["level"])
            group = probe_groups.setdefault(key,{"pairs":0,"gained":0,"lost":0,"exact_gained":0,"exact_lost":0})
            earlier = previous_index[row["id"]]
            group["pairs"] += 1
            group["gained"] += int(row["valid_placement"] and not earlier["valid_placement"])
            group["lost"] += int(not row["valid_placement"] and earlier["valid_placement"])
            group["exact_gained"] += int(row["exact_target"] and not earlier["exact_target"])
            group["exact_lost"] += int(not row["exact_target"] and earlier["exact_target"])
        paired.append({"policy":policy,"seed":seed,"parent_policy":prior_policy,"synthetic":by_split,
                       "parent_checkpoint_replay":control_replay,
                       "factor_probes":probe_groups,"parent_metrics_sha256":teacher.base.sha(
                           base.artifact_paths({"policies":[prior_policy],"seeds":[seed],"outputs":raw_config["outputs"]},
                                               prior_policy,seed)[0]),
                       "parent_probe_sha256":teacher.base.sha(probe_path)})
    return paired


def aggregate(path=CONFIG):
    reg,raw,tc,corpus,probs,probes,receipt = prepared(path)
    results = []
    for policy in reg["policies"]:
        for seed in reg["seeds"]:
            replay = verify(policy,seed,path)
            metrics,_ = base.artifact_paths(reg,policy,seed)
            saved = json.loads(metrics.read_text())
            r = saved["result"]
            results.append({"policy":policy,"seed":seed,"replay":replay,"summary":r["synthetic"]["summary"],
                            "local_confusion":r["synthetic"]["local_confusion"],"synthetic_cases":r["synthetic"]["cases"],
                            "equivariance":r["equivariance"],"probe_summary":r["probes"]["summary"],
                            "probe_paired":r["probes"]["paired"],"probe_records":r["probes"]["records"],
                            "arc_transfer":r["arc_transfer"],"parameters":saved["parameters"],
                            "optimizer_updates":saved["optimizer_updates"]})
            print(json.dumps({"policy":policy,"seed":seed,"aggregate_replay":"exact"}),flush=True)
    means = {policy:{split:statistics.mean(r["summary"][split]["valid_placement_rate"]
                    for r in results if r["policy"]==policy) for split in SPLITS} for policy in reg["policies"]}
    combined = {p:(means[p]["test"]*24+means[p]["extrapolation"]*16)/40 for p in reg["policies"]}
    tied = [r for r in results if r["policy"]=="tied_graph"]
    gates = {"test_valid_placement":all(r["summary"]["test"]["valid_placement_rate"]>=0.95 for r in tied),
             "extrapolation_valid_placement":all(r["summary"]["extrapolation"]["valid_placement_rate"]>=0.90 for r in tied),
             "arc_2454_full_and_all_folds":all(any(2454 in ids for ids in r["arc_transfer"]["accepted_source_indices"])
                                               for r in tied),
             "equivariance":all(r["equivariance"]["passed"] for r in results),
             "replay":all(r["replay"]["status"]=="checkpoint_replay_exact" for r in results)}
    paired = comparisons(reg,results)
    for r in results:
        del r["probe_records"]
        del r["synthetic_cases"]
    return {"schema":"relational-notch-controller-matched-v0.1","status":"complete",
            "registration_sha256":teacher.base.sha(path),"source_hashes":source_hashes(),
            "manifest_sha256":receipt["manifest_sha256"],"run_count":len(results),
            "policy_mean_valid_placement_rates":means,"combined_test_extrapolation_means":combined,
            "registered_relation_effect":combined["tied_graph"]-combined["relation_masked_graph"]>=0.05,
            "registered_loop_effect":combined["tied_graph"]-combined["single_visit_graph"]>=0.05,
            "promotion_gates":gates,"nominate_for_separate_compatibility_audit":all(gates.values()),
            "integrated":False,"environment_mastery_established":False,"paired_raw_comparisons":paired,
            "results":results,"official_rows_evaluated":0,"protected_evaluation_accessed":False,
            "boundaries":reg["boundaries"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("prepare","verify-preparation","train","verify","aggregate","verify-aggregate"))
    parser.add_argument("--config",type=Path,default=CONFIG)
    parser.add_argument("--policy")
    parser.add_argument("--seed",type=int)
    args = parser.parse_args()
    if args.action=="prepare":
        print(json.dumps(prepare(args.config)))
    elif args.action=="verify-preparation":
        reg,raw,tc,corpus,probs,probes,receipt = prepared(args.config)
        manifest,audit = preparation_data(reg,tc,corpus,probs)
        root = Path(reg["outputs"]["directory"])
        normalized = json.loads(json.dumps(audit))
        if manifest!=json.loads((root/"graph_manifest.json").read_text()) or any(receipt[k]!=v for k,v in normalized.items()):
            raise RuntimeError("Preparation replay differs")
        print(json.dumps({"status":"preparation_replay_exact","manifest_sha256":receipt["manifest_sha256"]}))
    elif args.action=="train":
        value = train(args.policy,args.seed,args.config)
        print(json.dumps({k:v for k,v in value.items() if k!="result"}))
        print(json.dumps(value["result"]["synthetic"]["summary"]))
    elif args.action=="verify":
        print(json.dumps(verify(args.policy,args.seed,args.config)))
    else:
        reg = json.loads(args.config.read_text())
        output = Path(reg["outputs"]["directory"])/"matched_result.json"
        if args.action=="aggregate" and output.exists():
            raise RuntimeError("Refusing to overwrite aggregate")
        value = aggregate(args.config)
        if args.action=="verify-aggregate":
            if json.loads(output.read_text())!=value:
                raise RuntimeError("Aggregate replay differs")
            print(json.dumps({"status":"aggregate_replay_exact","sha256":teacher.base.sha(output)}))
        else:
            base.write_json(output,value)
            print(json.dumps({k:v for k,v in value.items() if k not in ("results","paired_raw_comparisons","boundaries")}))


if __name__=="__main__":
    main()
