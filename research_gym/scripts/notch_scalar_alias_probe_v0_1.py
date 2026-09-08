"""Certified action pairs invisible to the frozen scalar-only node scorer."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import torch
from research_gym.scripts import relational_notch_controller_v0_1 as parent

base,graph,teacher = parent.base,parent.graph,parent.teacher
CONFIG = Path("configs/notch_scalar_alias_probe_v0_1.json")


def context(path=CONFIG):
    reg = json.loads(path.read_text())
    for key,entry in reg["components"].items():
        if teacher.base.sha(Path(entry["path"]))!=entry["sha256"]:
            raise RuntimeError("Frozen component mismatch: "+key)
    cfg,raw,tc,corpus,probs,probes,receipt = parent.prepared(Path(reg["components"]["controller_config"]["path"]))
    if reg["policies"]!=cfg["policies"] or reg["seeds"]!=cfg["seeds"]:
        raise RuntimeError("Checkpoint matrix changed")
    return reg,cfg,tc,corpus,probs


class FixedOrderReference:
    """Independent residual CSP enumeration; no Oracle or MRV helper calls."""
    def __init__(self, prob, budget):
        self.prob,self.budget,self.nodes,self.cache = prob,budget,0,{}

    def feasible(self, remaining, occupied):
        remaining = tuple(sorted(remaining))
        key = remaining,occupied
        if key in self.cache:
            return self.cache[key]
        if self.nodes>=self.budget:
            raise teacher.base.Unsupported("independent_reference_budget")
        self.nodes += 1
        if not remaining:
            answer = occupied&self.prob["holes"]==self.prob["holes"]
        else:
            domains = [[p for p in self.prob["candidates"][i] if not p["bits"]&occupied]
                       for i in remaining]
            possible = occupied
            for domain in domains:
                for p in domain:
                    possible |= p["bits"]
            if any(not domain for domain in domains) or possible&self.prob["holes"]!=self.prob["holes"]:
                answer = False
            else:
                answer = any(self.feasible(remaining[1:],occupied|p["bits"]) for p in domains[0])
        self.cache[key] = answer
        return answer

    def witness(self, remaining, occupied, forced):
        piece,candidate = forced
        if piece not in remaining:
            raise ValueError("Forced piece absent")
        p = self.prob["candidates"][piece][candidate]
        if p["bits"]&occupied:
            raise ValueError("Forced action collides")
        assignment = [[piece,candidate]]
        occupied |= p["bits"]
        remaining = tuple(sorted(i for i in remaining if i!=piece))
        if not self.feasible(remaining,occupied):
            return None
        while remaining:
            i = remaining[0]
            for j,p in enumerate(self.prob["candidates"][i]):
                if not p["bits"]&occupied and self.feasible(remaining[1:],occupied|p["bits"]):
                    assignment.append([i,j])
                    occupied |= p["bits"]
                    break
            else:
                raise RuntimeError("Feasible reference lost its witness")
            remaining = remaining[1:]
        return assignment


def verify_witness(prob, remaining, occupied, forced, assignment):
    if not assignment or assignment[0]!=list(forced):
        raise ValueError("Forced action not first")
    if sorted(i for i,j in assignment)!=sorted(remaining):
        raise ValueError("Residual piece usage mismatch")
    for i,j in assignment:
        if not isinstance(j,int) or j<0 or j>=len(prob["candidates"][i]):
            raise ValueError("Candidate out of range")
        bits = prob["candidates"][i][j]["bits"]
        if bits&occupied:
            raise ValueError("Witness collision")
        occupied |= bits
    if occupied&prob["holes"]!=prob["holes"]:
        raise ValueError("Witness leaves uncovered holes")
    return True


def aliases(g, state):
    groups = defaultdict(list)
    labels = dict(state["labels"])
    for node,(i,j,p) in enumerate(g.entries):
        if i==g.chosen:
            groups[tuple(g.features[node].tolist())].append((node,j,labels[j]))
    return sorted(groups.items())


def swapped_input_proof(g, positive_node, negative_node):
    order = list(range(len(g.features)))
    order[positive_node],order[negative_node] = order[negative_node],order[positive_node]
    order = torch.tensor(order,dtype=torch.long)
    same_features = torch.equal(g.features,g.features[order])
    changed_edges = not torch.equal(g.relations,g.relations[order][:,order])
    if not same_features or not changed_edges:
        raise RuntimeError("Required scalar alias / edge distinction failed")
    return {"identical_features_after_swap":same_features,"changed_relations_after_swap":changed_edges}


def extract(reg, cfg, corpus, probs):
    pairs,selected_states,failures,references = [],[],[],[]
    counts = {s:Counter() for s in parent.SPLITS}
    for case in corpus["cases"]:
        prob = probs[case["id"]]
        oracle = base.Oracle(prob,reg["references"]["original_oracle_budget_per_case"])
        ref = FixedOrderReference(prob,reg["references"]["independent_fixed_order_budget_per_case"])
        try:
            for state_index,state in enumerate(corpus["states"][case["id"]]):
                g,y = graph.labelled_graph(prob,state,cfg)
                remaining = tuple(state["remaining"])
                rest = tuple(i for i in remaining if i!=g.chosen)
                for j,label in state["labels"]:
                    occupied = state["occupied"]|prob["candidates"][g.chosen][j]["bits"]
                    if int(oracle.feasible(rest,occupied))!=label or int(ref.feasible(rest,occupied))!=label:
                        raise RuntimeError("Frozen action label disagrees with reference")
                stat = counts[case["split"]]
                stat["states"] += 1
                state_pairs = []
                state_id = case["id"]+"/state"+str(state_index)
                for group_index,(feature,values) in enumerate(aliases(g,state)):
                    positive = [v for v in values if v[2]==1]
                    negative = [v for v in values if v[2]==0]
                    stat["actions"] += len(values)
                    stat["positive_labels"] += len(positive)
                    stat["negative_labels"] += len(negative)
                    stat["optimistic_correct_ceiling_count"] += max(len(positive),len(negative))
                    if not positive or not negative:
                        continue
                    stat["mixed_classes"] += 1
                    stat["false_positive_floor_if_zero_false_negatives"] += len(negative)
                    a = min(positive,key=lambda v:v[1])
                    b = min(negative,key=lambda v:v[1])
                    proof = swapped_input_proof(g,a[0],b[0])
                    forced = [g.chosen,a[1]]
                    witness = ref.witness(remaining,state["occupied"],forced)
                    verify_witness(prob,remaining,state["occupied"],forced,witness)
                    node_index = {(i,j):k for k,(i,j,p) in enumerate(g.entries)}
                    if not graph.graph_assignment_valid(g,[node_index[tuple(action)] for action in witness]):
                        raise RuntimeError("Independent witness disagrees with graph constraints")
                    pair_id = state_id+"/class"+str(group_index)
                    pair = {"id":pair_id,"state_id":state_id,"split":case["split"],
                            "feature":list(feature),"positive_node":a[0],"negative_node":b[0],
                            "positive_candidate_index":a[1],"negative_candidate_index":b[1],
                            "class_members":[[j,label] for node,j,label in values],
                            "positive_witness":witness,**proof}
                    pairs.append(pair)
                    state_pairs.append(pair_id)
                    if len(pairs)>reg["references"]["maximum_pairs"]:
                        raise RuntimeError("Pair safety cap exceeded; no truncation allowed")
                if state_pairs:
                    selected_states.append({"id":state_id,"case_id":case["id"],"split":case["split"],
                        "state_index":state_index,**state,"pair_ids":state_pairs,
                        "features_sha256":base.digest(g.features.tolist()),
                        "relations_sha256":base.digest(g.relations.tolist())})
            references.append({"id":case["id"],"oracle_nodes":oracle.nodes,"independent_nodes":ref.nodes})
        except (ValueError,RuntimeError) as exc:
            failures.append({"id":case["id"],"reason":str(exc)})
    expected = {"train":190,"test":142,"extrapolation":96}
    passed = (not failures and bool(pairs) and len(corpus["cases"])==72 and
              all(counts[s]["states"]==expected[s] for s in parent.SPLITS))
    stats = {s:{**dict(v),"optimistic_scalar_class_accuracy_ceiling":
                    v["optimistic_correct_ceiling_count"]/v["actions"] if v["actions"] else None}
             for s,v in counts.items()}
    return {"pairs":pairs,"states":selected_states},{"status":"passed" if passed else "failed",
                "pair_count":len(pairs),"selected_state_count":len(selected_states),
                "statistics":stats,"failures":failures,"references":references,
                "cases_sha256":base.digest(corpus["cases"]),"states_sha256":base.digest(corpus["states"])}


def prepare(path=CONFIG):
    reg,cfg,tc,corpus,probs = context(path)
    root = Path(reg["outputs"]["directory"])
    if (root/"corpus.json").exists() or (root/"preparation.json").exists():
        raise RuntimeError("Refusing to overwrite preparation")
    extracted,receipt = extract(reg,cfg,corpus,probs)
    base.write_json(root/"corpus.json",extracted)
    receipt.update(registration_sha256=teacher.base.sha(path),source_sha256=teacher.base.sha(Path(__file__)),
                   corpus_sha256=teacher.base.sha(root/"corpus.json"))
    base.write_json(root/"preparation.json",receipt)
    return receipt


def prepared(path=CONFIG):
    reg,cfg,tc,corpus,probs = context(path)
    root = Path(reg["outputs"]["directory"])
    receipt = json.loads((root/"preparation.json").read_text())
    if (receipt["status"]!="passed" or receipt["registration_sha256"]!=teacher.base.sha(path)
        or receipt["source_sha256"]!=teacher.base.sha(Path(__file__))
        or receipt["corpus_sha256"]!=teacher.base.sha(root/"corpus.json")
        or receipt["cases_sha256"]!=base.digest(corpus["cases"])
        or receipt["states_sha256"]!=base.digest(corpus["states"])):
        raise RuntimeError("Preparation/source/corpus gate mismatch")
    extracted = json.loads((root/"corpus.json").read_text())
    return reg,cfg,tc,corpus,probs,extracted,receipt


def summarize(pair_records, state_records):
    result = {}
    for split in parent.SPLITS:
        pairs = [r for r in pair_records if r["split"]==split]
        states = [r for r in state_records if r["split"]==split]
        counts = Counter(r["ranking"] for r in pairs)
        result[split] = {"pairs":len(pairs),"states":len(states),
            **{k:counts[k] for k in ("correct","tied","wrong")},
            "both_endpoint_labels_correct":sum(r["both_endpoint_labels_correct"] for r in pairs),
            "forward_feasible":sum(r["forward"]["feasible"] for r in states),
            "reverse_feasible":sum(r["reverse"]["feasible"] for r in states),
            "tie_order_changed_action":sum(r["forward"]["candidate"]!=r["reverse"]["candidate"] for r in states),
            "tie_order_changed_feasibility":sum(r["forward"]["feasible"]!=r["reverse"]["feasible"] for r in states)}
    return result


def evaluate(model, cfg, probs, extracted, tolerance):
    model.eval()
    logits_by_state,graphs = {},{}
    state_records = []
    for state in extracted["states"]:
        g = graph.encode(probs[state["case_id"]],tuple(state["remaining"]),state["occupied"],cfg)
        if (g is None or g.chosen!=state["chosen"] or base.digest(g.features.tolist())!=state["features_sha256"]
            or base.digest(g.relations.tolist())!=state["relations_sha256"]):
            raise RuntimeError("Prepared state graph changed")
        logits = graph.scores(model,g)
        logits_by_state[state["id"]],graphs[state["id"]] = logits,g
        labels = dict(state["labels"])
        indices = [k for k,(i,j,p) in enumerate(g.entries) if i==g.chosen]
        def choose(order):
            best = max(order,key=lambda k:float(logits[k]))
            refused = float(logits[best])<0
            candidate = None if refused else g.entries[best][1]
            return {"candidate":candidate,"refused":refused,
                    "feasible":not refused and bool(labels[candidate]),"maximum_logit":float(logits[best])}
        state_records.append({"id":state["id"],"split":state["split"],
                              "forward":choose(indices),"reverse":choose(list(reversed(indices)))})
    records = []
    for pair in extracted["pairs"]:
        logits = logits_by_state[pair["state_id"]]
        positive,negative = float(logits[pair["positive_node"]]),float(logits[pair["negative_node"]])
        margin = positive-negative
        ranking = "correct" if margin>tolerance else "wrong" if margin < -tolerance else "tied"
        records.append({"id":pair["id"],"split":pair["split"],"positive_logit":positive,
                        "negative_logit":negative,"margin":margin,"ranking":ranking,
                        "both_endpoint_labels_correct":positive>=0 and negative<0})
    return {"summary":summarize(records,state_records),"pairs":records,"states":state_records,
            "maximum_pair_score_difference":max(abs(r["margin"]) for r in records)}


def run(policy, seed, path=CONFIG):
    reg,cfg,tc,corpus,probs,extracted,receipt = prepared(path)
    base.artifact_paths(reg,policy,seed)
    frozen = json.loads(Path(reg["components"]["controller_result"]["path"]).read_text())
    entry = next(r for r in frozen["results"] if r["policy"]==policy and r["seed"]==seed)
    metrics,checkpoint = base.artifact_paths(cfg,policy,seed)
    if (teacher.base.sha(metrics)!=entry["replay"]["metrics_sha256"]
        or teacher.base.sha(checkpoint)!=entry["replay"]["checkpoint_sha256"]):
        raise RuntimeError("Frozen checkpoint or parent metrics changed")
    parent.setup_torch(cfg)
    model = graph.Controller(cfg,policy)
    model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True),strict=True)
    result = evaluate(model,cfg,probs,extracted,reg["evaluation"]["tolerance"])
    return {"schema":"notch-scalar-alias-cell-v0.1","policy":policy,"seed":seed,
            "registration_sha256":teacher.base.sha(path),"corpus_sha256":receipt["corpus_sha256"],
            "checkpoint_sha256":teacher.base.sha(checkpoint),"result":result,
            "optimizer_steps":0,"official_rows_evaluated":0,"protected_evaluation_accessed":False}


def aggregate(path=CONFIG):
    reg,cfg,tc,corpus,probs,extracted,receipt = prepared(path)
    cells = []
    for policy in reg["policies"]:
        for seed in reg["seeds"]:
            output,_ = base.artifact_paths(reg,policy,seed)
            actual = run(policy,seed,path)
            if actual!=json.loads(output.read_text()):
                raise RuntimeError("Probe cell replay differs")
            cells.append({"policy":policy,"seed":seed,"sha256":teacher.base.sha(output),
                          "checkpoint_sha256":actual["checkpoint_sha256"],
                          "summary":actual["result"]["summary"],
                          "maximum_pair_score_difference":actual["result"]["maximum_pair_score_difference"]})
    masked = [r for r in cells if r["policy"]=="relation_masked_graph"]
    return {"schema":"notch-scalar-alias-matched-v0.1","status":"complete",
            "registration_sha256":teacher.base.sha(path),"source_sha256":teacher.base.sha(Path(__file__)),
            "corpus_sha256":receipt["corpus_sha256"],"run_count":len(cells),
            "pair_count":receipt["pair_count"],"selected_state_count":receipt["selected_state_count"],
            "preparation_statistics":receipt["statistics"],"cells":cells,
            "masked_pair_ties_within_tolerance":all(r["maximum_pair_score_difference"]<=reg["evaluation"]["tolerance"]
                                                   for r in masked),
            "optimizer_steps":0,"official_rows_evaluated":0,"protected_evaluation_accessed":False,
            "promotion":"not_evaluated_and_no_parent_gate_changes","boundaries":reg["boundaries"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("prepare","verify-preparation","evaluate","verify","aggregate","verify-aggregate"))
    parser.add_argument("--config",type=Path,default=CONFIG)
    parser.add_argument("--policy")
    parser.add_argument("--seed",type=int)
    args = parser.parse_args()
    if args.action=="prepare":
        result = prepare(args.config)
        print(json.dumps({k:v for k,v in result.items() if k!="references"}))
        return
    reg,cfg,tc,corpus,probs,extracted,receipt = prepared(args.config)
    if args.action=="verify-preparation":
        regenerated,audit = extract(reg,cfg,corpus,probs)
        if regenerated!=extracted or any(receipt[k]!=v for k,v in json.loads(json.dumps(audit)).items()):
            raise RuntimeError("Preparation replay differs")
        print(json.dumps({"status":"preparation_replay_exact","pairs":receipt["pair_count"]}))
        return
    if args.action in ("evaluate","verify"):
        output,_ = base.artifact_paths(reg,args.policy,args.seed)
        if args.action=="evaluate" and output.exists():
            raise RuntimeError("Refusing to overwrite cell")
        result = run(args.policy,args.seed,args.config)
    else:
        output = Path(reg["outputs"]["directory"])/"matched_result.json"
        if args.action=="aggregate" and output.exists():
            raise RuntimeError("Refusing to overwrite aggregate")
        result = aggregate(args.config)
    if args.action.startswith("verify"):
        if json.loads(output.read_text())!=result:
            raise RuntimeError("Saved result replay differs")
        print(json.dumps({"status":"probe_replay_exact","sha256":teacher.base.sha(output)}))
    else:
        base.write_json(output,result)
        print(json.dumps({k:v for k,v in result.items() if k not in ("result","cells")}))
        if "result" in result:
            print(json.dumps(result["result"]["summary"]))


if __name__=="__main__":
    main()

