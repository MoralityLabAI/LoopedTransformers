"""Actual-grid collision forks, certified before frozen-model evaluation."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import torch
from research_gym.scripts import notch_scalar_alias_probe_v0_1 as alias

parent,base,graph,teacher = alias.parent,alias.base,alias.graph,alias.teacher
CONFIG = Path("configs/notch_collision_forks_v0_1.json")


def context(path=CONFIG):
    reg = json.loads(path.read_text())
    for key,entry in reg["components"].items():
        if teacher.base.sha(Path(entry["path"]))!=entry["sha256"]:
            raise RuntimeError("Frozen component mismatch: "+key)
    cfg,raw,tc,old,probs,probes,receipt = parent.prepared(Path(reg["components"]["controller_config"]["path"]))
    if reg["policies"]!=cfg["policies"] or reg["seeds"]!=cfg["seeds"]:
        raise RuntimeError("Model matrix changed")
    return reg,cfg,tc,old


def l_shape(extension, direction):
    return [(r,0) for r in range(3)]+[(2,direction*c) for c in range(1,extension+1)]


def make_cases(reg):
    spec = reg["generator"]
    cases = []
    for a,b,d in itertools.product(spec["tail_extensions"],spec["tail_extensions"],spec["slot_spacings"]):
        if a+b<d:
            continue
        left,right = spec["left_slot"],spec["left_slot"]+d
        grid = [[0]*spec["width"] for _ in range(spec["height"])]
        for r in range(spec["host_depth"]):
            grid[r] = [spec["host_color"]]*spec["width"]
        for r,c in itertools.product((1,2),(left,right)):
            grid[r][c] = 0
        target = [row[:] for row in grid]
        for shape,source,dest in ((l_shape(a,1),(10,2),(1,right)),
                                  (l_shape(b,-1),(10,12),(1,left))):
            for r,c in shape:
                sr,sc = source[0]+r,source[1]+c
                dr,dc = dest[0]+r,dest[1]+c
                if grid[sr][sc]!=0 or target[dr][dc]!=0:
                    raise RuntimeError("Constructed source/target overlaps")
                grid[sr][sc] = spec["piece_color"]
                target[dr][dc] = spec["placed_color"]
        for turns in spec["rotations"]:
            cases.append({"id":f"tails{a}-{b}-gap{d}-r{turns}","tail_a":a,"tail_b":b,"spacing":d,"turns":turns,
                          "input":parent.factors.rotate(grid,turns),"target":parent.factors.rotate(target,turns),
                          "program":{"host_color":spec["host_color"],"piece_color":spec["piece_color"],
                                     "placed_color":spec["placed_color"]}})
    return cases


def all_assignments(prob, program, tc, budget):
    attempts,valid = 0,[]
    for indices in itertools.product(*(range(len(c)) for c in prob["candidates"])):
        if attempts>=budget:
            raise teacher.base.Unsupported("cartesian_assignment_budget")
        attempts += 1
        occupied,certificate,legal = 0,[],True
        for i,j in enumerate(indices):
            p = prob["candidates"][i][j]
            if p["bits"]&occupied:
                legal = False
                break
            occupied |= p["bits"]
            certificate.append({"piece_id":i,"translation":p["translation"],"destination_cells":p["cells"]})
        if not legal or occupied&prob["holes"]!=prob["holes"]:
            continue
        output = teacher.render(prob["grid"],program,certificate)
        teacher.verify_certificate(prob["grid"],program,output,certificate,tc)
        valid.append({"assignment":[[i,j] for i,j in enumerate(indices)],
                      "certificate":certificate,"prediction":output})
    return valid,attempts


def certify_case(case, reg, cfg, tc):
    prob = base.problem(case["input"],case["program"],tc)
    remaining = tuple(range(len(prob["pieces"])))
    g = graph.encode(prob,remaining,0,cfg)
    valid,attempts = all_assignments(prob,case["program"],tc,reg["reference"]["cartesian_assignment_budget_per_case"])
    if not valid or any(r["prediction"]!=case["target"] for r in valid):
        raise RuntimeError("Constructed target is not the unique valid footprint")
    oracle = base.Oracle(prob,reg["reference"]["oracle_budget_per_case"])
    fixed = alias.FixedOrderReference(prob,reg["reference"]["fixed_order_budget_per_case"])
    rest = tuple(i for i in remaining if i!=g.chosen)
    labels = []
    for i,j,p in g.entries:
        if i!=g.chosen:
            continue
        expected = any([i,j] in r["assignment"] for r in valid)
        if oracle.feasible(rest,p["bits"])!=expected or fixed.feasible(rest,p["bits"])!=expected:
            raise RuntimeError("Root action reference disagreement")
        labels.append([j,int(expected)])
    state = {"remaining":list(remaining),"occupied":0,"chosen":g.chosen,"labels":labels}
    pairs = []
    for feature,values in alias.aliases(g,state):
        positive = [v for v in values if v[2]]
        negative = [v for v in values if not v[2]]
        if not positive or not negative:
            continue
        a,b = min(positive,key=lambda v:v[1]),min(negative,key=lambda v:v[1])
        proof = alias.swapped_input_proof(g,a[0],b[0])
        forced = [g.chosen,a[1]]
        witness = fixed.witness(remaining,0,forced)
        alias.verify_witness(prob,remaining,0,forced,witness)
        pairs.append({"feature":list(feature),"positive_node":a[0],"negative_node":b[0],
                      "positive_candidate_index":a[1],"negative_candidate_index":b[1],
                      "class_members":[[j,label] for node,j,label in values],
                      "positive_witness":witness,**proof})
    if not pairs:
        raise RuntimeError("No required opposing scalar alias")
    return {"id":case["id"],**state,"pairs":pairs,
            "features_sha256":base.digest(g.features.tolist()),"relations_sha256":base.digest(g.relations.tolist()),
            "candidate_counts":[len(c) for c in prob["candidates"]],
            "cartesian_attempts":attempts,"valid_assignments":len(valid),
            "target_certificate":valid[0]["certificate"],
            "oracle_nodes":oracle.nodes,"fixed_order_nodes":fixed.nodes,
            "shape_groups":sorted({base.digest(base.canonical_shape(p.cells)) for p in prob["pieces"]})}


def preparation_data(reg, cfg, tc, old):
    cases = make_cases(reg)
    roots,failures = [],[]
    for case in cases:
        try:
            roots.append(certify_case(case,reg,cfg,tc))
        except (RuntimeError,ValueError) as exc:
            failures.append({"id":case["id"],"reason":str(exc)})
    old_groups = {g for c in old["cases"] for g in c["shape_groups"]}
    new_groups = {g for root in roots for g in root["shape_groups"]}
    geometries = len({(c["tail_a"],c["tail_b"],c["spacing"]) for c in cases})
    passed = (not failures and len(roots)==len(cases)==reg["gates"]["expected_cases"]
              and geometries==reg["gates"]["expected_geometries"])
    return {"cases":cases,"roots":roots},{"status":"passed" if passed else "failed",
        "cases":len(cases),"certified_cases":len(roots),"geometries":geometries,
        "opposing_pairs":sum(len(r["pairs"]) for r in roots),"failures":failures,
        "canonical_shape_groups":sorted(new_groups),"parent_shape_group_overlap":sorted(new_groups&old_groups),
        "maximum_cartesian_attempts":max((r["cartesian_attempts"] for r in roots),default=0),
        "maximum_oracle_nodes":max((r["oracle_nodes"] for r in roots),default=0),
        "maximum_fixed_order_nodes":max((r["fixed_order_nodes"] for r in roots),default=0)}


def prepare(path=CONFIG):
    reg,cfg,tc,old = context(path)
    root = Path(reg["outputs"]["directory"])
    if (root/"corpus.json").exists() or (root/"preparation.json").exists():
        raise RuntimeError("Refusing to overwrite preparation")
    corpus,receipt = preparation_data(reg,cfg,tc,old)
    base.write_json(root/"corpus.json",corpus)
    receipt.update(registration_sha256=teacher.base.sha(path),source_sha256=teacher.base.sha(Path(__file__)),
                   corpus_sha256=teacher.base.sha(root/"corpus.json"))
    base.write_json(root/"preparation.json",receipt)
    return receipt


def prepared(path=CONFIG):
    reg,cfg,tc,old = context(path)
    root = Path(reg["outputs"]["directory"])
    receipt = json.loads((root/"preparation.json").read_text())
    if (receipt["status"]!="passed" or receipt["registration_sha256"]!=teacher.base.sha(path)
        or receipt["source_sha256"]!=teacher.base.sha(Path(__file__))
        or receipt["corpus_sha256"]!=teacher.base.sha(root/"corpus.json")):
        raise RuntimeError("Preparation/source/corpus gate mismatch")
    return reg,cfg,tc,json.loads((root/"corpus.json").read_text()),receipt


def summary(records):
    groups = {"all":records,**{str(t):[r for r in records if r["turns"]==t] for t in (0,1,2,3)}}
    summaries = {}
    for key,rows in groups.items():
        pairs = [p for r in rows for p in r["pair_scores"]]
        counts = Counter(p["ranking"] for p in pairs)
        summaries[key] = {"cases":len(rows),"valid":sum(r["valid"] for r in rows),
            "exact":sum(r["exact"] for r in rows),"pairs":len(pairs),
            **{name:counts[name] for name in ("correct","tied","wrong")},
            "both_endpoint_labels_correct":sum(p["both_endpoint_labels_correct"] for p in pairs),
            "forward_root_feasible":sum(r["forward"]["feasible"] for r in rows),
            "reverse_root_feasible":sum(r["reverse"]["feasible"] for r in rows),
            "refusals":dict(Counter(r["reason"] for r in rows if r["reason"]))}
    return summaries


def evaluate(model, reg, cfg, tc, corpus):
    model.eval()
    root_index = {r["id"]:r for r in corpus["roots"]}
    records = []
    tolerance = reg["evaluation"]["tolerance"]
    for case in corpus["cases"]:
        root = root_index[case["id"]]
        prob = base.problem(case["input"],case["program"],tc)
        g = graph.encode(prob,tuple(root["remaining"]),0,cfg)
        if (g.chosen!=root["chosen"] or base.digest(g.features.tolist())!=root["features_sha256"]
            or base.digest(g.relations.tolist())!=root["relations_sha256"]):
            raise RuntimeError("Certified graph changed")
        logits = graph.scores(model,g)
        indices = [k for k,(i,j,p) in enumerate(g.entries) if i==g.chosen]
        labels = dict(root["labels"])
        def choose(order):
            best = max(order,key=lambda k:float(logits[k]))
            refused = float(logits[best])<0
            candidate = None if refused else g.entries[best][1]
            return {"candidate":candidate,"refused":refused,
                    "feasible":not refused and bool(labels[candidate]),"maximum_logit":float(logits[best])}
        scores = []
        for pair in root["pairs"]:
            pos,neg = float(logits[pair["positive_node"]]),float(logits[pair["negative_node"]])
            margin = pos-neg
            scores.append({"positive_logit":pos,"negative_logit":neg,"margin":margin,
                           "ranking":"correct" if margin>tolerance else "wrong" if margin < -tolerance else "tied",
                           "both_endpoint_labels_correct":pos>=0 and neg<0})
        result = graph.rollout(prob,case["program"],tc,cfg,model)
        if result["prediction"] is not None:
            teacher.verify_certificate(case["input"],case["program"],result["prediction"],result["certificate"],tc)
        result.update(id=case["id"],turns=case["turns"],pair_scores=scores,forward=choose(indices),
                      reverse=choose(list(reversed(indices))),valid=result["prediction"] is not None,
                      exact=result["prediction"]==case["target"])
        records.append(result)
    return {"summary":summary(records),"records":records}


def run(policy,seed,path=CONFIG):
    reg,cfg,tc,corpus,receipt = prepared(path)
    base.artifact_paths(reg,policy,seed)
    frozen = json.loads(Path(reg["components"]["controller_result"]["path"]).read_text())
    entry = next(r for r in frozen["results"] if r["policy"]==policy and r["seed"]==seed)
    metrics,checkpoint = base.artifact_paths(cfg,policy,seed)
    if (teacher.base.sha(metrics)!=entry["replay"]["metrics_sha256"]
        or teacher.base.sha(checkpoint)!=entry["replay"]["checkpoint_sha256"]):
        raise RuntimeError("Frozen checkpoint changed")
    parent.setup_torch(cfg)
    model = graph.Controller(cfg,policy)
    model.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True),strict=True)
    result = evaluate(model,reg,cfg,tc,corpus)
    return {"schema":"notch-collision-forks-cell-v0.1","policy":policy,"seed":seed,
            "registration_sha256":teacher.base.sha(path),"corpus_sha256":receipt["corpus_sha256"],
            "checkpoint_sha256":teacher.base.sha(checkpoint),"result":result,
            "optimizer_steps":0,"official_rows_evaluated":0,"protected_evaluation_accessed":False}


def aggregate(path=CONFIG):
    reg,cfg,tc,corpus,receipt = prepared(path)
    cells = []
    for policy in reg["policies"]:
        for seed in reg["seeds"]:
            output,_ = base.artifact_paths(reg,policy,seed)
            actual = run(policy,seed,path)
            if actual!=json.loads(output.read_text()):
                raise RuntimeError("Cell replay differs")
            cells.append({"policy":policy,"seed":seed,"sha256":teacher.base.sha(output),
                          "summary":actual["result"]["summary"],"checkpoint_sha256":actual["checkpoint_sha256"]})
    return {"schema":"notch-collision-forks-matched-v0.1","status":"complete",
            "registration_sha256":teacher.base.sha(path),"source_sha256":teacher.base.sha(Path(__file__)),
            "corpus_sha256":receipt["corpus_sha256"],"cases_per_run":len(corpus["cases"]),
            "run_count":len(cells),"cells":cells,"optimizer_steps":0,
            "official_rows_evaluated":0,"protected_evaluation_accessed":False,
            "promotion":"no_parent_gate_changes","boundaries":reg["boundaries"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("prepare","verify-preparation","evaluate","verify","aggregate","verify-aggregate"))
    parser.add_argument("--config",type=Path,default=CONFIG)
    parser.add_argument("--policy")
    parser.add_argument("--seed",type=int)
    args = parser.parse_args()
    if args.action=="prepare":
        print(json.dumps(prepare(args.config)))
        return
    reg,cfg,tc,corpus,receipt = prepared(args.config)
    if args.action=="verify-preparation":
        _,_,_,old = context(args.config)
        generated,audit = preparation_data(reg,cfg,tc,old)
        if generated!=corpus or any(receipt[k]!=v for k,v in audit.items()):
            raise RuntimeError("Preparation replay differs")
        print(json.dumps({"status":"preparation_replay_exact","cases":len(corpus["cases"])}))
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
            raise RuntimeError("Saved replay differs")
        print(json.dumps({"status":"replay_exact","sha256":teacher.base.sha(output)}))
    else:
        base.write_json(output,result)
        if "result" in result:
            print(json.dumps({"policy":args.policy,"seed":args.seed,**result["result"]["summary"]["all"]}))
        else:
            print(json.dumps({k:v for k,v in result.items() if k not in ("cells","boundaries")}))


if __name__=="__main__":
    main()

