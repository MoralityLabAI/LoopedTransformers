"""Frozen-controller factor probes; no training or inference normalization."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
import random
import statistics
import torch
from research_gym.scripts import learned_notch_controller_v0_2 as prior

base = prior.base
teacher = base.teacher
CONFIG = Path("configs/notch_transfer_factors_v0_1.json")


def context(path=CONFIG):
    reg = json.loads(path.read_text())
    for key,entry in reg["components"].items():
        if teacher.base.sha(Path(entry["path"])) != entry["sha256"]:
            raise RuntimeError("Frozen controller mismatch: "+key)
    config,tc,corpus,probs,receipt = prior.prepared(Path(reg["components"]["controller_config"]["path"]))
    if reg["policies"]!=config["policies"] or reg["seeds"]!=config["seeds"]:
        raise RuntimeError("Registered model matrix changed")
    return reg,config,tc,corpus


def rotate(grid, turns):
    result = [list(row) for row in grid]
    for _ in range(turns%4):
        result = [list(row) for row in zip(*result[::-1])]
    return result


def rebuild_depth(grid, target, program, depth):
    h,w = len(grid),len(grid[0])
    host,piece,ink = program["host_color"],program["piece_color"],program["placed_color"]
    source = [[host if r<depth else 0 for c in range(w)] for r in range(h)]
    output = deepcopy(source)
    for r in range(h):
        for c in range(w):
            if target[r][c]==ink:
                source[r][c] = 0
                output[r][c] = ink
    for r,row in enumerate(grid):
        for c,value in enumerate(row):
            if value==piece:
                source[r][c] = piece
    return source,output


def dimensions(shape):
    return shape["width"],max(r for r,c in shape["cells"])+1


def matched_cases(reg, parents):
    spec = reg["shape_count"]
    rng = random.Random(spec["seed"])
    library = base.shape_library()
    indexed = {pool:defaultdict(list) for pool in spec["shape_pools"]}
    for pool in indexed:
        for shape in library[pool]:
            indexed[pool][dimensions(shape)].append(shape)
    common = sorted(set.intersection(*(set(values) for values in indexed.values())))
    if not common:
        raise RuntimeError("No dimension-matched shape pools")
    seen = {g for c in parents if c["split"]=="train" for g in c["shape_groups"]}
    results = []
    for replicate in range(spec["replicates"]):
        sizes = [rng.choice(common) for _ in range(5)]
        shapes = {pool:[rng.choice(indexed[pool][size]) for size in sizes] for pool in indexed}
        slots = list(range(5))
        rng.shuffle(slots)
        host,piece,ink = rng.sample(range(1,10),3)
        program = {"host_color":host,"piece_color":piece,"placed_color":ink}
        h,w = spec["canvas"]
        for pool in spec["shape_pools"]:
            for count in spec["piece_counts"]:
                grid = [[host if r<spec["host_depth"] else 0 for c in range(w)] for r in range(h)]
                target = deepcopy(grid)
                for i,shape in enumerate(shapes[pool][:count]):
                    for r,c in shape["cells"]:
                        rr,cc = 1+r,1+5*i+c
                        target[rr][cc] = ink
                        if rr<spec["host_depth"]:
                            grid[rr][cc] = 0
                        grid[10+r][1+5*slots[i]+c] = piece
                results.append({"id":f"shape_count/{replicate}/{pool}/{count}",
                    "family":"shape_count","origin":f"matched-{replicate}","split":pool,"pool":pool,
                    "level":count,"reference_level":2,"input":grid,"target":target,"program":program,
                    "dimensions":[list(d) for d in sizes[:count]],"source_slots":slots[:count],
                    "shape_groups":[s["group"] for s in shapes[pool][:count]],
                    "previously_observed_shape_count":sum(s["group"] in seen for s in shapes[pool][:count]),
                    "identity_control":False})
    return results


def make_cases(reg, parents):
    results = []
    for original in parents:
        grid = rotate(original["input"],-original["turns"])
        target = rotate(original["target"],-original["turns"])
        shared = {"origin":original["id"],"split":original["split"],"program":original["program"]}
        for turns in range(4):
            case = dict(shared,id=f"orientation/{original['id']}/{turns}",family="orientation",
                        level=turns,reference_level=original["turns"],
                        input=rotate(grid,turns),target=rotate(target,turns),
                        identity_control=turns==original["turns"])
            if case["identity_control"] and (case["input"]!=original["input"] or case["target"]!=original["target"]):
                raise RuntimeError("Orientation identity mismatch")
            results.append(case)
        for depth in reg["native_depth"]["depths"]:
            source,output = rebuild_depth(grid,target,original["program"],depth)
            case = dict(shared,id=f"depth/{original['id']}/{depth}",family="depth",level=depth,
                        reference_level=4,input=rotate(source,original["turns"]),
                        target=rotate(output,original["turns"]),identity_control=depth==4)
            if case["identity_control"] and (case["input"]!=original["input"] or case["target"]!=original["target"]):
                raise RuntimeError("Depth identity mismatch")
            results.append(case)
    return results+matched_cases(reg,parents)


def normalized(cells):
    top,left = min(r for r,c in cells),min(c for r,c in cells)
    return tuple(sorted((r-top,c-left) for r,c in cells))


def target_certificate(case, prob, tc):
    """Match literal translated components, without candidate search."""
    targets = [p for p in teacher.base.selected(case["target"],"all")
               if p.color==case["program"]["placed_color"]]
    unused = list(targets)
    certificate = []
    for i,part in enumerate(prob["pieces"]):
        matches = [j for j,p in enumerate(unused) if normalized(part.cells)==normalized(p.cells)]
        if not matches:
            raise RuntimeError("Target does not preserve a piece shape")
        target = unused.pop(matches[0])
        dr = min(r for r,c in target.cells)-min(r for r,c in part.cells)
        dc = min(c for r,c in target.cells)-min(c for r,c in part.cells)
        certificate.append({"piece_id":i,"translation":[dr,dc],
                            "destination_cells":[list(p) for p in target.cells]})
    if unused:
        raise RuntimeError("Unused target piece")
    teacher.verify_certificate(case["input"],case["program"],case["target"],certificate,tc)
    return certificate


def prepare(path=CONFIG):
    reg,config,tc,corpus = context(path)
    root = Path(reg["outputs"]["directory"])
    if (root/"corpus.jsonl").exists() or (root/"preparation.json").exists():
        raise RuntimeError("Refusing to overwrite preparation")
    failures,references = [],[]
    try:
        cases = make_cases(reg,corpus["cases"])
    except (ValueError,RuntimeError) as exc:
        cases = []
        failures.append({"stage":"generation","reason":str(exc)})
    if len(cases)!=reg["preparation"]["expected_cases"] or len({c["id"] for c in cases})!=len(cases):
        failures.append({"stage":"generation","reason":"case_count_or_identity_mismatch"})
    for case in cases:
        try:
            prob = base.problem(case["input"],case["program"],tc)
            certificate = target_certificate(case,prob,tc)
        except (ValueError,RuntimeError) as exc:
            failures.append({"id":case["id"],"reason":str(exc)})
            continue
        oracle = base.Oracle(prob,reg["preparation"]["reference_solver_node_budget"])
        try:
            exact = oracle.assignment()
            if exact is None:
                raise RuntimeError("Reference refuses certified solvable case")
            output = teacher.render(case["input"],case["program"],exact)
            teacher.verify_certificate(case["input"],case["program"],output,exact,tc)
            reference = {"status":"valid","prediction":output,"exact_target":output==case["target"]}
        except teacher.base.Unsupported as exc:
            reference = {"status":"budget_failure","reason":str(exc)}
        references.append({"id":case["id"],"target_certificate":certificate,"reference":reference,
                           "reference_expanded_states":oracle.nodes,
                           "root_candidate_count":sum(map(len,prob["candidates"]))})
    root.mkdir(parents=True,exist_ok=True)
    with (root/"corpus.jsonl").open("x",encoding="utf-8") as output:
        for case in cases:
            output.write(json.dumps(case,separators=(",",":"))+"\n")
    receipt = {"status":"passed" if not failures else "failed","cases":len(cases),
               "family_counts":dict(Counter(c["family"] for c in cases)),
               "registration_sha256":teacher.base.sha(path),"implementation_sha256":teacher.base.sha(Path(__file__)),
               "corpus_sha256":teacher.base.sha(root/"corpus.jsonl"),"failures":failures,"references":references,
               "reference_budget_failures":sum(r["reference"]["status"]=="budget_failure" for r in references),
               "identity_controls":sum(c["identity_control"] for c in cases)}
    base.write_json(root/"preparation.json",receipt)
    return receipt


def prepared(path=CONFIG):
    reg,config,tc,parent = context(path)
    root = Path(reg["outputs"]["directory"])
    receipt = json.loads((root/"preparation.json").read_text())
    if (receipt["status"]!="passed" or receipt["registration_sha256"]!=teacher.base.sha(path) or
        receipt["implementation_sha256"]!=teacher.base.sha(Path(__file__)) or
        receipt["corpus_sha256"]!=teacher.base.sha(root/"corpus.jsonl")):
        raise RuntimeError("Preparation/source/corpus gate mismatch")
    with (root/"corpus.jsonl").open(encoding="utf-8") as source:
        cases = [json.loads(line) for line in source if line.strip()]
    if len(cases)!=reg["preparation"]["expected_cases"]:
        raise RuntimeError("Probe denominator changed")
    return reg,config,tc,parent,cases,receipt


def summary(records):
    groups = defaultdict(list)
    for r in records:
        groups[f"{r['family']}/{r['split']}/{r['level']}"].append(r)
    return {key:{"cases":len(values),"valid_placement_rate":sum(r["valid_placement"] for r in values)/len(values),
                 "exact_target_rate":sum(r["exact_target"] for r in values)/len(values),
                 "refusal_reasons":dict(Counter(r["reason"] for r in values if r["reason"]))}
            for key,values in sorted(groups.items())}


def paired(records):
    index = {(r["family"],r["origin"],r.get("pool"),r["level"]):r for r in records}
    groups = defaultdict(list)
    for r in records:
        if r["level"]!=r["reference_level"]:
            baseline = index[r["family"],r["origin"],r.get("pool"),r["reference_level"]]
            key = f"{r['family']}/{r['split']}/{r['reference_level']}->{r['level']}"
            groups[key].append((baseline,r))
        if r["family"]=="shape_count" and r["pool"]!="train":
            baseline = index["shape_count",r["origin"],"train",r["level"]]
            groups[f"shape_pool/{r['level']}/train->{r['pool']}"].append((baseline,r))
    result = {}
    for key,values in sorted(groups.items()):
        counts = Counter(("both_valid" if b["valid_placement"] else "lost") if a["valid_placement"]
                         else ("gained" if b["valid_placement"] else "both_failed") for a,b in values)
        result[key] = {"pairs":len(values),**{k:counts[k] for k in ("both_valid","lost","gained","both_failed")},
                       "valid_rate_delta":sum(b["valid_placement"]-a["valid_placement"] for a,b in values)/len(values),
                       "exact_rate_delta":sum(b["exact_target"]-a["exact_target"] for a,b in values)/len(values)}
    return result


def result_path(reg,policy,seed):
    if policy not in reg["policies"] or seed not in reg["seeds"]:
        raise ValueError("Unregistered checkpoint")
    return Path(reg["outputs"]["directory"])/(policy+"_seed"+str(seed)+".json")


def run(policy,seed,path=CONFIG):
    reg,config,tc,parent,cases,receipt = prepared(path)
    result_path(reg,policy,seed)
    checkpoint_replay = prior.verify(policy,seed,Path(reg["components"]["controller_config"]["path"]))
    metrics_path,checkpoint_path = base.artifact_paths(config,policy,seed)
    saved = json.loads(metrics_path.read_text())
    controls = {r["id"]:r for r in saved["result"]["cases"]}
    torch.set_num_threads(config["training"]["torch_threads"])
    torch.use_deterministic_algorithms(True)
    model = base.Controller(config,policy)
    model.load_state_dict(torch.load(checkpoint_path,map_location="cpu",weights_only=True),strict=True)
    model.eval()
    records = []
    identities = 0
    for case in cases:
        prob = base.problem(case["input"],case["program"],tc)
        result = base.rollout(prob,case["program"],tc,config,model)
        if case["identity_control"]:
            expected = {k:v for k,v in controls[case["origin"]].items()
                        if k in ("prediction","reason","decisions","certificate")}
            if result!=expected:
                raise RuntimeError("Frozen identity rollout changed: "+case["id"])
            identities += 1
        result.update({k:case[k] for k in ("id","family","origin","split","level","reference_level")})
        if "pool" in case:
            result["pool"] = case["pool"]
        result["valid_placement"] = result["prediction"] is not None
        result["exact_target"] = result["prediction"]==case["target"]
        records.append(result)
    if identities!=receipt["identity_controls"]:
        raise RuntimeError("Identity control count changed")
    return {"schema":"notch-transfer-factors-cell-v0.1","status":"complete","policy":policy,"seed":seed,
            "registration_sha256":teacher.base.sha(path),"corpus_sha256":receipt["corpus_sha256"],
            "checkpoint_sha256":teacher.base.sha(checkpoint_path),"checkpoint_replay":checkpoint_replay,
            "probe_cases":len(records),"identity_replays":identities,
            "summary":summary(records),"paired":paired(records),"records":records,
            "optimizer_steps":0,"official_rows_evaluated":0,"protected_evaluation_accessed":False}


def aggregate(path=CONFIG):
    reg,config,tc,parent,cases,receipt = prepared(path)
    cells = []
    for policy in reg["policies"]:
        for seed in reg["seeds"]:
            target = result_path(reg,policy,seed)
            if not target.exists():
                raise RuntimeError("Incomplete factor matrix")
            saved = json.loads(target.read_text())
            if run(policy,seed,path)!=saved:
                raise RuntimeError("Factor cell replay differs")
            cells.append({"policy":policy,"seed":seed,"path":str(target),"sha256":teacher.base.sha(target),
                          "summary":saved["summary"],"paired":saved["paired"]})
            print(json.dumps({"policy":policy,"seed":seed,"replay":"exact"}),flush=True)
    means,contrasts = {},{}
    for policy in reg["policies"]:
        selected = [r for r in cells if r["policy"]==policy]
        means[policy] = {key:{"cases_per_seed":selected[0]["summary"][key]["cases"],
                               **{metric:statistics.mean(c["summary"][key][metric] for c in selected)
                                  for metric in ("valid_placement_rate","exact_target_rate")}}
                         for key in selected[0]["summary"]}
        contrasts[policy] = {key:{"pairs_per_seed":selected[0]["paired"][key]["pairs"],
                                 **{metric:statistics.mean(c["paired"][key][metric] for c in selected)
                                    for metric in ("lost","gained","valid_rate_delta","exact_rate_delta")}}
                            for key in selected[0]["paired"]}
    return {"schema":"notch-transfer-factors-matched-v0.1","status":"complete",
            "registration_sha256":teacher.base.sha(path),"corpus_sha256":receipt["corpus_sha256"],
            "run_count":len(cells),"cases_per_run":len(cases),"identity_replays_per_run":receipt["identity_controls"],
            "policy_means":means,"paired_policy_means":contrasts,"cells":cells,
            "reference_budget_failures":receipt["reference_budget_failures"],
            "optimizer_steps":0,"official_rows_evaluated":0,"protected_evaluation_accessed":False,
            "decision":"descriptive_failure_localization_only","boundaries":reg["boundaries"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("prepare","evaluate","verify","aggregate","verify-aggregate"))
    parser.add_argument("--policy")
    parser.add_argument("--seed",type=int)
    parser.add_argument("--config",type=Path,default=CONFIG)
    args = parser.parse_args()
    reg,_,_,_ = context(args.config)
    if args.action=="prepare":
        receipt = prepare(args.config)
        print(json.dumps({k:v for k,v in receipt.items() if k!="references"}))
        return
    if args.action in ("evaluate","verify"):
        target = result_path(reg,args.policy,args.seed)
        if args.action=="evaluate" and target.exists():
            raise RuntimeError("Refusing to overwrite factor result")
        result = run(args.policy,args.seed,args.config)
    else:
        target = Path(reg["outputs"]["directory"])/"matched_result.json"
        if args.action=="aggregate" and target.exists():
            raise RuntimeError("Refusing to overwrite factor aggregate")
        result = aggregate(args.config)
    if args.action.startswith("verify"):
        if json.loads(target.read_text())!=result:
            raise RuntimeError("Factor replay differs")
        print(json.dumps({"status":"factor_replay_exact","sha256":teacher.base.sha(target)}))
    else:
        base.write_json(target,result)
        print(json.dumps({"status":"complete","path":str(target),"sha256":teacher.base.sha(target)}))


if __name__=="__main__":
    main()

