"""Learn a placement choice from exact-cover teacher labels, without search at runtime."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import random
import time

import torch
from torch import nn
from research_gym.neural.reasoning_shaper_training import peak_rss_bytes
from research_gym.scripts import arc_notch_packing_v0_1 as teacher

CONFIG = Path("configs/learned_notch_controller_v0_1.json")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_config(path=CONFIG):
    config = json.loads(path.read_text())
    for key, entry in config["components"].items():
        if teacher.base.sha(Path(entry["path"])) != entry["sha256"]:
            raise RuntimeError("Frozen teacher changed: "+key)
    return config, json.loads(Path(config["components"]["teacher_config"]["path"]).read_text())


def canonical_shape(cells):
    variants = []
    for swap in (False, True):
        for sy in (-1, 1):
            for sx in (-1, 1):
                transformed = [(sy*(c if swap else r), sx*(r if swap else c)) for r,c in cells]
                top = min(r for r,c in transformed)
                left = min(c for r,c in transformed)
                variants.append(tuple(sorted((r-top,c-left) for r,c in transformed)))
    return min(variants)


def shape_library():
    pools = {"train":[], "test":[], "extrapolation":[]}
    for width in range(1,5):
        for tops in itertools.product(range(3),repeat=width):
            if min(tops) != 0:
                continue
            for bottom in (3,4):
                cells = tuple((r,c) for c,top in enumerate(tops) for r in range(top,bottom+1))
                key = digest(canonical_shape(cells))
                group = int(key,16)%5
                split = "train" if group < 3 else "test" if group == 3 else "extrapolation"
                pools[split].append({"cells":sorted(cells),"width":width,"group":key})
    return pools


def make_cases(config):
    spec = config["generator"]
    rng = random.Random(spec["seed"])
    pools = shape_library()
    cases = []
    for split in ("train","test","extrapolation"):
        for index in range(spec[split+"_cases"]):
            count = rng.choice(spec[split+"_piece_counts"])
            shapes = [rng.choice(pools[split]) for _ in range(count)]
            width = max(10,sum(p["width"] for p in shapes)+count+1)
            grid = [[0]*width for _ in range(18)]
            host,piece,ink = rng.sample(range(1,10),3)
            for r in range(4):
                grid[r] = [host]*width
            target = [row[:] for row in grid]
            left = 1
            for shape in shapes:
                for r,c in shape["cells"]:
                    rr,cc = 1+r,left+c
                    target[rr][cc] = ink
                    if rr < 4:
                        grid[rr][cc] = 0
                left += shape["width"]+1
            order = list(range(count))
            rng.shuffle(order)
            left = 1
            for i in order:
                for r,c in shapes[i]["cells"]:
                    grid[10+r][left+c] = piece
                left += shapes[i]["width"]+1
            turns = rng.choice((0,1) if split != "extrapolation" else (2,3))
            for _ in range(turns):
                grid = [list(row) for row in zip(*grid[::-1])]
                target = [list(row) for row in zip(*target[::-1])]
            cases.append({"id":split+"-"+str(index),"split":split,"input":grid,"target":target,
                          "program":{"host_color":host,"piece_color":piece,"placed_color":ink},
                          "shape_groups":sorted({p["group"] for p in shapes}),"turns":turns})
    return cases


def problem(grid, program, teacher_config):
    frozen = teacher.base.freeze([grid],teacher.base.LIMITS)[0]
    h,w,host,holes,pieces,_ = teacher.prepare(
        frozen,program["host_color"],program["piece_color"],teacher_config["grammar"])
    candidates,attempts,reason = teacher.placement_candidates(
        h,w,host,holes,pieces,teacher_config["grammar"]["maximum_placement_attempts_per_piece"])
    if reason:
        raise teacher.base.Unsupported(reason)
    return {"grid":grid,"height":h,"width":w,"pieces":pieces,"holes":teacher.mask(holes,w),
            "candidates":candidates,"placement_attempts":attempts}


def legal_state(prob, remaining, occupied):
    legal = {i:[(j,p) for j,p in enumerate(prob["candidates"][i]) if not p["bits"] & occupied]
             for i in remaining}
    if not remaining or any(not p for p in legal.values()):
        return legal,None
    chosen = min(remaining,key=lambda i:(len(legal[i]),i))
    return legal,chosen


class Oracle:
    """Preparation-only feasibility search; neither model inputs nor runtime call it."""
    def __init__(self, prob, budget):
        self.prob,self.budget = prob,budget
        self.nodes,self.cache = 0,{}

    def feasible(self, remaining, occupied):
        key = tuple(remaining),occupied
        if key in self.cache:
            return self.cache[key]
        if self.nodes >= self.budget:
            raise teacher.base.Unsupported("teacher_node_budget_exceeded")
        self.nodes += 1
        covered = occupied & self.prob["holes"]
        if not remaining:
            answer = covered == self.prob["holes"]
        else:
            legal,chosen = legal_state(self.prob,remaining,occupied)
            possible = covered
            for values in legal.values():
                for _,p in values:
                    possible |= p["covered"]
            answer = False
            if chosen is not None and possible == self.prob["holes"]:
                rest = tuple(i for i in remaining if i != chosen)
                answer = any(self.feasible(rest,occupied|p["bits"]) for _,p in legal[chosen])
        self.cache[key] = answer
        return answer

    def assignment(self):
        remaining = tuple(range(len(self.prob["pieces"])))
        occupied,certificate = 0,[]
        if not self.feasible(remaining,occupied):
            return None
        while remaining:
            legal,chosen = legal_state(self.prob,remaining,occupied)
            rest = tuple(i for i in remaining if i != chosen)
            _,p = next((j,p) for j,p in legal[chosen] if self.feasible(rest,occupied|p["bits"]))
            certificate.append({"piece_id":chosen,"translation":p["translation"],
                                "destination_cells":p["cells"]})
            occupied |= p["bits"]
            remaining = rest
        return sorted(certificate,key=lambda p:p["piece_id"])


def sample_states(prob, spec, seed, oracle):
    rng = random.Random(seed)
    root = tuple(range(len(prob["pieces"])))
    remaining,occupied = root,0
    found = {}
    for _ in range(24):
        legal,chosen = legal_state(prob,remaining,occupied)
        if chosen is None:
            remaining,occupied = root,0
            continue
        if sum(map(len,legal.values())) > spec["candidate_limit"]:
            raise teacher.base.Unsupported("candidate_token_limit")
        key = remaining,occupied
        if key not in found:
            rest = tuple(i for i in remaining if i != chosen)
            labels = [[j,int(oracle.feasible(rest,occupied|p["bits"]))] for j,p in legal[chosen]]
            found[key] = {"remaining":list(remaining),"occupied":occupied,"chosen":chosen,"labels":labels}
        _,p = rng.choice(legal[chosen])
        occupied |= p["bits"]
        remaining = tuple(i for i in remaining if i != chosen)
        if len(found) >= spec["states_per_training_case"]:
            break
    return list(found.values())


@lru_cache(maxsize=8192)
def canvas_indices(bits,width):
    values = []
    while bits:
        low = bits & -bits
        index = low.bit_length()-1
        r,c = divmod(index,width)
        values.append(r*30+c)
        bits ^= low
    return values


def encode(prob, remaining, occupied, limit):
    legal,chosen = legal_state(prob,remaining,occupied)
    if chosen is None:
        return None,None,None
    entries = [(i,j,p) for i in remaining for j,p in legal[i]]
    if len(entries) > limit:
        raise teacher.base.Unsupported("candidate_token_limit")
    features = torch.zeros((len(entries),1812),dtype=torch.float32)
    uncovered = prob["holes"] & ~occupied
    hole_indices = [900+i for i in canvas_indices(uncovered,prob["width"])]
    if hole_indices:
        features[:,hole_indices] = 1
    for k,(i,j,p) in enumerate(entries):
        features[k,canvas_indices(p["bits"],prob["width"])] = 1
        part = prob["pieces"][i]
        top = min(r for r,c in p["cells"])
        left = min(c for r,c in p["cells"])
        features[k,1800:] = torch.tensor([
            int(i==chosen),i/8,part.area/64,part.height/30,part.width/30,
            top/30,left/30,(p["bits"]&uncovered).bit_count()/128,
            uncovered.bit_count()/128,len(remaining)/8,len(legal[i])/900,
            prob["height"]*prob["width"]/900])
    return features,entries,chosen


class Controller(nn.Module):
    def __init__(self,config,policy):
        super().__init__()
        if policy not in config["policies"]:
            raise ValueError("Unknown policy")
        self.policy = policy
        spec = config["architecture"]
        width = spec["d_model"]
        self.encoder = nn.Linear(spec["input_features"],width)
        if policy == "pooled_mlp":
            self.net = nn.Sequential(nn.Linear(2*width,spec["mlp_hidden"]),nn.GELU(),
                                     nn.Linear(spec["mlp_hidden"],width),nn.GELU(),nn.Linear(width,1))
        else:
            self.block = nn.TransformerEncoderLayer(
                width,spec["nhead"],spec["dim_feedforward"],dropout=spec["dropout"],
                activation="gelu",batch_first=True)
            self.head = nn.Linear(width,1)
            self.loops = spec["shared_loops"] if policy == "tied_transformer" else 1

    def forward(self, features, padding):
        hidden = self.encoder(features)
        if self.policy == "pooled_mlp":
            keep = (~padding).unsqueeze(-1)
            pooled = (hidden*keep).sum(1)/keep.sum(1).clamp_min(1)
            return self.net(torch.cat((hidden,pooled[:,None,:].expand_as(hidden)),-1)).squeeze(-1)
        for _ in range(self.loops):
            hidden = self.block(hidden,src_key_padding_mask=padding)
        return self.head(hidden).squeeze(-1)


def batch(rows, probs, config):
    encoded = []
    for case_id,state in rows:
        x,entries,chosen = encode(probs[case_id],tuple(state["remaining"]),state["occupied"],
                                 config["generator"]["candidate_limit"])
        labels = dict(state["labels"])
        targets = [labels[j] if i==chosen else -1 for i,j,p in entries]
        encoded.append((x,targets))
    length = max(len(x) for x,_ in encoded)
    x = torch.zeros((len(rows),length,1812))
    pad = torch.ones((len(rows),length),dtype=torch.bool)
    y = torch.full((len(rows),length),-1.0)
    for k,(values,targets) in enumerate(encoded):
        n = len(values)
        x[k,:n],pad[k,:n],y[k,:n] = values,False,torch.tensor(targets,dtype=torch.float32)
    return x,pad,y


def rollout(prob, program, teacher_config, config, model=None, forced_first=None):
    """No Oracle/teacher search: commit literal argmax choices once, with no repair."""
    remaining = tuple(range(len(prob["pieces"])))
    occupied,certificate,decisions = 0,[],[]
    while remaining:
        try:
            features,entries,chosen = encode(prob,remaining,occupied,config["generator"]["candidate_limit"])
        except teacher.base.Unsupported as exc:
            return {"prediction":None,"reason":str(exc),"decisions":decisions}
        if chosen is None:
            return {"prediction":None,"reason":"no_legal_remaining_piece","decisions":decisions}
        indices = [k for k,(i,j,p) in enumerate(entries) if i==chosen]
        if model is None:
            selected = indices[0]
        else:
            with torch.no_grad():
                logits = model(features[None],torch.zeros((1,len(entries)),dtype=torch.bool))[0]
            selected = max(indices,key=lambda k:float(logits[k]))
            if float(logits[selected]) < 0:
                return {"prediction":None,"reason":"model_refused","decisions":decisions}
        if forced_first is not None and not decisions:
            selected = next(k for k in indices if entries[k][1] == forced_first)
        i,j,p = entries[selected]
        occupied |= p["bits"]
        certificate.append({"piece_id":i,"translation":p["translation"],"destination_cells":p["cells"]})
        decisions.append({"piece_id":i,"candidate_index":j,"occupied":occupied})
        remaining = tuple(k for k in remaining if k!=i)
    output = teacher.render(prob["grid"],program,certificate)
    try:
        teacher.verify_certificate(prob["grid"],program,output,certificate,teacher_config)
    except ValueError as exc:
        return {"prediction":None,"reason":"invalid_final_certificate:"+str(exc),"decisions":decisions}
    return {"prediction":output,"reason":None,"decisions":decisions,"certificate":certificate}


def write_json(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as out:
        json.dump(value,out,indent=2,sort_keys=True)
        out.write("\n")


def prepare(config_path=CONFIG):
    config,teacher_config = load_config(config_path)
    root = Path(config["outputs"]["directory"])
    if (root/"corpus.json").exists() or (root/"preparation.json").exists():
        raise RuntimeError("Refusing to overwrite preparation")
    cases = make_cases(config)
    failures,states,baselines = [],{},[]
    group_sets = {split:set() for split in ("train","test","extrapolation")}
    for index,case in enumerate(cases):
        group_sets[case["split"]].update(case["shape_groups"])
        try:
            prob = problem(case["input"],case["program"],teacher_config)
            oracle = Oracle(prob,config["generator"]["teacher_node_budget_per_case"])
            certificate = oracle.assignment()
            if certificate is None:
                raise teacher.base.Unsupported("constructed_case_has_no_solution")
            output = teacher.render(case["input"],case["program"],certificate)
            teacher.verify_certificate(case["input"],case["program"],output,certificate,teacher_config)
            baseline_nodes = oracle.nodes
            sampled = sample_states(prob,config["generator"],config["generator"]["seed"]+index,oracle)
            states[case["id"]] = sampled
            baselines.append({"id":case["id"],"split":case["split"],"exact_search_nodes":baseline_nodes,
                              "teacher_expanded_states":oracle.nodes,"certificate":certificate,
                              "prediction":output,"greedy":rollout(prob,case["program"],teacher_config,config)})
        except (teacher.base.Unsupported,ValueError) as exc:
            failures.append({"id":case["id"],"reason":str(exc)})
    overlap = any(group_sets[a]&group_sets[b] for a,b in itertools.combinations(group_sets,2))
    labels = Counter(label for case in cases if case["split"]=="train"
                     for state in states.get(case["id"],[]) for _,label in state["labels"])
    passed = not failures and not overlap and labels[0]>0 and labels[1]>0
    corpus = {"cases":cases,"states":states}
    write_json(root/"corpus.json",corpus)
    receipt = {"status":"passed" if passed else "failed","registration_sha256":teacher.base.sha(config_path),
               "implementation_sha256":teacher.base.sha(Path(__file__)),
               "corpus_sha256":teacher.base.sha(root/"corpus.json"),"failures":failures,
               "shape_groups_disjoint":not overlap,"shape_group_counts":{k:len(v) for k,v in group_sets.items()},
               "train_labels":dict(labels),"states_per_split":{
                   split:sum(len(states.get(c["id"],[])) for c in cases if c["split"]==split)
                   for split in group_sets},"baselines":baselines,"official_rows_evaluated":0}
    write_json(root/"preparation.json",receipt)
    return receipt


def prepared(config_path=CONFIG):
    config,teacher_config = load_config(config_path)
    root = Path(config["outputs"]["directory"])
    receipt = json.loads((root/"preparation.json").read_text())
    if receipt["status"] != "passed" or receipt["registration_sha256"] != teacher.base.sha(config_path):
        raise RuntimeError("Preparation gate failed or registration changed")
    if receipt["corpus_sha256"] != teacher.base.sha(root/"corpus.json"):
        raise RuntimeError("Frozen corpus changed")
    if receipt["implementation_sha256"] != teacher.base.sha(Path(__file__)):
        raise RuntimeError("Prepared implementation changed")
    corpus = json.loads((root/"corpus.json").read_text())
    probs = {case["id"]:problem(case["input"],case["program"],teacher_config) for case in corpus["cases"]}
    return config,teacher_config,corpus,probs,receipt


def evaluate_model(model, config, teacher_config, corpus, probs):
    model.eval()
    results = []
    for case in corpus["cases"]:
        result = rollout(probs[case["id"]],case["program"],teacher_config,config,model)
        result.update(id=case["id"],split=case["split"],
                      valid_placement=result["prediction"] is not None,
                      exact_target=result["prediction"]==case["target"])
        results.append(result)
    confusion = {}
    for split in ("train","test","extrapolation"):
        counts = Counter()
        rows = [(c["id"],state) for c in corpus["cases"] if c["split"]==split
                for state in corpus["states"][c["id"]]]
        raw = []
        with torch.no_grad():
            for start in range(0,len(rows),config["training"]["batch_size"]):
                x,pad,y = batch(rows[start:start+config["training"]["batch_size"]],probs,config)
                prediction = model(x,pad)>=0
                for actual,guess in zip(y[y>=0].tolist(),prediction[y>=0].tolist()):
                    counts[("tp" if guess else "fn") if actual else ("fp" if guess else "tn")] += 1
                    raw.append(int(guess))
        confusion[split] = {**{k:counts[k] for k in ("tp","tn","fp","fn")},
                            "prediction_sha256":digest(raw)}
    summary = {}
    for split in ("train","test","extrapolation"):
        subset = [r for r in results if r["split"]==split]
        summary[split] = {"cases":len(subset),
                          "valid_placement_rate":sum(r["valid_placement"] for r in subset)/len(subset),
                          "exact_target_rate":sum(r["exact_target"] for r in subset)/len(subset),
                          "refusal_reasons":dict(Counter(r["reason"] for r in subset if r["reason"]))}
    return {"summary":summary,"local_confusion":confusion,"cases":results}


def artifact_paths(config,policy,seed):
    if policy not in config["policies"] or seed not in config["seeds"]:
        raise ValueError("Unregistered run")
    root = Path(config["outputs"]["directory"])
    stem = root/(policy+"_seed"+str(seed))
    return Path(str(stem)+".json"),Path(str(stem)+".pt")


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
    positive_weight = torch.tensor(labels["0"]/labels["1"])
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("prepare","train","verify"))
    parser.add_argument("--config",type=Path,default=CONFIG)
    parser.add_argument("--policy")
    parser.add_argument("--seed",type=int)
    args = parser.parse_args()
    if args.action=="prepare":
        value = prepare(args.config)
        print(json.dumps({k:v for k,v in value.items() if k!="baselines"}))
    elif args.action=="train":
        value = train(args.policy,args.seed,args.config)
        print(json.dumps({k:v for k,v in value.items() if k!="result"}))
        print(json.dumps(value["result"]["summary"]))
    else:
        print(json.dumps(verify(args.policy,args.seed,args.config)))


if __name__ == "__main__":
    main()
