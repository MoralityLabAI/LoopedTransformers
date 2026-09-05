"""A learned finite periodic-group cell, executed without oracle correction."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import random
import time

import torch
from torch import nn

from research_gym.neural.reasoning_shaper_training import peak_rss_bytes
from research_gym.scripts.arc_visible_composition_v0_1 import select_rows, sha

CONFIG_PATH = Path("configs/learned_periodic_cell_v0_1.json")
REFUSE = 10


def teacher(hist):
    active = [i for i,n in enumerate(hist) if n]
    return active[0] if len(active) == 1 and hist[active[0]] == 2 else REFUSE


def all_histograms():
    return list(itertools.product(range(3),repeat=10))


def hist_index(hist):
    index = 0
    for count in hist:
        index = index*3 + count
    return index


def training_rows(config):
    rows = [h for h in all_histograms() if sum(n>0 for n in h) <= 2]
    repeated = []
    for hist in rows:
        repetitions = config["training"]["positive_repetitions" if teacher(hist) != REFUSE else "negative_repetitions"]
        repeated.extend([hist]*repetitions)
    return torch.tensor(repeated,dtype=torch.long), torch.tensor([teacher(h) for h in repeated],dtype=torch.long)


class Cell(nn.Module):
    def __init__(self,config,policy):
        super().__init__()
        self.policy = policy
        if policy == "tied_transformer":
            spec=config["architectures"][policy]
            width=spec["d_model"]
            self.counts=nn.Embedding(3,width)
            self.colors=nn.Embedding(10,width)
            self.block=nn.TransformerEncoderLayer(width,spec["nhead"],spec["dim_feedforward"],
                                                  dropout=spec["dropout"],activation="gelu",batch_first=True)
            self.loops=spec["shared_loops"]
            self.head=nn.Linear(10*width,11)
        elif policy == "mlp":
            a,b=config["architectures"][policy]["hidden_sizes"]
            self.net=nn.Sequential(nn.Linear(30,a),nn.GELU(),nn.Linear(a,b),nn.GELU(),nn.Linear(b,11))
        else:
            raise ValueError("Unknown policy")

    def forward(self,x):
        if self.policy == "mlp":
            return self.net(torch.nn.functional.one_hot(x,num_classes=3).float().flatten(1))
        hidden=self.counts(x)+self.colors(torch.arange(10,device=x.device))[None,:,:]
        for _ in range(self.loops):
            hidden=self.block(hidden)
        return self.head(hidden.flatten(1))


def prediction_table(model):
    model.eval()
    values=torch.tensor(all_histograms(),dtype=torch.long)
    outputs=[]
    with torch.no_grad():
        for batch in values.split(512):
            outputs.extend(model(batch).argmax(-1).tolist())
    return outputs


def local_metrics(table):
    histograms=all_histograms()
    truth=[teacher(h) for h in histograms]
    sparse=[i for i,h in enumerate(histograms) if sum(n>0 for n in h)<=2]
    dense=[i for i,h in enumerate(histograms) if sum(n>0 for n in h)>=3]
    supported=[i for i,t in enumerate(truth) if t != REFUSE]
    return {"total_histograms":len(table),"exact_count":sum(p==t for p,t in zip(table,truth)),
            "trained_unique_histograms":len(sparse),"trained_exact_count":sum(table[i]==truth[i] for i in sparse),
            "supported_color_accuracy":sum(table[i]==truth[i] for i in supported)/len(supported),
            "unseen_dense_histograms":len(dense),"unseen_dense_false_accepts":sum(table[i]!=REFUSE for i in dense),
            "table_sha256":hashlib.sha256(bytes(table)).hexdigest()}


def execute(grid,table,hypotheses,mask=0):
    """All semantic group decisions are literal model-table outputs."""
    height,width=len(grid),len(grid[0])
    missing=[(r,c) for r in range(height) for c in range(width) if grid[r][c]==mask]
    if not missing:
        return None
    known=[(r,c,grid[r][c]) for r in range(height) for c in range(width) if grid[r][c]!=mask]
    consensus=None
    for ph in range(1,min(hypotheses["maximum_period"],height//2)+1):
        for pw in range(1,min(hypotheses["maximum_period"],width//2)+1):
            groups=[[0]*10 for _ in range(ph*pw)]
            for r,c,color in known:
                counts=groups[(r%ph)*pw+c%pw]
                counts[color]=min(2,counts[color]+1)
            symbols=[table[hist_index(counts)] for counts in groups]
            if REFUSE in symbols:
                continue
            output=[list(row) for row in grid]
            for r,c in missing:
                output[r][c]=symbols[(r%ph)*pw+c%pw]
            if output == grid:
                continue
            if consensus is None:
                consensus=output
            elif output != consensus:
                return None
    return consensus


def make_cases(config):
    spec=config["synthetic"]
    rng=random.Random(spec["seed"])
    cases=[]
    for index in range(spec["positive_count"]):
        family=spec["families"][index%len(spec["families"])]
        ph=rng.choice(spec["periods"])
        pw=ph if family == "modular_product_tile" else rng.choice(spec["periods"])
        tile=[[1+(r*c)%ph if family == "modular_product_tile" else rng.randrange(1,10)
               for c in range(pw)] for r in range(ph)]
        height=rng.randint(max(spec["grid_size_min"],2*ph),spec["grid_size_max"])
        width=rng.randint(max(spec["grid_size_min"],2*pw),spec["grid_size_max"])
        target=[[tile[r%ph][c%pw] for c in range(width)] for r in range(height)]
        source=[row[:] for row in target]
        cells=list(itertools.product(range(height),range(width)))
        remaining={}
        for r,c in cells:
            key=(r%ph,c%pw)
            remaining[key]=remaining.get(key,0)+1
        rng.shuffle(cells)
        wanted=int(height*width*spec["mask_fraction"])
        masked=0
        for r,c in cells:
            key=(r%ph,c%pw)
            if remaining[key] > spec["minimum_remaining_observations_per_true_residue"]:
                source[r][c]=0
                remaining[key]-=1
                masked+=1
                if masked >= wanted:
                    break
        cases.append({"id":"positive-"+str(index),"family":family,"input":source,"target":target})
    for index in range(spec["negative_count"]):
        family=spec["negative_families"][index%len(spec["negative_families"])]
        a,b=rng.sample(range(1,10),2)
        if family == "ambiguous_checker":
            size=rng.choice([4,6,8,10])
            source=[[a if r%2==0 and c%2==0 else b if r%2==1 and c%2==1 else 0
                     for c in range(size)] for r in range(size)]
        elif family == "all_masked":
            size=rng.randint(4,12)
            source=[[0]*size for _ in range(size)]
        else:
            colors=rng.sample(range(1,10),4)
            a,b,c,d=colors
            source=[[a,b,a,b],[c,d,c,0],[a,b,a,b],[c,0,c,0]]
        cases.append({"id":"negative-"+str(index),"family":family,"input":source,"target":None})
    return cases


def load_context(config):
    prior_path=Path(config["prior_config"])
    if sha(prior_path) != config["prior_config_sha256"]:
        raise RuntimeError("Prior config mismatch")
    prior=json.loads(prior_path.read_text())
    selection_path=Path(prior["prior_registration"])
    if sha(selection_path) != prior["prior_registration_sha256"]:
        raise RuntimeError("Selection registration mismatch")
    selection=json.loads(selection_path.read_text())
    root=Path(config["source_root"])
    paths={k:root/selection[k]["path"] for k in ("source","baseline")}
    for key,path in paths.items():
        if sha(path) != selection[key]["sha256"]:
            raise RuntimeError("Frozen input changed:"+key)
    baseline=json.loads(paths["baseline"].read_text())
    if baseline["split"] != "training" or baseline["evaluation_target_leakage"]:
        raise RuntimeError("Invalid baseline")
    with paths["source"].open(encoding="utf-8") as source:
        rows=select_rows((json.loads(line) for line in source if line.strip()),
                         {r["source_index"] for r in baseline["failures"]})
    return prior["hypotheses"],rows,{key:sha(path) for key,path in paths.items()}


def evaluate(table,cases,rows,hypotheses):
    synthetic=[]
    for case in cases:
        output=execute(case["input"],table,hypotheses)
        synthetic.append({"id":case["id"],"family":case["family"],"positive":case["target"] is not None,
                          "exact":output==case["target"],"refused":output is None,"prediction":output})
    arc=[]
    for row in rows:
        predictions=[execute(pair["input"],table,hypotheses) for pair in row["pairs"]]
        arc.append({"source_indices":row["source_indices"],"canonical_sha256":row["canonical_sha256"],
                    "all_demonstrations_exact":all(p==pair["output"] for p,pair in zip(predictions,row["pairs"])),
                    "demonstrations":[{"exact":p==pair["output"],"refused":p is None,"prediction":p}
                                      for p,pair in zip(predictions,row["pairs"])]})
    positives=[r for r in synthetic if r["positive"]]
    negatives=[r for r in synthetic if not r["positive"]]
    return {"synthetic_complete_grid_accuracy":sum(r["exact"] for r in positives)/len(positives),
            "synthetic_refusal_accuracy":sum(r["exact"] for r in negatives)/len(negatives),
            "arc_all_demo_exact_tasks":sum(r["all_demonstrations_exact"] for r in arc),
            "arc_tasks":len(arc),"synthetic":synthetic,"arc":arc}


def paths(config,policy,seed):
    root=Path(config["outputs"]["directory"])
    stem=root/(policy+"_seed"+str(seed))
    return Path(str(stem)+".json"),Path(str(stem)+".pt")


def prepare(config):
    root=Path(config["outputs"]["directory"])
    corpus=Path(config["outputs"]["corpus"])
    baseline_path=root/"exact_baseline.json"
    if corpus.exists() or baseline_path.exists():
        raise RuntimeError("Refusing to overwrite prepared artifacts")
    hypotheses,rows,hashes=load_context(config)
    cases=make_cases(config)
    baseline=evaluate([teacher(h) for h in all_histograms()],cases,rows,hypotheses)
    root.mkdir(parents=True,exist_ok=True)
    with corpus.open("x",encoding="utf-8") as output:
        for case in cases:
            output.write(json.dumps(case,separators=(",",":"))+"\n")
    payload={"registration_sha256":sha(CONFIG_PATH),"corpus_sha256":sha(corpus),"inputs":hashes,
             "result":baseline,"official_rows_evaluated":0}
    with baseline_path.open("x",encoding="utf-8") as output:
        json.dump(payload,output,indent=2,sort_keys=True)
        output.write("\n")
    print(json.dumps({"prepared_cases":len(cases),"baseline_arc_exact":baseline["arc_all_demo_exact_tasks"],
                      "baseline_synthetic_exact":baseline["synthetic_complete_grid_accuracy"],
                      "baseline_refusal_exact":baseline["synthetic_refusal_accuracy"]}))


def run(config,policy,seed):
    metrics_path,checkpoint_path=paths(config,policy,seed)
    if metrics_path.exists() or checkpoint_path.exists():
        raise RuntimeError("Refusing to overwrite run artifacts")
    torch.set_num_threads(config["training"]["torch_threads"])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    random.seed(seed)
    hypotheses,rows,hashes=load_context(config)
    corpus=Path(config["outputs"]["corpus"])
    cases=[json.loads(line) for line in corpus.read_text().splitlines()]
    baseline_path=Path(config["outputs"]["directory"])/"exact_baseline.json"
    baseline=json.loads(baseline_path.read_text())
    if baseline["registration_sha256"] != sha(CONFIG_PATH) or baseline["corpus_sha256"] != sha(corpus) or baseline["inputs"] != hashes:
        raise RuntimeError("Prepared input mismatch")
    model=Cell(config,policy)
    train_x,train_y=training_rows(config)
    spec=config["training"]
    optimizer=torch.optim.AdamW(model.parameters(),lr=spec["learning_rate"],weight_decay=spec["weight_decay"])
    losses=[]
    start=time.perf_counter()
    steps=0
    for epoch in range(spec["epochs"]):
        model.train()
        order=torch.randperm(len(train_x))
        total=0.
        for indices in order.split(spec["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss=nn.functional.cross_entropy(model(train_x[indices]),train_y[indices])
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise RuntimeError("Nonfinite gradients")
            optimizer.step()
            total+=loss.item()*len(indices)
            steps+=1
        losses.append(total/len(train_x))
    training_seconds=time.perf_counter()-start
    table=prediction_table(model)
    local=local_metrics(table)
    evaluation=evaluate(table,cases,rows,hypotheses)
    gates={"supported_color_accuracy":local["supported_color_accuracy"]==1,
           "unseen_dense_false_accepts":local["unseen_dense_false_accepts"]==0,
           "synthetic_complete_grid_accuracy":evaluation["synthetic_complete_grid_accuracy"]==1,
           "synthetic_refusal_accuracy":evaluation["synthetic_refusal_accuracy"]==1,
           "arc_not_worse_than_exact_periodic_baseline":evaluation["arc_all_demo_exact_tasks"]>=baseline["result"]["arc_all_demo_exact_tasks"]}
    torch.save({"state_dict":model.state_dict(),"policy":policy,"seed":seed,"registration_sha256":sha(CONFIG_PATH)},checkpoint_path)
    metrics={"schema":config["schema"],"policy":policy,"seed":seed,"registration_sha256":sha(CONFIG_PATH),
             "source_sha256":sha(Path(__file__)),"corpus_sha256":sha(corpus),"baseline_sha256":sha(baseline_path),
             "inputs":hashes,"checkpoint_sha256":sha(checkpoint_path),
             "parameters":sum(p.numel() for p in model.parameters()),"training_rows":len(train_x),
             "optimizer_steps":steps,"epoch_losses":losses,"training_seconds":training_seconds,
             "total_seconds":time.perf_counter()-start,"peak_rss_bytes":peak_rss_bytes(),
             "local":local,"evaluation":evaluation,"gates":gates,
             "exhaustive_semantics_exact":local["exact_count"]==local["total_histograms"],
             "official_rows_evaluated":0,"protected_evaluation_accessed":False,
             "checkpoint_replay_pending":True}
    with metrics_path.open("x",encoding="utf-8") as output:
        json.dump(metrics,output,indent=2,sort_keys=True)
        output.write("\n")
    print(json.dumps({k:v for k,v in metrics.items() if k not in ("epoch_losses","evaluation","inputs")},
                     sort_keys=True))


def verify(config,policy,seed):
    metrics_path,checkpoint_path=paths(config,policy,seed)
    metrics=json.loads(metrics_path.read_text())
    if metrics["checkpoint_sha256"] != sha(checkpoint_path) or metrics["registration_sha256"] != sha(CONFIG_PATH):
        raise RuntimeError("Checkpoint or registration changed")
    torch.set_num_threads(1)
    model=Cell(config,policy)
    checkpoint=torch.load(checkpoint_path,map_location="cpu",weights_only=True)
    if checkpoint["policy"] != policy or checkpoint["seed"] != seed or checkpoint["registration_sha256"] != sha(CONFIG_PATH):
        raise RuntimeError("Checkpoint identity mismatch")
    model.load_state_dict(checkpoint["state_dict"],strict=True)
    table=prediction_table(model)
    hypotheses,rows,hashes=load_context(config)
    corpus=Path(config["outputs"]["corpus"])
    cases=[json.loads(line) for line in corpus.read_text().splitlines()]
    if hashes != metrics["inputs"] or sha(corpus) != metrics["corpus_sha256"]:
        raise RuntimeError("Evaluation input changed")
    if local_metrics(table) != metrics["local"] or evaluate(table,cases,rows,hypotheses) != metrics["evaluation"]:
        raise RuntimeError("Checkpoint behavior differs")
    return {"policy":policy,"seed":seed,"status":"checkpoint_replay_exact","metrics_sha256":sha(metrics_path),
            "table_sha256":metrics["local"]["table_sha256"]}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--policy",choices=["tied_transformer","mlp"])
    parser.add_argument("--seed",type=int)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    config=json.loads(CONFIG_PATH.read_text())
    if args.prepare:
        prepare(config)
    else:
        if args.policy not in config["policies"] or args.seed not in config["seeds"]:
            raise ValueError("Unregistered run")
        if args.verify:
            print(json.dumps(verify(config,args.policy,args.seed)))
        else:
            run(config,args.policy,args.seed)


if __name__ == "__main__":
    main()
