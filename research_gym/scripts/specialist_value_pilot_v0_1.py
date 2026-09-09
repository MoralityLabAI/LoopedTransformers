"""Frozen small specialist-value diagnostic. See configs/specialist_value_pilot_v0_1.json."""
from __future__ import annotations
import argparse, ast, ctypes, hashlib, itertools, json, math, os, random, subprocess, sys, tempfile, time
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research_gym.neural.looped_decoder import DecoderBlock
CFG = ROOT / "configs/specialist_value_pilot_v0_1.json"
OUT = ROOT / "experiments/specialist_value_pilot_v0_1"
FAMILIES = ("boolean", "web", "math")

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(path, obj):
    with Path(path).open("x", encoding="utf8") as f:
        json.dump(obj, f, sort_keys=True, indent=2)
        f.write("\n")

def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))

def source_hashes():
    cfg = read(CFG)
    return {p: digest(ROOT / p) for p in cfg["source_files"] + [str(CFG.relative_to(ROOT))]}

def verify():
    m = read(OUT / "manifest.json")
    if source_hashes() != m["sources"]:
        raise ValueError("Frozen source/config drift")
    for p, h in m["corpora"].items():
        if digest(OUT / p) != h:
            raise ValueError("Corpus drift: " + p)
    return m

def fs(x):
    return str(x.numerator) if x.denominator == 1 else str(x)

def actions(values, expressions=None):
    expressions = expressions or [fs(v) for v in values]
    result = []
    for i in range(len(values)):
        for j in range(len(values)):
            if i == j: continue
            for op in "+-*/":
                if op in "+*" and i > j: continue
                if op == "/" and not values[j]: continue
                a, b = values[i], values[j]
                value = a+b if op == "+" else a-b if op == "-" else a*b if op == "*" else a/b
                rest = [v for k, v in enumerate(values) if k not in (i,j)] + [value]
                exprs = [e for k, e in enumerate(expressions) if k not in (i,j)]
                exprs += ["(" + expressions[i] + op + expressions[j] + ")"]
                result.append((rest, exprs, (i, j, op)))
    return result

@lru_cache(maxsize=100000)
def solvable(values, target):
    if len(values) == 1: return values[0] == target
    return any(solvable(tuple(sorted(v)), target) for v, _, _ in actions(list(values)))

def action_text(values, target, action):
    i,j,op = action
    return "values=" + ",".join(fs(x) for x in values) + ";target=" + fs(target) + ";action=" + str(i)+op+str(j)

def boolean_ref(expr):
    def walk(node):
        if isinstance(node, ast.Constant) and type(node.value) == bool: return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not): return not walk(node.operand)
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            vals = [walk(x) for x in node.values]
            return all(vals) if isinstance(node.op, ast.And) else any(vals)
        raise ValueError("Unsupported Boolean grammar")
    return walk(ast.parse(expr, mode="eval").body)

def math_ref(expr, numbers):
    used = []
    def walk(n):
        if isinstance(n, ast.Constant) and type(n.value) == int and n.value > 0:
            used.append(n.value); return F(n.value)
        if not isinstance(n, ast.BinOp): raise ValueError("Only binary operations allowed")
        a,b = walk(n.left), walk(n.right)
        if isinstance(n.op, ast.Add): return a+b
        if isinstance(n.op, ast.Sub): return a-b
        if isinstance(n.op, ast.Mult): return a*b
        if isinstance(n.op, ast.Div): return a/b
        raise ValueError("Forbidden operator")
    value = walk(ast.parse(expr, mode="eval").body)
    if sorted(used) != sorted(numbers): raise ValueError("Number multiset mismatch")
    return value

def web_ref(row):
    known = {row["anchor"]: bool(row["anchor_value"])}
    for _ in range(len(row["nodes"])):
        for a,b,same in row["edges"]:
            if a in known and b not in known: known[b] = known[a] if same else not known[a]
            if b in known and a not in known: known[a] = known[b] if same else not known[b]
            if a in known and b in known and (known[a] == known[b]) != same:
                raise ValueError("Inconsistent parity graph")
    if row["query"] not in known: raise ValueError("Unanchored query")
    return known[row["query"]]

def make_case(rng, family, stratum):
    if family == "boolean":
        depth = rng.randint(2,3) if stratum in ("train","validation","in_range") else rng.randint(4,5)
        def tree(d):
            if d == 0: return rng.choice(["True", "False"])
            if stratum == "composition":
                op = "and" if d % 2 else "or"
                return "(" + tree(d-1) + " " + op + " " + rng.choice(["True","False"]) + ")"
            if rng.random() < .25: return "(not " + tree(d-1) + ")"
            return "(" + tree(d-1) + rng.choice([" and ", " or "]) + tree(rng.randrange(d)) + ")"
        expr = tree(depth)
        return dict(family=family, x=expr, question="Evaluate: " + expr,
                    label=int(boolean_ref(expr)), depth=depth)
    if family == "web":
        n = rng.randint(4,7) if stratum in ("train","validation","in_range") else rng.randint(9,12) if stratum == "longer" else rng.randint(8,10)
        names = ["P"+str(i) for i in range(n)]
        rng.shuffle(names)
        values = [bool(rng.getrandbits(1)) for _ in range(n)]
        parents = [i-1 if stratum == "composition" else rng.randrange(i) for i in range(1,n)]
        if stratum in ("train","validation","in_range") and parents == list(range(n-1)):
            return None
        edges = [(names[p], names[i], values[p] == values[i]) for i,p in enumerate(parents,1)]
        rng.shuffle(edges)
        row = dict(family=family,nodes=names,edges=edges,anchor=names[0],
                   anchor_value=int(values[0]),query=names[-1],label=int(values[-1]))
        row["x"] = names[0]+"="+str(int(values[0]))+";"+";".join(a+("=" if same else "!")+b for a,b,same in edges)+";?"+names[-1]
        row["question"] = ("Each person always tells the truth or always lies. "+
            names[0]+(" tells the truth. " if values[0] else " lies. ")+
            " ".join(a+" says "+b+(" tells the truth." if same else " lies.") for a,b,same in edges)+
            " Does "+names[-1]+" tell the truth?")
        assert web_ref(row) == values[-1]
        return row
    count = 4 if stratum == "longer" else 3
    low, high = (10,15) if stratum == "composition" else (1,9)
    numbers = [rng.randint(low, high) for _ in range(count)]
    values = [F(x) for x in numbers]
    state, exprs = values[:], [str(x) for x in numbers]
    while len(state) > 1:
        state, exprs, _ = rng.choice(actions(state,exprs))
    target = state[0]
    if target.denominator != 1 or not 1 <= target <= 64: return None
    assert math_ref(exprs[0], numbers) == target
    choice = rng.choice(actions(values))
    label = int(solvable(tuple(sorted(choice[0])), target))
    return dict(family=family,numbers=numbers,target=int(target),
                x=action_text(values,target,choice[2]),label=label,
                question="Use each of "+json.dumps(numbers)+" exactly once with binary + - * / and parentheses to make "+str(int(target))+".",
                witness=exprs[0])

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/"manifest.json").exists(): raise FileExistsError("Corpus already frozen")
    cfg = read(CFG)
    sources = source_hashes()
    save(OUT/"source_freeze.json",sources)
    rng = random.Random(cfg["data"]["seed"])
    seen = set()
    counts = {}
    for family in FAMILIES:
        for split, n in [("train",1200),("validation",120),("in_range",4),("longer",4),("composition",4)]:
            rows = []
            for _ in range(100000):
                row = make_case(rng,family,split)
                if row is None or len(row["x"]) > 190: continue
                key = hashlib.sha256(row["question"].encode()).hexdigest()
                if key in seen: continue
                seen.add(key)
                row.update(id=family+"_"+split+"_"+str(len(rows)), stratum=split, question_sha256=key)
                rows.append(row)
                if len(rows) == n: break
            if len(rows) != n: raise RuntimeError("Insufficient unique rows "+family+split)
            name = family+"_"+split+".json"
            save(OUT/name,rows); counts[name]=len(rows)
    if source_hashes() != sources: raise RuntimeError("Source changed during prepare")
    save(OUT/"manifest.json",dict(sources=sources,corpora={p:digest(OUT/p) for p in counts},counts=counts))
    print(json.dumps(dict(status="frozen",counts=counts)))

class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding=nn.Embedding(128,32)
        self.positions=nn.Embedding(192,32)
        self.block=DecoderBlock(32,2,alpha=1,beta=1,normalization="pre")
        self.norm=nn.LayerNorm(32)
        self.head=nn.Linear(32,2)
    def forward(self, tokens, lengths):
        h=self.embedding(tokens)+self.positions(torch.arange(tokens.shape[1]))[None]
        mask=torch.triu(torch.ones(tokens.shape[1],tokens.shape[1],dtype=torch.bool),diagonal=1)
        for _ in range(4): h=self.block(h,causal_mask=mask)
        return self.head(self.norm(h[torch.arange(len(tokens)),lengths-1]))

def encode(texts):
    if any(not t or len(t)>190 or any(ord(c)>=128 for c in t) for t in texts):
        raise ValueError("Out-of-contract neural input")
    sizes=torch.tensor([len(t) for t in texts])
    tokens=torch.zeros(len(texts),int(sizes.max()),dtype=torch.long)
    for i,t in enumerate(texts): tokens[i,:len(t)]=torch.tensor([ord(c) for c in t])
    return tokens,sizes

def rss():
    class Info(ctypes.Structure):
        _fields_=[("cb",ctypes.c_ulong),("faults",ctypes.c_ulong)]+[(n,ctypes.c_size_t) for n in ("peak","rss","qpp","qp","qnp","qn","page","peakpage")]
    info=Info(); info.cb=ctypes.sizeof(info)
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(),ctypes.byref(info),info.cb):
        raise OSError("Cannot enforce RAM cap")
    return int(info.rss)

def train(family,seed):
    verify()
    cfg=read(CFG)["model"]
    torch.set_num_threads(1); torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    rng=random.Random(seed)
    rows=read(OUT/(family+"_train.json"))
    start=time.monotonic(); cpu=time.process_time()
    model=Tiny(); params=sum(p.numel() for p in model.parameters())
    if params>cfg["max_parameters"]: raise ValueError("Parameter cap")
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    losses=[]; peak=0; stopped=None
    for step in range(cfg["train_steps"]):
        if time.process_time()-cpu>=cfg["per_run_cpu_seconds_cap"]:
            stopped="CPU_CAP"; break
        memory=rss(); peak=max(peak,memory)
        if memory>cfg["per_run_ram_bytes_cap"]: stopped="RAM_CAP"; break
        batch=rng.choices(rows,k=32)
        x,lengths=encode([r["x"] for r in batch])
        y=torch.tensor([r["label"] for r in batch])
        optimizer.zero_grad()
        loss=nn.functional.cross_entropy(model(x,lengths),y)
        if not torch.isfinite(loss): stopped="NONFINITE"; break
        loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1)
        optimizer.step(); losses.append(float(loss.detach()))
        if len(losses)%300==0: print(json.dumps(dict(family=family,seed=seed,steps=len(losses),loss=losses[-1],cpu_seconds=time.process_time()-cpu)),flush=True)
    prefix=family+"_"+str(seed)
    if stopped:
        save(OUT/(prefix+"_training.json"),dict(status=stopped,steps=len(losses),cpu_seconds=time.process_time()-cpu))
        raise RuntimeError(stopped)
    checkpoint=OUT/(prefix+".pt")
    with checkpoint.open("xb") as f: torch.save(model.state_dict(),f)
    save(OUT/(prefix+"_training.json"),dict(status="complete",seed=seed,family=family,parameters=params,
        steps=len(losses),initial_loss=losses[0],final_loss=losses[-1],last100_mean=sum(losses[-100:])/100,
        cpu_seconds=time.process_time()-cpu,wall_seconds=time.monotonic()-start,peak_rss_bytes=peak,
        checkpoint_sha256=digest(checkpoint),manifest_sha256=digest(OUT/"manifest.json")))
    print(prefix+" complete",flush=True)

def score_model(model,texts):
    with torch.no_grad():
        return model(*encode(texts)).softmax(-1)[:,1].tolist()

def search_math(row,model):
    used=0; calls=0
    target=F(row["target"])
    def search(values,exprs):
        nonlocal used,calls
        if len(values)==1: return exprs[0] if values[0]==target else None
        if used>=32: return None
        used+=1
        choices=actions(values,exprs)
        if model is not None:
            scores=score_model(model,[action_text(values,target,a) for _,_,a in choices]); calls+=len(choices)
            choices=[choices[i] for i in sorted(range(len(choices)),key=lambda i:(-scores[i],i))]
        for vals,exps,_ in choices:
            answer=search(vals,exps)
            if answer is not None: return answer
        return None
    result=search([F(n) for n in row["numbers"]],[str(n) for n in row["numbers"]])
    return result,dict(expanded_states=used,neural_scored_actions=calls)

def correct(row,answer):
    if not isinstance(answer,str): return False
    try:
        if row["family"]=="math": return math_ref(answer.strip(),row["numbers"])==F(row["target"])
        return answer.strip().lower()==("true" if row["label"] else "false")
    except Exception: return False

def backend():
    verify(); torch.set_num_threads(1)
    result={}
    for family in FAMILIES:
        rows=sum([read(OUT/(family+"_"+s+".json")) for s in ("in_range","longer","composition")],[])
        arms={}
        for arm in ("learned401","learned409","exact"):
            model=None
            if arm!="exact":
                prefix=family+"_"+arm[-3:]
                receipt=read(OUT/(prefix+"_training.json"))
                if digest(OUT/(prefix+".pt"))!=receipt["checkpoint_sha256"]: raise ValueError("Checkpoint drift")
                model=Tiny()
                model.load_state_dict(torch.load(OUT/(prefix+".pt"),weights_only=True)); model.eval()
            outputs=[]
            for row in rows:
                start=time.perf_counter()
                meta={}
                if family=="math": answer,meta=search_math(row,model)
                elif model is not None: answer="true" if score_model(model,[row["x"]])[0]>=.5 else "false"
                elif family=="boolean": answer=str(boolean_ref(row["x"])).lower()
                else: answer=str(web_ref(row)).lower()
                elapsed=time.perf_counter()-start
                outputs.append(dict(id=row["id"],answer=answer,correct=correct(row,answer),seconds=elapsed,**meta))
            arms[arm]=outputs
        result[family]=arms
    save(OUT/"backend.json",result)
    print(json.dumps({f:{a:sum(x["correct"] for x in v) for a,v in arms.items()} for f,arms in result.items()}))

def hook(family,arm,codex):
    verify()
    cfg=read(CFG)["llm"]
    rows=sum([read(OUT/(family+"_"+s+".json")) for s in ("in_range","longer","composition")],[])
    payload=[dict(id=r["id"],question=r["question"]) for r in rows]
    if arm!="alone":
        values=read(OUT/"backend.json")[family][arm]
        for p,v in zip(payload,values):
            if p["id"]!=v["id"]: raise ValueError("ID mismatch")
            p["specialist_result"]=dict(answer=v["answer"])
    prompt=cfg["prompt"]+"\n"+json.dumps(payload)
    clean_env={k:v for k,v in os.environ.items() if k not in ("OPENAI_API_KEY","OPENAI_KEY","CODEX_API_KEY")}
    started=time.monotonic()
    with tempfile.TemporaryDirectory(prefix="specialist-hook-") as directory:
        command=[codex,"exec","--ignore-user-config","--ephemeral","--skip-git-repo-check","--sandbox","read-only",
                 "-C",directory,"-m",cfg["model"],"-c","features.shell_tool=false",
                 "-c",'model_reasoning_effort="low"',"--json",prompt]
        try:
            proc=subprocess.run(command,capture_output=True,text=True,encoding="utf8",errors="replace",
                                env=clean_env,timeout=cfg["per_call_wall_seconds"])
            stdout,stderr,returncode=proc.stdout,proc.stderr,proc.returncode
        except subprocess.TimeoutExpired as e:
            stdout=e.stdout or ""; stderr=e.stderr or ""; returncode=-1
            if isinstance(stdout,bytes): stdout=stdout.decode("utf8","replace")
            if isinstance(stderr,bytes): stderr=stderr.decode("utf8","replace")
    events=[]; messages=[]; usage={}; forbidden=False
    for line in stdout.splitlines():
        try: event=json.loads(line)
        except Exception: continue
        events.append(event)
        item=event.get("item",{})
        if item and item.get("type") not in ("agent_message","reasoning"):
            forbidden=True
        if event.get("type")=="item.completed" and item.get("type")=="agent_message":
            messages.append(item.get("text",""))
        if event.get("type")=="turn.completed": usage=event.get("usage",{})
    answers={}
    if returncode==0 and not forbidden and messages:
        try:
            candidate=json.loads(messages[-1])
            if isinstance(candidate,dict): answers=candidate
        except Exception: pass
    receipt=dict(family=family,arm=arm,returncode=returncode,forbidden_tool_event=forbidden,
                 wall_seconds=time.monotonic()-started,usage=usage,events=events,stderr=stderr,
                 prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                 rows=[dict(id=r["id"],stratum=r["stratum"],answer=answers.get(r["id"]),
                            correct=correct(r,answers.get(r["id"]))) for r in rows])
    save(OUT/("hook_"+family+"_"+arm+".json"),receipt)
    print(json.dumps(dict(family=family,arm=arm,correct=sum(r["correct"] for r in receipt["rows"]),
                          total=len(rows),usage=usage,returncode=returncode,forbidden=forbidden)))
    if returncode!=0 or forbidden or not answers: raise SystemExit(1)

def main():
    p=argparse.ArgumentParser(); p.add_argument("stage",choices=["prepare","train","backend","hook"])
    p.add_argument("--family",choices=FAMILIES); p.add_argument("--seed",type=int,choices=[401,409])
    p.add_argument("--arm",choices=["alone","learned401","learned409","exact"])
    p.add_argument("--codex")
    a=p.parse_args()
    if a.stage=="prepare": prepare()
    elif a.stage=="train": train(a.family,a.seed)
    elif a.stage=="backend": backend()
    else: hook(a.family,a.arm,a.codex)

if __name__=="__main__": main()
