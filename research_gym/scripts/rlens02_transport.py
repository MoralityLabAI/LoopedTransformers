"""SRT-01/02/03: partial backward rules, full-state transport sketches, development only."""
from contextlib import ExitStack, contextmanager
import argparse, hashlib, json, math, time
from pathlib import Path
from unittest.mock import patch
import torch
from torch import nn
from torch.nn import functional as F

ARMS = {"J": (1., 1.), "LN_only": (0., 1.), "GELU_only": (1., 0.),
        "R": (0., 0.), "a25": (.25, 0.), "a50": (.5, 0.), "a75": (.75, 0.)}


class ForwardAs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, proxy):
        return value

    @staticmethod
    def backward(ctx, grad):
        return None, grad


@contextmanager
def rules(model, alpha, beta):
    """alpha=beta=1 exact; alpha=beta=0 original centered-LN/GELU RelP."""
    if not (0 <= alpha <= 1 and 0 <= beta <= 1):
        raise ValueError("rule strengths outside [0,1]")
    native_gelu = F.gelu

    def ln(m, x):
        value = F.layer_norm(x, m.normalized_shape, m.weight, m.bias, m.eps)
        dims = tuple(range(x.ndim-len(m.normalized_shape), x.ndim))
        z = x-x.mean(dims, keepdim=True)
        s = (z.square().mean(dims, keepdim=True)+m.eps).rsqrt()
        proxy = z*(alpha*s+(1-alpha)*s.detach())
        if m.weight is not None: proxy = proxy*m.weight
        if m.bias is not None: proxy = proxy+m.bias
        return ForwardAs.apply(value.detach(), proxy)

    def gelu(x, approximate="none"):
        value = native_gelu(x, approximate=approximate)
        if approximate == "none": factor = .5*(1+torch.erf(x/math.sqrt(2)))
        elif approximate == "tanh": factor = .5*(1+torch.tanh(math.sqrt(2/math.pi)*(x+.044715*x**3)))
        else: raise ValueError(approximate)
        proxy = beta*value+(1-beta)*x*factor.detach()
        return ForwardAs.apply(value.detach(), proxy)

    with ExitStack() as stack:
        if alpha != 1:
            for m in model.modules():
                if isinstance(m, nn.LayerNorm):
                    stack.enter_context(patch.object(m, "forward", lambda x, m=m: ln(m,x)))
        if beta != 1: stack.enter_context(patch.object(F,"gelu",gelu))
        yield


def sketch(states, q):
    """Rows of Q^T M, Q orthonormal. SVD gives restricted singular values, lower bounds."""
    rows = []
    for v in q:
        direct, = torch.autograd.grad(states[-1], states[0], v, retain_graph=True)
        rows.append(direct.flatten().double().cpu())
    v = q[0]
    gains = []
    for t in range(len(states)-1,0,-1):
        old = float(v.norm())
        v, = torch.autograd.grad(states[t], states[t-1], v, retain_graph=True)
        gains.append(math.log(max(float(v.norm()),1e-30)/max(old,1e-30)))
    direct = rows[0]
    composition_error = float((v.flatten().double().cpu()-direct).norm())/max(float(direct.norm()),1e-30)
    return {"restricted_singular_values":torch.linalg.svdvals(torch.stack(rows)).tolist(),
            "backward_log_gains":gains,"composition_relative_error":composition_error}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(a):
    from research_gym.scripts.rlens3050_models import load_chase_checkpoint, trace_any
    from research_gym.scripts.rlens3050_eval_ext import make_roots_ext, nvidia_smi_mem_mib
    if a.roots < 2 or a.fit < 2 or a.loops < 2 or not 1 <= a.target <= a.loops or a.fit >= 1000000:
        raise ValueError("invalid fit/root/horizon/target")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    if a.device.startswith("cuda"):
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.cuda.reset_peak_memory_stats()
    model,cfg=load_chase_checkpoint(a.checkpoint,a.device)
    if cfg.get("arch","LoopedChase") != "LoopedChase": raise ValueError("first SRT adapter supports LoopedChase only")
    if cfg.get("fixed_depth",False): raise ValueError("use variable-budget depth-token checkpoint for fixed-target sweep")
    seen=set(); fit,xf,_=make_roots_ext(cfg,a.root_base,a.fit,seen,a.target,a.loops)
    dev,xd,hd=make_roots_ext(cfg,a.root_base+1000000,a.roots,seen,a.target,a.loops)
    a.out.mkdir(parents=True,exist_ok=False)
    def dump(name,obj): (a.out/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    dump("registration.json",{"checkpoint_sha256":sha(a.checkpoint),"code_sha256":sha(__file__),"cfg":cfg,
         "arms":ARMS,"fit":fit,"dev":dev,"loops":a.loops,"target":a.target,"device":a.device,
         "primary":"a50 minus R full-state bounded margin damage at loop 1", "dose":"0.1 fit median full-state L2",
         "planned_comparisons":a.comparisons,"confirmation_opened":False})
    start=time.monotonic()
    with torch.no_grad():
        norms=[float(trace_any(model,x[None].to(a.device),a.loops)[1][0].norm()) for x in xf]
    dose=.1*float(torch.tensor(norms).median()); records=[]; pilot=[]
    if dose<=0: raise RuntimeError("zero dose")
    with (a.out/"cases.jsonl").open("x",encoding="utf-8") as f:
        for x,h,root in zip(xd,hd,dev):
            x=x[None].to(a.device); answer=int(h[a.target-1]); n=cfg["n_nodes"]
            gen=torch.Generator().manual_seed(root["seed"]+55555555)
            foil=(answer+int(torch.randint(1,n,(),generator=gen)))%n
            margin=lambda y:y[0,answer]-y[0,foil]
            with torch.no_grad(): clean,reference,_=trace_any(model,x,a.loops)
            q=torch.linalg.qr(torch.randn(reference[-1].numel(),4,generator=gen,dtype=torch.float64),mode="reduced")[0].T
            q=q.reshape(-1,*reference[-1].shape).to(reference[-1]); directions={}; diag={}
            for name,(alpha,beta) in ARMS.items():
                with rules(model,alpha,beta): y,states,_=trace_any(model,x,a.loops,grad=True)
                if not torch.equal(y,clean) or not all(torch.equal(u,v) for u,v in zip(states,reference)):
                    raise RuntimeError("forward parity failed")
                g,=torch.autograd.grad(margin(y),states[0],retain_graph=True)
                directions[name]=g.detach(); diag[name]=sketch(states,q)
                del y,states,g
            for j in range(2): directions[f"sham{j}"]=torch.randn(reference[0].shape,generator=gen).to(reference[0])
            row={"root_id":root["root_id"],"answer":answer,"foil":foil,"clean_correct":int(clean.argmax(-1).item()==answer),"transport":diag,"arms":{}}
            g=directions["J"].flatten()
            with torch.no_grad():
                for name,v in directions.items():
                    norm=float(v.norm()); base={"norm":norm}
                    if not math.isfinite(norm): raise RuntimeError("nonfinite direction")
                    if norm<1e-12:
                        row["arms"][name]={**base,"degenerate":True,"damage":0.,"delivered":0.,"cosine":None}; continue
                    unit=v/norm; y,_,actual=trace_any(model,x,a.loops,shift=(0,-dose*unit))
                    delivered=float(actual[0].item())
                    if not math.isclose(delivered,dose,rel_tol=1e-4,abs_tol=1e-6): raise RuntimeError("dose mismatch")
                    damage=float(margin(clean)-margin(y)); cosine=float(g@unit.flatten())/float(g.norm()) if float(g.norm())>=1e-12 else None
                    row["arms"][name]={**base,"degenerate":False,"damage":damage,"delivered":delivered,"cosine":cosine,"correct":int(y.argmax(-1).item()==answer)}
            f.write(json.dumps(row,allow_nan=False)+"\n"); f.flush(); records.append(row)
            d=lambda name:math.tanh(row["arms"][name]["damage"]/2)
            pilot.append({"unit_id":root["root_id"],"paired_effect":str((d("a50")-d("R"))/2),"sham_effects":[str((d("sham0")-d("sham1"))/2)]})
    dump("pilot.json",{"schema_version":1,"experiment_id":"SRT-03-a50-v-R","independent_unit":"permutation graph conditional on checkpoint",
          "alpha":"0.05","scientific_min_effect":"0.05","target_effect":"0.15","measurement_resolution":"0.001",
          "sham_quantile":"0.95","sham_confidence":"0.95","planned_comparisons":a.comparisons,"confirm_units_planned":256,
          "pilot_from_development_only":True,"heldout_sealed":False,"units_independent":True,"pilot":pilot})
    mean=lambda x:sum(x)/len(x)
    dump("summary.json",{"status":"DEVELOPMENT_ONLY","clean_accuracy":mean([r["clean_correct"] for r in records]),
         "primary_mean":mean([float(r["paired_effect"]) for r in pilot]),"mean_damage":{k:mean([r["arms"][k]["damage"] for r in records]) for k in directions},
         "degenerate_counts":{k:sum(r["arms"][k]["degenerate"] for r in records]) for k in directions},"dose":dose,
         "seconds":time.monotonic()-start,"peak_reserved_mib":torch.cuda.max_memory_reserved()/2**20 if a.device.startswith("cuda") else None,
         "board_end":nvidia_smi_mem_mib() if a.device.startswith("cuda") else {},"hashes":{p.name:sha(p) for p in a.out.iterdir()}})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True); p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",default="cpu"); p.add_argument("--loops",type=int,required=True); p.add_argument("--target",type=int,default=2)
    p.add_argument("--fit",type=int,default=32); p.add_argument("--roots",type=int,default=64)
    p.add_argument("--root-base",type=int,default=202612230000); p.add_argument("--comparisons",type=int,default=4)
    run(p.parse_args())
