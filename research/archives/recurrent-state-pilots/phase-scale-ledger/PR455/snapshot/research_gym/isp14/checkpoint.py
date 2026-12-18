"""Pinned previously trained 44,001-parameter upstream TRM-inspired mixer replay."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import subprocess
import time

import numpy as np
import torch

from .tensor import Tensor, Stats, linear, layernorm, add, gelu_ordinary, bf16_mantissa, int8_blocks

REVISION="f0406195fece4d0db29ced28f3a69d1993d95b1e"
CHECKPOINT_SHA="3bab6189d4f25fe1e7a326a6b29ddc3141d21325f835ed1cd6409c0ac31447e1"
MODEL_BLOB="44898cd3baf5335601aac5259a707289811ad41c"
ROOTS=(14121,14122,14123,14124)
MODES=("wide64","bf16_mantissa","int8_group16")


def git_blob(data):
    return hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()


def load(upstream):
    revision=subprocess.check_output(["git","-C",str(upstream),"rev-parse","HEAD"],text=True).strip()
    if revision!=REVISION:
        raise ValueError("upstream revision mismatch")
    path=upstream/"src/tiny_recursive_model/model.py"
    checkpoint=upstream/"models/trm.pt"
    data=checkpoint.read_bytes()
    if len(data)!=181147 or hashlib.sha256(data).hexdigest()!=CHECKPOINT_SHA or git_blob(path.read_bytes())!=MODEL_BLOB:
        raise ValueError("upstream source or checkpoint mismatch")
    spec=importlib.util.spec_from_file_location("isp14_pinned_upstream",path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model=mod.TinyRecursiveModel(n_steps=4)
    payload=torch.load(checkpoint,map_location="cpu",weights_only=True)
    if set(payload)!={"state_dict","n_steps"} or payload["n_steps"]!=4:
        raise ValueError("unexpected checkpoint schema")
    model.load_state_dict(payload["state_dict"],strict=True)
    if sum(p.numel() for p in model.parameters())!=44001:
        raise ValueError("parameter count mismatch")
    return model.eval()


def pack(x):
    return Tensor.pack(x.detach().cpu().numpy())


def affine(z,module,stats):
    return linear(z,pack(module.weight),stats,bias=pack(module.bias))


def norm(z,module,stats):
    return layernorm(z,module.eps,pack(module.weight),pack(module.bias),stats)


def replay_step(z,model,stats):
    b=model.block
    t=z.transpose(1,0)
    t=affine(gelu_ordinary(affine(t,b.tok_mix[0],stats)),b.tok_mix[2],stats)
    z=norm(add(z,t.transpose(1,0),stats),b.ln1,stats)
    t=affine(gelu_ordinary(affine(z,b.chan_mix[0],stats)),b.chan_mix[2],stats)
    return norm(add(z,t,stats),b.ln2,stats)


def compress(z,mode):
    if mode=="wide64":
        return z,0
    if mode=="bf16_mantissa":
        return bf16_mantissa(z),0
    q,r=int8_blocks(z,16)
    return q,r["nonzero_lost"]


def puzzle(root):
    # Public, deterministic canonical-grid family, not an upstream benchmark.
    rng=np.random.default_rng(root)
    grid=(np.arange(9)[:,None]*3+np.arange(9)[:,None]//3+np.arange(9)[None,:])%9
    target=rng.permutation(np.arange(1,10))[grid].reshape(-1)
    inp=target.copy()
    inp[rng.choice(81,30,replace=False)]=0
    return torch.tensor(inp[None,:],dtype=torch.long),target


def run(upstream,out):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model=load(upstream)
    gold=copy.deepcopy(model).double()
    cases=[]
    for root in ROOTS:
        x,target=puzzle(root)
        with torch.inference_mode():
            pos=torch.arange(81)[None,:]
            g=gold.token_emb(x)+gold.pos_emb(pos)
            f=model.token_emb(x)+model.pos_emb(pos)
            initial=pack(g[0])
            gs=[];fs=[]
            for _ in range(4):
                g=gold.block(g); f=model.block(f)
                gs.append(gold.head(g)[0].numpy());fs.append(model.head(f)[0].numpy())
            native=gold(x)[0].numpy()
            if not np.array_equal(native,gs[-1]):
                raise AssertionError("native recurrence trace changed")
            missing=(x.numpy()[0]==0)
            for mode in MODES:
                stats=Stats()
                z,lost=compress(initial,mode)
                layers=[];start=time.perf_counter()
                for step in range(4):
                    z=replay_step(z,gold,stats)
                    z,removed=compress(z,mode);lost+=removed
                    logits=affine(z,gold.head,stats).physical()
                    error=float(np.max(np.abs(logits-gs[step])))
                    layers.append({"step":step+1,"max_logit_error":error,
                                  "argmax_agreement":int(np.sum(logits.argmax(-1)==gs[step].argmax(-1)))})
                elapsed=time.perf_counter()-start
                if mode=="wide64" and (max(r["max_logit_error"] for r in layers)>1e-9 or layers[-1]["argmax_agreement"]!=81):
                    raise AssertionError("wide64 failed frozen checkpoint parity")
                cases.append({"root":root,"mode":mode,"layers":layers,"seconds":elapsed,
                              "lost_state_coordinates":lost,"stats":stats.receipt(),
                              "missing_cell_correct":int(np.sum((logits.argmax(-1)==target)&missing)),
                              "native_fp64_missing_cell_correct":int(np.sum((gs[-1].argmax(-1)==target)&missing)),
                              "native_fp32_max_logit_error":float(np.max(np.abs(fs[-1]-gs[-1]))),
                              "native_fp32_argmax_agreement":int(np.sum(fs[-1].argmax(-1)==gs[-1].argmax(-1))),
                              "input":x.tolist()[0],"target":target.tolist(),
                              "logits":logits.tolist(),"native_fp64_logits":gs[-1].tolist()})
    out.mkdir(parents=True,exist_ok=False)
    (out/"cases.jsonl").write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in cases))
    summaries=[]
    for mode in MODES:
        rows=[r for r in cases if r["mode"]==mode]
        summaries.append({"mode":mode,"max_logit_error":max(max(l["max_logit_error"] for l in r["layers"]) for r in rows),
                          "final_argmax_agreement":sum(r["layers"][-1]["argmax_agreement"] for r in rows),
                          "final_cells":81*len(rows),"missing_cell_correct":sum(r["missing_cell_correct"] for r in rows),
                          "missing_cells":30*len(rows),"lost_state_coordinates":sum(r["lost_state_coordinates"] for r in rows),
                          "seconds":sum(r["seconds"] for r in rows),
                          "dots":sum(r["stats"]["dots"] for r in rows),"exact_fallbacks":sum(r["stats"]["exact"] for r in rows)})
    return {"schema":"isp14.checkpoint.v1","upstream_revision":REVISION,"checkpoint_sha256":CHECKPOINT_SHA,
            "parameters":44001,"pretrained_checkpoints":1,"training_updates":0,
            "scope":"frozen TRM-inspired MLP mixer, not attention TRM or InkyNano",
            "verdict":"development_only","unit":"one frozen checkpoint; four related public puzzle roots",
            "n_units":1,"n_cases":4,"roots":ROOTS,"primary_contrast":"physical wide64 versus native FP64",
            "physical_dose":"unchanged weights and inputs; state storage quantization at boundaries",
            "scientific_variation_floor":None,"matched_sham_floor":None,"planned_comparisons":3,"actual_comparisons":3,
            "estimated_resolution_power":"numerical qualification, no sealed inference or causal claim",
            "readout_selection_exposure":"public canonical-grid family; no ARG-03-N data",
            "causal_controls":"native FP64/FP32, shared checkpoint, unchanged logits head",
            "native_fp64_missing_cell_correct":sum(r["native_fp64_missing_cell_correct"] for r in cases if r["mode"]=="wide64"),
            "native_fp32_max_logit_error":max(r["native_fp32_max_logit_error"] for r in cases),
            "native_fp32_argmax_agreement":sum(r["native_fp32_argmax_agreement"] for r in cases if r["mode"]=="wide64"),
            "modes":summaries}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--upstream",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    resource.setrlimit(resource.RLIMIT_AS,(1024**3,1024**3))
    resource.setrlimit(resource.RLIMIT_CPU,(25,25))
    start=time.monotonic()
    r=run(a.upstream,a.output)
    r.update(elapsed_seconds=time.monotonic()-start,
             peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
             torch_version=torch.__version__,numpy_version=np.__version__,
             source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in sorted(Path(__file__).parent.glob("*.py"))})
    (a.output/"summary.json").write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    print(json.dumps(r,indent=2,allow_nan=False))

if __name__=="__main__":
    main()
