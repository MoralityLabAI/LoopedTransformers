"""Train the repository's actual tiny TRMBlock and independently replay its weights.

No external checkpoints are downloaded. Frozen trained weights are used for
development parity, not a claim of better task capability or causal mediation.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import resource
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mechinterp.loopscope02.scripts.trm_sudoku import TRMBlock
from .block import Weights, block, matrix
from .ledger import Scale

TRAIN_ROOT=13101
EVAL_ROOTS=(13201,13202,13203,13204)
SEEDS=(103,109)
STEPS=48
DEPTH=3
D=8
HEADS=2
TOKENS=4


def make_data(root,batch):
    rng=torch.Generator().manual_seed(root)
    x=torch.randn(batch,TOKENS,D,generator=rng)
    # Cross-token nonlinear label; no native benchmark or hidden cohort.
    label=(x[:,-1,0]+x[:,0,1]-.5*x[:,1,2].abs()>0).long()
    return x,label


def rotations():
    freqs=torch.outer(torch.arange(TOKENS,dtype=torch.float32),torch.tensor([1.,.01]))
    phases=torch.cat((freqs,freqs),dim=-1)
    return phases.cos(),phases.sin()


def native_trace(model,x,c,s):
    rows=[]
    for _ in range(DEPTH):
        x=model(x,c,s)
        rows.append(x)
    return rows


def freeze_weights(model):
    return Weights(matrix(model.qkv_proj.weight.detach().tolist()),
                   matrix(model.o_proj.weight.detach().tolist()),
                   matrix(model.gate_up_proj.weight.detach().tolist()),
                   matrix(model.down_proj.weight.detach().tolist()),HEADS,model.eps)


def train(seed):
    torch.manual_seed(seed)
    model=TRMBlock(hidden_size=D,num_heads=HEADS)
    head=nn.Linear(D,2)
    opt=torch.optim.AdamW([*model.parameters(),*head.parameters()],lr=.007)
    x,y=make_data(TRAIN_ROOT+seed,128)
    gen=torch.Generator().manual_seed(seed+901)
    c,s=rotations()
    before={k:t.detach().clone() for k,t in model.state_dict().items()}
    losses=[]
    for _ in range(STEPS):
        idx=torch.randint(len(x),(16,),generator=gen)
        logits=head(native_trace(model,x[idx],c,s)[-1][:,-1])
        loss=F.cross_entropy(logits,y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    change=math.sqrt(sum(float(((t-before[k])**2).sum()) for k,t in model.state_dict().items()))
    if change<=0:
        raise AssertionError("recurrent weights did not train")
    return model.eval(),head.eval(),losses,change


def run(output):
    output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    c,s=rotations()
    results=[];case_rows=[]
    for seed in SEEDS:
        model,head,losses,change=train(seed)
        w=freeze_weights(model)
        with torch.inference_mode():
            for root in EVAL_ROOTS:
                x,y=make_data(root,2)
                native=native_trace(model,x,c,s)
                c_ledger,s_ledger=matrix(c.tolist()),matrix(s.tolist())
                for i in range(len(x)):
                    ledger=matrix(x[i].tolist())
                    errors=[]
                    for depth in range(DEPTH):
                        ledger=block(ledger,w,c_ledger,s_ledger)
                        decoded=torch.tensor([[a.to_float() for a in r] for r in ledger],dtype=torch.float32)
                        error=float((decoded-native[depth][i]).abs().max())
                        errors.append(error)
                    native_logits=head(native[-1][i,-1])
                    ledger_logits=head(decoded[-1])
                    delta=float((native_logits-ledger_logits).abs().max())
                    if max(errors)>1e-5 or delta>1e-5:
                        raise AssertionError("native trained block parity exceeded tolerance")
                    case_rows.append({"seed":seed,"root":root,"case":i,"stage_errors":errors,
                                      "native_logits":native_logits.tolist(),"ledger_logits":ledger_logits.tolist(),
                                      "max_logit_error":delta,"argmax_agrees":bool(native_logits.argmax()==ledger_logits.argmax()),
                                      "label":int(y[i])})
        arrays={f"block.{k}":v.detach().numpy() for k,v in model.state_dict().items()}
        arrays.update({f"head.{k}":v.detach().numpy() for k,v in head.state_dict().items()})
        np.savez_compressed(output/f"weights-{seed}.npz",**arrays)
        results.append({"seed":seed,"steps":STEPS,"loss_history":losses,"core_update_norm":change,
                        "parameter_count":sum(p.numel() for p in [*model.parameters(),*head.parameters()])})
    (output/"cases.jsonl").write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in case_rows))
    return {"schema":"isp13.native.v1","scope":"trained synthetic native TRMBlock numerical parity",
            "verdict":"development_only","unit":"public synthetic source root; two fit seeds reuse roots",
            "n_units":len(EVAL_ROOTS),"n_cases":len(case_rows),
            "fit_seeds":SEEDS,"train_root_rule":"13101+fit_seed","eval_roots":EVAL_ROOTS,
            "primary_contrast":"same frozen native weights: ledger versus native FP32 physical state",
            "physical_dose":"identical input and weights; no causal intervention",
            "scientific_variation_floor":None,"matched_sham_floor":None,
            "planned_comparisons":1,"actual_comparisons":1,
            "estimated_resolution_power":"descriptive numerical parity only; no calibrated sham or sealed task readout",
            "readout_selection_exposure":"public synthetic task; no benchmark or ARG-03-N data opened",
            "causal_controls":"matched frozen weights, stagewise native state, independent arithmetic controls",
            "native_dtype":"float32","ledger_mantissa_dtype":"binary64",
            "max_state_error":max(max(r["stage_errors"]) for r in case_rows),
            "max_logit_error":max(r["max_logit_error"] for r in case_rows),
            "argmax_agreements":sum(r["argmax_agrees"] for r in case_rows),
            "pretrained_checkpoints":0,"training_updates":sum(r["steps"] for r in results),
            "fits":results,"torch_version":torch.__version__,
            "native_source_sha256":hashlib.sha256(Path("mechinterp/loopscope02/scripts/trm_sudoku.py").read_bytes()).hexdigest()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    # Linux cap after torch import (import-time allocations are outside it).
    resource.setrlimit(resource.RLIMIT_AS,(1024**3,1024**3))
    resource.setrlimit(resource.RLIMIT_CPU,(25,25))
    start=time.monotonic()
    result=run(a.output)
    result.update(elapsed_seconds=time.monotonic()-start,
                  peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                  source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in Path(__file__).parent.glob("*.py")})
    (a.output/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    (a.output/"manifest.json").write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(a.output.iterdir())},indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k!="fits"},indent=2,allow_nan=False))


if __name__=="__main__":
    main()
