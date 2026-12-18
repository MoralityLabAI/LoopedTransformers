"""Bounded local base-checkpoint prefill smoke. No network, no generation, no GPU."""
from __future__ import annotations
import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time

from .boundary import Boundary, fit_mode, install
from research_gym.ink_fp_audit_01.core import UPSTREAM, digest, roots
from research_gym.inkling_routing_01.checkpoint import (
    FILE_HASHES, TRANSFORMERS_VERSION, WEIGHTS, load_model, verify_metadata,
)


def run(a):
    import numpy as np
    import psutil
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer
    if importlib.metadata.version('transformers') != TRANSFORMERS_VERSION:
        raise RuntimeError(f'require transformers=={TRANSFORMERS_VERSION}')
    if subprocess.check_output(['git','-C',str(a.upstream),'rev-parse','HEAD'],text=True).strip()!=UPSTREAM:
        raise RuntimeError('upstream revision mismatch')
    if subprocess.check_output(['git','-C',str(a.upstream),'status','--porcelain'],text=True).strip():
        raise RuntimeError('upstream checkout not clean')
    sys.path.insert(0,str(a.upstream.resolve()))
    verify_metadata(a.snapshot)
    if digest(a.snapshot/WEIGHTS)!=FILE_HASHES[WEIGHTS]:
        raise RuntimeError('base weight hash mismatch')
    if digest(a.snapshot/'tokenizer.json')!=FILE_HASHES['tokenizer.json']:
        raise RuntimeError('tokenizer hash mismatch')
    torch.set_num_threads(1)
    def headroom():
        if psutil.virtual_memory().available < 6*1024**3:
            raise RuntimeError('less than 6 GiB host RAM available')
    # Packed checkpoint still needs substantial RAM; conservative pre-load check.
    if psutil.virtual_memory().available < (a.snapshot/WEIGHTS).stat().st_size + 6*1024**3:
        raise RuntimeError('insufficient RAM for packed checkpoint and working headroom')
    cal,diagnostic,probe = (roots(seed=s,n=n) for s,n in ((915101,4),(915201,4),(915301,2)))
    receipt={'schema':'lfp02.native_smoke.v1','evidence_class':'development_prefill_only','sealed_readout':False,'checkpoint_sha256':FILE_HASHES[WEIGHTS],'upstream':UPSTREAM,'calibration_ids':[r['root_id'] for r in cal],'diagnostic_ids':[r['root_id'] for r in diagnostic],'probe_ids':[r['root_id'] for r in probe],'parity':[],'probes':[],'status':'started'}
    a.out.mkdir(parents=True,exist_ok=False)
    def save():
        (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    save()
    try:
        tok=AutoTokenizer.from_pretrained(a.snapshot,local_files_only=True,trust_remote_code=False)
        with safe_open(str(a.snapshot/WEIGHTS),framework='pt',device='cpu') as weights:
            model,packed=load_model(a.snapshot,weights,'cpu')
            model.eval()
            receipt['packed_count']=packed
            def enc(root):
                text=tok.apply_chat_template([{'role':'user','content':root['prompt']}],tokenize=False,add_generation_prompt=True)
                e=tok(text,add_special_tokens=False,return_tensors='pt')
                if e['input_ids'].shape[1]>256:
                    raise RuntimeError('prompt exceeds bounded smoke length')
                return e
            def f(e):
                headroom()
                with torch.inference_mode():
                    z=model(**e,use_cache=False,logits_to_keep=1).logits[:,-1].float().cpu()
                if not torch.isfinite(z).all(): raise RuntimeError('nonfinite logits')
                return z
            def traced(e,depth,mode=None,full=False):
                c=Boundary(mode,sample_tokens=8,capture_full=full)
                start=time.perf_counter()
                with install(model,depth,c): z=f(e)
                return z,c,time.perf_counter()-start
            for root in probe:
                e=enc(root); native=f(e); wrapped,c,_=traced(e,3)
                delta=float((native-wrapped).abs().max()); same=bool(native.argmax()==wrapped.argmax())
                receipt['parity'].append({'root_id':root['root_id'],'max_logit_delta':delta,'same_top1':same})
                save()
                if delta>.05 or not same: raise RuntimeError('native R3 parity failed')
            train=[np.stack(traced(enc(r),5)[1].traces) for r in cal]
            dev=[np.stack(traced(enc(r),5)[1].traces) for r in diagnostic]
            mode,fit=fit_mode(train,dev,rank=a.rank)
            receipt['fit']=fit
            np.savez_compressed(a.out/'mode.npz',right=mode.right,left=mode.left,eigenvalue=mode.eigenvalue,alpha=mode.alpha)
            receipt['mode_sha256']=digest(a.out/'mode.npz');save()
            for root in probe:
                e=enc(root)
                z0,b,t0=traced(e,5,full=True)
                z1,c,t1=traced(e,5,mode=mode,full=True)
                same=all(torch.equal(x,y) for x,y in zip(b.raw_prefix,c.raw_prefix))
                if not same: raise RuntimeError('active intervention changed R1-R3 bundle')
                delta4=c.traces[3]-b.traces[3]
                observed=c.raw_traces[4]-b.raw_traces[4]
                predicted=mode.eigenvalue*delta4
                norm=float(np.linalg.norm(predicted))
                residual=float(np.linalg.norm(observed-predicted)/max(norm,1e-12))
                row={'root_id':root['root_id'],'prefix_exact':same,'realized_rms':c.realized_rms,'prediction_norm':norm,'perturbation_relative_error':residual,'max_logit_delta':float((z1-z0).abs().max()),'same_top1':bool(z1.argmax()==z0.argmax()),'base_seconds':t0,'active_seconds':t1}
                receipt['probes'].append(row);save()
                if norm<1e-6 or residual>.5: raise RuntimeError('perturbation agreement gate failed')
            receipt['status']='prefill_smoke_passed';save()
    except Exception as exc:
        receipt['status']='blocked';receipt['error']=repr(exc);save();raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot',type=Path,required=True)
    p.add_argument('--upstream',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--rank',type=int,choices=range(1,17),default=8)
    run(p.parse_args())


if __name__=='__main__': main()
