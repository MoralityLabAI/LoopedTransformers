"""LCD-02 read-only native trace. No cache use, no edits, no network.
Run from repo root with PYTHONPATH=. and existing pinned packed checkpoint dependencies.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from campaign import signed

class WriterTrace:
    def __init__(self,decoder,width=2304,layer=17,passes=3):
        self.decoder=decoder; self.width=width; self.layer=layer; self.passes=passes; self.states=[]; self.handle=None
    def capture(self,module,args,output):
        import torch
        if not isinstance(output,torch.Tensor) or output.ndim!=3 or output.shape[-1]!=self.width or output.shape[0]!=1 or output.shape[1]<1: raise RuntimeError('unexpected writer output contract')
        if len(self.states)>=self.passes: raise RuntimeError('unexpected extra writer visit')
        self.states.append(output[0,-1].detach().to('cpu',dtype=torch.float64).clone().numpy())
        return None
    def __enter__(self):
        if self.handle is not None: raise RuntimeError('trace already active')
        self.states=[]; self.handle=self.decoder.layers[self.layer].register_forward_hook(self.capture); return self
    def __exit__(self,*exc):
        self.handle.remove(); self.handle=None
    def result(self):
        if len(self.states)!=self.passes: raise RuntimeError('unexpected writer count')
        x=np.stack(self.states)
        if not np.isfinite(x).all(): raise RuntimeError('nonfinite writer state')
        return x

def diagnostic(x):
    if x.ndim!=2 or len(x)!=3: raise ValueError('three observed exits required')
    a,b,c=x; u=b-a; v=c-b; nu=np.linalg.norm(u); nv=np.linalg.norm(v); z=signed(x)
    dose=float(np.linalg.norm(z-c)); nc=np.linalg.norm(c); nz=np.linalg.norm(z)
    return dict(residual_norms=[float(nu),float(nv)],lambda_hat=float(u@v/max(nu**2,1e-30)),cos=float(u@v/max(nu*nv,1e-30)),raw_dose=dose,rms_matched_dose=float(np.linalg.norm(z*nc/max(nz,1e-30)-c)) if nz>0 else None,gate=bool(dose>0))

def mock_test():
    import torch
    from torch import nn
    class M(nn.Module):
        def __init__(self): super().__init__(); self.layers=nn.ModuleList([nn.Identity() for _ in range(18)])
        def forward(self,x):
            for _ in range(3): x=self.layers[17](.6*x+1)
            return x
    m=M(); x=torch.arange(8.).reshape(1,2,4); clean=m(x)
    with WriterTrace(m,width=4) as tr: trace=m(x)
    assert torch.equal(clean,trace); assert len(m.layers[17]._forward_hooks)==0
    states=tr.result(); assert states.shape==(3,4); assert diagnostic(states)['gate']
    try:
        with WriterTrace(m,width=5): m(x)
        raise AssertionError('invalid width accepted')
    except RuntimeError: pass
    assert len(m.layers[17]._forward_hooks)==0
    try:
        with WriterTrace(m,width=4,passes=4) as tr: m(x)
        tr.result(); raise AssertionError('invalid pass count accepted')
    except RuntimeError: pass
    print('mock parity, trace cleanup, shape and pass-count checks passed')

def native(snapshot,out,prompt_file,device):
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer
    from research_gym.inkling_routing_01.checkpoint import (load_model,verify_metadata,WEIGHTS,FILE_HASHES,file_sha256,TRANSFORMERS_VERSION,TRANSFORMERS_REVISION)
    import transformers
    if transformers.__version__!=TRANSFORMERS_VERSION: raise RuntimeError('unexpected Transformers version')
    meta=verify_metadata(snapshot); weight=snapshot/WEIGHTS
    if file_sha256(weight)!=FILE_HASHES[WEIGHTS]: raise RuntimeError('checkpoint hash mismatch')
    prompts=json.loads(prompt_file.read_text());
    if not isinstance(prompts,dict) or not prompts or len(prompts)>64 or any(not isinstance(k,str) or not isinstance(v,str) for k,v in prompts.items()): raise ValueError('expected 1..64 root-id -> prompt strings')
    out.mkdir(parents=True,exist_ok=False)
    tokenizer=AutoTokenizer.from_pretrained(snapshot,local_files_only=True,trust_remote_code=False)
    with safe_open(str(weight),framework='pt',device='cpu') as weights:
        model,_=load_model(snapshot,weights,device)
        for index,(root,prompt) in enumerate(prompts.items()):
            inp=tokenizer(prompt,return_tensors='pt',add_special_tokens=False); inp={k:v.to(device) for k,v in inp.items()}
            with torch.inference_mode():
                clean=model(**inp,use_cache=False,logits_to_keep=1).logits.detach().float().cpu()
                with WriterTrace(model.model) as tr: traced=model(**inp,use_cache=False,logits_to_keep=1).logits.detach().float().cpu()
            if not torch.equal(clean,traced): raise RuntimeError('read-only trace failed exact logit parity')
            states=tr.result(); np.savez_compressed(out/f'{index:03d}.npz',writer_exits=states,input_ids=inp['input_ids'].cpu().numpy())
            record=dict(root_id=root,trace_file=f'{index:03d}.npz',model=meta['model_id'],revision=meta['revision'],transformers_expected_revision=TRANSFORMERS_REVISION,transformers_version=transformers.__version__,use_cache=False,writer_layer=17,pass_indices=[1,2,3],logit_parity=True,**diagnostic(states))
            with (out/'records.jsonl').open('a') as f:f.write(json.dumps(record,allow_nan=False)+'\n')
    (out/'manifest.json').write_text(json.dumps(dict(metadata=meta,prompt_manifest_sha256=hashlib.sha256(prompt_file.read_bytes()).hexdigest(),n=len(prompts),status='observational_only'),indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--mock',action='store_true'); p.add_argument('--snapshot',type=Path); p.add_argument('--out',type=Path); p.add_argument('--prompts',type=Path); p.add_argument('--device',default='cpu'); a=p.parse_args()
    if a.mock: mock_test()
    elif a.snapshot and a.out and a.prompts: native(a.snapshot,a.out,a.prompts,a.device)
    else: p.error('provide --mock or --snapshot --out --prompts')
