"""Cache-disabled paired next-token qualification; no native weights bundled."""
import argparse, hashlib, inspect, json, time
from pathlib import Path
import numpy as np
from terminal_hook import TerminalTrace
from augmented_gym import coefficient

ARMS=('clean','zero','fixed','terminal_signed','terminal_sham','augmented_signed','augmented_sham','augmented_rms')
SOURCE_BLOB='78498834e2806e83a1bb96eea5cf5447d9b1531f'

class AugmentedTrace(TerminalTrace):
    def __init__(self,decoder,arm,width=2304,seed=0):
        if arm not in ARMS: raise ValueError(arm)
        super().__init__(decoder,'clean',width,seed); self.arm=arm; self.mid=[]; self.next_bank=None; self.mid_full=None; self.prefix=None
    def middle(self,module,args,output):
        import torch
        if not isinstance(output,torch.Tensor) or output.ndim!=3 or output.shape[0]!=1 or output.shape[-1]!=self.width or len(self.mid)>=3: raise RuntimeError('middle writer contract')
        self.mid.append(output[0,-1].detach().double().cpu().clone().numpy())
        if len(self.mid)==3: self.mid_full=output.detach().cpu().clone()
    def writer(self,module,args,output):
        import torch
        if not isinstance(output,torch.Tensor) or output.ndim!=3 or output.shape[0]!=1 or output.shape[-1]!=self.width or len(self.states)>=3: raise RuntimeError('terminal writer contract')
        self.states.append(output[0,-1].detach().double().cpu().clone().numpy())
        if len(self.states)<3: return None
        if len(self.mid)!=3: raise RuntimeError('missing aligned middle states')
        x=np.stack(self.states); joint=np.concatenate((np.stack(self.mid),x),axis=-1); c=x[-1]; d=c-x[-2]
        self.wt=coefficient(x); self.wa=coefficient(joint); arm=self.arm
        w=.15 if arm=='fixed' else self.wa if arm.startswith('augmented') else self.wt if arm.startswith('terminal') else 0.
        z=c+w*d
        if arm.endswith('sham'):
            direction=np.random.default_rng(self.seed).normal(size=c.shape); z=c+np.linalg.norm(z-c)*direction/np.linalg.norm(direction)
        if arm=='augmented_rms' and np.linalg.norm(z)>0: z=z*np.linalg.norm(c)/np.linalg.norm(z)
        edit=torch.as_tensor(z,device=output.device,dtype=output.dtype)
        if not torch.isfinite(edit).all(): raise RuntimeError('nonfinite edit')
        self.expected=edit.detach().cpu().clone(); self.prefix=output[:,:-1].detach().cpu().clone(); self.realized=float(np.linalg.norm(self.expected.double().numpy()-c))
        if torch.equal(edit,output[0,-1]): return None
        result=output.clone(); result[0,-1]=edit; return result
    def before_suffix(self,module,args,kwargs):
        import torch
        super().before_suffix(module,args,kwargs)
        if self.bank.ndim!=4 or not torch.equal(self.bank[:,:,-1,:],self.mid_full): raise RuntimeError('middle-to-bank mismatch')
        if not torch.equal(args[0][:,:-1].detach().cpu(),self.prefix): raise RuntimeError('prefix was modified')
    def after_boundary(self,module,args,kwargs):
        import torch
        if self.next_bank is not None or len(args)<2 or self.bank is None: raise RuntimeError('unexpected post-boundary consumer')
        bank=args[1].detach().cpu().clone(); self.next_bank=bank
        if bank.shape[-2]!=self.bank.shape[-2]+1 or not torch.equal(bank[:,:,:-1],self.bank) or not torch.equal(bank[0,-1,-1],self.expected) or not torch.equal(bank[:,:-1,-1],self.prefix): raise RuntimeError('suffix append mismatch')
    def __enter__(self):
        super().__enter__()
        try:
            self.stack.callback(self.decoder.layers[11].register_forward_hook(self.middle).remove)
            self.stack.callback(self.decoder.layers[19].register_forward_pre_hook(self.after_boundary,with_kwargs=True).remove)
        except BaseException: self.stack.close(); raise
        return self
    def verify(self):
        r=super().verify()
        if self.next_bank is None or len(self.mid)!=3: raise RuntimeError('incomplete augmented trace')
        return dict(**r,middle=np.stack(self.mid),terminal_w=self.wt,augmented_w=self.wa)


def paired(decoder,forward,seed,width=2304):
    import torch
    start=time.perf_counter(); raw=forward().detach().float().cpu(); raw_s=time.perf_counter()-start; receipts={}; trace0=None; logits={}
    for arm in ARMS:
        start=time.perf_counter()
        with AugmentedTrace(decoder,arm,width,seed) as trace: value=forward().detach().float().cpu()
        info=trace.verify(); elapsed=time.perf_counter()-start
        if arm=='clean': trace0=trace
        else:
            if not np.array_equal(info['states'],np.stack(trace0.states)) or not np.array_equal(info['middle'],np.stack(trace0.mid)) or not torch.equal(trace.bank,trace0.bank) or not torch.equal(trace.prefix,trace0.prefix): raise RuntimeError('pre-intervention paired parity failed')
        if arm in ('clean','zero') and not torch.equal(value,raw): raise RuntimeError('zero-dose parity failed')
        if not torch.isfinite(value).all(): raise RuntimeError('nonfinite logits')
        logits[arm]=value
        receipts[arm]=dict(realized_dose=info['realized_dose'],seconds=elapsed,terminal_w=info['terminal_w'],augmented_w=info['augmented_w'])
    for prefix in ('terminal','augmented'):
        a=receipts[prefix+'_signed']['realized_dose']; b=receipts[prefix+'_sham']['realized_dose']
        receipts[prefix+'_sham']['dose_relative_error']=abs(a-b)/max(a,1e-30)
        receipts[prefix+'_sham']['dose_match']=abs(a-b)<=max(.1*a,1e-7)
    return raw,logits,receipts,trace0,raw_s


def mock_test():
    import torch
    from torch import nn
    class Update(nn.Module):
        def forward(self,x): return .6*x+1
    class Suffix(nn.Module):
        def forward(self,x,b,**kw): return x+b.sum(dim=-2)
    class Model(nn.Module):
        def __init__(self):
            super().__init__(); self.layers=nn.ModuleList([nn.Identity() for _ in range(20)]); self.layers[11]=Update(); self.layers[17]=Update(); self.layers[18]=Suffix(); self.layers[19]=Suffix()
        def forward(self,x,use_cache=False,cache=None):
            initial=x.unsqueeze(-2)
            for _ in range(3):
                m=self.layers[11](x); x=self.layers[17](m)
            bank=torch.cat((initial,m.unsqueeze(-2)),dim=-2); y=self.layers[18](x,bank,cache=cache); bank=torch.cat((bank,x.unsqueeze(-2)),dim=-2); return self.layers[19](y,bank,cache=cache)
    m=Model(); x=torch.arange(12.).reshape(1,3,4)
    raw,logits,rows,tr,_=paired(m,lambda:m(x,use_cache=False),7,4)
    assert rows['zero']['realized_dose']==0 and rows['terminal_signed']['realized_dose']>0
    assert all(torch.equal(v[:,:-1],raw[:,:-1]) for v in logits.values())
    assert all(rows[k]['dose_match'] for k in ('terminal_sham','augmented_sham'))
    assert not m._forward_pre_hooks and all(not l._forward_hooks and not l._forward_pre_hooks for l in m.layers)
    try:
        paired(m,lambda:m(x,use_cache=True),7,4); raise AssertionError('cache accepted')
    except RuntimeError: pass
    print('8-arm mock paired parity, bank propagation, sham dose and cache rejection passed')


def native(snapshot,manifest,out,max_tokens,threads):
    import torch, transformers
    from transformers import AutoTokenizer
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopTextModel
    from safetensors import safe_open
    from research_gym.inkling_routing_01.checkpoint import load_model,verify_metadata,WEIGHTS,FILE_HASHES,file_sha256,TRANSFORMERS_VERSION
    torch.set_num_threads(threads)
    src=Path(inspect.getfile(Inkling2LoopTextModel)).read_bytes(); blob=hashlib.sha1(f'blob {len(src)}\0'.encode()+src).hexdigest()
    if blob!=SOURCE_BLOB or transformers.__version__!=TRANSFORMERS_VERSION: raise RuntimeError('pinned runtime source mismatch')
    meta=verify_metadata(snapshot); weight=snapshot/WEIGHTS
    if file_sha256(weight)!=FILE_HASHES[WEIGHTS]: raise RuntimeError('weights hash mismatch')
    roots=json.loads(manifest.read_text()); tokenizer=AutoTokenizer.from_pretrained(snapshot,local_files_only=True,trust_remote_code=False)
    if not isinstance(roots,dict) or not 1<=len(roots)<=64: raise ValueError('1..64 distinct root IDs required')
    prepared=[]
    for root,v in roots.items():
        if not isinstance(v,dict) or set(v)!={'prompt','target'} or not all(isinstance(v[k],str) and v[k] for k in v): raise ValueError('each root requires prompt and target strings')
        inp=tokenizer(v['prompt'],return_tensors='pt',add_special_tokens=False); ids=inp['input_ids'][0].tolist(); both=tokenizer(v['prompt']+v['target'],add_special_tokens=False)['input_ids']
        if not 1<=len(ids)<=max_tokens or both[:-1]!=ids: raise ValueError(f'{root}: expected exactly one appended target token; prompt token cap {max_tokens}')
        prepared.append((root,inp,both[-1]))
    out.mkdir(parents=True,exist_ok=False)
    (out/'manifest.json').write_text(json.dumps(dict(metadata=meta,runtime_blob=blob,root_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),n=len(prepared),max_tokens=max_tokens,threads=threads,status='development_only_next_token'),indent=2)+'\n')
    with safe_open(str(weight),framework='pt',device='cpu') as weights:
        model,_=load_model(snapshot,weights,'cpu')
        for i,(root,inp,target) in enumerate(prepared):
            seed=int.from_bytes(hashlib.sha256(root.encode()).digest()[:8],'little')
            with torch.inference_mode(): raw,logits,rows,tr,raw_s=paired(model.model,lambda:model(**inp,use_cache=False,logits_to_keep=1).logits,seed)
            base=raw.reshape(-1).log_softmax(-1)
            for arm,value in logits.items():
                lp=value.reshape(-1).log_softmax(-1); pred=int(lp.argmax()); rows[arm].update(top1=pred,correct=int(pred==target),target_logprob=float(lp[target]),kl_clean_to_arm=float((base.exp()*(base-lp)).sum()))
            np.savez_compressed(out/f'{i:03d}.npz',input_ids=inp['input_ids'].numpy(),terminal=np.stack(tr.states),middle=np.stack(tr.mid),**{k:v.numpy() for k,v in logits.items()})
            with (out/'records.jsonl').open('a') as f: f.write(json.dumps(dict(root=root,target_id=target,unhooked_seconds=raw_s,arms=rows),allow_nan=False)+'\n')
            if not all(rows[k]['dose_match'] for k in ('terminal_sham','augmented_sham')): raise RuntimeError('realized sham dose mismatch; inspect partial receipts')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--mock',action='store_true'); p.add_argument('--snapshot',type=Path); p.add_argument('--manifest',type=Path); p.add_argument('--out',type=Path); p.add_argument('--max-tokens',type=int,default=128); p.add_argument('--threads',type=int,default=2); a=p.parse_args()
    if a.mock: mock_test()
    elif a.snapshot and a.manifest and a.out and 1<=a.max_tokens<=256 and 1<=a.threads<=4: native(a.snapshot,a.manifest,a.out,a.max_tokens,a.threads)
    else: p.error('provide --mock or --snapshot --manifest --out (CPU, <=256 tokens, <=4 threads)')
