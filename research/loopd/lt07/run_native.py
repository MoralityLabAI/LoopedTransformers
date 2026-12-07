"""Operator-owned local GPU pilot. All rosters, weights, adapter and raw output stay local."""
import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path
import torch
from torch.nn import functional as F
from safetensors.torch import save_file
from aleph_backend import Config,Adapter,load_checkpoint,generate,crop,greedy_id,sha,sync,SOURCE


def state_digest(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():
        h.update(k.encode()); h.update(v.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def check_rosters(rosters,cfg,cap):
    if not isinstance(rosters,dict) or set(rosters)!= {'train','development'}: raise ValueError('provide exactly train/development rosters; keep confirmation sealed')
    seen=set(); prompts=set()
    for rows in rosters.values():
        if not rows: raise ValueError('empty roster')
        for r in rows:
            root=r['root']; p=r['tokens']; key=tuple(p)
            if not isinstance(root,str) or not root or root in seen or key in prompts or not p or len(p)+5>cap or any(type(t) is not int or not 0<=t<cfg.vocab for t in p): raise ValueError('duplicate root/prompt or invalid tokens/context')
            seen.add(root); prompts.add(key)


def train(model,rows,ad,steps,cap):
    opt=torch.optim.AdamW(ad.parameters(),lr=1e-3); losses=[]
    for i in range(steps):
        p=rows[i%len(rows)]['tokens']; k=(3,5)[i%2]; c=model.new_cache(cap)
        with torch.no_grad():
            l=model.advance(c,p)[-1]; targets=[]
            for _ in range(k):
                t=greedy_id(l); targets.append(t); l=model.advance(c,[t])[-1]
            crop(c,len(p))
        # Gradient path through the frozen shallow block only. CE on teacher greedy tokens.
        logits=model.shallow(c,targets[0],k,ad)[1:]; y=torch.tensor(targets[1:],device=logits.device)
        loss=F.cross_entropy(logits,y); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss.detach()))
        if not all(p.grad is None for p in model.parameters()): raise AssertionError('verifier gradient')
    return losses


def evaluate(model,rows,ad,cap,n,eos,repeats):
    arms=[('greedy',1,'greedy'),('lookup3',3,'lookup'),('lookup5',5,'lookup'),('adapter3',3,'adapter'),('adapter5',5,'adapter')]
    refs={}; audits=[]; records=[]; sweeps={a[0]:[] for a in arms}; gpu=model.embed.weight.is_cuda
    for row in rows:
        p=row['tokens']; root=row['root']; ref=generate(model,p,n,cap=cap,eos=eos)['tokens']; refs[root]=ref
        for name,k,mode in arms[1:]:
            try: z=generate(model,p,n,k,mode,ad,eos,cap,True)
            except (AssertionError,RuntimeError) as exc:
                audits.append(dict(root=root,arm=name,match=False,stage='cache_audit',error_type=type(exc).__name__,error=str(exc))); return dict(verdict='PARITY_FAIL',audits=audits,rows=records)
            same=z['tokens']==ref
            audits.append(dict(root=root,arm=name,match=same,counts=z['counts'],tokens=z['tokens'],reference=ref))
            if not same: return dict(verdict='PARITY_FAIL',audits=audits,rows=records)
    for name,k,mode in arms: generate(model,rows[0]['tokens'],n,k,mode,ad,eos,cap)
    for i in range(repeats):
        for name,k,mode in arms[i%len(arms):]+arms[:i%len(arms)]:
            sync(model)
            if gpu: torch.cuda.reset_peak_memory_stats(model.embed.weight.device)
            sweep=[]
            for row in rows:
                z=generate(model,row['tokens'],n,k,mode,ad,eos,cap); same=z['tokens']==refs[row['root']]; record=dict(root=row['root'],arm=name,repeat=i,match=same,**z); records.append(record); sweep.append(record)
                if not same: return dict(verdict='PARITY_FAIL',audits=audits,rows=records)
            elapsed=sum(z['decode_s'] for z in sweep); tokens=sum(len(z['tokens']) for z in sweep)
            sweeps[name].append(dict(tokens=tokens,decode_s=elapsed,prefill_s=sum(z['prefill_s'] for z in sweep),allocated=torch.cuda.max_memory_allocated() if gpu else None,reserved=torch.cuda.max_memory_reserved() if gpu else None))
    med={name:statistics.median(z['tokens']/max(z['decode_s'],1e-9) for z in rs) for name,rs in sweeps.items()}; speeds={name:v/med['greedy'] for name,v in med.items()}
    return dict(verdict='DEV_SPEED_GATE_PASS' if max(speeds.values())>=1.5 else 'REDESIGN_OR_PILOT_ONLY',audits=audits,rows=records,sweeps=sweeps,speed=speeds)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--checkpoint-sha256',required=True); p.add_argument('--rosters',type=Path,required=True); p.add_argument('--tokenizer',type=Path,required=True); p.add_argument('--tokenizer-sha256',required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--precision',choices=['fp32','bf16'],default='bf16'); p.add_argument('--cap',type=int,default=512); p.add_argument('--gpu-budget-gib',type=float,required=True); p.add_argument('--steps',type=int,default=48); p.add_argument('--draft-visits',type=int,default=1); p.add_argument('--new-tokens',type=int,default=64); p.add_argument('--eos',type=int); p.add_argument('--repeats',type=int,default=5); args=p.parse_args()
    if not torch.cuda.is_available(): raise SystemExit('CUDA unavailable; no CPU fallback')
    cfg=Config(); free,total=torch.cuda.mem_get_info(); budget=int(args.gpu_budget_gib*2**30)
    if not 0<budget<=min(free,total-2*2**30) or not 0<args.cap<=cfg.context or not 1<=args.steps<=10000 or not 1<=args.repeats<=20 or not 1<=args.new_tokens<=args.cap or not 1<=args.draft_visits<len(cfg.word) or (args.eos is not None and not 0<=args.eos<cfg.vocab): raise SystemExit('resource/generation cap invalid')
    if args.out.exists() or args.out.with_suffix('.adapter.safetensors').exists(): raise SystemExit('use fresh output path')
    if sha(args.tokenizer)!=args.tokenizer_sha256.lower(): raise SystemExit('tokenizer digest mismatch')
    rosters=json.loads(args.rosters.read_text()); check_rosters(rosters,cfg,args.cap)
    if len(rosters['train'])<16 or len(rosters['development'])<24: raise SystemExit('need >=16 train and >=24 dev source roots')
    torch.cuda.set_per_process_memory_fraction(budget/total); torch.manual_seed(731); start=time.perf_counter()
    model=load_checkpoint(args.checkpoint,args.checkpoint_sha256,device='cuda',precision=args.precision); frozen=state_digest(model)
    ad=Adapter(cfg,rank=8,visits=args.draft_visits).to('cuda'); torch.cuda.reset_peak_memory_stats(); t=time.perf_counter(); losses=train(model,rosters['train'],ad,args.steps,args.cap); sync(model)
    training=dict(losses=losses,seconds=time.perf_counter()-t,peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved()); ad.eval()
    args.out.parent.mkdir(parents=True,exist_ok=True); adapter_path=args.out.with_suffix('.adapter.safetensors'); save_file({k:v.detach().cpu() for k,v in ad.state_dict().items()},str(adapter_path))
    result=evaluate(model,rosters['development'],ad,args.cap,args.new_tokens,args.eos,args.repeats)
    if state_digest(model)!=frozen: raise AssertionError('frozen verifier hash changed')
    result.update(verifier_state_sha256=frozen,source_commit=SOURCE,checkpoint_sha256=args.checkpoint_sha256,tokenizer_sha256=args.tokenizer_sha256,roster_sha256=sha(args.rosters),adapter_sha256=sha(adapter_path),precision=args.precision,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,gpu_budget_bytes=budget,logical_schedule=list(cfg.word),draft_visits=args.draft_visits,context_cap=args.cap,steps=args.steps,eos=args.eos,training=training,elapsed_s=time.perf_counter()-start)
    with args.out.open('x') as f: json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k not in ('rows','audits','training')},indent=2)); raise SystemExit(2 if result['verdict']=='PARITY_FAIL' else 0)

if __name__=='__main__': main()
