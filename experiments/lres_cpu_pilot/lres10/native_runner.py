"""Development-only, cache-free native Inkling depth/intervention runner.
Run as a script from LoopedTransformers root; no downloads, no network calls.
"""
import argparse,hashlib,importlib.metadata,json,platform,subprocess,sys,time
from pathlib import Path
from native_hooks import ReaderIntervention,rel
from journal import Journal, atomic, encoded
from preflight import check_history_context

ARMS=(('plain',1.),('bank_scale',.75),('bank_delta',.75),('message_scale',.75),('message_cap',.75))
def write(path,record):
    with path.open('x',encoding='utf-8') as f:json.dump(record,f,indent=2,allow_nan=False);f.write('\n')

def run(a, arms=ARMS, hook_factory=ReaderIntervention, protocol_extra=None):
    if not arms or arms[0][0] != "plain" or len(set(arms))!=len(arms):
        raise ValueError("ordered unique arms must start with plain")
    protocol_extra = {} if protocol_extra is None else protocol_extra
    import torch,psutil
    from research_gym.ink_fp_audit_01.core import UPSTREAM,digest,roots,grade
    from research_gym.inkling_routing_01.checkpoint import FILE_HASHES,TRANSFORMERS_VERSION,WEIGHTS,load_model,verify_metadata
    if not a.snapshot.is_dir() or not (a.snapshot/WEIGHTS).is_file():raise RuntimeError('local checkpoint shard unavailable')
    if importlib.metadata.version('transformers')!=TRANSFORMERS_VERSION:raise RuntimeError('pinned Transformers required')
    if subprocess.check_output(['git','-C',str(a.upstream),'rev-parse','HEAD'],text=True).strip()!=UPSTREAM:raise RuntimeError('upstream wrapper commit mismatch')
    if subprocess.check_output(['git','-C',str(a.upstream),'status','--porcelain'],text=True).strip():raise RuntimeError('upstream checkout dirty')
    if a.checkpoint=='base':
        verify_metadata(a.snapshot)
        if a.sha256 and a.sha256!=FILE_HASHES[WEIGHTS]:raise RuntimeError('base SHA mismatch')
        expected=FILE_HASHES[WEIGHTS]
    else:
        if not a.sha256:raise RuntimeError('edited checkpoint requires recorded SHA256 and separate provenance')
        expected=a.sha256
    if protocol_extra.get('expected_checkpoint_sha256',expected)!=expected:raise RuntimeError('selection checkpoint mismatch')
    if digest(a.snapshot/WEIGHTS)!=expected or digest(a.snapshot/'tokenizer.json')!=FILE_HASHES['tokenizer.json']:raise RuntimeError('checkpoint/tokenizer hash mismatch')
    if psutil.virtual_memory().available<4*1024**3:raise RuntimeError('insufficient host memory')
    if a.device.startswith('cuda'):
        free,total=torch.cuda.mem_get_info(a.device);budget=int(a.cuda_budget_gib*1024**3)
        if free<budget+2*1024**3:raise RuntimeError('insufficient CUDA headroom')
        torch.cuda.set_per_process_memory_fraction(budget/total,a.device)
    torch.set_num_threads(a.threads);torch.manual_seed(0)
    sys.path.insert(0,str(a.upstream.resolve()))
    from rse_looper.looping import LoopConfig,install_midstack_loop_forward
    from safetensors import safe_open
    from transformers import AutoTokenizer
    plan=roots(seed=a.seed,n=a.roots)
    local=Path(__file__).resolve().parent
    code_names=('native_runner.py','native_hooks.py','journal.py','matched_hooks.py','native_campaign.py','selection.py','preflight.py')
    source_hashes={name:digest(local/name) for name in code_names if (local/name).is_file()}
    from research_gym.ink_fp_audit_01 import core as root_source
    from research_gym.inkling_routing_01 import checkpoint as loader_source
    source_hashes.update(root_generator=digest(Path(root_source.__file__)),loader=digest(Path(loader_source.__file__)))
    config_hashes={p.name:digest(p) for p in sorted(a.snapshot.glob('*.json')) if p.is_file()}
    manifest=dict(schema='lres10-native-dev-v1',checkpoint=a.checkpoint,weight_sha256=expected,upstream=UPSTREAM,transformers=TRANSFORMERS_VERSION,torch=str(torch.__version__),device=a.device,roots=plan,depths=a.depths,arms=arms,protocol=protocol_extra,scope='development only',cache=False,max_new_tokens=a.max_new_tokens,mode=a.mode,threads=a.threads,cuda_budget_gib=a.cuda_budget_gib,python=platform.python_version(),platform=platform.platform(),source_hashes=source_hashes,config_hashes=config_hashes)
    journal=Journal(a.out,manifest,resume=getattr(a,'resume',False))
    with journal.open():
        if (a.out/'complete.json').exists():
            print('Already complete; verified journal and records.',flush=True);return
        try:
            tok=AutoTokenizer.from_pretrained(a.snapshot,local_files_only=True,trust_remote_code=False);tok.padding_side='left'
            encoded_roots={}
            for root in plan:
                prompt=tok.apply_chat_template([{'role':'user','content':root['prompt']}],tokenize=False,add_generation_prompt=True)
                tensors=tok(prompt,add_special_tokens=False,return_tensors='pt')
                if any(depth>3 for depth in a.depths) and any(mode in ('history_rotate','sham_rotate') and beta for mode,beta in arms):
                    check_history_context(tensors['input_ids'].shape[1],a.max_new_tokens if a.mode=='behavior' else 0)
                encoded_roots[root['root_id']]=tensors
            with safe_open(str(a.snapshot/WEIGHTS),framework='pt',device='cpu') as wf:
                model,packed_count=load_model(a.snapshot,wf,a.device);d=model.model;native=d.forward
                def enc(root):
                    return {k:v.to(a.device) for k,v in encoded_roots[root['root_id']].items()}
                def install(depth,original=False):
                    if original:
                        d.forward=native;d.config.loop_num_passes=3;model.config.loop_num_passes=3
                    else:install_midstack_loop_forward(model,LoopConfig(num_passes=depth))
                def probe(x,depth,mode,beta):
                    with torch.inference_mode(),hook_factory(d,depth,mode,beta) as h:
                        z=model(**x,use_cache=False,logits_to_keep=1).logits[:,-1].float().cpu();v=torch.stack(h.writer_vectors)
                        if h.completed!=1 or not torch.isfinite(z).all() or not torch.isfinite(v).all():raise RuntimeError('invalid prefill trace')
                        return z,v,list(h.trace),list(getattr(h,'dose_trace',[])),getattr(h,'first_messages',{})
                parity=[]
                for root in plan[:2]:
                    x=enc(root);install(3,True);z,v,_,_,_=probe(x,3,*arms[0]);install(3);q,w,_,_,_=probe(x,3,*arms[0])
                    parity.append(dict(root=root['root_id'],same_top1=bool(z.argmax()==q.argmax()),max_logit_delta=float((z-q).abs().max()),relative_writer_delta=rel(v,w)))
                journal.parity(parity)
                if any(not p['same_top1'] or p['max_logit_delta']>.05 or p['relative_writer_delta']>.005 for p in parity):raise RuntimeError('native/wrapper R3 parity failed')
                for root in plan:
                    x=enc(root)
                    for depth in a.depths:
                        cell_arms=arms if depth>3 else arms[:1]
                        if all((root['root_id'],depth,*arm) in journal.rows for arm in cell_arms):continue
                        install(depth);baseline=None;baseline_messages={}
                        for mode,beta in cell_arms:
                            key=(root['root_id'],depth,mode,beta)
                            # On resume, recompute only the baseline prefill required for comparisons.
                            if key in journal.rows and mode!='plain':continue
                            start=time.perf_counter();z,v,trace,dose_trace,messages=probe(x,depth,mode,beta)
                            fingerprint=hashlib.sha256()
                            for tensor in (z,v,*(messages[k] for k in sorted(messages))):
                                fingerprint.update(str(tuple(tensor.shape)).encode());fingerprint.update(tensor.contiguous().numpy().tobytes())
                            prefill_hash=fingerprint.hexdigest()
                            if mode=='plain':baseline=z;baseline_messages=messages
                            if key in journal.rows:
                                if journal.rows[key]['prefill_sha256']!=prefill_hash:raise RuntimeError('resume baseline prefill changed')
                                continue
                            if messages.keys()!=baseline_messages.keys():raise RuntimeError('paired message trace mismatch')
                            first_message_rel={str(k):rel(baseline_messages[k],v0) for k,v0 in messages.items()}
                            rec=dict(root=root['root_id'],depth=depth,arm=mode,beta=beta,prefill_sha256=prefill_hash,logit_rel=rel(baseline,z),same_top1=bool(z.argmax()==baseline.argmax()),trace=trace,dose_trace=dose_trace,first_message_rel=first_message_rel,writer_shape=list(v.shape),packed_count=packed_count,prefill_seconds=time.perf_counter()-start)
                            if a.mode=='behavior':
                                with torch.inference_mode(),hook_factory(d,depth,mode,beta,capture=False) as h:
                                    out=model.generate(**x,use_cache=False,do_sample=False,max_new_tokens=a.max_new_tokens)
                                    if not h.completed:raise RuntimeError('generation hook never fired')
                                raw=tok.decode(out[0,x['input_ids'].shape[1]:],skip_special_tokens=False);rec.update(raw=raw,**grade(raw,root['answer']))
                            rec.update(seconds=time.perf_counter()-start,rss=psutil.Process().memory_info().rss,cuda_peak=torch.cuda.max_memory_allocated(a.device) if a.device.startswith('cuda') else 0)
                            journal.put(rec)
                            print(root['root_id'],depth,mode,rec.get('correct'),flush=True)
                journal.finish()
        except BaseException as exc:
            atomic(a.out/'failure.json',encoded(dict(error=repr(exc),completed_cells=len(journal.rows))));raise

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--upstream',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--checkpoint',choices=('base','fpsolve'),default='base');p.add_argument('--sha256');p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=2);p.add_argument('--cuda-budget-gib',type=float,default=5.);p.add_argument('--roots',type=int,default=2);p.add_argument('--seed',type=int,default=381001);p.add_argument('--depths',type=int,nargs='+',default=[3,4]);p.add_argument('--max-new-tokens',type=int,default=128);p.add_argument('--mode',choices=('prefill','behavior'),default='prefill');p.add_argument('--run',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
    if not 2<=a.roots<=8 or not 1<=a.threads or not 1<=a.max_new_tokens<=512 or len(set(a.depths))!=len(a.depths) or not all(3<=x<=8 for x in a.depths) or a.cuda_budget_gib<=0:p.error('invalid limits')
    if not a.run:print('Dry run. No model load. Planned arms:',ARMS);return
    run(a)
if __name__=='__main__':main()
