"""Checkpoint-native deferred decoder. See NATIVE_HANDOFF.md for backend ABI."""
import importlib, json, statistics, time, argparse
from pathlib import Path


def generate(b,prompt,n,width,edges=(),table=(),eos=None,cap=None,audit=False):
    if not prompt or n<0 or width<1 or (cap is not None and len(prompt)>cap): raise ValueError('invalid generation bounds')
    if table and (len(table)!=len(edges)+1 or any(w<1 or w>width for w in table) or sorted(edges)!=list(edges)): raise ValueError('invalid frozen gate')
    limit=n if cap is None else min(n,cap-len(prompt)); b.sync(); t=time.perf_counter(); c,l=b.prefill(prompt); b.sync(); prefill=time.perf_counter()-t
    assert b.length(c)==len(prompt); t=time.perf_counter(); out=[]; calls=positions=drafts=draft_positions=0
    while len(out)<limit and (not out or out[-1]!=eos):
        a=b.argmax(l); conf=b.margin(l) if table else None; w=table[sum(conf>=edge for edge in edges)] if table else width
        k=min(w,limit-len(out)); k=1 if a==eos else k
        if k==1: cand=[a]
        else:
            cand=list(b.draft(c,a,k)); assert len(cand)==k and cand[0]==a
            drafts+=1; draft_positions+=k
        trial,logits=b.advance(c,cand); calls+=1; positions+=k; assert len(logits)==k
        good=1
        while good<k and cand[good]==b.argmax(logits[good-1]): good+=1
        accepted=cand[:good]
        if eos in accepted: accepted=accepted[:accepted.index(eos)+1]
        out.extend(accepted); c=b.crop(trial,len(prompt)+len(out)); l=logits[len(accepted)-1]
        assert b.length(c)==len(prompt)+len(out)
        if audit:
            ref,rl=b.prefill(prompt+out); assert b.argmax(l)==b.argmax(rl)
            b.audit(c,ref,l,rl)
    b.sync(); elapsed=time.perf_counter()-t
    return dict(tokens=out,prefill_s=prefill,decode_s=elapsed,counts=[calls,positions,drafts,draft_positions])


def benchmark(b,roster,arms,*,n=64,eos=None,cap=None,repeats=5):
    """Calibration is external and must be frozen before the development roster."""
    assert roster and arms and repeats>=1
    ids=[r['id'] for r in roster]; assert len(set(ids))==len(ids)
    truth={}; audits=[]; times={a['name']:[] for a in arms}; rows=[]
    # Native greedy must materialize the final token and synchronize its own timing.
    for r in roster:
        t=b.greedy(r['tokens'],n,eos=eos,cap=cap); truth[r['id']]=t['tokens']
        for a in arms:
            z=generate(b,r['tokens'],n,a['width'],a.get('edges',()),a.get('table',()),eos,cap,True)
            assert z['tokens']==truth[r['id']],(r['id'],a['name']); audits.append([r['id'],a['name'],z['counts']])
    names=['native_greedy']+[a['name'] for a in arms]; assert len(set(names))==len(names)
    byname={a['name']:a for a in arms}; times['native_greedy']=[]
    def one(name,r):
        if name=='native_greedy': return b.greedy(r['tokens'],n,eos=eos,cap=cap)
        a=byname[name]; return generate(b,r['tokens'],n,a['width'],a.get('edges',()),a.get('table',()),eos,cap)
    for name in names: one(name,roster[0])
    for i in range(repeats):
        for name in names[i%len(names):]+names[:i%len(names)]:
            b.sync(); b.reset_peak(); sweep=[]
            for r in roster:
                z=one(name,r); assert z['tokens']==truth[r['id']],(r['id'],name,i); sweep.append(z)
                rows.append(dict(repeat=i,arm=name,root=r['id'],**z))
            b.sync(); times[name].append(dict(decode_s=sum(z['decode_s'] for z in sweep),prefill_s=sum(z['prefill_s'] for z in sweep),tokens=sum(len(z['tokens']) for z in sweep),memory=b.peak()))
    med={name:statistics.median(z['tokens']/z['decode_s'] for z in ts) for name,ts in times.items()}
    return dict(metadata=b.metadata(),arms=arms,root_ids=ids,parity_cases=len(audits),audits=audits,rows=rows,sweeps=times,median_toks_per_s=med,speed={name:v/med['native_greedy'] for name,v in med.items()})


def main():
    p=argparse.ArgumentParser(); p.add_argument('--backend',required=True,help='local_module:factory'); p.add_argument('--config',required=True); p.add_argument('--out',required=True); args=p.parse_args()
    cfg=json.loads(Path(args.config).read_text()); mod,fn=args.backend.split(':',1); b=getattr(importlib.import_module(mod),fn)(cfg['backend'])
    meta=b.metadata(); assert meta.get('device','').startswith('cuda') and meta.get('checkpoint_sha256'), 'real GPU run requires CUDA and checkpoint hash'
    roster=cfg['development']; result=benchmark(b,roster,cfg['arms'],n=cfg.get('max_new_tokens',64),eos=cfg.get('eos'),cap=cfg.get('context_cap'),repeats=cfg.get('repeats',5))
    Path(args.out).write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__': main()
