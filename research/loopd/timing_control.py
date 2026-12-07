"""LT-LOOPD-04: timing control using an efficient sequential greedy loop."""
import hashlib, json, time
from pathlib import Path
import torch
from deferred_pilot import ARMS, decode, fit_model
from trained_pilot import sequences

@torch.no_grad()
def greedy(model,x,n):
    logits,cache=model.full(x); t=time.perf_counter(); out=[]
    for _ in range(n):
        token=logits[:,-1].argmax(-1,keepdim=True)
        logits,cache=model.full(token,cache); out.append(token.item())
    assert all(kv[0].size(2)==x.size(1)+n for kv in cache)
    return out,time.perf_counter()-t

def run():
    torch.set_num_threads(1); model,ads,dev=fit_model()
    ref=json.loads(Path('deferred_receipt.json').read_text())
    state_hash=hashlib.sha256(b''.join(t.numpy().tobytes() for t in model.state_dict().values())).hexdigest()
    assert state_hash==ref['teacher_sha256']
    samples=[sequences([m],7+i%12) for i,m in enumerate(dev)]
    assert all(m==row[1] for m,row in zip(dev,ref['rows']))
    arms=('greedy_fast',)+ARMS; times={a:[] for a in arms}; full={a:[] for a in arms}
    def one(a,x):
        if a=='greedy_fast': return greedy(model,x,24)
        y,_,dt=decode(model,x,24,ads.get(a),a); return y,dt
    for a in arms: one(a,samples[0])
    for rep in range(6):
        for a in arms[rep:]+arms[:rep]:
            t=time.perf_counter(); dt=0
            for x,row in zip(samples,ref['rows']):
                y,elapsed=one(a,x); assert y==row[3]; dt+=elapsed
            times[a].append(dt); full[a].append(time.perf_counter()-t)
    return dict(experiment='LT-LOOPD-04-timing-control',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),teacher_sha256=state_hash,reference_receipt_sha256=hashlib.sha256(Path('deferred_receipt.json').read_bytes()).hexdigest(),roots=len(dev),sweeps=6,parity_checks=len(dev)*len(arms)*6,decode_seconds=times,full_sweep_seconds=full)

if __name__=='__main__':
    r=run(); Path('timing_control_receipt.json').write_text(json.dumps(r,separators=(',',':'))+'\n'); print(json.dumps(r,indent=2))
