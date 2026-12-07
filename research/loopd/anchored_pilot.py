"""LT-LOOPD-03: known-next-token conditioning, matched hidden-anchor control."""
import argparse, hashlib, json, resource, statistics, time
from pathlib import Path
import torch
from torch.nn import functional as F
from gym import Adapter, Model, V, crop, teacher
from trained_pilot import roots, sequences

ARMS = ('vanilla', 'hidden', 'anchor')
N = 24


def draft(model, cache, ad, k, anchor=None):
    p = cache[0][0].size(2)
    x = ad.mask[None,None,:] + model.pos(torch.arange(p,p+k))[None,:,:]
    x = x.expand(cache[0][0].size(0),-1,-1)
    if anchor is not None:
        x = torch.cat([model.emb(anchor)+model.pos.weight[p],x[:,1:]],1)
    h,_ = model.block(x,cache[0],ad,causal=False)
    return model.head(h)


@torch.no_grad()
def decode(model, prefix, n, ad=None, arm='vanilla', audit=False, force=None):
    logits,cache = model.full(prefix)
    prefill_end = time.perf_counter()
    out = []
    # accepted speculative tokens, proposed speculative tokens, verifier calls,
    # verified token positions, rounds, known anchors, rejected rounds
    c = [0]*7
    while len(out)<n:
        known = logits[:,-1:].argmax(-1)
        if ad is None:
            logits,cache=model.full(known,cache); out.append(known.item()); c[2]+=1; c[3]+=1
            continue
        k = min(3,n-len(out)); p = cache[0][0].size(2)
        fixed = arm!='vanilla'
        if fixed and k==1: d = known
        else:
            d = draft(model,cache,ad,k,known if arm=='anchor' else None).argmax(-1)
            if fixed: d[:,0] = known[:,0]
        if force is not None and not out:
            d,_ = teacher(model,prefix,k)
            d[0,force] = (d[0,force]+1)%V
        trial,kv = model.full(d,cache)
        expected = torch.cat([logits[:,-1:],trial[:,:-1]],1).argmax(-1)
        a = 0
        while a<k and d[0,a]==expected[0,a]: a+=1
        if force is not None and not out: assert a==force
        if fixed: assert a>=1
        c[2]+=1; c[3]+=k; c[4]+=1
        c[0]+=a-int(fixed); c[1]+=k-int(fixed); c[5]+=int(fixed)
        out.extend(d[0,:a].tolist())
        if a==k: logits,cache=trial,kv
        else:
            t=expected[:,a:a+1]; out.append(t.item())
            logits,cache=model.full(t,crop(kv,p+a))
            c[2]+=1; c[3]+=1; c[6]+=1
        if audit:
            l,ref=model.full(torch.cat([prefix,torch.tensor([out])],1))
            torch.testing.assert_close(logits[:,-1],l[:,-1],atol=4e-5,rtol=4e-5)
            for pair,expected_pair in zip(cache,ref):
                for x,y in zip(pair,expected_pair): torch.testing.assert_close(x,y,atol=4e-5,rtol=4e-5)
    return out,c,time.perf_counter()-prefill_end


def run():
    torch.set_num_threads(1); torch.manual_seed(20261209)
    used=set(); pre=roots(2400,range(7),101,used); fit=roots(384,[7,8],102,used)
    old=roots(24,[9],103,used); dev=roots(N,[9],104,used)
    model=Model(); opt=torch.optim.AdamW(model.parameters(),lr=.003)
    data=sequences(pre,57); loss=[]; start=time.perf_counter()
    for _ in range(350):
        x=data[torch.randint(len(data),(24,))]; q,_=model.full(x[:,:-1])
        l=F.cross_entropy(q.flatten(0,1),x[:,1:].flatten()); opt.zero_grad(); l.backward(); opt.step(); loss.append(l.item())
    model.eval().requires_grad_(False)
    def state_hash(): return hashlib.sha256(b''.join(t.numpy().tobytes() for t in model.state_dict().values())).hexdigest()
    frozen=state_hash(); groups=[]
    with torch.no_grad():
        for j,(length,roll) in enumerate(zip([6,10,14,18,22,26],[0,3,6,9,12,15])):
            x=sequences(fit[j*64:(j+1)*64],length)
            if roll: x=torch.cat([x,teacher(model,x,roll)[0]],1)
            _,cache=model.full(x); y,p=teacher(model,x,3); groups.append((cache,y,p))
    adapters={}; fit_loss={}
    for arm in ARMS:
        torch.manual_seed(333); ad=Adapter(); opt=torch.optim.AdamW(ad.parameters(),lr=.01); ls=[]
        for i in range(240):
            cache,y,p=groups[i%6]; q=draft(model,cache,ad,3,y[:,:1] if arm=='anchor' else None)
            j=int(arm!='vanilla'); q=q[:,j:].log_softmax(-1); target=p[:,j:]; label=y[:,j:]
            l=(target-q.exp()).abs().sum(-1).mean()+.1*F.kl_div(q,target,reduction='sum')/label.numel()+.1*F.nll_loss(q.flatten(0,1),label.flatten())
            opt.zero_grad(); l.backward(); opt.step(); ls.append(l.item())
        adapters[arm]=ad.eval(); fit_loss[arm]=[statistics.mean(ls[:6]),statistics.mean(ls[-6:])]
    samples=[sequences([m],7+i%12) for i,m in enumerate(dev)]; rows=[]
    for i,(m,x) in enumerate(zip(dev,samples)):
        base,_,_=decode(model,x,24); truth=sequences([m],x.size(1)+24)[0,x.size(1):].tolist(); counts=[]
        for arm in ARMS:
            out,c,_=decode(model,x,24,adapters[arm],arm,True); assert out==base; counts.append(c)
        for arm in ('hidden','anchor'):
            for j in (1,2): assert decode(model,x,24,adapters[arm],arm,True,j)[0]==base
        for n in (1,2,4):
            for arm in ARMS: assert decode(model,x,n,adapters[arm],arm,True)[0]==base[:n]
        rows.append([i,m,x.size(1),base,sum(a==b for a,b in zip(base,truth)),counts])
    names=['greedy',*ARMS]; times={a:[] for a in names}; full={a:[] for a in names}
    for arm in names: decode(model,samples[0],24,adapters.get(arm),arm)
    for rep in range(5):
        for arm in names[rep%4:]+names[:rep%4]:
            t=time.perf_counter(); dt=0
            for x,row in zip(samples,rows):
                out,_,elapsed=decode(model,x,24,adapters.get(arm),arm); assert out==row[3]; dt+=elapsed
            times[arm].append(dt); full[arm].append(time.perf_counter()-t)
    assert frozen==state_hash()
    return dict(experiment='LT-LOOPD-03',torch=torch.__version__,seed=20261209,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),teacher_sha256=frozen,pretrain_loss=[statistics.mean(loss[:10]),statistics.mean(loss[-10:])],adapter_loss=fit_loss,pretrain_roots=len(pre),fit_roots=len(fit),dev_roots=N,excluded_previous_dev=len(old),arm_order=ARMS,count_fields=['accepted_spec','proposed_spec','verifier_calls','verified_positions','rounds','known_anchors','rejected_rounds'],row_fields=['root','motif','prefix_length','greedy_and_all_arm_tokens','truth_correct','counts'],rows=rows,parity_cases=N*len(ARMS),forced_cases=N*4,tail_cases=N*9,decode_seconds=times,full_sweep_seconds=full,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,elapsed_seconds=time.perf_counter()-start)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='anchored_receipt.json');a=p.parse_args();r=run();Path(a.out).write_text(json.dumps(r,separators=(',',':'))+'\n');print(json.dumps({k:v for k,v in r.items() if k!='rows'},indent=2))
