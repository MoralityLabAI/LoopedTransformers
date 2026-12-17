"""LT-LOOPD-04: CPU deferred correction; returned cache fully materialized."""
import hashlib, json, time, resource
from pathlib import Path
import torch
from torch.nn import functional as F
from gym import Adapter, Model, V, crop, teacher
from trained_pilot import roots, sequences
from anchored_pilot import draft

ARMS = ('greedy','hidden_immediate','hidden_deferred','visible_immediate','visible_deferred')
FIELDS = ('accepted','proposed','verifier_calls','verified_positions','draft_calls','rejects','correction_calls')

@torch.no_grad()
def decode(model,x,n,ad=None,arm='greedy',audit=False,force=None,eos=None,cap=56):
    assert 0 < x.size(1) <= cap <= model.pos.num_embeddings and n >= 0
    limit=min(n,cap-x.size(1)); logits,cache=model.full(x); start=time.perf_counter()
    out=[]; c=[0]*7
    while len(out)<limit and (not out or out[-1]!=eos):
        p=x.size(1)+len(out); known=logits[:,-1:].argmax(-1)
        assert cache[0][0].size(2)==p
        k=1 if ad is None or known.item()==eos else min(3,limit-len(out))
        if k==1: d=known
        else:
            d=draft(model,cache,ad,k,known if arm.startswith('visible') else None).argmax(-1)
            d[:,0]=known[:,0]; c[4]+=1
        if force is not None and not out:
            assert 0<force<k and eos is None
            d,_=teacher(model,x,k); d[0,force]=(d[0,force]+1)%V
        trial,kv=model.full(d,cache)
        expected=torch.cat([logits[:,-1:],trial[:,:-1]],1).argmax(-1)
        a=0
        while a<k and d[0,a]==expected[0,a]: a+=1
        assert a>=1
        if force is not None and not out: assert a==force
        accepted=d[0,:a].tolist(); rejected=a<k
        if eos in accepted:
            a=accepted.index(eos)+1; accepted=accepted[:a]; rejected=False
        c[0]+=a-1; c[1]+=k-1; c[2]+=1; c[3]+=k; out.extend(accepted)
        logits,cache=trial[:,a-1:a],crop(kv,p+a)
        if rejected:
            c[5]+=1
            # Cropped logits already predict the correction. The deferred arm
            # leaves it unemitted and uses it as the next block's known anchor.
            if not arm.endswith('deferred'):
                t=expected[:,a:a+1]; out.append(t.item()); logits,cache=model.full(t,cache)
                c[2]+=1; c[3]+=1; c[6]+=1
        if audit:
            l,ref=model.full(torch.cat([x,torch.tensor([out])],1))
            torch.testing.assert_close(logits[:,-1],l[:,-1],atol=4e-5,rtol=4e-5)
            assert torch.equal(logits[:,-1].argmax(-1),l[:,-1].argmax(-1))
            for pair,refpair in zip(cache,ref):
                for u,v in zip(pair,refpair): torch.testing.assert_close(u,v,atol=4e-5,rtol=4e-5)
    assert len(out)<=limit and all(kv[0].size(2)==x.size(1)+len(out) for kv in cache)
    assert not arm.endswith('deferred') or c[6]==0
    return out,c,time.perf_counter()-start

def fit_model():
    torch.manual_seed(20261209); used=set()
    pre=roots(2400,range(7),101,used); fit=roots(384,[7,8],102,used)
    roots(24,[9],103,used); roots(24,[9],104,used); dev=roots(32,[9],105,used)
    model=Model(); opt=torch.optim.AdamW(model.parameters(),lr=.003); data=sequences(pre,57)
    for _ in range(350):
        x=data[torch.randint(len(data),(24,))]; q,_=model.full(x[:,:-1])
        l=F.cross_entropy(q.flatten(0,1),x[:,1:].flatten()); opt.zero_grad(); l.backward(); opt.step()
    model.eval().requires_grad_(False); groups=[]
    with torch.no_grad():
        for j,(length,roll) in enumerate(zip([6,10,14,18,22,26],[0,3,6,9,12,15])):
            x=sequences(fit[j*64:(j+1)*64],length)
            if roll: x=torch.cat([x,teacher(model,x,roll)[0]],1)
            _,cache=model.full(x); y,p=teacher(model,x,3); groups.append((cache,y,p))
    ads={}
    for arm in ('hidden','visible'):
        torch.manual_seed(333); ad=Adapter(); opt=torch.optim.AdamW(ad.parameters(),lr=.01)
        for i in range(240):
            cache,y,p=groups[i%6]; q=draft(model,cache,ad,3,y[:,:1] if arm=='visible' else None)[:,1:].log_softmax(-1)
            target=p[:,1:]; label=y[:,1:]
            l=(target-q.exp()).abs().sum(-1).mean()+.1*F.kl_div(q,target,reduction='sum')/label.numel()+.1*F.nll_loss(q.flatten(0,1),label.flatten())
            opt.zero_grad(); l.backward(); opt.step()
        ads[arm+'_immediate']=ads[arm+'_deferred']=ad.eval()
    return model,ads,dev

def run():
    torch.set_num_threads(1); start=time.perf_counter(); model,ads,dev=fit_model()
    def state_hash(): return hashlib.sha256(b''.join(t.numpy().tobytes() for t in model.state_dict().values())).hexdigest()
    frozen=state_hash(); rows=[]; cases=dict(ordinary=0,forced=0,tail=0,eos=0,context=0,perturbed=0)
    samples=[sequences([m],7+i%12) for i,m in enumerate(dev)]
    for i,(m,x) in enumerate(zip(dev,samples)):
        base=decode(model,x,24)[0]; truth=sequences([m],x.size(1)+24)[0,x.size(1):].tolist(); counts=[]
        for arm in ARMS:
            y,c,_=decode(model,x,24,ads.get(arm),arm,True); assert y==base; counts.append(c)
            if arm=='greedy': continue
            cases['ordinary']+=1
            for j in (1,2):
                assert decode(model,x,24,ads[arm],arm,True,j)[0]==base; cases['forced']+=1
            for n in (0,1,2,4):
                assert decode(model,x,n,ads[arm],arm,True)[0]==base[:n]; cases['tail']+=1
            for eos in set(base[:3]):
                assert decode(model,x,24,ads[arm],arm,True,eos=eos)[0]==base[:base.index(eos)+1]; cases['eos']+=1
            for n in (0,1,2,3):
                z=sequences([m],56-n); ref=decode(model,z,24)[0]
                assert decode(model,z,24,ads[arm],arm,True)[0]==ref and len(ref)==n; cases['context']+=1
            z=x.clone(); z[0,-1]=(z[0,-1]+1)%V; ref=decode(model,z,24)[0]
            assert decode(model,z,24,ads[arm],arm,True)[0]==ref; cases['perturbed']+=1
        rows.append([i,m,x.size(1),base,sum(a==b for a,b in zip(base,truth)),counts])
    times={a:[] for a in ARMS}; full={a:[] for a in ARMS}
    for arm in ARMS: decode(model,samples[0],24,ads.get(arm),arm)
    for rep in range(5):
        for arm in ARMS[rep:]+ARMS[:rep]:
            t=time.perf_counter(); dt=0
            for x,row in zip(samples,rows):
                y,_,elapsed=decode(model,x,24,ads.get(arm),arm); assert y==row[3]; dt+=elapsed
            times[arm].append(dt); full[arm].append(time.perf_counter()-t)
    assert frozen==state_hash()
    return dict(experiment='LT-LOOPD-04',torch=str(torch.__version__),seed=20261209,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),teacher_sha256=frozen,dev_roots=len(dev),excluded_previous_dev=48,arm_order=ARMS,count_fields=FIELDS,row_fields=['root','motif','prefix_length','greedy_and_all_arm_tokens','truth_correct','counts'],rows=rows,cases=cases,decode_seconds=times,full_sweep_seconds=full,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,elapsed_seconds=time.perf_counter()-start)

if __name__=='__main__':
    r=run(); Path('deferred_receipt.json').write_text(json.dumps(r,separators=(',',':'))+'\n')
    print(json.dumps({k:v for k,v in r.items() if k!='rows'},indent=2))
