"""LT-LOOPD-06: mixed-period pre-draft margin gate (development only)."""
import argparse, hashlib, json, random, statistics, sys, time
from pathlib import Path
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'lt05'))
from adaptive_pilot import Net, Adapter, crop, teacher, V

WIDTHS=(1,3,5)
ARMS=('greedy','fixed3','fixed5','gate')
FIELDS=('calls','verified','draft_calls','draft_positions','accepted_spec','proposed_spec')

def roster(n,buckets,seed,used):
    rng=random.Random(seed); out=[]
    while len(out)<n:
        m=tuple(rng.sample(range(V),rng.choice((2,4,5))))
        key=min(m[i:]+m[:i] for i in range(len(m)))
        if key in used or int(hashlib.sha256(bytes(key)).hexdigest(),16)%10 not in buckets: continue
        used.add(key); out.append(list(m))
    return out

def seq(ms,n): return torch.tensor([[m[i%len(m)] for i in range(n)] for m in ms],dtype=torch.long)
def sync():
    if torch.get_default_device().type=='cuda': torch.cuda.synchronize()

def fit(pre,train):
    torch.manual_seed(20261211); model=Net(); opt=torch.optim.AdamW(model.parameters(),lr=.003); data=seq(pre,57); losses=[]
    for _ in range(320):
        x=data[torch.randint(len(data),(24,))]; q,_=model.full(x[:,:-1]); l=F.cross_entropy(q.flatten(0,1),x[:,1:].flatten())
        opt.zero_grad(); l.backward(); opt.step(); losses.append(l.item())
    model.eval().requires_grad_(False); groups=[]
    with torch.no_grad():
        for j,(p,roll) in enumerate(zip((8,12,16,20,24,28),(0,3,6,9,12,15))):
            x=seq(train[j*64:(j+1)*64],p)
            if roll: x=torch.cat((x,teacher(model,x,roll)[0]),1)
            _,c=model.full(x); y,t=teacher(model,x,5); groups.append((c,y,t))
    torch.manual_seed(333); ad=Adapter(); opt=torch.optim.AdamW(ad.parameters(),lr=.01); als=[]
    for i in range(240):
        c,y,t=groups[i%6]; k=WIDTHS[1+(i//6)%2]; q=model.draft(c,ad,k,y[:,:1])[:,1:].log_softmax(-1); lab=y[:,1:k]; target=t[:,1:k]
        l=(target-q.exp()).abs().sum(-1).mean()+.1*F.kl_div(q,target,reduction='sum')/lab.numel()+.1*F.nll_loss(q.flatten(0,1),lab.flatten())
        opt.zero_grad(); l.backward(); opt.step(); als.append(l.item())
    return model,ad.eval(),[statistics.mean(losses[:10]),statistics.mean(losses[-10:])],[statistics.mean(als[:12]),statistics.mean(als[-12:])]

def margin(l):
    v=torch.topk(l[:,-1],2,dim=-1).values
    return float((v[:,0]-v[:,1]).item())
def bin_id(m,edges): return sum(m>=e for e in edges)
def propose(model,ad,c,anchor,k):
    if k==1: return anchor
    d=model.draft(c,ad,k,anchor).argmax(-1); d[:,0]=anchor[:,0]; return d

def verified(model,l,c,d):
    p=c[0][0].size(2); q,kv=model.full(d,c)
    expected=torch.cat((l[:,-1:],q[:,:-1]),1).argmax(-1)
    matches=(d==expected)[0].tolist(); a=next((i for i,m in enumerate(matches) if not m),len(matches)); assert a>=1
    return d[0,:a].tolist(),q[:,a-1:a],crop(kv,p+a)

@torch.no_grad()
def calibrate(model,ad,roots):
    rows=[]
    for i,m in enumerate(roots):
        x=seq([m],10+i%10); y,_=teacher(model,x,24)
        for j in (0,3,6,9,12,15,18):
            l,c=model.full(torch.cat((x,y[:,:j]),1)); anchor=l[:,-1:].argmax(-1); conf=margin(l)
            for k in WIDTHS:
                sync(); t=time.perf_counter_ns(); d=propose(model,ad,c,anchor,k); out,_,_=verified(model,l,c,d); sync(); ns=time.perf_counter_ns()-t
                assert out==y[0,j:j+len(out)].tolist(); rows.append([i,j,k,conf,len(out),ns])
    ms=sorted(r[3] for r in rows if r[2]==1); edges=[ms[len(ms)//3],ms[2*len(ms)//3]]; table=[]; scores=[]
    for b in range(3):
        costs={}
        for k in WIDTHS:
            g=[r for r in rows if r[2]==k]; z=[r for r in g if bin_id(r[3],edges)==b]
            ns=sorted(r[5] for r in g); lo,hi=ns[len(ns)//10],ns[9*len(ns)//10]; cost=lambda r:min(hi,max(lo,r[5]))
            costs[k]=(sum(map(cost,z))+8*statistics.mean(map(cost,g)))/(sum(r[4] for r in z)+8*statistics.mean(r[4] for r in g))
        table.append(min(WIDTHS,key=lambda k:costs[k])); scores.append(costs)
    return edges,table,scores,rows

@torch.no_grad()
def decode(model,ad,x,n,arm,edges,table,audit=False):
    l,c=model.full(x); sync(); start=time.perf_counter(); out=[]; counts=[0]*6; actions={str(k):0 for k in range(1,6)}
    if arm=='greedy':
        for _ in range(n):
            anchor=l[:,-1].argmax(-1,keepdim=True); l,c=model.full(anchor,c); out.append(anchor.item())
        counts[:2]=[n,n]; actions['1']=n
    else:
        while len(out)<n:
            anchor=l[:,-1:].argmax(-1); width=table[bin_id(margin(l),edges)] if arm=='gate' else int(arm[-1]); k=min(width,n-len(out)); actions[str(k)]+=1
            d=propose(model,ad,c,anchor,k); a,l,c=verified(model,l,c,d); out.extend(a)
            for i,v in enumerate((1,k,int(k>1),k if k>1 else 0,len(a)-1,k-1)): counts[i]+=v
            if audit:
                q,ref=model.full(torch.cat((x,torch.tensor([out])),1)); torch.testing.assert_close(l[:,-1],q[:,-1],atol=5e-5,rtol=5e-5)
                for pair,rpair in zip(c,ref):
                    for u,v in zip(pair,rpair): torch.testing.assert_close(u,v,atol=5e-5,rtol=5e-5)
    assert all(kv[0].size(2)==x.size(1)+n for kv in c)
    sync(); return out,counts,actions,time.perf_counter()-start

def run(device):
    torch.set_num_threads(1); torch.set_default_device(device); start=time.perf_counter(); used=set()
    pre=roster(1800,range(7),601,used); train=roster(384,[7,8],602,used); cal=roster(16,[9],603,used); dev=roster(24,[9],604,used)
    model,ad,loss,aloss=fit(pre,train); digest=lambda:hashlib.sha256(b''.join(t.cpu().numpy().tobytes() for t in model.state_dict().values())).hexdigest(); frozen=digest()
    edges,table,scores,cal_rows=calibrate(model,ad,cal); rows=[]; prompts=[seq([m],10+i%10) for i,m in enumerate(dev)]
    for i,(m,x) in enumerate(zip(dev,prompts)):
        base=decode(model,ad,x,24,'greedy',edges,table)[0]; truth=seq([m],x.size(1)+24)[0,x.size(1):].tolist(); arms=[]
        for arm in ARMS:
            out,c,a,_=decode(model,ad,x,24,arm,edges,table,True); assert out==base,(i,arm); arms.append([c,a])
        rows.append([i,m,x.size(1),base,sum(a==b for a,b in zip(base,truth)),arms])
    times={a:[] for a in ARMS}; peaks={a:[] for a in ARMS}
    for a in ARMS: decode(model,ad,prompts[0],24,a,edges,table)
    for rep in range(4):
        for a in ARMS[rep:]+ARMS[:rep]:
            if device=='cuda': torch.cuda.reset_peak_memory_stats()
            total=0
            for x,row in zip(prompts,rows):
                y,_,_,dt=decode(model,ad,x,24,a,edges,table); assert y==row[3]; total+=dt
            times[a].append(total)
            if device=='cuda': peaks[a].append(torch.cuda.max_memory_allocated())
    assert digest()==frozen
    return dict(experiment='LT-LOOPD-06',device=device,torch=str(torch.__version__),seed=20261211,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),teacher_sha256=frozen,train_loss=loss,adapter_loss=aloss,pretrain_roots=len(pre),adapter_roots=len(train),calibration_roots=cal,calibration_rows=cal_rows,edges=edges,gate_table=table,score_ns_per_token=scores,development_roots=dev,arms=ARMS,count_fields=FIELDS,rows=rows,decode_seconds=times,peak_allocated_bytes=peaks,parity_cases=72,timing_cases=384,elapsed_seconds=time.perf_counter()-start)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--device',choices=['cpu','cuda'],default='cpu'); p.add_argument('--out',default='gate_receipt.json'); args=p.parse_args()
    if args.device=='cuda' and not torch.cuda.is_available(): raise SystemExit('CUDA requested but unavailable; no CPU fallback')
    r=run(args.device); Path(args.out).write_text(json.dumps(r,separators=(',',':'))+'\n')
    print(json.dumps({k:v for k,v in r.items() if k not in ('rows','calibration_rows')},indent=2))
