"""LT-LOOPD-05: development-only cost-calibrated anchored decoding."""
import hashlib, itertools, json, random, statistics, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

V,D,H,R=32,48,4,4
N=24
ARMS=('greedy','w2i','w2d','w3i','w3d','adaptive')

def roots(n,buckets,seed,used):
    rng=random.Random(seed); out=[]
    while len(out)<n:
        m=tuple(rng.sample(range(V),3)); key=min(m[i:]+m[:i] for i in range(3))
        if key in used or int(hashlib.sha256(bytes(key)).hexdigest(),16)%10 not in buckets: continue
        used.add(key); out.append(list(m))
    return out

def seq(ms,n): return torch.tensor(ms).repeat(1,(n+2)//3)[:,:n]

class Net(nn.Module):
    def __init__(self):
        super().__init__(); self.emb=nn.Embedding(V,D); self.pos=nn.Embedding(128,D)
        self.n1=nn.LayerNorm(D); self.n2=nn.LayerNorm(D); self.qkv=nn.Linear(D,3*D)
        self.out=nn.Linear(D,D); self.ff=nn.Sequential(nn.Linear(D,2*D),nn.GELU(),nn.Linear(2*D,D))
        self.head=nn.Sequential(nn.LayerNorm(D),nn.Linear(D,V))
    def block(self,x,cache=None,ad=None,causal=True):
        b,n,_=x.shape; z=self.n1(x); qkv=self.qkv(z)
        if ad is not None: qkv=qkv+ad.b(ad.a(z))
        q,k,v=(t.reshape(b,n,H,D//H).transpose(1,2) for t in qkv.chunk(3,-1))
        p=0 if cache is None else cache[0].size(2)
        if cache is not None: k,v=torch.cat((cache[0],k),2),torch.cat((cache[1],v),2)
        mask=torch.arange(p+n)[None,:]<=(p+torch.arange(n))[:,None] if causal else None
        x=x+self.out(F.scaled_dot_product_attention(q,k,v,attn_mask=mask).transpose(1,2).reshape(b,n,D))
        return x+self.ff(self.n2(x)),(k,v)
    def full(self,t,cache=None):
        p=0 if cache is None else cache[0][0].size(2); x=self.emb(t)+self.pos(torch.arange(p,p+t.size(1))); kv=[]
        for r in range(R): x,c=self.block(x,None if cache is None else cache[r]); kv.append(c)
        return self.head(x),kv
    def draft(self,cache,ad,k,anchor):
        p=cache[0][0].size(2); x=ad.mask[None,None,:]+self.pos(torch.arange(p,p+k))[None,:,:]
        x=x.expand(anchor.size(0),-1,-1); x=torch.cat((self.emb(anchor)+self.pos.weight[p],x[:,1:]),1)
        return self.head(self.block(x,cache[0],ad,False)[0])

class Adapter(nn.Module):
    def __init__(self):
        super().__init__(); self.a=nn.Linear(D,8,bias=False); self.b=nn.Linear(8,3*D,bias=False)
        nn.init.zeros_(self.b.weight); self.mask=nn.Parameter(torch.zeros(D))

def crop(c,n): return [(k[:,:,:n],v[:,:,:n]) for k,v in c]

@torch.no_grad()
def teacher(m,x,n):
    l,c=m.full(x); tokens=[]; probs=[]
    for _ in range(n):
        t=l[:,-1].argmax(-1,keepdim=True); tokens.append(t); probs.append(l[:,-1].softmax(-1)); l,c=m.full(t,c)
    return torch.cat(tokens,1),torch.stack(probs,1)

def fit(pre,fit_roots):
    torch.manual_seed(20261210); m=Net(); opt=torch.optim.AdamW(m.parameters(),lr=.003); data=seq(pre,57); ls=[]
    for _ in range(300):
        x=data[torch.randint(len(data),(24,))]; q,_=m.full(x[:,:-1]); l=F.cross_entropy(q.flatten(0,1),x[:,1:].flatten())
        opt.zero_grad(); l.backward(); opt.step(); ls.append(l.item())
    m.eval().requires_grad_(False); groups=[]
    with torch.no_grad():
        for j,(p,roll) in enumerate(zip([6,10,14,18,22,26],[0,3,6,9,12,15])):
            x=seq(fit_roots[j*64:(j+1)*64],p)
            if roll: x=torch.cat([x,teacher(m,x,roll)[0]],1)
            _,c=m.full(x); y,t=teacher(m,x,3); groups.append((c,y,t))
    torch.manual_seed(333); ad=Adapter(); opt=torch.optim.AdamW(ad.parameters(),lr=.01); als=[]
    for i in range(240):
        c,y,t=groups[i%6]; k=2+(i//6)%2; q=m.draft(c,ad,k,y[:,:1])[:,1:].log_softmax(-1); target=t[:,1:k]; lab=y[:,1:k]
        l=(target-q.exp()).abs().sum(-1).mean()+.1*F.kl_div(q,target,reduction='sum')/lab.numel()+.1*F.nll_loss(q.flatten(0,1),lab.flatten())
        opt.zero_grad(); l.backward(); opt.step(); als.append(l.item())
    return m,ad.eval(),[statistics.mean(ls[:10]),statistics.mean(ls[-10:])],[statistics.mean(als[:12]),statistics.mean(als[-12:])]

def confidence(q,k): return float(q[0,1:k].softmax(-1).amax(-1).amin())
def bucket(p): return int(p>=.5)+int(p>=.8)

@torch.no_grad()
def calibrate(m,ad,roster):
    samples={f'{d}:{k}':[] for d in (2,3) for k in range(2,d+1)}
    costs={f'{kind}{k}':[] for kind in ('v','d') for k in (1,2,3)}; rows=[]
    for i,motif in enumerate(roster):
        x=seq([motif],7+i%12); y,_=teacher(m,x,24)
        for j in (0,3,6,9,12,15,18,21):
            p=torch.cat([x,y[:,:j]],1); l,c=m.full(p); anchor=l[:,-1:].argmax(-1)
            for d in (2,3):
                t=time.perf_counter_ns(); q=m.draft(c,ad,d,anchor); proposed=q.argmax(-1); proposed[:,0]=anchor[:,0]
                costs[f'd{d}'].append(time.perf_counter_ns()-t)
                for k in range(2,d+1):
                    a=1
                    while a<k and proposed[0,a]==y[0,j+a]: a+=1
                    b=bucket(confidence(q,k)); samples[f'{d}:{k}'].append((b,a)); rows.append([i,j,d,k,b,a])
            for k in (1,2,3):
                t=time.perf_counter_ns(); m.full(y[:,j:j+k],c); costs[f'v{k}'].append(time.perf_counter_ns()-t)
    med={k:statistics.median(v) for k,v in costs.items() if v}; table={}
    for key,items in samples.items():
        k=int(key[-1]); global_p=[sum(a==j for _,a in items)/len(items) for j in range(1,k+1)]
        for b in range(3):
            group=[a for bb,a in items if bb==b]; hist=[group.count(j) for j in range(1,k+1)]
            table[f'{key}:{b}']={'n':len(group),'p':[(h+8*g)/(len(group)+8) for h,g in zip(hist,global_p)]}
    return med,table,rows,costs

def choose(q,d,cost,table):
    candidates=[(cost['v1']+cost[f'd{d}'],1,False)]
    for k in range(2,d+1):
        ps=table[f'{d}:{k}:{bucket(confidence(q,k))}']['p']; a=sum((j+1)*p for j,p in enumerate(ps)); reject=1-ps[-1]
        base=cost[f'v{k}']+cost[f'd{d}']; candidates.extend([(base/a,k,True),((base+reject*cost['v1'])/(a+reject),k,False)])
    _,k,defer=min(candidates); return k,defer

@torch.no_grad()
def decode(m,ad,x,n,arm,cost=None,table=None,audit=False):
    l,c=m.full(x); start=time.perf_counter(); out=[]; counts=[0]*7; actions={}
    for _ in range(n) if arm=='greedy' else ():
        t=l[:,-1].argmax(-1,keepdim=True); l,c=m.full(t,c); out.append(t.item()); counts[0]+=1; counts[1]+=1
    while len(out)<n:
        anchor=l[:,-1:].argmax(-1); p=x.size(1)+len(out); d=min(3 if arm=='adaptive' else int(arm[1]),n-len(out)); defer=arm.endswith('d')
        if d==1: k=1; cand=anchor
        else:
            q=m.draft(c,ad,d,anchor); cand=q.argmax(-1); cand[:,0]=anchor[:,0]; counts[2]+=1; counts[3]+=d
            k,defer=choose(q,d,cost,table) if arm=='adaptive' else (d,defer); cand=cand[:,:k]
        key=f'{k}{"d" if defer else "i"}'; actions[key]=actions.get(key,0)+1
        trial,kv=m.full(cand,c); expected=torch.cat((l[:,-1:],trial[:,:-1]),1).argmax(-1); a=1
        assert cand[0,0]==expected[0,0]
        while a<k and cand[0,a]==expected[0,a]: a+=1
        counts[0]+=1; counts[1]+=k; counts[4]+=a-1; counts[5]+=k-1; out.extend(cand[0,:a].tolist()); l,c=trial[:,a-1:a],crop(kv,p+a)
        if a<k and not defer:
            t=expected[:,a:a+1]; out.append(t.item()); l,c=m.full(t,c); counts[0]+=1; counts[1]+=1; counts[6]+=1
        if audit:
            fresh,ref=m.full(torch.cat([x,torch.tensor([out])],1)); torch.testing.assert_close(l[:,-1],fresh[:,-1],atol=4e-5,rtol=4e-5)
            for pair,rpair in zip(c,ref):
                for u,v in zip(pair,rpair): torch.testing.assert_close(u,v,atol=4e-5,rtol=4e-5)
    assert all(kv[0].size(2)==x.size(1)+n for kv in c)
    return out,counts,actions,time.perf_counter()-start


def run():
    torch.set_num_threads(1); start=time.perf_counter(); used=set(); pre=roots(2400,range(7),101,used); fit_roots=roots(384,[7,8],102,used)
    for n,s in ((24,103),(24,104),(32,105)): roots(n,[9],s,used)
    cal=roots(16,[9],106,used); dev=roots(24,[9],107,used)
    m,ad,loss,aloss=fit(pre,fit_roots); frozen=lambda:hashlib.sha256(b''.join(t.numpy().tobytes() for t in m.state_dict().values())).hexdigest(); h=frozen()
    cost,table,cal_rows,raw=calibrate(m,ad,cal); rows=[]; prompts=[seq([r],7+i%12) for i,r in enumerate(dev)]
    for i,(motif,x) in enumerate(zip(dev,prompts)):
        base=decode(m,ad,x,N,'greedy')[0]; truth=seq([motif],x.size(1)+N)[0,x.size(1):].tolist(); arm_rows=[]
        for arm in ARMS:
            y,c,a,_=decode(m,ad,x,N,arm,cost,table,True); assert y==base; arm_rows.append([c,a])
        rows.append([i,motif,x.size(1),base,sum(a==b for a,b in zip(base,truth)),arm_rows])
    times={a:[] for a in ARMS}
    for arm in ARMS: decode(m,ad,prompts[0],N,arm,cost,table)
    for rep in range(6):
        for arm in ARMS[rep:]+ARMS[:rep]:
            total=0
            for x,row in zip(prompts,rows):
                y,_,_,dt=decode(m,ad,x,N,arm,cost,table); assert y==row[3]; total+=dt
            times[arm].append(total)
    assert h==frozen()
    receipt=dict(experiment='LT-LOOPD-05',torch=str(torch.__version__),seed=20261210,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),teacher_sha256=h,loss=loss,adapter_loss=aloss,calibration_roots=cal,calibration_rows=cal_rows,calibration_cost_samples_ns=raw,cost_median_ns=cost,policy_table=table,dev_roots=dev,arms=ARMS,count_fields=['verifier_calls','verified_positions','draft_calls','draft_positions','accepted_spec','proposed_spec','correction_calls'],rows=rows,decode_seconds=times,parity_sequences=len(dev)*(len(ARMS)-1),timing_checks=len(dev)*len(ARMS)*6,elapsed_seconds=time.perf_counter()-start)
    Path('adaptive_receipt.json').write_text(json.dumps(receipt,separators=(',',':'))+'\n')
    print(json.dumps(dict(teacher=h,loss=loss,adapter_loss=aloss,truth=sum(r[4] for r in rows),cost=cost,counts={a:[sum(r[5][i][0][j] for r in rows) for j in range(7)] for i,a in enumerate(ARMS)},actions={a:dict((k,sum(r[5][i][1].get(k,0) for r in rows)) for k in ('1i','1d','2i','2d','3i','3d')) for i,a in enumerate(ARMS)},times=times,elapsed=receipt['elapsed_seconds']),indent=2))

if __name__=='__main__': run()
