"""PLATO-DYN-03: map-held-out joint register states, CPU-only GRU pilot."""
import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path
import torch
from torch import nn

PERMS = torch.tensor(list(itertools.permutations(range(4))))
STATES = torch.tensor(list(itertools.product(range(4), repeat=4)))

def oracle(x):
    s = torch.zeros(len(x), 4, dtype=torch.long)
    out = []
    for op in x.T:
        slot, val = op // 8, op % 8
        old = s.gather(1, slot[:, None])[:, 0]
        s = s.scatter(1, slot[:, None], torch.where(val < 4, old ^ val, val-4)[:, None])
        out.append(s)
    return torch.stack(out, 1)

def history(s, g, lo, hi):
    n = len(s)
    init = torch.randint(4, (n,4), generator=g)
    p = PERMS[torch.randint(lo,hi,(n,),generator=g)]
    q = PERMS[torch.randint(24,(n,),generator=g)]
    return torch.cat((8*p+4+init.gather(1,p),8*q+(init^s).gather(1,q)),1)

def cases():
    g = torch.Generator().manual_seed(301103)
    hold = STATES.sum(1)%4 == 0
    def make(s, n, lo, hi):
        y = s.repeat_interleave(n,0)
        x = history(y,g,lo,hi)
        assert torch.equal(oracle(x)[:,-1],y)
        seen=set()
        for i,row in enumerate(x):
            while tuple(row.tolist()) in seen:
                x[i]=history(y[i:i+1],g,lo,hi)[0]
            seen.add(tuple(row.tolist()))
        assert len(seen)==len(x)
        return x,y
    cal = make(STATES[~hold],8,12,18)
    iid = make(STATES[~hold],4,18,24)
    ood = make(STATES[hold],12,18,24)
    return cal, iid, ood

class Loop(nn.Module):
    def __init__(self,w=64):
        super().__init__()
        self.emb=nn.Embedding(32,w)
        self.cell=nn.GRUCell(w,w)
        self.head=nn.Linear(w,16)
    def step(self,h,op):
        return self.cell(self.emb(op),h)
    def run(self,x,h=None):
        h=torch.zeros(len(x),self.cell.hidden_size) if h is None else h
        out=[]
        for op in x.T:
            h=self.step(h,op)
            out.append(h)
        return torch.stack(out,1)
    def logits(self,h):
        return self.head(h).unflatten(-1,(4,4))

def train(seed,steps,w,out):
    torch.manual_seed(seed)
    g=torch.Generator().manual_seed(seed+13000)
    m=Loop(w)
    opt=torch.optim.AdamW(m.parameters(),lr=.003)
    start=time.monotonic()
    for _ in range(steps):
        s=torch.randint(4,(96,4),generator=g)
        x=torch.cat((history(s,g,0,12),torch.randint(32,(96,2),generator=g)),1)
        loss=nn.functional.cross_entropy(m.logits(m.run(x)).reshape(-1,4),oracle(x).reshape(-1))
        opt.zero_grad();loss.backward();opt.step()
    torch.save(m.state_dict(),out/f'model-{seed}.pt')
    print(seed, float(loss.detach()), time.monotonic()-start,flush=True)

def ridge(x,y,lam=.1):
    return torch.linalg.solve(x.T@x+lam*torch.eye(x.shape[1]),x.T@y)

def design(s):
    return nn.functional.one_hot(s,4).float().flatten(1)

def fit(x,y,s,seed):
    a,b=x.mean(0),y.mean(0)
    xc,yc=x-a,y-b
    g=torch.Generator().manual_seed(seed)
    u,_,vh=torch.linalg.svd(xc.T@yc,full_matrices=False)
    r=ridge(xc,yc)
    sh=ridge(xc,yc[torch.randperm(len(s),generator=g)])
    order=torch.arange(len(s))
    classes,ids=torch.unique(s,dim=0,return_inverse=True)
    for k in range(len(classes)):
        ix=torch.where(ids==k)[0]
        order[ix]=ix[torch.randperm(len(ix),generator=g)]
    within=ridge(xc,yc[order])
    z=design(s); zm=z.mean(0)
    decode=ridge(xc,z-zm)
    encode=ridge(z-zm,yc)
    def dec(h):
        return ((h-a)@decode+zm).reshape(-1,4,4).argmax(2)
    def rec(s0):
        return (design(s0)-zm)@encode+b
    centers=torch.stack([y[ids==k].mean(0) for k in range(len(classes))])
    def joint(h):
        guess=dec(h)
        matches=(guess[:,None,:]==classes[None,:,:]).all(2)
        ok=matches.any(1)
        return centers[matches.long().argmax(1)],ok
    qr=torch.linalg.qr(torch.randn(x.shape[1],x.shape[1],generator=g))[0]
    maps={'ridge':lambda h:(h-a)@r+b,'procrustes':lambda h:(h-a)@(u@vh)+b,
          'within_class_ridge':lambda h:(h-a)@within+b,'shuffle':lambda h:(h-a)@sh+b,
          'random':lambda h:(h-a)@qr+b,'mean':lambda h:b.expand_as(h),
          'identity':lambda h:h,'factorized':lambda h:rec(dec(h))}
    _,_,vx=torch.linalg.svd(xc,full_matrices=False)
    _,_,vy=torch.linalg.svd(yc,full_matrices=False)
    for rank in (4,8,12,16,32):
        if rank<=min(x.shape[1],y.shape[1]):
            px,py=vx[:rank].T,vy[:rank].T
            up,_,vp=torch.linalg.svd((xc@px).T@(yc@py),full_matrices=False)
            maps[f'pca_{rank}']=lambda h,px=px,py=py,t=up@vp:(h-a)@px@t@py.T+b
    return maps,rec,dec,joint

def masks(x):
    return hex(sum(int(v)<<i for i,v in enumerate(x.tolist())))[2:]

@torch.no_grad()
def evaluate(models,cal,sets):
    x,s=cal
    hs=[m.run(x)[:,-1] for m in models]
    rows={}
    for kind,(x,s) in sets.items():
        g=torch.Generator().manual_seed(301104)
        n=len(s); p=PERMS[torch.randint(24,(n,),generator=g)]
        q0,q1,dist=p[:,0],p[:,1],p[:,2]
        idx=torch.arange(n)
        dif=s[:,None,:]!=s[None,:,:]
        eligible=dif[idx[:,None],idx[None,:],q0[:,None]] & dif[idx[:,None],idx[None,:],q1[:,None]]
        # deterministic random choice among eligible recipient histories
        recidx=(torch.rand(n,n,generator=g)*eligible).argmax(1)
        assert eligible[idx,recidx].all()
        op=8*dist+4+torch.randint(4,(n,),generator=g)
        ops=torch.cat((op[:,None],torch.randint(4,(n,8),generator=g)+8*dist[:,None]),1)
        hd=[m.run(x)[:,-1] for m in models]
        for i,j in [(k,k^1) for k in range(len(models))]:
            a,b=models[i],models[j]
            maps,enc,dec,joint=fit(hs[i],hs[j],cal[1],301105+i)
            h=hd[i]; native=hd[j]; factual=hd[j][recidx]
            pred0=lambda m,z:m.logits(z).argmax(-1)[idx,q0]
            jt,covered=joint(h)
            patches={k:f(h) for k,f in maps.items()}
            patches.update(oracle_factorized=enc(s),native=native,unpatched=factual,joint_centroid=jt)
            for depth in (1,4,9):
                suffix=ops[:,:depth]
                def score(m,z,labels):
                    before=pred0(m,z)==labels[idx,q0]
                    after=m.logits(m.run(suffix,z)[:,-1]).argmax(-1)[idx,q1]==labels[idx,q1]
                    return before & after
                competent=score(a,h,s)&score(b,native,s)&score(b,factual,s[recidx])
                arms={}
                for name,z in patches.items():
                    ok=score(b,z,s)
                    if name=='joint_centroid':ok=ok&covered
                    arms[name]={'correct':int(ok.sum()),'competent_correct':int((ok&competent).sum()),'mask':masks(ok)}
                rows[f'{kind}:{i}->{j}@{depth}']={'n':n,'competent':int(competent.sum()),'competent_mask':masks(competent),'joint_coverage':int(covered.sum()),'decode_joint':int((dec(h)==s).all(1).sum()),'arms':arms}
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int);p.add_argument('--seeds',type=int,default=8)
    p.add_argument('--width',type=int,default=64);p.add_argument('--steps',type=int,default=1000)
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    if a.seed is not None:
        train(a.seed,a.steps,a.width,a.out);return
    start=time.monotonic();cal,iid,ood=cases()
    models=[]
    seeds=list(range(230,230+a.seeds))
    for seed in seeds:
        m=Loop(a.width);m.load_state_dict(torch.load(a.out/f'model-{seed}.pt',weights_only=True));models.append(m.eval())
    rows=evaluate(models,cal,{'seen_state':iid,'heldout_state':ood})
    receipt={'schema':'plato-dyn-03-v0','torch':torch.__version__,'seeds':seeds,'width':a.width,'steps':a.steps,'device':'cpu','states':{'cal':192,'heldout':64},'case_sha256':hashlib.sha256(torch.cat([z[0] for z in (cal,iid,ood)]).numpy().tobytes()).hexdigest(),'eval_seconds':time.monotonic()-start,'rows':rows}
    (a.out/'receipt.json').write_text(json.dumps(receipt,separators=(',',':'))+'\n')
    print('eval',receipt['eval_seconds'])
if __name__=='__main__':main()
