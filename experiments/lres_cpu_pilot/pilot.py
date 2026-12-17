"""CPU LoopRes-inspired recurrent MLP pilot; not a transformer replication."""
import argparse, itertools, json, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
N,W,T=8,32,4
DEPTHS=(1,2,3,4,6,8,12,16)
ARMS=('plain','structural','content','full')
def groups(seed):
    g=torch.Generator().manual_seed(seed)
    affine=torch.tensor(sorted({tuple((a*i+b)%N for i in range(N)) for a in (1,3,5,7) for b in range(N)}))
    excluded=set(map(tuple,affine.tolist()))
    perm=torch.tensor([p for p in itertools.permutations(range(N)) if p not in excluded])
    perm=perm[torch.randperm(len(perm),generator=g)]; affine=affine[torch.randperm(len(affine),generator=g)]
    return [(perm[:2000],affine[:20]),(perm[2000:2400],affine[20:26]),(perm[2400:3200],affine[26:])]
def batch(seed,n,gs,lo=1,hi=4):
    g=torch.Generator().manual_seed(seed); family=torch.arange(n)%2
    p,a=gs; edges=torch.where(family[:,None]==0,p[torch.randint(len(p),(n,),generator=g)],a[torch.randint(len(a),(n,),generator=g)])
    start=torch.randint(N,(n,),generator=g); hops=torch.randint(lo,hi+1,(n,),generator=g); cur=start.clone()
    for i in range(hi): cur=torch.where(hops>i,edges.gather(1,cur[:,None]).squeeze(1),cur)
    mat=F.one_hot(edges,N).float(); x=torch.cat([mat.flatten(1),F.one_hot(start,N).float(),hops[:,None].float()/4],1)
    return x,mat,cur,family
class Core(nn.Module):
    def __init__(self,arm):
        super().__init__(); self.arm=arm
        self.enc=nn.Linear(N*N+N+1,W); self.f=nn.Sequential(nn.Linear(2*W+N,W),nn.Tanh(),nn.Linear(W,W)); self.out=nn.Linear(W,N)
        self.keys=nn.Parameter(torch.tensor([[2.,-2.,-2.]]*T)); self.query=nn.Parameter(torch.zeros(W))
    def forward(self,x,mat,depth,alpha=None):
        p=self.enc(x); h=prev=p; states=[]
        for t in range(depth):
            mixed=h
            if self.arm!='plain':
                sources=torch.stack([h,prev,p],1)
                scores=self.keys[min(t,T-1)] if self.arm in ('structural','full') else h.new_tensor([2.,-2.,-2.])
                if self.arm in ('content','full'): scores=scores+(F.normalize(sources,dim=-1)*self.query).sum(-1)
                mixed=(scores.softmax(-1).unsqueeze(-1)*sources).sum(1)
            proposal=torch.bmm(F.softmax(self.out(mixed),-1).unsqueeze(1),mat).squeeze(1)
            candidate=mixed+self.f(torch.cat([mixed,p,proposal],-1))
            if alpha is not None and t>=T: candidate=h+alpha*(candidate-h)
            prev,h=h,candidate; states.append(h)
        return self.out(h),states
@torch.no_grad()
def fit_alpha(model,data):
    x,m,_,_=data; _,s=model(x,m,8); target=model.out(s[3]); before=torch.stack([model.out(h) for h in s[3:7]])
    delta=torch.stack([model.out(h) for h in s[4:8]])-before; den=delta.square().sum(); ridge=.01*den+1e-8
    return float(((((target-before)*delta).sum()+.5*ridge)/(den+ridge)).clamp(0,1))
@torch.no_grad()
def evaluate(model,data,alpha=None):
    x,m,y,family=data; result={}
    for d in DEPTHS:
        logits,s=model(x,m,d,alpha); ok=logits.argmax(-1)==y
        result[str(d)]=dict(acc=float(ok.float().mean()),pointer=float(ok[family==0].float().mean()),affine=float(ok[family==1].float().mean()),similarity=float(F.cosine_similarity(s[-1],s[-2]).mean()) if d>1 else None,norm=float(s[-1].norm(dim=-1).mean()))
    return result
def run(seeds,steps,deep=False):
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True); records=[]
    for seed in range(seeds):
        base=1000000*(seed+1); tr,ca,te=groups(base)
        train=batch(base+1,8192,tr); cal=batch(base+2,1024,ca); test=batch(base+3,2048,te); ood=batch(base+4,2048,te,5,8)
        ids=torch.randint(len(train[0]),(steps,64),generator=torch.Generator().manual_seed(base+5))
        for arm in ARMS:
            torch.manual_seed(base+6); model=Core(arm); opt=torch.optim.AdamW(model.parameters(),lr=.003); start=time.process_time()
            for ix in ids:
                if deep:
                    x,m=train[0][ix],train[1][ix]
                    _,states=model(x,m,T); h=x[:,64:72].argmax(1); hops=(x[:,-1]*4).long(); edges=m.argmax(-1)
                    losses=[F.cross_entropy(model.out(model.enc(x)),h)]
                    for t,state in enumerate(states):
                        h=torch.where(hops>t,edges.gather(1,h[:,None]).squeeze(1),h)
                        losses.append(F.cross_entropy(model.out(state),h))
                    loss=torch.stack(losses).mean()
                else:
                    z,_=model(train[0][ix],train[1][ix],T); loss=F.cross_entropy(z,train[2][ix])
                opt.zero_grad(); loss.backward(); opt.step()
            r=dict(seed=seed,arm=arm,train_cpu_s=time.process_time()-start,test=evaluate(model,test),ood=evaluate(model,ood))
            if arm=='plain':
                alpha=fit_alpha(model,cal); r['alpha']=alpha
                r['repair']={name:dict(test=evaluate(model,test,a),ood=evaluate(model,ood,a)) for name,a in [('stop4',0.),('damp025',.25),('damp05',.5),('ridge',alpha)]}
            records.append(r)
        print('completed seed',seed,flush=True)
    return dict(protocol='lres-proxy-v1-deep-supervision' if deep else 'lres-proxy-v1',torch_version=torch.__version__,steps=steps,seeds=seeds,records=records)
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--seeds',type=int,default=8); ap.add_argument('--steps',type=int,default=200); ap.add_argument('--out',type=Path,default=Path('lres_receipts.json')); ap.add_argument('--deep',action='store_true'); args=ap.parse_args()
    args.out.write_text(json.dumps(run(args.seeds,args.steps,args.deep),indent=2,allow_nan=False)+'\n')
