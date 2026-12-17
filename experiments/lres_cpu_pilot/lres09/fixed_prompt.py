"""LRES09 fixed-prompt tied attention transducer; no explicit transition at inference."""
import argparse,json,time,copy,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
N,D,T,M,K=16,24,4,16,7
FAMILIES=('pointer','stack')

def data(seed,counts=(4096,384,192,512)):
    rng=np.random.default_rng(seed); seen=set(); out=[]
    for count in counts:
        rows=[]
        for f in range(2):
            for i in range(count//2):
                while True:
                    # Random full cycle; avoids early return/start shortcut. At d16 all
                    # return to start, so evaluate d12/15 and path as primary endpoints.
                    # Use random non-cycle permutations for pointer as well, below.
                    if f==0:
                        e=rng.permutation(N)
                    else:
                        p=rng.permutation(N); e=np.empty(N,dtype=np.int64);e[p]=np.roll(p,-1)
                    o=rng.integers(0,4,N) if f else np.zeros(N,dtype=np.int64)
                    key=(f,*e.tolist(),*o.tolist())
                    if key not in seen:seen.add(key);break
                s=int(rng.integers(N)); z=int(rng.integers(K)) if f else 0
                aa=[s];zz=[z]
                for _ in range(M):
                    op=o[s]
                    # heap code: root=0; push bit b -> 2*z+1+b, pop -> (z-1)//2
                    if op in (1,2) and z<3:z=2*z+op
                    elif op==3 and z>0:z=(z-1)//2
                    s=int(e[s]);aa.append(s);zz.append(z)
                rows.append((e,o,aa,zz,f))
        rng.shuffle(rows);out.append(tuple(torch.tensor(np.array([r[j] for r in rows])) for j in range(5)))
    assert len(seen)==sum(counts)
    return out

def sub(x,i):return tuple(z[i] for z in x)
class Model(nn.Module):
    def __init__(self):
        super().__init__();self.addr=nn.Embedding(N,D);self.stack=nn.Embedding(K,D);self.op=nn.Embedding(4,D);self.fam=nn.Embedding(2,D)
        self.q=nn.Linear(D,D);self.k=nn.Linear(D,D);self.v=nn.Linear(2*D,D);self.proj=nn.Linear(D,D)
        self.n1=nn.LayerNorm(D);self.n2=nn.LayerNorm(D);self.n3=nn.LayerNorm(D)
        self.ff1=nn.Sequential(nn.Linear(2*D,2*D),nn.GELU(),nn.Linear(2*D,D))
        self.ff2=nn.Sequential(nn.Linear(3*D,3*D),nn.GELU(),nn.Linear(3*D,2*D))
        self.read_a=nn.Linear(D,N);self.read_z=nn.Linear(D,K)
    def prep(self,d):
        e,o,a,z,f=d;keys=self.k(self.addr.weight)[None].expand(len(e),-1,-1)
        values=self.v(torch.cat([self.addr(e),self.op(o)],-1));fam=self.fam(f)
        return keys,values,fam
    def init(self,d):return torch.stack([self.addr(d[2][:,0]),self.stack(d[3][:,0])],1)
    def logits(self,h):return torch.cat([self.read_a(h[:,0]),self.read_z(h[:,1])],-1)
    def core(self,h,p):
        k,v,fam=p; a,z=h.unbind(1)
        c=F.scaled_dot_product_attention(self.q(self.n1(a))[:,None,None],k[:,None],v[:,None]).squeeze(1).squeeze(1)
        c=self.proj(c)
        # two tied residual sub-blocks: cross-attention then joint FF memory update
        ga=a+self.ff1(torch.cat([self.n2(a),c],-1));g=torch.stack([ga,z],1)
        r=self.ff2(torch.cat([self.n3(ga),self.n3(z),c+fam],-1)).reshape(-1,2,D)
        return g,g+r
    def forward(self,d,depth):
        h=self.init(d);p=self.prep(d);out=[self.logits(h)]
        for _ in range(depth):_,h=self.core(h,p);out.append(self.logits(h))
        return torch.stack(out)
def train(seed,d,steps):
    torch.manual_seed(seed);m=Model();opt=torch.optim.AdamW(m.parameters(),lr=.004);rng=torch.Generator().manual_seed(seed+1);st=time.process_time()
    for j in range(steps):
        x=sub(d,torch.randint(len(d[0]),(64,),generator=rng));z=m(x,T);aa=x[2][:,:T+1].T;ss=x[3][:,:T+1].T
        loss=F.cross_entropy(z[...,:N].flatten(0,1),aa.flatten())+F.cross_entropy(z[...,N:].flatten(0,1),ss.flatten());opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);opt.step()
    return m.eval(),time.process_time()-st
@torch.no_grad()
def summary(z,d):
    dep=z.shape[0];a=z[...,:N].argmax(-1)==d[2][:,:dep].T;b=z[...,N:].argmax(-1)==d[3][:,:dep].T;ok=a & ((d[4]==0)[None]|b);res={}
    for f,name in enumerate(FAMILIES):
        k=d[4]==f;o=ok[:,k];res[name]={'depth':o.float().mean(1).tolist(),'addr':a[:,k].float().mean(1).tolist(),'stack':b[:,k].float().mean(1).tolist(),'late':float(o[T+1:].float().mean()) if dep>T+1 else None,'survival':float(o[T+1:].all(0).float().mean()) if dep>T+1 else None}
    return res
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=3100000);p.add_argument('--steps',type=int,default=1200);a=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);tr,ca,va,te=data(a.seed);m,t=train(a.seed+1,tr,a.steps);print(t,json.dumps(summary(m(va,M),va)),flush=True)
