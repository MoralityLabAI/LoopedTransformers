import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
D,S,T,M,OPS=16,8,4,16,8

def dataset(seed,counts=(2048,384,192,512)):
    rng=np.random.default_rng(seed);seen=set();out=[]
    for n in counts:
        rows=[]
        for f in (0,1):
            for _ in range(n//2):
                while True:
                    s=int(rng.integers(S)); ops=rng.integers(OPS,size=M);key=(f,s,*ops[:T].tolist())
                    if key not in seen:seen.add(key);break
                y=[s]
                for op in ops:
                    # Two distinct families: affine permutations of Z8, and XOR translations of F2^3.
                    s=(int((1,1,3,3,5,5,7,7)[op])*s+int((1,3,1,5,3,7,2,6)[op]))%S if f==0 else s^int(op)
                    y.append(s)
                rows.append((y[0],ops+f*OPS,y,f))
        rng.shuffle(rows);out.append(tuple(torch.tensor(np.array([r[i] for r in rows])) for i in range(4)))
    assert len(seen)==sum(counts)
    return out

def sub(d,i):return tuple(x[i] for x in d)
class Block(nn.Module):
    def __init__(self):
        super().__init__();self.n=nn.LayerNorm(D);self.qkv=nn.Linear(D,3*D);self.proj=nn.Linear(D,D);self.n2=nn.LayerNorm(D);self.ff=nn.Sequential(nn.Linear(D,2*D),nn.GELU(),nn.Linear(2*D,D))
    def forward(self,x):
        b,l,_=x.shape;q,k,v=self.qkv(self.n(x)).reshape(b,l,3,2,D//2).permute(2,0,3,1,4).unbind(0)
        a=F.scaled_dot_product_attention(q,k,v);x=x+self.proj(a.transpose(1,2).reshape(b,l,D));return x+self.ff(self.n2(x))
class Model(nn.Module):
    def __init__(self):
        super().__init__();self.initial=nn.Embedding(S,2*D);self.op=nn.Embedding(2*OPS,D);self.pos=nn.Parameter(torch.randn(3,D)*.1);self.blocks=nn.ModuleList([Block(),Block()]);self.read=nn.Linear(2*D,S)
    def init(self,s):return self.initial(s).reshape(-1,2,D)
    def logits(self,h):return self.read(h.flatten(1))
    def core(self,h,op):
        x=torch.cat([h,self.op(op)[:,None]],1)+self.pos;g=self.blocks[0](x);q=self.blocks[1](g);return g[:,:2],q[:,:2]
    def forward(self,s,ops):
        h=self.init(s);ys=[self.logits(h)]
        for op in ops.T:_,h=self.core(h,op);ys.append(self.logits(h))
        return torch.stack(ys)
def train(seed,data,steps):
    torch.manual_seed(seed);m=Model();opt=torch.optim.AdamW(m.parameters(),lr=.004);gen=torch.Generator().manual_seed(seed+1);st=time.process_time()
    for j in range(steps):
        i=torch.randint(len(data[0]),(48,),generator=gen);s,x,y,_=sub(data,i);z=m(s,x[:,:T]);loss=F.cross_entropy(z.flatten(0,1),y[:,:T+1].T.flatten());opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    return m.eval(),time.process_time()-st
@torch.no_grad()
def anchors(m,train):
    z=m(train[0],train[1][:,:T])[1:].transpose(0,1);y=train[2][:,1:T+1];return torch.stack([z[y==k].mean(0) for k in range(S)])

def dictionary(h,g,q,pg,kind,basis):
    if kind=='native':return torch.stack([q-h,g-h,pg-h,h],-1)
    if kind=='random':return torch.cat([(q-h)[...,None],basis.reshape(1,2,D,3).expand(len(h),-1,-1,-1)],-1)
    if kind=='scalar':return (q-h)[...,None]
    raise ValueError(kind)
@torch.no_grad()
def forward(m,data,arm='plain',a=None,basis=None,collect=False,depth=M):
    s,ops,y,_=data;h=m.init(s);pg=h;zs=[m.logits(h)];rows=[]
    for t in range(1,depth+1):
        g,q=m.core(h,ops[:,t-1]);n=q
        if t>T:
            if arm=='stop':n=h
            elif arm!='plain' or collect:
                kind='native' if arm=='plain' else arm;u=dictionary(h,g,q,pg,kind,basis)
                if collect:
                    # logits are affine in memory, use readout weight only for displacements
                    x=torch.einsum('sd,bdr->bsr',m.read.weight,u.reshape(len(h),2*D,-1));rows.append((x,m.logits(h),y[:,t]))
                if a is not None:n=h+(u*a).sum(-1)
        pg,h=g,n;zs.append(m.logits(h))
    return torch.stack(zs),rows
@torch.no_grad()
def metrics(m,d,arm='plain',a=None,basis=None):
    st=time.process_time();z,_=forward(m,d,arm,a,basis);cpu=time.process_time()-st;y=d[2].T;ok=z.argmax(-1)==y;result={}
    for f in (0,1):
        o=ok[:,d[3]==f];result[str(f)]={'d4':float(o[T].float().mean()),'d8':float(o[8].float().mean()),'d16':float(o[-1].float().mean()),'late':float(o[T+1:].float().mean()),'survival':float(o[T+1:].all(0).float().mean()),'depth':[float(v.float().mean()) for v in o]}
    return {'families':result,'cpu_s':cpu}
def score(met):
    v=met['families']['0'];return (v['d16']+v['late']+v['survival'])/3
@torch.no_grad()
def fit(m,d,anchor,kind,basis,lam,shuffle=False,seed=0):
    _,rows=forward(m,d,kind,basis=basis,collect=True,depth=8);x=torch.cat([r[0] for r in rows]);base=torch.cat([r[1] for r in rows]);y=torch.cat([r[2] for r in rows]);
    if shuffle:y=y[torch.randperm(len(y),generator=torch.Generator().manual_seed(seed))]
    target=anchor[y]-base;# center around identity, preserving baseline when evidence weak
    x=x.flatten(0,1).double();target=target.flatten().double();identity=torch.zeros(x.shape[-1],dtype=x.dtype);identity[0]=1;g=x.T@x/len(x);b=x.T@target/len(x);return torch.linalg.solve(g+lam*torch.eye(len(identity),dtype=x.dtype),b+lam*identity).float().clamp(-3,3)
@torch.no_grad()
def predict(m,d,arm,a,basis):
    h=m.init(d[0]);pg=h
    for t in range(1,M+1):
        g,q=m.core(h,d[1][:,t-1]);n=q
        if t>T and arm!='plain':n=h if arm=='stop' else h+(dictionary(h,g,q,pg,arm,basis)*a).sum(-1)
        pg,h=g,n
    return m.logits(h).argmax(-1)
@torch.no_grad()
def timed(m,d,arm,a,basis,budget=.05):
    st=time.process_time();n=correct=i=0;bs=64
    while time.process_time()-st<budget:
        ids=(torch.arange(bs)+i*bs)%len(d[0]);b=sub(d,ids);p=predict(m,b,arm,a,basis);c=int((p==b[2][:,-1]).sum())
        if time.process_time()-st>budget:break
        n+=bs;correct+=c;i+=1
    return {'maps':n,'correct':correct,'budget':budget}
def run(roots,steps,out,base,start_root=0):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);records=json.loads(out.read_text())["records"] if start_root else []
    assert len(records)==start_root
    for root in range(start_root,roots):
        seed=base+root*10000;tr,ca,va,te=dataset(seed);m,ts=train(seed+1,tr,steps);anchor=anchors(m,tr);ca=sub(ca,ca[3]==0);gen=torch.Generator().manual_seed(seed+3);basis=torch.linalg.qr(torch.randn(2*D,3,generator=gen)).Q
        start=time.process_time();basev=metrics(m,va);arms={'plain':('plain',None,None),'stop':('stop',None,None)};grid={};co={}
        for kind,shuf in [('native',False),('random',False),('scalar',False),('native',True)]:
            key=kind+('_shuffled' if shuf else '');b=basis if kind=='random' else None;candidates=[(1e-3,fit(m,ca,anchor,kind,b,1e-3,shuf,seed+4)),(.03,fit(m,ca,anchor,kind,b,.03,shuf,seed+4)),(.3,fit(m,ca,anchor,kind,b,.3,shuf,seed+4)),(3.,fit(m,ca,anchor,kind,b,3.,shuf,seed+4))];ident=torch.zeros_like(candidates[0][1]);ident[0]=1;candidates.append((None,ident));v=[metrics(m,va,kind,a,b) for _,a in candidates];i=max(range(len(v)),key=lambda i:(score(v[i]),i==len(v)-1));arms[key]=(kind,candidates[i][1],b);co[key]=[{'lam':l,'a':a.tolist(),'validation':met} for (l,a),met in zip(candidates,v)];grid[key]=i
        fixed=[0.,.5,.75,1.,1.25,1.5,2.];fv=[metrics(m,va,'scalar',torch.tensor([a])) for a in fixed];i=max(range(len(fv)),key=lambda j:(score(fv[j]),-abs(fixed[j]-1)));arms['fixed']=('scalar',torch.tensor([fixed[i]]),None);fc=time.process_time()-start
        results={k:metrics(m,te,*v) for k,v in arms.items()};timings={k:timed(m,te,*arms[k]) for k in ('plain','native','random','fixed')};rec={'root':root,'seed':seed,'train_cpu_s':ts,'fit_cpu_s':fc,'baseline_validation':basev,'grid':grid,'candidates':co,'fixed_grid':fv,'fixed':fixed[i],'results':results,'timed':timings};records.append(rec);payload={'protocol':'lres08-v1','steps':steps,'roots':len(records),'records':records};tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n');tmp.replace(out)
        print(root, 'train',round(ts,2), 'val',[(f,round(v['d4'],3),round(v['d16'],3)) for f,v in basev['families'].items()], 'test',[(k,*[round(v['families'][str(f)]['d16'],3) for f in (0,1)]) for k,v in results.items()],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--roots',type=int,default=1);p.add_argument('--steps',type=int,default=300);p.add_argument('--base',type=int,default=2100000);p.add_argument('--out',type=Path,default=Path('transformer_receipts.json'));p.add_argument('--start-root',type=int,default=0);a=p.parse_args();run(a.roots,a.steps,a.out,a.base,a.start_root)
