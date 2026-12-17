"""LRES-07: frozen latent recurrent register model; calibration-only repair."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
H,T,MAX,OPS=24,8,16,8
REGIMES=('clean','lag','rotation','mixed','shifted_lag','unseen_erase')
FIT=REGIMES[:4]

def dataset(seed,counts=(4096,512,256,1024)):
    rng=np.random.default_rng(seed);seen=set();out=[]
    for n in counts:
        a=[];x=[]
        while len(a)<n:
            v=int(rng.integers(4));z=rng.integers(OPS,size=MAX);key=(v,*z.tolist())
            if key in seen:continue
            seen.add(key);a.append(v);x.append(z)
        a=np.array(a);x=np.array(x);y=[a.copy()]
        for j in range(MAX):
            op=x[:,j];u=a&1;b=(a>>1)&1
            nu=np.select([op==0,op==2,op==3,op==4],[1-u,b,0,1],default=u)
            nb=np.select([op==1,op==2,op==5,op==6],[1-b,u,0,1],default=b)
            a=nu+2*nb;y.append(a.copy())
        out.append(tuple(torch.tensor(z) for z in (y[0],x,np.stack(y,1))))
    assert len(seen)==sum(counts)
    return out

def sub(data,i):return tuple(x[i] for x in data)
class Model(nn.Module):
    def __init__(self):
        super().__init__();self.initial=nn.Embedding(4,H);self.emb=nn.Embedding(OPS,12)
        self.gru=nn.GRUCell(12,H);self.ff=nn.Sequential(nn.Linear(H,H),nn.Tanh(),nn.Linear(H,H));self.read=nn.Linear(H,4)
    def core(self,h,op):
        g=self.gru(self.emb(op),h);return g,g+.25*self.ff(g)
    def forward(self,a,ops):
        h=self.initial(a);hs=[h]
        for op in ops.T:
            _,h=self.core(h,op);hs.append(h)
        return torch.stack(hs)

def train(seed,data,steps):
    torch.manual_seed(seed);m=Model();opt=torch.optim.AdamW(m.parameters(),lr=.008);gen=torch.Generator().manual_seed(seed+1);st=time.process_time()
    for _ in range(steps):
        i=torch.randint(len(data[0]),(96,),generator=gen);a,x,y=sub(data,i);h=m(a,x[:,:T]);loss=F.cross_entropy(m.read(h).flatten(0,1),y[:,:T+1].T.flatten());opt.zero_grad();loss.backward();opt.step()
    return m.eval(),time.process_time()-st

@torch.no_grad()
def clean_metrics(m,data):
    h=m(data[0],data[1]);ok=m.read(h).argmax(-1)==data[2].T
    return {'d8':float(ok[T].float().mean()),'d16':float(ok[-1].float().mean()),'survival':float(ok[1:].all(0).float().mean())}

def fault_params(seed,n,regime,rot):
    gen=torch.Generator().manual_seed(seed);shape=(MAX-T,n,1);z=torch.zeros(shape)
    u=lambda:torch.rand(shape,generator=gen)
    if regime=='clean':return z,z,z,rot
    if regime=='lag':return .40+.40*u(),z,z,rot
    if regime=='rotation':return z,.35+.50*u(),z,rot
    if regime=='mixed':return .15+.35*u(),.15+.50*u(),z,rot
    if regime=='shifted_lag':return .75+.20*u(),z,z,rot
    if regime=='unseen_erase':return z,z,.50+.45*u(),rot
    raise ValueError(regime)

def observed(m,h,op,params,t):
    g,q=m.core(h,op)
    if t<=T:return g,q
    lag,r,er,rot=params;lag,r,er=[z[t-T-1] for z in (lag,r,er)]
    mask=(torch.arange(H)%3==0).float()
    def fault(x):
        x=(1-lag)*x+lag*h;x=(1-r)*x+r*(x@rot);return x*(1-er*mask)
    return fault(g),fault(q)

def dirs(h,g,q,pg,pq,kind='native',basis=None):
    if kind=='random':return torch.cat([(q-h)[...,None],basis.expand(len(h),-1,-1)],-1)
    if kind=='scalar':return (q-h)[...,None]
    return torch.stack([q-h,g-h,pg-h,pq-h,q-g,g-pg,q-pq,h],-1)

def ridge(x,y,lam=.01):
    x=x.double();y=y.double();eye=torch.eye(x.shape[-1],dtype=x.dtype)
    return torch.linalg.solve(x.T@x/len(x)+lam*eye,x.T@y/len(x)).float()

def features(m,h,g,q,repair):
    p=m.read(q).softmax(-1);r=m.read(repair).softmax(-1)
    return torch.cat([p,r,torch.stack([h.norm(dim=-1),q.norm(dim=-1),(q-h).norm(dim=-1),(q-g).norm(dim=-1),F.cosine_similarity(q,h),F.cosine_similarity(q,g),(repair-q).norm(dim=-1),p.max(-1).values,r.max(-1).values],-1)],-1)

@torch.no_grad()
def collect(m,data,params,a=None,kind='native',basis=None,gate=None,threshold=0.,receipt=False):
    init,ops,y=data;clean=m(init,ops) if receipt else None;h=m.initial(init);pg=pq=h;hist=[h];rows=[];accepted=[];gain=[];harm=[]
    st=time.process_time()
    for t in range(1,MAX+1):
        g,q=observed(m,h,ops[:,t-1],params,t);new=q
        if t>T and (a is not None or receipt):
            u=dirs(h,g,q,pg,pq,kind,basis)
            if a is not None:
                repair=h+u@a;f=features(m,h,g,q,repair)
                p=m.read(q).argmax(-1)==y[:,t];r=m.read(repair).argmax(-1)==y[:,t]
                target=r.float()-p.float();take=torch.ones_like(p) if gate is None else predict(gate,f)>threshold
                new=torch.where(take[:,None],repair,q);accepted.append(take);gain.append(take & ~p & r);harm.append(take & p & ~r)
                if receipt:rows.append((u,clean[t]-h,f,target,p,r))
            elif receipt:rows.append((u,clean[t]-h))
        pg,pq=g,q;h=new;hist.append(h)
    hs=torch.stack(hist);ok=m.read(hs).argmax(-1)==y.T;elapsed=time.process_time()-st
    frac=lambda x:float(torch.stack(x).float().mean()) if x else 0.
    return rows,dict(late=float(ok[T+1:].float().mean()),endpoint=float(ok[-1].float().mean()),survival=float(ok[T+1:].all(0).float().mean()),accept=frac(accepted),gain=frac(gain),harm=frac(harm),d8=float(ok[T].float().mean()),cpu_s=elapsed)

def fit_repair(rows,shuffle=False,seed=0):
    x=torch.cat([r[0] for r in rows]);y=torch.cat([r[1] for r in rows])
    if shuffle:y=y[torch.randperm(len(y),generator=torch.Generator().manual_seed(seed))]
    return ridge(x.flatten(0,1),y.flatten(),lam=.002).clamp(-3,3)

def gatefit(rows):
    x=torch.cat([r[2] for r in rows]);y=torch.cat([r[3] for r in rows]);mu=x.mean(0);sd=x.std(0).clamp_min(.01);x=(x-mu)/sd;x=torch.cat([x,torch.ones_like(x[:,:1])],1)
    return mu,sd,ridge(x,y,.05)

def predict(g,f):
    mu,sd,a=g;x=(f-mu)/sd;return torch.cat([x,torch.ones_like(x[:,:1])],1)@a

@torch.no_grad()
def alias_probe(m,data,params,a,gate):
    rows,_=collect(m,data,params,a,receipt=True);x=torch.cat([r[2] for r in rows]);y=torch.cat([r[3] for r in rows]);mu,sd,_=gate;x=(x-mu)/sd
    pos=x[y>0][:512];neg=x[y<0][:512]
    if not len(pos) or not len(neg):return {'n_help':int((y>0).sum()),'n_harm':int((y<0).sum()),'median_opposite_distance':None,'nearest_opposite_lt1':None}
    ds=torch.cdist(pos,neg);v=torch.cat([ds.min(0).values,ds.min(1).values])
    return {'n_help':int((y>0).sum()),'n_harm':int((y<0).sum()),'median_opposite_distance':float(v.median()),'nearest_opposite_lt1':float((v<1).float().mean())}

def run(roots,steps,out,start=0,seed_base=1700000):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    records=json.loads(out.read_text())['records'] if start else []
    for root in range(start,roots):
        seed=seed_base+root*10000;tr,ca,va,te=dataset(seed);m,ts=train(seed+1,tr,steps);qual=clean_metrics(m,va);test_qual=clean_metrics(m,te)
        print('qualified',root,qual,test_qual,flush=True)
        gen=torch.Generator().manual_seed(seed+2);rot=torch.linalg.qr(torch.randn(H,H,generator=gen)).Q;basis=torch.linalg.qr(torch.randn(H,7,generator=gen)).Q
        params=lambda data,s,offset:fault_params(seed+offset+REGIMES.index(s),len(data[0]),s,rot)
        def allrows(data,offset,a=None,k='native',b=None):return [r for s in FIT for r in collect(m,data,params(data,s,offset),a,k,b,receipt=True)[0]]
        st=time.process_time();arms={};coef={};valid={};gates={}
        baseline={s:collect(m,va,params(va,s,30))[1] for s in FIT}
        for name,k,b,shuf in [('native','native',None,False),('random','random',basis,False),('shuffled','native',None,True),('scalar','scalar',None,False)]:
            a=fit_repair(allrows(ca,10,k=k,b=b),shuf,seed+4);coef[name]=a.tolist();rows=allrows(ca,10,a,k,b);gate=gatefit(rows);gates[name]=gate
            grid=[-.2,-.1,-.05,0.,.025,.05,.1,.2,1e6];vals={}
            for th in grid:vals[th]={s:collect(m,va,params(va,s,30),a,k,b,gate,th)[1] for s in FIT}
            eligible=[th for th in grid if all(vals[th]['clean'][metric]>=baseline['clean'][metric]-.01 for metric in ('late','endpoint'))]
            th=max(eligible,key=lambda t:(sum(vals[t][s]['late']+vals[t][s]['endpoint'] for s in FIT[1:]),t))
            arms[name+'_always']=(a,k,b,None,0.);arms[name+'_gated']=(a,k,b,gate,th)
            valid[name]=dict(threshold=th,grid={str(t):v for t,v in vals.items()},baseline=baseline,gate=[v.tolist() for v in gate])
        grid={}
        for val in (0.,.5,.75,1.,1.25,1.5,2.,2.5,3.):grid[val]={s:collect(m,va,params(va,s,30),torch.tensor([val]),'scalar')[1] for s in FIT}
        eligible=[v for v in grid if all(grid[v]['clean'][k]>=baseline['clean'][k]-.01 for k in ('late','endpoint'))];fixed=max(eligible,key=lambda v:(sum(grid[v][s]['late']+grid[v][s]['endpoint'] for s in FIT[1:]),-abs(v-1)))
        arms['best_fixed']=(torch.tensor([fixed]),'scalar',None,None,0.);fc=time.process_time()-st
        test={};alias={}
        for s in REGIMES:
            p=params(te,s,70);test[s]={'damaged':collect(m,te,p)[1]}
            for name,(a,k,b,g,th) in arms.items():test[s][name]=collect(m,te,p,a,k,b,g,th)[1]
            alias[s]=alias_probe(m,te,p,torch.tensor(coef['native']),gates['native'])
        records.append(dict(root=root,seed=seed,train_cpu_s=ts,fit_cpu_s=fc,qualification=qual,test_qualification=test_qual,coeff=coef,validation=valid,fixed=fixed,fixed_grid=grid,test=test,alias=alias))
        payload=dict(protocol='lres07-v1',roots=len(records),steps=steps,torch=str(torch.__version__),records=records);tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n');tmp.replace(out)
        print('result',root,[(s,round(test[s]['damaged']['endpoint'],3),round(test[s]['native_gated']['endpoint'],3),round(test[s]['native_gated']['accept'],3)) for s in REGIMES],flush=True)
    return payload
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--roots',type=int,default=4);p.add_argument('--steps',type=int,default=400);p.add_argument('--start',type=int,default=0);p.add_argument('--seed-base',type=int,default=1700000);p.add_argument('--out',type=Path,default=Path('hidden_receipts.json'));a=p.parse_args();run(a.roots,a.steps,a.out,a.start,a.seed_base)
