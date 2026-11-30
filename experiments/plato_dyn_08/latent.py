"""DYN-08F exploratory recurrent certificate transport, no pretrained models."""
import argparse, json, time, hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
import search as s

W=64; SEEDS=(820,821); STEPS=240

def arrays(roots):
    return tuple(torch.from_numpy(np.stack(z)).long() for z in zip(*[(p,f,y) for _,p,children in roots for f,y in children]))

class Model(nn.Module):
    def __init__(self):
        super().__init__();self.emb=nn.Embedding(2*s.N,W);self.enc=nn.GRU(W,W,batch_first=True);self.clause=nn.Sequential(nn.Linear(3*W,W),nn.GELU(),nn.Linear(W,W));self.loop=nn.GRUCell(W,W);self.head=nn.Linear(W,s.N);self.probe=nn.Linear(W,s.N)
    def encode(self,p):
        return self.enc(self.emb(2*torch.arange(s.N)+p))[1][0]
    def resume(self,h,f):
        z=2*(f.abs()-1)+(f>0).long();e=self.clause(self.emb(z).flatten(-2)).mean(1)
        hs=[]
        for _ in range(4):h=self.loop(e,h);hs.append(self.head(h))
        return torch.stack(hs,1)

def train(data,seed):
    torch.manual_seed(seed);g=torch.Generator().manual_seed(seed+1000);m=Model();opt=torch.optim.AdamW(m.parameters(),lr=.003);p,f,y=data;start=time.monotonic()
    for _ in range(STEPS):
        ix=torch.randint(len(p),(64,),generator=g);h=m.encode(p[ix]);pred=m.resume(h,f[ix]);loss=nn.functional.binary_cross_entropy_with_logits(pred,y[ix,None,:].float().expand_as(pred))+.5*nn.functional.binary_cross_entropy_with_logits(m.probe(h),p[ix].float())
        opt.zero_grad();loss.backward();opt.step()
    return m.eval(),{'seed':seed,'steps':STEPS,'loss':float(loss.detach()),'seconds':time.monotonic()-start}

def ridge(x,y):
    a,b=x.mean(0),y.mean(0);z=x-a;w=torch.linalg.solve(z.T@z+.1*torch.eye(x.shape[1]),z.T@(y-b));return lambda h:(h-a)@w+b

@torch.no_grad()
def evaluate(models,cal,roots):
    p,f,y=arrays(roots);pc,fc,yc=cal;hc=[m.encode(pc) for m in models];ht=[m.encode(p) for m in models];rows={}
    for i,a in enumerate(models):
        j=i^1;b=models[j];x,z=hc[i],hc[j];ma,mb=x.mean(0),z.mean(0);u,_,vh=torch.linalg.svd((x-ma).T@(z-mb),full_matrices=False);g=torch.Generator().manual_seed(82010+i);perm=torch.randperm(len(z),generator=g)
        dec=ridge(x,pc.float());dp=(dec(ht[i])>=.5).long();r=ridge(x,z);sh=ridge(x,z[perm]);h=ht[i];native=ht[j]
        hs={'native':native,'ridge':r(h),'orthogonal':(h-ma)@(u@vh)+mb,'semantic_replay':b.encode(dp),'shuffled':sh(h),'unpatched':native.roll(s.CHILDREN,0),'self':native.clone()}
        starts={k:(b.resume(v,f)[:,-1]>=0).long().numpy().astype(np.int8) for k,v in hs.items()};starts['parent']=p.numpy().astype(np.int8);starts['decoded_parent']=dp.numpy().astype(np.int8)
        rec={'decoded_exact':int((dp==p).all(1).sum()),'decoded_bits':int((dp==p).sum()),'n':len(p),'arms':{}}
        for name,initial in starts.items():
            rs=[];tic=time.process_time()
            for k,(formula,x0) in enumerate(zip(f.numpy(),initial)):
                seed=900000+k;ok,calls,hist,w=s.walksat(formula,x0,seed,64)
                if ok:assert s.reference(formula,w)
                rs.append({'direct':hist[0]==0,'correct':ok,'calls':calls,'initial_violations':hist[0]})
            rec['arms'][name]={'rows':rs,'search_cpu_s':time.process_time()-tic}
        assert rec['arms']['self']['rows']==rec['arms']['native']['rows'];rows[f'{SEEDS[i]}->{SEEDS[j]}']=rec
    return rows

def main(out):
    torch.set_num_threads(1);start=time.monotonic();roots={k:s.dataset(k) for k in ('train','cal','val','test')};keys=set()
    for split,rr in roots.items():
        for base,p,ch in rr:
            for f in [base]+[f for f,y in ch]:
                q=s.canonical(f);assert q not in keys;keys.add(q)
    trainset=arrays(roots['train']);cal=arrays(roots['cal']);ms=[];training=[]
    for seed in SEEDS:
        m,t=train(trainset,seed);path=out/f'model-{seed}.pt';torch.save(m.state_dict(),path);t['weight_sha256']=hashlib.sha256(path.read_bytes()).hexdigest();ms.append(m);training.append(t);print(t,flush=True)
    result={'schema':'plato-dyn-08-latent-v1','torch':torch.__version__,'seeds':SEEDS,'steps':STEPS,'training':training,'split_digests':{k:s.digest(v) for k,v in roots.items()},'unique_formulas':len(keys),'val':evaluate(ms,cal,roots['val']),'test':evaluate(ms,cal,roots['test']),'wall_seconds':time.monotonic()-start}
    (out/'latent.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
    for split in ('val','test'):
        rr=list(result[split].values());print(split,'decoded',sum(z['decoded_exact'] for z in rr),'n',sum(z['n'] for z in rr))
        for arm in rr[0]['arms']:
            z=[r for a in rr for r in a['arms'][arm]['rows']];print(arm,len(z),sum(t['direct'] for t in z),sum(t['correct'] for t in z),sum(t['calls'] for t in z),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);main(a.out)
