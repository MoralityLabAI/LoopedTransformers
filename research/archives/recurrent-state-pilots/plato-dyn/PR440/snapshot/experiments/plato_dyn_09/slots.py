"""Slot-addressed certificate memory and variable-equivariant repair proposal.
Explicit variable slots are an architectural prior, not discovered latent structure.
"""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import benchmark as b
SEEDS=(920,921,922,923);W=12;STEPS=180
class Model(nn.Module):
    def __init__(self):
        super().__init__();self.mem=nn.Embedding(2,W);self.read=nn.Linear(W,1)
        self.clause=nn.Sequential(nn.Linear(W+2,W),nn.GELU(),nn.Linear(W,W))
        self.update=nn.Sequential(nn.Linear(2*W,W),nn.GELU(),nn.Linear(W,W))
        self.head=nn.Linear(W,1)
    def encode(self,p):return self.mem(p)
    def decode(self,h):return self.read(h).squeeze(-1)
    def resume(self,h,f):
        ix=f.abs()-1;sign=(f>0).float();rows=torch.arange(len(f))[:,None,None]
        for _ in range(2):
            z=h[rows,ix];c=self.clause(torch.cat((z,sign[...,None],(1-sign)[...,None]),-1)).mean(2)
            msg=torch.zeros_like(h);msg.scatter_add_(1,ix.flatten(1)[:,:,None].expand(-1,-1,W),c[:,:,None,:].expand(-1,-1,3,-1).reshape(len(f),-1,W))
            degree=torch.zeros_like(h[:,:,:1]);degree.scatter_add_(1,ix.flatten(1)[:,:,None],torch.ones_like(ix.flatten(1)[:,:,None],dtype=h.dtype));h=h+self.update(torch.cat((h,msg/degree.clamp_min(1)),-1))
        return self.head(h).squeeze(-1)

def trainset():
    r=np.random.default_rng(92001);p=[];f=[];y=[]
    for _ in range(512):
        _,a,c,_,pi,w=b.gen(20,int(r.choice([1,4,8,10])),84,int(r.choice([4,8])),r,True)
        p.append(b.carry(a,pi));f.append(c);y.append(w)
    return tuple(torch.tensor(np.stack(x)).long() for x in (p,f,y))
def train(data,seed,out):
    torch.manual_seed(seed);g=torch.Generator().manual_seed(seed+1000);m=Model();opt=torch.optim.AdamW(m.parameters(),lr=.006);p,f,y=data;tic=time.monotonic()
    for _ in range(STEPS):
        ix=torch.randint(len(p),(32,),generator=g);h=m.encode(p[ix]);pred=m.resume(h,f[ix]);loss=nn.functional.binary_cross_entropy_with_logits(pred,y[ix].float())+nn.functional.binary_cross_entropy_with_logits(m.decode(h),p[ix].float());opt.zero_grad();loss.backward();opt.step()
    path=out/f'model-{seed}.pt';torch.save(m.state_dict(),path);return {'seed':seed,'steps':STEPS,'loss':float(loss.detach()),'seconds':time.monotonic()-tic,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
def ridge(x,y):
    a,c=x.mean(0),y.mean(0);z=x-a;w=torch.linalg.solve(z.T@z+.01*torch.eye(x.shape[1]),z.T@(y-c));return lambda h:(h-a)@w+c
@torch.no_grad()
def eval_slots(out):
    models=[]
    for seed in SEEDS:
        m=Model();m.load_state_dict(torch.load(out/f'model-{seed}.pt',weights_only=True));models.append(m.eval())
    allrows=[];r=np.random.default_rng(92100);cal=torch.tensor(r.integers(0,2,(128,20))).long();hc=[m.encode(cal).flatten(0,1) for m in models]
    for n in (20,40):
        for d in (1,4,8,n//2):
            for rep in (n//5,2*n//5):
                seed=91000+n*100+d*10+rep+100000;r=np.random.default_rng(seed);cases=[b.gen(n,d,round(4.2*n),rep,r) for _ in range(16)]
                ps=torch.tensor(np.stack([c[1] for c in cases])).long();fs=torch.tensor(np.stack([c[2] for c in cases])).long();pis=np.stack([c[4] for c in cases]);inv=torch.tensor(np.argsort(pis,axis=1));aligned=ps.gather(1,inv);ri=torch.arange(len(ps))[:,None];maps=[]
                for k,(f,p,g,anchor,pi) in enumerate(cases):maps.append(b.align(f,g,n,seed*1000+k)[1])
                ia=torch.tensor(np.argsort(np.stack(maps),axis=1));fsource=torch.tensor(np.stack([b.rename(c[2],np.argsort(c[4])) for c in cases])).long()
                for i,a in enumerate(models):
                    j=i^1;c=models[j];T=ridge(hc[i],hc[j]);sh=ridge(hc[i],hc[j][torch.randperm(len(hc[j]),generator=torch.Generator().manual_seed(92200+i))]);h=a.encode(ps);z=T(h);native=c.encode(aligned);known=z[ri,inv];inferred=z[ri,ia];decoded=(c.decode(known)>=0).long();decoded_graph=(c.decode(inferred)>=0).long();
                    # Exact permutation equivariance checked using original namespace.
                    lhs=c.resume(native,fs);rhs=c.resume(c.encode(ps),fsource).gather(1,inv);err=float((lhs-rhs).abs().max());assert err<1e-4
                    starts={'known_parent':aligned,'decoded_transport':decoded,'decoded_inferred':decoded_graph,'native_proposal':(lhs>=0).long(),'known_latent_proposal':(c.resume(known,fs)>=0).long(),'inferred_latent_proposal':(c.resume(inferred,fs)>=0).long(),'shuffled_latent_proposal':(c.resume(sh(h)[ri,inv],fs)>=0).long()}
                    for k in range(len(ps)):
                        row={'n':n,'d':d,'replaced':rep,'root':k,'source':SEEDS[i],'target':SEEDS[j],'known_decode_bits':int((decoded[k]==aligned[k]).sum()),'inferred_decode_bits':int((decoded_graph[k]==aligned[k]).sum()),'equivariance_max_error':err,'arms':{}}
                        for name,xx in starts.items():
                            ok,calls,viol=b.walksat(fs[k].numpy(),xx[k].numpy().astype(np.int8),seed*1000+k);row['arms'][name]={'success':bool(ok),'calls':calls,'direct':viol==0}
                        allrows.append(row)
    (out/'slots.json').write_text(json.dumps({'schema':'plato-dyn-09-slots-v1','rows':allrows},separators=(',',':'))+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--eval',action='store_true');a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(exist_ok=True)
    if a.eval:eval_slots(a.out)
    else:
        data=trainset();recs=[train(data,s,a.out) for s in SEEDS];(a.out/'training.json').write_text(json.dumps(recs,indent=2)+'\n');print(recs)
