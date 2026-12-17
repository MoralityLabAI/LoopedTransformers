"""Causal mini-transformer with shared recurrent block and loop-specific lookup gates."""
import argparse,hashlib,json,time
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(1)
SEEDS=(4701,4702,4703)
ARMS=('small','dense','hash','shared_gate','shuffled','collision')
def addresses(x,rows):
    keys=x[:,1:5];out=[]
    for n in (2,3,4):
        h=torch.zeros(len(x),dtype=torch.long,device=x.device)
        for j in range(n):h=(h*131+keys[:,-n+j]+1)%2147483647
        out.append(h%rows)
    return torch.stack(out,-1)
class Model(nn.Module):
    def __init__(self,w,arm,rows=256):
        super().__init__();self.rows=rows;self.emb=nn.Embedding(43,w);self.pos=nn.Parameter(torch.zeros(7,w));self.attn=nn.MultiheadAttention(w,4,batch_first=True);self.n1=nn.LayerNorm(w);self.n2=nn.LayerNorm(w);self.ff=nn.Sequential(nn.Linear(w,2*w),nn.GELU(),nn.Linear(2*w,w));self.out=nn.Linear(w,8)
        if arm not in ('small','dense'):
            self.tables=nn.ModuleList([nn.Embedding(rows,16) for _ in range(3)]);self.mem=nn.Linear(48,w);self.gates=nn.ModuleList([nn.Linear(w,1) for _ in range(1 if arm=='shared_gate' else 3)])
    def forward(self,x,perm=None,disable=()):
        h=self.emb(x)+self.pos;m=None;gs=[]
        if hasattr(self,'tables'):
            a=addresses(x,self.rows);a=a if perm is None else a[perm];m=self.mem(torch.cat([t(a[:,i]) for i,t in enumerate(self.tables)],-1))
        mask=torch.ones(7,7,dtype=torch.bool,device=x.device).triu(1)
        for r in range(3):
            h=self.n1(h+self.attn(h,h,h,attn_mask=mask,need_weights=False)[0]);h=self.n2(h+self.ff(h))
            if m is not None:
                g=torch.sigmoid(self.gates[0 if len(self.gates)==1 else r](h[:,-1]));gs.append(g.mean().detach())
                if r not in disable:h=torch.cat([h[:,:-1],(h[:,-1]+g*m)[:,None]],1)
        return self.out(h[:,-1]),gs
def count(m):return sum(p.numel() for p in m.parameters())
def trial(seed,steps):
    g=torch.Generator().manual_seed(seed);ids=torch.randperm(32**4,generator=g)[:256];keys=torch.stack([(ids//32**j)%32 for j in range(4)],-1);labels=torch.randint(8,(256,),generator=g)
    def sample(n,train):
        idx=torch.randint(256,(n,),generator=g);dom=torch.randint(2,(n,),generator=g);shift=(torch.randint(4,(n,),generator=g)*2+(idx%2)+(0 if train else 1))%8
        x=torch.cat([dom[:,None]+32,keys[idx],shift[:,None]+35,torch.full((n,1),34)],-1);return x,(labels[idx]+dom*shift)%8
    batches=[sample(64,True) for _ in range(steps)];test=sample(1024,False);target=count(Model(32,'hash'));width=min(range(32,129,4),key=lambda w:abs(count(Model(w,'dense'))-target));rows=[]
    for arm in ARMS:
        torch.manual_seed(seed);m=Model(width if arm=='dense' else 32,arm,32 if arm=='collision' else 256);opt=torch.optim.AdamW(m.parameters(),lr=.003);t=time.perf_counter()
        for x,y in batches:
            opt.zero_grad();pred,_=m(x,torch.roll(torch.arange(len(x)),1) if arm=='shuffled' else None);F.cross_entropy(pred,y).backward();opt.step()
        elapsed=time.perf_counter()-t;x,y=test
        with torch.no_grad():
            pred,gs=m(x,torch.roll(torch.arange(len(x)),1) if arm=='shuffled' else None);acc=lambda p:(p.argmax(-1)==y).float().mean().item();abl={str(r):acc(m(x,disable=(r,))[0]) for r in range(3)} if arm=='hash' else {}
            if arm=='hash':abl['all']=acc(m(x,disable=(0,1,2))[0]);abl['permuted']=acc(m(x,torch.roll(torch.arange(len(x)),1))[0])
            domacc=[(pred[x[:,0]==i].argmax(-1)==y[x[:,0]==i]).float().mean().item() for i in (32,33)]
            rows.append(dict(seed=seed,arm=arm,params=count(m),seconds=elapsed,accuracy=acc(pred),recall=domacc[0],composition=domacc[1],nll=F.cross_entropy(pred,y).item(),gates=[float(z) for z in gs],ablation=abl))
    return rows
def main():
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=160);p.add_argument('--out',type=Path,default=Path('engram03_results.json'));a=p.parse_args();rows=[r for s in SEEDS for r in trial(s,a.steps)]
    summary={arm:{k:sum(r[k] for r in rows if r['arm']==arm)/len(SEEDS) for k in ('accuracy','recall','composition','seconds','params')} for arm in ARMS}
    a.out.write_text(json.dumps(dict(scope='synthetic next-token classification, held-out key-shift pairs with all shift tokens seen globally; equal steps, not FLOP matched',steps=a.steps,torch=torch.__version__,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),rows=rows,summary=summary),indent=2)+'\n');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
