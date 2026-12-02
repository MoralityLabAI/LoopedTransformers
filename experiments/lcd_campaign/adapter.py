"""Frozen tiny learned graph-reader retrofit. CPU toy; not Baby Goblin weights."""
import argparse,gzip,json,time
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
D=16

def batch(gen,n,depth):
    graph=torch.randint(D,(n,D),generator=gen); start=torch.randint(D,(n,),generator=gen); t=start
    for _ in range(depth): t=graph.gather(1,t[:,None])[:,0]
    return F.one_hot(graph,D).float(),F.one_hot(start,D).float(),t

class Reader(nn.Module):
    def __init__(self):
        super().__init__(); self.q=nn.Linear(D,12,bias=False); self.keys=nn.Parameter(torch.randn(D,12)*.25); self.out=nn.Linear(D,D)
    def forward(self,graph,state):
        a=(self.q(state)@self.keys.T).softmax(-1); return self.out(torch.bmm(a[:,None],graph)[:,0])

class Adapter(nn.Module):
    def __init__(self):
        super().__init__(); self.down=nn.Linear(D,4,bias=False); self.up=nn.Linear(4,D,bias=False); nn.init.zeros_(self.up.weight); self.log_temp=nn.Parameter(torch.zeros(()))
    def forward(self,logits): return logits+self.up(torch.tanh(self.down(logits)))
    def state(self,logits): return (self.forward(logits)*self.log_temp.exp().clamp(.25,8.)).softmax(-1)

def run():
    torch.set_num_threads(1); rows=[]; timings=[]
    for seed in range(4):
        torch.manual_seed(seed); gen=torch.Generator().manual_seed(seed+1000); train=torch.Generator().manual_seed(seed+2000); test=torch.Generator().manual_seed(seed+3000)
        base=Reader(); opt=torch.optim.AdamW(base.parameters(),lr=.025)
        for _ in range(100):
            g,s,t=batch(gen,128,1); loss=F.cross_entropy(base(g,s),t); opt.zero_grad(); loss.backward(); opt.step()
        for p in base.parameters():p.requires_grad_(False)
        frozen={k:v.clone() for k,v in base.state_dict().items()}; a=Adapter(); opt=torch.optim.AdamW(a.parameters(),lr=.01)
        for i in range(300):
            depth=1+i%4; g,s,t=batch(train,128,depth); p=s
            for j in range(depth):
                logits=base(g,p); p=a.state(logits)
            loss=F.cross_entropy(a(logits),t); opt.zero_grad(); loss.backward(); opt.step()
        assert all(torch.equal(v,frozen[k]) for k,v in base.state_dict().items())
        with torch.no_grad():
            for d in range(1,7):
                g,s,t=batch(test,512,d); p=s; q=s; first=base(g,s)
                for j in range(d):
                    l=base(g,p); p=l.softmax(-1); ll=base(g,q); q=a.state(ll)
                aa=a(ll); pred={'one_pass':first.argmax(-1),'frozen_loop':l.argmax(-1),'adapter_loop':aa.argmax(-1)}
                for i in range(len(t)):
                    rows.append(dict(seed=seed,depth=d,case=i,target=int(t[i]),arms={k:int(v[i]==t[i]) for k,v in pred.items()}))
        timings.append(dict(seed=seed,base_params=sum(p.numel() for p in base.parameters()),adapter_params=sum(p.numel() for p in a.parameters()),temperature=float(a.log_temp.exp().detach())))
    agg={str(d):{k:sum(r['arms'][k] for r in rows if r['depth']==d)/sum(r['depth']==d for r in rows) for k in rows[0]['arms']} for d in range(1,7)}
    return dict(seeds=4,n_cases=len(rows),depths=agg,training=dict(base_steps=100,adapter_steps=300,training_depths=[1,2,3,4]),models=timings),rows

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True); a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True); t=time.perf_counter(); result,rows=run(); result['elapsed_s']=time.perf_counter()-t
    (a.out/'adapter.json').write_text(json.dumps(result,indent=2)+'\n')
    with gzip.open(a.out/'adapter_cases.jsonl.gz','wt') as f:
        for r in rows:f.write(json.dumps(r)+'\n')
    print(json.dumps(result,indent=2))
