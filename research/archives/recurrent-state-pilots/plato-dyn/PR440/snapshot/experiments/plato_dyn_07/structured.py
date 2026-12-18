"""Six-node slot-addressed recurrent attention positive control, not an unstructured-cell replication."""
import argparse,json,sys,time,hashlib
from pathlib import Path
import torch
from torch import nn
from selective import cases,mask
N=6;D=16;SEEDS=tuple(range(710,718));STEPS=300
class Model(nn.Module):
    def __init__(self):
        super().__init__();self.values=nn.Embedding(N,D);self.keys=nn.Parameter(torch.randn(N,D));self.query=nn.Linear(D,D,bias=False);self.head=nn.Linear(D,N)
    def run(self,x,h=None):
        # Slots 0..5 store outgoing values; slot 6 is the pointer.
        h=self.values.weight[0].expand(len(x),N+1,D) if h is None else h
        out=[]
        for a in x.T:
            write=a<N*N;start=(a>=N*N)&(a<N*N+N);follow=a==N*N+N
            u=(a//N).clamp_max(N-1);v=a%N
            g,p=h[:,:N],h[:,N]
            upd=(torch.arange(N)[None,:]==u[:,None])&write[:,None]
            g=torch.where(upd[:,:,None],self.values(v)[:,None,:],g)
            logits=self.query(p)@self.keys.T/(D**.5)
            retrieved=(logits.softmax(-1)[:,None,:]@g)[:,0]
            p=torch.where(start[:,None],self.values(v),torch.where(follow[:,None],retrieved,p))
            h=torch.cat((g,p[:,None,:]),1);out.append(h)
        return torch.stack(out,1)
    def logits(self,h):return self.head(h)

def train(r,seed,out):
    torch.manual_seed(seed);g=torch.Generator().manual_seed(seed+17000);m=Model();opt=torch.optim.AdamW(m.parameters(),lr=.006);tic=time.monotonic();seen=set()
    for _ in range(STEPS):
        x=r.batch(g);y=r.oracle(x);seen.update((y[:,:,:N].sum(-1)%N).unique().tolist());assert r.HOLD not in seen
        h=m.logits(m.run(x));loss=nn.functional.cross_entropy(h.reshape(-1,N),y.reshape(-1));opt.zero_grad();loss.backward();opt.step()
    f=out/f'model-{seed}.pt';torch.save(m.state_dict(),f);(out/f'train-{seed}.json').write_text(json.dumps({'seed':seed,'steps':STEPS,'residues':sorted(seen),'state_checks':STEPS*64*13,'loss':float(loss.detach()),'seconds':time.monotonic()-tic,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()}));print(seed,float(loss.detach()),flush=True)

@torch.no_grad()
def evaluate(r,ge,out):
    (xc,sc),(xv0,sv0),(xt0,st0)=r.split_cases();_,sg=ge.fresh_cases(st0);old=set(map(tuple,torch.cat((sc,sv0,st0,sg))[:,:N].tolist()));xv,sv=cases(r,old,512,71111);xt,st=cases(r,old,768,71112)
    models=[];hc=[];training=[]
    for seed in SEEDS:
        m=Model();m.load_state_dict(torch.load(out/f'model-{seed}.pt',weights_only=True));m.eval();models.append(m);hc.append(m.run(xc)[:,-1].flatten(1));training.append(json.loads((out/f'train-{seed}.json').read_text()))
    def replay(m,seq):
        h=torch.zeros(len(seq),N+1,D)
        for length in sorted(set(map(len,seq))):
            ix=[i for i,s in enumerate(seq) if len(s)==length];h[ix]=m.run(torch.tensor([seq[i] for i in ix]))[:,-1]
        return h
    xvword=torch.full((len(sv),8),r.FOL,dtype=torch.long);vtarget=r.oracle(xvword,sv)[:,:,N];word=torch.full((len(st),8),r.FOL,dtype=torch.long);target=r.oracle(word,st)[:,:,N];rows={};val={}
    for i,a in enumerate(models):
        j=i^1;b=models[j];val[str(SEEDS[i])]=int((a.logits(a.run(xvword,a.run(xv)[:,-1]))[:,:,N].argmax(-1)==vtarget).all(1).sum());ha=a.run(xt)[:,-1].flatten(1);native=b.run(xt)[:,-1];dec=r.ridge(hc[i],r.feat(sc));ds=dec(ha).reshape(-1,N+1,N).argmax(-1);seq=r.sequences(ds);ridge=r.ridge(hc[i],hc[j]);patch={'native':native,'ridge':ridge(ha).reshape(-1,N+1,D),'sparse':replay(b,seq['sparse_path']),'padded_repeat':replay(b,seq['padded_repeat']),'padded_offorbit':replay(b,seq['padded_offorbit']),'full':replay(b,seq['full_sorted'])};arms={}
        for k,h in patch.items():
            ok=(b.logits(b.run(word,h))[:,:,N].argmax(-1)==target).all(1);arms[k]={'correct':int(ok.sum()),'mask':mask(ok)}
        rows[f'{SEEDS[i]}->{SEEDS[j]}']={'n':len(st),'decoded':int((ds==st).all(1).sum()),'arms':arms}
    rec={'architecture':'slot-addressed learned attention; explicit WRITE and START gates; no oracle during FOLLOW','training':training,'validation_n':len(sv),'validation_correct':val,'gate':all(x/len(sv)>=.9 for x in val.values()),'rows':rows};(out/'receipt.json').write_text(json.dumps(rec,separators=(',',':'))+'\n');print(val,rec['gate'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS);a=p.parse_args();sys.path.insert(0,str(a.source.resolve()));import run as r;import gate_eval as ge;torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    if a.seed is None:evaluate(r,ge,a.out)
    else:train(r,a.seed,a.out)
