"""DYN-05D/E/F CPU screen, strict intermediate-topology holdout."""
import argparse,json,time,hashlib
from pathlib import Path
import torch
from torch import nn
CFG={'six':(6,64,'gru',False,False,600),'strict':(4,64,'gru',True,False,600),'final':(4,64,'gru',True,True,600),'attention':(4,48,'attention',True,False,250)}
def step(s,a,n):
 g,p=s[:,:n],s[:,n];u=(a//n).clamp_max(n-1);v=torch.where(a<n*n,a%n,g.gather(1,u[:,None])[:,0]);g=g.scatter(1,u[:,None],v[:,None]);p=torch.where((a>=n*n)&(a<n*n+n),a-n*n,p);p=torch.where(a==n*n+n,g.gather(1,p[:,None])[:,0],p);return torch.cat((g,p[:,None]),1)
def oracle(x,n,s=None):
 s=torch.zeros(len(x),n+1,dtype=torch.long) if s is None else s;out=[]
 for a in x.T:s=step(s,a,n);out.append(s)
 return torch.stack(out,1)
def history(s,n,g):
 order=torch.rand(len(s),n,generator=g).argsort(1);return torch.cat((n*order+s[:,:n].gather(1,order),s[:,n:]+n*n),1)
def batch(n,g,strict):
 s=torch.zeros(64,n+1,dtype=torch.long);out=[];order=torch.rand(64,n,generator=g).argsort(1);suffix=torch.randint(n*n+n+1,(64,6),generator=g);suffix=torch.where(torch.rand(64,6,generator=g)<.65,n*n+n,suffix);ops=torch.cat((n*order+torch.randint(n,(64,n),generator=g),n*n+torch.randint(n,(64,1),generator=g),suffix),1)
 for a in ops.T:
  if strict:
   u=(a//n).clamp_max(n-1);old=s[:,:n].gather(1,u[:,None])[:,0];bad=(a<n*n)&((s[:,:n].sum(1)-old+a%n)%n==1);a=torch.where(bad,n*u+(a%n+1)%n,a)
  s=step(s,a,n);out.append(a)
  if strict:assert (s[:,:n].sum(1)%n!=1).all()
 return torch.stack(out,1)
class Model(nn.Module):
 def __init__(self,n,w,arch):
  super().__init__();self.n=n;self.w=w;self.arch=arch;self.emb=nn.Embedding(n*n+n+1,w);self.head=nn.Linear(w,(n+1)*n)
  if arch=='gru':self.cell=nn.GRUCell(w,w)
  else:self.attn=nn.MultiheadAttention(w,2,batch_first=True);self.norm=nn.LayerNorm(w);self.ff=nn.Sequential(nn.Linear(w,w),nn.GELU(),nn.Linear(w,w));self.norm2=nn.LayerNorm(w)
 def step(self,h,a):
  e=self.emb(a)
  if self.arch=='gru':return self.cell(e,h)
  z=torch.stack((h,e),1);h=self.norm(h+self.attn(z[:,:1],z,z,need_weights=False)[0][:,0]);return self.norm2(h+self.ff(h))
 def run(self,x,h=None):
  h=torch.zeros(len(x),self.w) if h is None else h;out=[]
  for a in x.T:h=self.step(h,a);out.append(h)
  return torch.stack(out,1)
 def logits(self,h):return self.head(h).unflatten(-1,(self.n+1,self.n))
def train(kind,seed,out):
 n,w,arch,strict,final,steps=CFG[kind];torch.manual_seed(seed);g=torch.Generator().manual_seed(seed+10000);m=Model(n,w,arch);opt=torch.optim.AdamW(m.parameters(),lr=.003);t=time.monotonic();seen=set()
 for _ in range(steps):
  x=batch(n,g,strict);y=oracle(x,n);h=m.logits(m.run(x));seen.update((y[:,:,:n].sum(-1)%n).unique().tolist());assert not strict or 1 not in seen
  if final:loss=nn.functional.cross_entropy(h[:,-1,n],y[:,-1,n])
  else:loss=nn.functional.cross_entropy(h[:,:,:n].reshape(-1,n),y[:,:,:n].reshape(-1))+nn.functional.cross_entropy(h[:,:,n].reshape(-1,n),y[:,:,n].reshape(-1))
  opt.zero_grad();loss.backward();opt.step()
 torch.save(m.state_dict(),out/f'{kind}-{seed}.pt');rec={'seed':seed,'kind':kind,'steps':steps,'loss':float(loss.detach()),'seconds':time.monotonic()-t,'observed_residues':sorted(seen),'checked_states':steps*64*(n+7)};(out/f'{kind}-{seed}.json').write_text(json.dumps(rec));print(rec,flush=True)
def sample(n,hold,g,size):
 seen=set();rows=[]
 while len(rows)<size:
  for row in torch.randint(n,(size,n+1),generator=g).tolist():
   if (sum(row[:-1])%n==1)!=hold or tuple(row) in seen:continue
   seen.add(tuple(row));rows.append(row)
   if len(rows)==size:break
 return torch.tensor(rows)
def code(s):
 graph,p=s[:-1],s[-1];path=[]
 while p not in path:path.append(p);p=graph[p]
 return tuple(path),path.index(p)
def canon(s,n):
 path,b=code(s);graph=[0]*n
 for u,v in zip(path,path[1:]):graph[u]=v
 graph[path[-1]]=path[b];return graph+[path[0]]
def ridge(x,y):
 a,b=x.mean(0),y.mean(0);z=x-a;w=torch.linalg.solve(z.T@z+.1*torch.eye(x.shape[1]),z.T@(y-b));return lambda h:(h-a)@w+b
def feat(s,n,pair=False):
 z=nn.functional.one_hot(s,n).float();base=z.flatten(1)
 return torch.cat([base]+[(z[:,i,:,None]*z[:,j,None,:]).flatten(1) for i in range(n+1) for j in range(i+1,n+1)],1) if pair else base
@torch.no_grad()
def evaluate(kind,out):
 n,w,arch,strict,final,steps=CFG[kind];g=torch.Generator().manual_seed(56601+n);cal=sample(n,False,g,512);test=sample(n,True,g,min(512,n**n));xc=history(cal,n,g);xt=history(test,n,g);models=[];training=[]
 for seed in (510,511):
  m=Model(n,w,arch);m.load_state_dict(torch.load(out/f'{kind}-{seed}.pt',weights_only=True));models.append(m.eval());training.append(json.loads((out/f'{kind}-{seed}.json').read_text()))
 hc=[m.run(xc)[:,-1] for m in models];ht=[m.run(xt)[:,-1] for m in models];fol=n*n+n;rows={}
 for i,j in [(0,1),(1,0)]:
  a,b=models[i],models[j];ha,hb=ht[i],ht[j];r=ridge(hc[i],hc[j]);dec=ridge(hc[i],feat(cal,n));s=dec(ha).reshape(-1,n+1,n).argmax(-1);enc=ridge(feat(cal,n),hc[j]);enc2=ridge(feat(cal,n,True),hc[j]);ct=torch.tensor([canon(z,n) for z in s.tolist()]);ot=torch.tensor([canon(z,n) for z in test.tolist()]);replay=lambda z:b.run(torch.cat((n*torch.arange(n)+z[:,:n],n*n+z[:,n:]),1))[:,-1]
  patches={'native':hb,'ridge':r(ha),'shuffle':ridge(hc[i],hc[j][torch.randperm(len(cal),generator=g)])(ha),'factorized':enc(feat(s,n)),'pairwise':enc2(feat(s,n,True)),'full_replay':replay(s),'orbit_replay':replay(ct),'oracle_orbit':replay(ot)}
  for mut in (0,1):
   x=torch.full((len(test),8+mut),fol,dtype=torch.long)
   if mut:x[:,0]=test[:,n]*n+(test.gather(1,test[:,n:])[:,0]+1)%n
   y=oracle(x,n,test)[:,mut:,n];src=a.logits(a.run(x,ha))[:,mut:,n].argmax(-1);nat=b.logits(b.run(x,hb))[:,mut:,n].argmax(-1);comp=(src==y).all(1)&(nat==y).all(1);arms={}
   for k,z in patches.items():
    pred=b.logits(b.run(x,z))[:,mut:,n].argmax(-1);ok=(pred==y).all(1);arms[k]={'trace':int(ok.sum()),'competent_trace':int((ok&comp).sum()),'final':int((pred[:,-1]==y[:,-1]).sum()),'mask':''.join('1' if t else '0' for t in ok.tolist())}
   exact=int((oracle(x,n,ot)[:,mut:,n]==y).all(1).sum());rows[f'{i}->{j}:mut{mut}']={'n':len(test),'competent':int(comp.sum()),'decoded_state':int((s==test).all(1).sum()),'decoded_orbit':sum(code(x)==code(y) for x,y in zip(s.tolist(),test.tolist())),'exact_orbit_trace':exact,'arms':arms}
 rec={'kind':kind,'config':CFG[kind],'training':training,'cal_n':len(cal),'test_n':len(test),'case_sha256':hashlib.sha256(torch.cat((cal,test)).numpy().tobytes()).hexdigest(),'rows':rows};(out/f'{kind}-eval.json').write_text(json.dumps(rec,separators=(',',':')));print(kind,'eval',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('kind',choices=CFG);p.add_argument('--seed',type=int);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(exist_ok=True,parents=True)
 if a.seed is None:evaluate(a.kind,a.out)
 else:train(a.kind,a.seed,a.out)
