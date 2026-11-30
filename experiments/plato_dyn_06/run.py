"""Fresh six-node topology-disjoint sparse replay confirmation."""
import argparse, hashlib, json, time
from pathlib import Path
import torch
from torch import nn
N=6;W=64;HOLD=2;FOL=42;SEEDS=tuple(range(610,618));SNAPS=(600,1500)

def step(s,a):
    g,p=s[:,:N],s[:,N];u=(a//N).clamp_max(N-1)
    v=torch.where(a<N*N,a%N,g.gather(1,u[:,None])[:,0]);g=g.scatter(1,u[:,None],v[:,None])
    p=torch.where((a>=N*N)&(a<FOL),a-N*N,p);p=torch.where(a==FOL,g.gather(1,p[:,None])[:,0],p)
    return torch.cat((g,p[:,None]),1)
def oracle(x,s=None):
    s=torch.zeros(len(x),N+1,dtype=torch.long) if s is None else s;out=[]
    for a in x.T:s=step(s,a);out.append(s)
    return torch.stack(out,1)
class Model(nn.Module):
    def __init__(self):
        super().__init__();self.emb=nn.Embedding(FOL+1,W);self.cell=nn.GRUCell(W,W);self.head=nn.Linear(W,(N+1)*N)
    def run(self,x,h=None):
        h=torch.zeros(len(x),W) if h is None else h;out=[]
        for a in x.T:h=self.cell(self.emb(a),h);out.append(h)
        return torch.stack(out,1)
    def logits(self,h):return self.head(h).unflatten(-1,(N+1,N))
def batch(g):
    s=torch.zeros(64,N+1,dtype=torch.long);order=torch.rand(64,N,generator=g).argsort(1)
    suffix=torch.randint(FOL+1,(64,6),generator=g);suffix=torch.where(torch.rand(64,6,generator=g)<.65,FOL,suffix)
    ops=torch.cat((N*order+torch.randint(N,(64,N),generator=g),N*N+torch.randint(N,(64,1),generator=g),suffix),1);out=[]
    for a in ops.T:
        u=(a//N).clamp_max(N-1);old=s[:,:N].gather(1,u[:,None])[:,0]
        bad=(a<N*N)&((s[:,:N].sum(1)-old+a%N)%N==HOLD);a=torch.where(bad,N*u+(a%N+1)%N,a)
        s=step(s,a);assert (s[:,:N].sum(1)%N!=HOLD).all();out.append(a)
    return torch.stack(out,1)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def train(seed,out):
    torch.manual_seed(seed);g=torch.Generator().manual_seed(seed+16000);m=Model();opt=torch.optim.AdamW(m.parameters(),lr=.003);start=time.monotonic();seen=set()
    for k in range(1,max(SNAPS)+1):
        x=batch(g);y=oracle(x);seen.update((y[:,:,:N].sum(-1)%N).unique().tolist());assert HOLD not in seen
        h=m.logits(m.run(x));loss=nn.functional.cross_entropy(h[:,:,:N].reshape(-1,N),y[:,:,:N].reshape(-1))+nn.functional.cross_entropy(h[:,:,N].reshape(-1,N),y[:,:,N].reshape(-1))
        opt.zero_grad();loss.backward();opt.step()
        if k in SNAPS:
            p=out/f'model-{seed}-{k}.pt';torch.save(m.state_dict(),p)
            rec={'seed':seed,'updates':k,'training_states':k*64*13,'residues':sorted(seen),'loss':float(loss.detach()),'seconds':time.monotonic()-start,'sha256':digest(p)}
            (out/f'train-{seed}-{k}.json').write_text(json.dumps(rec));print(rec,flush=True)
def split_cases():
    g=torch.Generator().manual_seed(6112601);seen=set()
    def sample(n,hold):
        rows=[]
        while len(rows)<n:
            for z in torch.randint(N,(n,N+1),generator=g).tolist():
                key=tuple(z[:N])
                if key in seen or (sum(key)%N==HOLD)!=hold:continue
                seen.add(key);rows.append(z)
                if len(rows)==n:break
        s=torch.tensor(rows);order=torch.rand(len(s),N,generator=g).argsort(1)
        return torch.cat((N*order+s[:,:N].gather(1,order),N*N+s[:,N:]),1),s
    return sample(2048,False),sample(512,False),sample(768,True)
def code(s):
    g,p=s[:-1],s[-1];path=[]
    while p not in path:path.append(p);p=g[p]
    return path,path.index(p)
def ridge(x,y):
    a,b=x.mean(0),y.mean(0);z=x-a;w=torch.linalg.solve(z.T@z+.1*torch.eye(x.shape[1]),z.T@(y-b));return lambda h:(h-a)@w+b
def feat(s):return nn.functional.one_hot(s,N).float().flatten(1)
def sequences(s,seed=6112610):
    g=torch.Generator().manual_seed(seed);out={k:[] for k in ('full_sorted','full_orbit_sorted','sparse_path','sparse_shuffled','padded_repeat','padded_offorbit','random_edges')}
    for z in s.tolist():
        p,b=code(z);on=[N*u+v for u,v in zip(p,p[1:])]+[N*p[-1]+p[b]];off=[N*u for u in range(N) if u not in p];start=N*N+p[0]
        out['full_sorted'].append([N*u+z[u] for u in range(N)]+[start])
        out['full_orbit_sorted'].append(sorted(on+off)+[start]);out['sparse_path'].append(on+[start])
        out['sparse_shuffled'].append([on[i] for i in torch.randperm(len(on),generator=g).tolist()]+[start])
        out['padded_repeat'].append(on+[on[-1]]*(N-len(on))+[start]);out['padded_offorbit'].append(on+off+[start])
        out['random_edges'].append([N*u+z[u] for u in torch.randperm(N,generator=g).tolist()[:len(on)]]+[start])
    return out
def replay(m,seqs):
    h=torch.zeros(len(seqs),W);states=torch.zeros(len(seqs),N+1,dtype=torch.long)
    for l in sorted(set(map(len,seqs))):
        ix=[i for i,z in enumerate(seqs) if len(z)==l];x=torch.tensor([seqs[i] for i in ix]);h[ix]=m.run(x)[:,-1];states[ix]=oracle(x)[:,-1]
    return h,states
def contrast(test,mut):
    g=torch.Generator().manual_seed(6112602+mut);n=len(test);p=test[:,N];x=torch.full((n,8+mut),FOL,dtype=torch.long)
    if mut:x[:,0]=N*p+(test.gather(1,p[:,None])[:,0]+torch.randint(1,N,(n,),generator=g))%N
    y=oracle(x,test)[:,mut:,N];rec=torch.full((n,),-1,dtype=torch.long)
    for i in range(n):
        t=oracle(x[i:i+1].expand(n,-1),test)[:,mut:,N];ok=(p==p[i])&(t!=y[i]).any(1)
        if ok.any():rec[i]=torch.where(ok)[0][torch.randint(int(ok.sum()),(1,),generator=g)].item()
    ix=torch.where(rec>=0)[0];return ix,rec[ix],x[ix],y[ix]
def mask(z):return ''.join('1' if v else '0' for v in z.tolist())
@torch.no_grad()
def evaluate(out,k):
    start=time.monotonic();(xc,sc),(xv,sv),(xt,st)=split_cases();models=[];training=[]
    for seed in SEEDS:
        m=Model();m.load_state_dict(torch.load(out/f'model-{seed}-{k}.pt',weights_only=True));models.append(m.eval());training.append(json.loads((out/f'train-{seed}-{k}.json').read_text()))
    hc=[m.run(xc)[:,-1] for m in models];ht=[m.run(xt)[:,-1] for m in models];vword=torch.full((len(sv),8),FOL,dtype=torch.long);vtarget=oracle(vword,sv)[:,:,N]
    val={str(seed):int((m.logits(m.run(vword,m.run(xv)[:,-1]))[:,:,N].argmax(-1)==vtarget).all(1).sum()) for seed,m in zip(SEEDS,models)}
    prepared={mut:contrast(st,mut) for mut in (0,1)};rows={}
    for i in range(len(models)):
        j=i^1;a,b=models[i],models[j];dec=ridge(hc[i],feat(sc));ds=dec(ht[i]).reshape(-1,N+1,N).argmax(-1);seq=sequences(ds);patch={name:replay(b,z) for name,z in seq.items()}
        patch['oracle_sparse']=replay(b,sequences(st)['sparse_path']);selfs=ridge(hc[j],feat(sc))(ht[j]).reshape(-1,N+1,N).argmax(-1);patch['self_sparse']=replay(b,sequences(selfs)['sparse_path'])
        r=ridge(hc[i],hc[j]);sh=ridge(hc[i],hc[j][torch.randperm(len(sc),generator=torch.Generator().manual_seed(6112620+i))])
        for mut,(ix,rec,x,y) in prepared.items():
            src=a.logits(a.run(x,ht[i][ix]))[:,mut:,N].argmax(-1);factual=oracle(x,st[rec])[:,mut:,N]
            def pred(z):return b.logits(b.run(x,z))[:,mut:,N].argmax(-1)
            nat=pred(ht[j][ix]);fact=pred(ht[j][rec]);comp=(src==y).all(1)&(nat==y).all(1)&(fact==factual).all(1)
            arms={name:(h[ix],sem[ix]) for name,(h,sem) in patch.items()};arms.update(native=(ht[j][ix],st[ix]),unpatched=(ht[j][rec],st[rec]),ridge=(r(ht[i][ix]),None),shuffle=(sh(ht[i][ix]),None));res={}
            for name,(h,sem) in arms.items():
                pr=pred(h);ok=(pr==y).all(1);row={'correct':int(ok.sum()),'competent_correct':int((ok&comp).sum()),'final_correct':int((pr[:,-1]==y[:,-1]).sum()),'mask':mask(ok)}
                if sem is not None:row['symbolic_correct']=int((oracle(x,sem)[:,mut:,N]==y).all(1).sum())
                res[name]=row
            lens=[len(seq['sparse_path'][t])-1 for t in ix.tolist()]
            rows[f'{SEEDS[i]}->{SEEDS[j]}:mut{mut}']={'n':len(ix),'competent':int(comp.sum()),'competence_mask':mask(comp),'decoded_graph_pointer':int((ds[ix]==st[ix]).all(1).sum()),'decoded_orbit':sum(code(u)==code(v) for u,v in zip(ds[ix].tolist(),st[ix].tolist())),'orbit_lengths':lens,'arms':res}
    data={'schema':'plato-dyn-06-v0','torch':torch.__version__,'snapshot':k,'seeds':SEEDS,'training':training,'strict_holdout_residue':HOLD,'cal_n':len(sc),'validation_n':len(sv),'test_n':len(st),'case_sha256':hashlib.sha256(torch.cat((xc,xv,xt)).numpy().tobytes()).hexdigest(),'validation_native':val,'competence_threshold':.9,'threshold_met_all':all(v/len(sv)>=.9 for v in val.values()),'rows':rows,'eval_seconds':time.monotonic()-start}
    (out/f'eval-{k}.json').write_text(json.dumps(data,separators=(',',':'))+'\n');print('eval',k,val,data['eval_seconds'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS);p.add_argument('--snapshot',type=int,choices=SNAPS);a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    if a.seed is not None:train(a.seed,a.out)
    else:evaluate(a.out,a.snapshot)
