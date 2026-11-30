"""PLATO-DYN-04G: internal mutable functional graph traversal."""
import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path
import torch
from torch import nn

PERMS = torch.tensor(list(itertools.permutations(range(4))))
GRAPHS = torch.tensor(list(itertools.product(range(4), repeat=4)))


def transition(s, op):
    graph, p = s[:, :4], s[:, 4]
    write = op < 16
    edge = (op // 4).clamp_max(3)
    new = torch.where(write, op % 4, graph.gather(1, edge[:, None])[:, 0])
    graph = graph.scatter(1, edge[:, None], new[:, None])
    p = torch.where((op >= 16) & (op < 20), op - 16, p)
    p = torch.where(op == 20, graph.gather(1, p[:, None])[:, 0], p)
    return torch.cat((graph, p[:, None]), 1)


def oracle(x, s=None):
    s = torch.zeros(len(x), 5, dtype=torch.long) if s is None else s
    out = []
    for op in x.T:
        s = transition(s, op)
        out.append(s)
    return torch.stack(out, 1)


def history(s, g, lo, hi):
    order = PERMS[torch.randint(lo, hi, (len(s),), generator=g)]
    return torch.cat((4*order + s[:, :4].gather(1, order), s[:, 4:]+16), 1)


def make_cases():
    hold = GRAPHS.sum(1) % 4 == 0
    g = torch.Generator().manual_seed(301104)
    def make(graphs, lo, hi):
        s = torch.cat((graphs.repeat_interleave(4, 0), torch.arange(4).repeat(len(graphs))[:, None]), 1)
        s = s.repeat_interleave(hi-lo, 0)
        order = PERMS[lo:hi].repeat(len(s)//(hi-lo), 1)
        x = torch.cat((4*order+s[:, :4].gather(1, order), s[:, 4:]+16), 1)
        assert torch.equal(oracle(x)[:, -1], s)
        assert len(torch.unique(x, dim=0)) == len(x)
        return x, s
    return make(GRAPHS[~hold],12,18), make(GRAPHS[~hold],18,20), make(GRAPHS[hold],18,24)


class Loop(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.emb = nn.Embedding(21,w)
        self.cell = nn.GRUCell(w,w)
        self.head = nn.Linear(w,20)
    def step(self,h,op):
        return self.cell(self.emb(op),h)
    def run(self,x,h=None):
        h = torch.zeros(len(x),self.cell.hidden_size) if h is None else h
        out=[]
        for op in x.T:
            h=self.step(h,op);out.append(h)
        return torch.stack(out,1)
    def logits(self,h):
        return self.head(h).unflatten(-1,(5,4))


def train(seed,steps,w,out):
    torch.manual_seed(seed)
    g=torch.Generator().manual_seed(seed+14000)
    m=Loop(w); opt=torch.optim.AdamW(m.parameters(),lr=.003)
    start=time.monotonic()
    for _ in range(steps):
        s=torch.randint(4,(96,5),generator=g)
        suffix=torch.randint(21,(96,7),generator=g)
        suffix=torch.where(torch.rand(96,7,generator=g)<.65,20,suffix)
        x=torch.cat((history(s,g,0,12),suffix),1)
        y=oracle(x); logits=m.logits(m.run(x))
        loss=nn.functional.cross_entropy(logits[:,:,:4].reshape(-1,4),y[:,:,:4].reshape(-1)) + nn.functional.cross_entropy(logits[:,:,4].reshape(-1,4),y[:,:,4].reshape(-1))
        opt.zero_grad();loss.backward();opt.step()
    torch.save(m.state_dict(),out/f'model-{seed}.pt')
    print(seed,float(loss.detach()),time.monotonic()-start,flush=True)


def ridge(x,y):
    return torch.linalg.solve(x.T@x+.1*torch.eye(x.shape[1]),x.T@y)


def design(s,interactions=False):
    z=nn.functional.one_hot(s,4).float()
    if not interactions:return z.flatten(1)
    return torch.cat([z.flatten(1)]+[(z[:,i,:,None]*z[:,j,None,:]).flatten(1) for i in range(5) for j in range(i+1,5)],1)


def fit(x,y,s,seed):
    a,b=x.mean(0),y.mean(0);xc,yc=x-a,y-b
    g=torch.Generator().manual_seed(seed)
    u,_,vh=torch.linalg.svd(xc.T@yc,full_matrices=False)
    r=ridge(xc,yc);sh=ridge(xc,yc[torch.randperm(len(s),generator=g)])
    _,ids=torch.unique(s,dim=0,return_inverse=True)
    order=torch.arange(len(s))
    for k in torch.unique(ids):
        ix=torch.where(ids==k)[0];order[ix]=ix[torch.randperm(len(ix),generator=g)]
    within=ridge(xc,yc[order]); z=design(s);zm=z.mean(0);d=ridge(xc,z-zm)
    def decode(h):return ((h-a)@d+zm).reshape(-1,5,4).argmax(-1)
    def encoder(interactions):
        z=design(s,interactions);zm=z.mean(0);w=ridge(z-zm,yc)
        return lambda v:(design(v,interactions)-zm)@w+b
    enc=encoder(False);enc2=encoder(True)
    pointer=torch.stack([y[s[:,4]==k].mean(0) for k in range(4)])
    qr=torch.linalg.qr(torch.randn(x.shape[1],x.shape[1],generator=g))[0]
    maps={'ridge':lambda h:(h-a)@r+b,'procrustes':lambda h:(h-a)@(u@vh)+b,'within_class_ridge':lambda h:(h-a)@within+b,'shuffle':lambda h:(h-a)@sh+b,'random':lambda h:(h-a)@qr+b,'identity':lambda h:h,'mean':lambda h:b.expand_as(h),'pointer_only':lambda h:pointer[decode(h)[:,4]],'factorized':lambda h:enc(decode(h)),'factorized_pairwise':lambda h:enc2(decode(h))}
    _,_,vx=torch.linalg.svd(xc,full_matrices=False)
    _,_,vy=torch.linalg.svd(yc,full_matrices=False)
    for rank in (4,8,15,24,32):
        if rank<=min(x.shape[1],y.shape[1]):
            px,py=vx[:rank].T,vy[:rank].T
            up,_,vp=torch.linalg.svd((xc@px).T@(yc@py),full_matrices=False)
            maps[f'pca_{rank}']=lambda h,px=px,py=py,t=up@vp:(h-a)@px@t@py.T+b
    # Exact joint-state centroid with explicit abstention outside calibration.
    def key(v):return (v*(4**torch.arange(5))).sum(1)
    keys=key(s);counts=torch.bincount(keys,minlength=1024)
    centers=torch.zeros(1024,y.shape[1]);centers.index_add_(0,keys,y)
    centers=centers/counts.clamp_min(1)[:,None]
    def joint(h):
        ids=key(decode(h));return centers[ids],counts[ids]>0
    return maps,decode,enc,enc2,joint


def cases_for_suffix(s,mutation):
    g=torch.Generator().manual_seed(401104+mutation)
    n=len(s);ix=torch.arange(n);p=s[:,4];graph=s[:,:4]
    follow=torch.full((n,8),20,dtype=torch.long)
    if mutation:
        first=graph[ix,p];node=torch.where(first==p,p,first)
        val=(graph[ix,node]+torch.randint(1,4,(n,),generator=g))%4
        suffix=torch.cat((4*node[:,None]+val[:,None],follow),1)
        assert (oracle(suffix,s)[:,1:,4]!=oracle(follow,s)[:,:,4]).any(1).all()
    else:suffix=follow
    target=oracle(suffix,s)[:,:,4]
    # Equal starting pointers, differing oracle traces within first two follows.
    start=int(mutation);eligible=torch.zeros(n,n,dtype=torch.bool)
    for i in range(n):
        all_trace=oracle(suffix[i:i+1].expand(n,-1),s)[:,start:start+2,4]
        eligible[i]=(p==p[i]) & (all_trace!=target[i,start:start+2]).any(1)
    keep=eligible.any(1);ix=ix[keep]
    rec=(torch.rand(n,n,generator=g)*eligible).argmax(1)[keep]
    assert eligible[ix,rec].all()
    return ix,rec,suffix[keep]


def mask(x):return hex(sum(int(v)<<i for i,v in enumerate(x.tolist())))[2:]


@torch.no_grad()
def evaluate(models,cal,sets):
    xc,sc=cal;hc=[m.run(xc)[:,-1] for m in models];rows={}
    prepared={(kind,mutation):cases_for_suffix(s,mutation) for kind,(x,s) in sets.items() for mutation in (0,1)}
    for i,j in [(k,k^1) for k in range(len(models))]:
        a,b=models[i],models[j];maps,dec,enc,enc2,joint=fit(hc[i],hc[j],sc,41000+i)
        scale=(hc[j]-hc[j].mean(0)).square().mean().sqrt().clamp_min(1e-8)
        for kind,(x,s) in sets.items():
            ha=a.run(x)[:,-1];hb=b.run(x)[:,-1]
            for mutation in (0,1):
                ix,rec,suffix=prepared[kind,mutation];d=s[ix];r=s[rec];hd=ha[ix];native=hb[ix];fact=hb[rec]
                target=oracle(suffix,d)[:,mutation:,4];factual=oracle(suffix,r)[:,mutation:,4]
                patches={k:f(hd) for k,f in maps.items()};patches.update(oracle_factorized=enc(d),oracle_pairwise=enc2(d),native=native,unpatched=fact)
                jt,covered=joint(hd);patches['joint_centroid']=jt
                def trace(m,h):return m.logits(m.run(suffix,h))[:,mutation:,4].argmax(-1)
                src=trace(a,hd);nat=trace(b,native);fct=trace(b,fact)
                source_path=a.run(suffix,hd)
                paths={k:b.run(suffix,h) for k,h in patches.items()}
                pred={k:b.logits(v)[:,mutation:,4].argmax(-1) for k,v in paths.items()}
                for depth in (2,4,8):
                    distinct=target[:,depth-1]!=factual[:,depth-1]
                    comp=(src[:,:depth]==target[:,:depth]).all(1)&(nat[:,:depth]==target[:,:depth]).all(1)&(fct[:,:depth]==factual[:,:depth]).all(1)
                    arms={}
                    for k,v in pred.items():
                        ok=(v[:,:depth]==target[:,:depth]).all(1);final=(v[:,depth-1]==target[:,depth-1])
                        if k=='joint_centroid':ok=ok&covered;final=final&covered
                        arms[k]={'trace':int(ok.sum()),'competent_trace':int((ok&comp).sum()),'final':int(final.sum()),'contrast_final':int((final&distinct).sum()),'mask':mask(ok)}
                        if k in maps:
                            f=maps[k];t=mutation+depth-1
                            arms[k]['step_defect']=float((f(source_path[:,0])-paths[k][:,0]).square().mean().sqrt()/scale)
                            arms[k]['multistep_defect']=float((f(source_path[:,t])-paths[k][:,t]).square().mean().sqrt()/scale)
                    rows[f'{kind}:mut{mutation}:{i}->{j}@{depth}']={'n':len(ix),'competent':int(comp.sum()),'contrast_n':int(distinct.sum()),'competent_mask':mask(comp),'decoded_joint':int((dec(hd)==d).all(1).sum()),'joint_coverage':int(covered.sum()),'arms':arms}
    return rows


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int);p.add_argument('--steps',type=int,default=1800);p.add_argument('--width',type=int,default=64);p.add_argument('--seeds',type=int,default=8)
    a=p.parse_args();torch.set_num_threads(1);a.out.mkdir(parents=True,exist_ok=True)
    if a.seed is not None:train(a.seed,a.steps,a.width,a.out);return
    start=time.monotonic();cal,iid,ood=make_cases();models=[];seeds=list(range(340,340+a.seeds))
    for seed in seeds:
        m=Loop(a.width);m.load_state_dict(torch.load(a.out/f'model-{seed}.pt',weights_only=True));models.append(m.eval())
    rows=evaluate(models,cal,{'seen':iid,'heldout':ood})
    receipt={'schema':'plato-dyn-04g-v0','device':'cpu','torch':torch.__version__,'seeds':seeds,'steps':a.steps,'width':a.width,'cal_rows':len(cal[0]),'test_rows':len(ood[0]),'case_sha256':hashlib.sha256(torch.cat([v[0] for v in (cal,iid,ood)]).numpy().tobytes()).hexdigest(),'eval_seconds':time.monotonic()-start,'rows':rows}
    (a.out/'receipt.json').write_text(json.dumps(receipt,separators=(',',':'))+'\n');print('eval',receipt['eval_seconds'],flush=True)


if __name__=='__main__':main()
