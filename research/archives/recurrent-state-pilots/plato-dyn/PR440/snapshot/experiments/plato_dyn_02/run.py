"""PLATO-DYN-02: two-register transport, centroid baselines, depth and composition."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import torch
from torch import nn


def oracle(x):
    s = torch.zeros(len(x), 2, dtype=torch.long)
    out = []
    for op in x.T:
        slot = op // 8
        val = op % 8
        old = s.gather(1, slot[:, None])[:, 0]
        new = torch.where(val < 4, old ^ val, val - 4)
        s = s.scatter(1, slot[:, None], new[:, None])
        out.append(s)
    return torch.stack(out, 1)


def state(x):
    z = oracle(x)[:, -1]
    return 4*z[:, 0]+z[:, 1]


def splits():
    ids = torch.randperm(16**4, generator=torch.Generator().manual_seed(27113002))
    x = (ids[:, None] // (16 ** torch.arange(4))) % 16
    return x[:8192], x[8192:9216], x[9216:10240]


class Loop(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.start = nn.Parameter(torch.zeros(w))
        self.emb = nn.Embedding(16, w)
        self.attn = nn.MultiheadAttention(w, 2, batch_first=True)
        self.n1 = nn.LayerNorm(w)
        self.ff = nn.Sequential(nn.Linear(w, 2*w), nn.GELU(), nn.Linear(2*w,w))
        self.n2 = nn.LayerNorm(w)
        self.head = nn.Linear(w, 8)

    def step(self, h, op):
        z = torch.stack((h, self.emb(op)), 1)
        h = self.n1(h + self.attn(z[:, :1], z, z, need_weights=False)[0][:, 0])
        return self.n2(h + self.ff(h))

    def run(self, x, h=None):
        h = self.start.expand(len(x),-1) if h is None else h
        out = []
        for op in x.T:
            h = self.step(h,op)
            out.append(h)
        return torch.stack(out,1)

    def logits(self,h):
        return self.head(h).unflatten(-1,(2,4))


def fit(seed, w, steps, train, mode):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed+1000)
    m = Loop(w)
    opt = torch.optim.AdamW(m.parameters(), lr=.003)
    for _ in range(steps):
        p = train[torch.randint(len(train),(96,),generator=g)]
        x = torch.cat((p,torch.randint(16,(96,2),generator=g)),1)
        h = m.logits(m.run(x))
        y = oracle(x)
        if mode == 'final':
            h,y = h[:,-1],y[:,-1]
        loss = nn.functional.cross_entropy(h.reshape(-1,4),y.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()


def fit_maps(x,y,c,seed):
    a,b=x.mean(0),y.mean(0)
    xc,yc=x-a,y-b
    def ortho(z):
        u,_,vh=torch.linalg.svd(xc.T@z,full_matrices=False)
        return u@vh
    g=torch.Generator().manual_seed(seed)
    p=ortho(yc)
    order=torch.randperm(len(y),generator=g)
    ws=ortho(yc[order])
    wr=torch.linalg.qr(torch.randn(x.shape[1],x.shape[1],generator=g))[0]
    def fit_ridge(z):
        return torch.linalg.solve(xc.T@xc+.1*torch.eye(x.shape[1]),xc.T@z)
    r=fit_ridge(yc)
    within=torch.arange(len(c))
    for k in range(16):
        ix=torch.where(c==k)[0]
        if not len(ix):
            raise ValueError('missing calibration class')
        within[ix]=ix[torch.randperm(len(ix),generator=g)]
    rw=fit_ridge(yc[within])
    source=torch.stack([x[c==k].mean(0) for k in range(16)])
    target=torch.stack([y[c==k].mean(0) for k in range(16)])
    single=torch.stack([y[c//4==k].mean(0) for k in range(4)])
    maps={'ridge':lambda h: (h-a)@r+b,'procrustes':lambda h:(h-a)@p+b,
          'shuffle':lambda h:(h-a)@ws+b,'random':lambda h:(h-a)@wr+b,
          'within_class_ridge':lambda h:(h-a)@rw+b,
          'decoded_centroid':lambda h:target[torch.cdist(h,source).argmin(1)],
          'mean':lambda h:b.expand_as(h),'identity':lambda h:h}
    return maps,target,single


def bits(mask):
    return hex(sum(int(v)<<i for i,v in enumerate(mask.tolist())))[2:]


@torch.no_grad()
def run_eval(models,cal,test):
    c=state(cal)
    hcal=[m.run(cal)[:,-1] for m in models]
    htest=[m.run(test)[:,-1] for m in models]
    fs={(i,j):fit_maps(hcal[i],hcal[j],c,88000+100*i+j) for i in range(len(models)) for j in range(len(models)) if i!=j}
    donor=test.roll(1,0)
    keep=state(test)!=state(donor)
    d,r=donor[keep],test[keep]
    cd=state(d)
    hd=[h.roll(1,0)[keep] for h in htest]
    hr=[h[keep] for h in htest]
    g=torch.Generator().manual_seed(27113003)
    suffix=torch.randint(8,(len(d),16),generator=g)
    suffix=suffix+4*(suffix//4)
    rows={}
    for depth in (1,2,4,8,16):
        x=suffix[:,:depth]
        target=oracle(torch.cat((d,x),1))[:,-1]
        factual=oracle(torch.cat((r,x),1))[:,-1]
        native=[m.logits(m.run(x,hd[i])[:,-1]).argmax(-1).eq(target).all(-1) for i,m in enumerate(models)]
        for i,j in [(k,k^1) for k in range(len(models))]:
            a,b=models[i],models[j]
            maps,cent,single=fs[i,j]
            def pred(h):
                return b.logits(b.run(x,h)[:,-1]).argmax(-1)
            competence=native[i]&native[j]&pred(hr[j]).eq(factual).all(-1)
            patches={k:f(hd[i]) for k,f in maps.items()}
            patches.update(oracle_joint_centroid=cent[cd],oracle_slot0_centroid=single[cd//4],native=hd[j],unpatched=hr[j])
            k=(i+2)%len(models)
            if k!=j and k!=i:
                patches['composed_ridge']=fs[k,j][0]['ridge'](fs[i,k][0]['ridge'](hd[i]))
            arms={}
            for name,h in patches.items():
                eq=pred(h).eq(target)
                mask=eq.all(-1)
                arms[name]={'correct':int(mask.sum()),'competent_correct':int((mask&competence).sum()),'slot0':int(eq[:,0].sum()),'slot1':int(eq[:,1].sum()),'mask':bits(mask)}
            rows[f'{i}->{j}@{depth}']={'n':len(d),'competent':int(competence.sum()),'competence_mask':bits(competence),'arms':arms}
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=('dense','final'),required=True)
    p.add_argument('--seeds',type=int,default=8)
    p.add_argument('--steps',type=int,default=500)
    p.add_argument('--width',type=int,default=32)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if a.seeds<2 or a.seeds%2 or a.width%2:
        raise ValueError('even seeds and width required')
    torch.set_num_threads(1)
    start=time.monotonic()
    train,cal,test=splits()
    seeds=list(range(120,120+a.seeds))
    models=[fit(s,a.width,a.steps,train,a.mode) for s in seeds]
    rows=run_eval(models,cal,test)
    out={'schema':'plato-dyn-02-v1','mode':a.mode,'device':'cpu','torch':torch.__version__,'seeds':seeds,'width':a.width,'steps':a.steps,'split_sizes':[len(train),len(cal),len(test)],'split_sha256':hashlib.sha256(torch.cat((train,cal,test)).numpy().tobytes()).hexdigest(),'wall_seconds':time.monotonic()-start,'rows':rows}
    a.out.write_text(json.dumps(out,separators=(',',':'))+'\n')
    print(a.mode, out['wall_seconds'],flush=True)


if __name__=='__main__':
    main()
