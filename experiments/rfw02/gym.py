"""RFW-02: exposed CPU pilot, random-key overload and final-state donor transport."""
import argparse
import hashlib
import json
import math
import platform
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def unit(x):
    return F.normalize(x, dim=-1, eps=1e-8)


def polar(x, steps=5):
    x = x / x.norm(dim=(-2,-1), keepdim=True).clamp_min(1e-8)
    for _ in range(steps):
        x = 1.5*x - .5*((x @ x.mT) @ x)
    return x


def cap(x, b, equal=False):
    scale = b / x.norm(dim=(-2,-1), keepdim=True).clamp_min(1e-8)
    return x * (scale if equal else scale.clamp(max=1))


def batch(seed, n, packets=6, addresses=20, d=12, width=4, shared=False):
    """Independent dictionaries per training episode; shared within evaluation root."""
    r = torch.Generator().manual_seed(seed)
    def rand(*shape): return torch.randn(*shape, generator=r)
    b = 1 if shared else n
    # Four alias clusters; individual key directions remain distinct.
    centers = unit(rand(b, 4, d))
    keys = unit(centers[:, torch.arange(addresses)%4] + .65*rand(b, addresses, d)).expand(n,-1,-1).clone()
    a = torch.rand(n,packets,addresses,generator=r).argsort(-1)[...,:width]
    v = torch.randint(8,a.shape,generator=r)
    k = keys.gather(1,a.reshape(n,-1,1).expand(-1,-1,d)).reshape(n,packets,width,d)
    k = unit(k + .04*rand(*k.shape))
    y = torch.full((n,addresses),-100,dtype=torch.long)
    for t in range(packets): y.scatter_(1,a[:,t],v[:,t])
    return k,v,keys,y,a


class Writer(nn.Module):
    def __init__(self,arm,loops=2,d=12,hidden=32,m=16):
        super().__init__()
        self.arm,self.loops,self.m=arm,loops,m
        self.value=nn.Embedding(8,hidden)
        self.key_in=nn.Linear(d,hidden,bias=False)
        self.read=nn.Linear(m,hidden,bias=False)
        self.block=nn.TransformerEncoderLayer(hidden,4,2*hidden,dropout=0.,batch_first=True,norm_first=True)
        self.target=nn.Linear(hidden,m)
        self.gate=nn.Linear(hidden,1)
        # All arms carry same slow parameter count. Ridge uses gate as adaptive lambda.
        self.decode=nn.Linear(m,8)

    def forward(self,k,v,q,return_state=False):
        b,t,_,d=k.shape
        w=k.new_zeros(b,self.m,d)
        for i in range(t):
            a=k[:,i].mT
            h=self.key_in(k[:,i])+self.value(v[:,i])
            for _ in range(self.loops):
                h=self.block(h+self.read((w@a).mT))
                gate=self.gate(h).sigmoid().mT
                e=(self.target(h).mT-w@a)*gate
                g=e@a.mT
                budget=g.norm(dim=(-2,-1),keepdim=True)
                if self.arm=='polar': delta=cap(polar(g),budget,True)
                elif self.arm in ('ridge','adaptive'):
                    lam=.1 if self.arm=='ridge' else .02+.48*gate.mean(-1,keepdim=True)
                    gram=a.mT@a+lam*torch.eye(a.shape[-1],device=k.device,dtype=k.dtype)
                    delta=cap(torch.linalg.solve(gram,e.mT).mT@a.mT,budget)
                elif self.arm=='delta': delta=g
                else: raise ValueError(self.arm)
                w=w+delta
        z=self.readout(w,q)
        return (z,w) if return_state else z

    def readout(self,w,q): return self.decode((w@q.mT).mT)


def loss(z,y): return F.cross_entropy(z.flatten(0,1),y.flatten())


def protect_direction(keys, target, protected):
    """Projection of target onto complement of prespecified protected key span."""
    p=protected.mT
    x=target.unsqueeze(-1)
    x=x-p@(torch.linalg.pinv(p)@x)
    return unit(x.squeeze(-1))


def test():
    k,v,q,y,a=batch(17,5,shared=True)
    assert torch.equal(q[0],q[1])
    for i in range(5):
        truth=dict(zip(a[i].flatten().tolist(),v[i].flatten().tolist()))
        assert all(y[i,j].item()==truth.get(j,-100) for j in range(q.shape[1]))
    for arm in ['delta','polar','ridge','adaptive']:
        torch.manual_seed(19); model=Writer(arm)
        z,w=model(k,v,q,True)
        assert z.shape==(5,20,8) and w.shape==(5,16,12)
        assert torch.equal(z,model(k,v,q))
        loss(z,y).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    basis=torch.eye(12).expand(5,-1,-1)
    x=protect_direction(basis,basis[:,0],basis[:,1:5])
    assert torch.allclose(x,basis[:,0])
    assert ((basis[:,1:5]@x.unsqueeze(-1)).abs().max()<1e-6)
    print('PASS: shared-root/oracle, all-arm reset and gradient, protected direction')


@torch.no_grad()
def evaluate(model,seed,packets):
    k,v,q,y,a=batch(seed,256,packets=packets)
    z=model(k,v,q)
    mask=y!=-100; hit=(z.argmax(-1)==y)&mask
    return dict(accuracy=float(hit.sum()/mask.sum()),strict=float((hit|~mask).all(-1).float().mean()),loss=float(loss(z,y)),bindings=int(mask.sum()))


@torch.no_grad()
def causal(model,seed,n=16):
    k,v,q,y,a=batch(seed,n,shared=True)
    ix=torch.arange(n)
    idx=a[:,-1,0]; target=q[ix,idx]; original=v[:,-1,0]
    donor=(original+1+seed%7)%8; wrong=(original+1+(seed+1)%7)%8
    vd=v.clone(); vd[:,-1,0]=donor
    vw=v.clone(); vw[:,-1,0]=wrong
    z,w=model(k,v,q,True); zd,wd=model(k,vd,q,True); zw,ww=model(k,vw,q,True)
    base=z.argmax(-1)
    # Protect other three addresses in final packet; remaining addresses are measured collateral.
    protect=q[ix[:,None],a[:,-1,1:]]
    direction=protect_direction(q,target,protect)
    target_dot=(target*direction).sum(-1)
    # Isolate donor-dependent output vector at canonical target read.
    def projected(diff):
        response=(diff@target.unsqueeze(-1)).squeeze(-1)
        return response.unsqueeze(-1)*direction.unsqueeze(-2)/target_dot[:,None,None].clamp_min(1e-6)
    d=projected(wd-w); dw=projected(ww-w)
    # No amplification beyond full natural donor intervention norm.
    d=cap(d,(wd-w).norm(dim=(-2,-1),keepdim=True))
    budget=d.norm(dim=(-2,-1),keepdim=True)
    # Matched input-side subspace and rank; randomizes output direction only.
    r=torch.Generator().manual_seed(seed+900000)
    def sham():
        vec=unit(torch.randn(n,w.shape[-2],generator=r))
        return cap(vec.unsqueeze(-1)*direction.unsqueeze(-2),budget,True)
    controls={'target':d,'wrong':cap(dw,budget,True),'random1':sham(),'random2':sham(),'identity':torch.zeros_like(d),'full':wd-w}
    valid=y!=-100; unrelated=valid.clone(); unrelated[ix,idx]=False
    base_correct=(base==y)&unrelated
    rows=[]
    for arm,change in controls.items():
        pred=model.readout(w+change,q).argmax(-1)
        donor_hit=pred[ix,idx]==donor
        flip=(base[ix,idx]==original)&donor_hit
        lost=(base_correct&(pred!=y)).sum(-1); denom=unrelated.sum(-1)
        protect_error=(change@protect.mT).norm(dim=(-2,-1))
        norms=change.norm(dim=(-2,-1))
        for i in range(n):
            rows.append(dict(root_id=str(seed),case_id=f'{seed}:{i}',arm=arm,flip=int(flip[i]),donor_hit=int(donor_hit[i]),base_correct=int(base[i,idx[i]]==original[i]),natural_donor_correct=int(zd.argmax(-1)[i,idx[i]]==donor[i]),lost=int(lost[i]),unrelated=int(denom[i]),dose=float(norms[i]),target_dot=float(target_dot[i]),protected_response=float(protect_error[i])))
    return rows


def run(steps,roots,fit_seed,out):
    results=[]; allrows=[]
    for arm,loops in [('delta',1),('delta',2),('polar',2),('ridge',2),('adaptive',2)]:
        torch.manual_seed(fit_seed); model=Writer(arm,loops)
        opt=torch.optim.AdamW(model.parameters(),lr=.003)
        for t in range(steps):
            k,v,q,y,_=batch(100000+t,32)
            opt.zero_grad(set_to_none=True); z=model(k,v,q); l=loss(z,y); l.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
        row=dict(arm=arm,loops=loops,params=sum(p.numel() for p in model.parameters()),dev=evaluate(model,70001,6),length_dev=evaluate(model,70002,12))
        results.append(row); print(json.dumps(row),flush=True)
        # All arms audited, no winner selected for causal gate: fixed ridge-2 is primary.
        for seed in range(80000,80000+roots):
            for r in causal(model,seed): allrows.append(dict(model=arm,loops=loops,fit_seed=fit_seed,**r))
        torch.save(model.state_dict(),out/f'{arm}_{loops}_seed{fit_seed}.pt')
    rec=dict(stage='development_only',confirmation_authorized=False,torch_version=torch.__version__,python=platform.python_version(),fit_seed=fit_seed,steps=steps,batch_size=32,root_seeds=[80000,80000+roots-1],rows=results)
    (out/'summary.json').write_text(json.dumps(rec,indent=2,sort_keys=True)+'\n')
    with (out/'causal.jsonl').open('w') as f:
        for r in allrows:f.write(json.dumps(r,sort_keys=True)+'\n')
    print(f'{len(allrows)} causal rows',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=256);p.add_argument('--roots',type=int,default=64);p.add_argument('--seed',type=int,default=19);p.add_argument('--out',type=Path,default=Path('run'));p.add_argument('--test-only',action='store_true');a=p.parse_args()
    torch.set_num_threads(1);test()
    if not a.test_only:
        a.out.mkdir(parents=True,exist_ok=True);run(a.steps,a.roots,a.seed,a.out)


if __name__=='__main__': main()
