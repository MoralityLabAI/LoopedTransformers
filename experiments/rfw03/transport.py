"""RFW-03: development-only learned response, fixed dose, protected common-suffix test."""
import argparse
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

# In repository: sibling experiments/rfw02. In local archive: sibling rfw02.
parent=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(parent/('rfw02')))
from gym import Writer, batch, unit, cap, loss


def episode(seed,n=16):
    # New suffix generator: never overwrite the target after intervention.
    r=torch.Generator().manual_seed(seed)
    k,v,q,_,a=batch(seed,n,shared=True)
    i=torch.arange(n); idx=a[:,2,0]
    scores=torch.rand(n,3,20,generator=r)
    scores.scatter_(2,idx[:,None,None].expand(-1,3,1),2.)
    a[:,3:]=scores.argsort(-1)[...,:4]
    ks=q.gather(1,a[:,3:].reshape(n,-1,1).expand(-1,-1,12)).reshape(n,3,4,12)
    k[:,3:]=unit(ks+.04*torch.randn(ks.shape,generator=r))
    yp=torch.full((n,20),-100,dtype=torch.long)
    for j in range(3): yp.scatter_(1,a[:,j],v[:,j])
    y=yp.clone()
    for j in range(3,6): y.scatter_(1,a[:,j],v[:,j])
    orig=v[:,2,0]; donor=(orig+1+seed%7)%8; wrong=(orig+1+(seed+1)%7)%8
    assert torch.equal(y[i,idx],orig) and not (a[:,3:]==idx[:,None,None]).any()
    return k,v,q,a,yp,y,idx,orig,donor,wrong


def advance(model,w,k,v):
    for i in range(k.shape[1]):
        a=k[:,i].mT
        h=model.key_in(k[:,i])+model.value(v[:,i])
        for _ in range(model.loops):
            h=model.block(h+model.read((w@a).mT))
            e=(model.target(h).mT-w@a)*model.gate(h).sigmoid().mT
            g=e@a.mT; b=g.norm(dim=(-2,-1),keepdim=True)
            gram=a.mT@a+.1*torch.eye(a.shape[-1],dtype=a.dtype,device=a.device)
            w=w+cap(torch.linalg.solve(gram,e.mT).mT@a.mT,b)
    return w


def direction(q,idx,yp,a,rho=10.):
    i=torch.arange(len(q)); t=q[i,idx]; p=q[i[:,None],a[:,2,1:]].mT
    Q=torch.eye(q.shape[-1])-p@torch.linalg.pinv(p)
    other=yp!=-100; other[i,idx]=False
    u=q*other.unsqueeze(-1)
    x=Q@torch.linalg.solve(torch.eye(q.shape[-1])+rho*Q@u.mT@u@Q,Q@t.unsqueeze(-1))
    den=t.unsqueeze(-2)@x
    assert (den>1e-7).all()
    x=x/den
    return t,p,x.squeeze(-1)


@torch.no_grad()
def world(model,seed):
    k,v,q,a,yp,y,idx,orig,donor,wrong=episode(seed)
    n=len(q); i=torch.arange(n); t,p,x=direction(q,idx,yp,a)
    w=advance(model,q.new_zeros(n,16,12),k[:,:3],v[:,:3])
    vd=v.clone();vd[:,2,0]=donor
    wd=advance(model,q.new_zeros(n,16,12),k[:,:3],vd[:,:3])
    h=wd-w; response=(h@t.unsqueeze(-1)).squeeze(-1)
    oracle=cap(response.unsqueeze(-1)*x.unsqueeze(-2),h.norm(dim=(-2,-1),keepdim=True))
    return dict(k=k,v=v,q=q,a=a,yp=yp,y=y,idx=idx,orig=orig,donor=donor,wrong=wrong,w=w,h=h,t=t,p=p,x=x,response=response,oracle=oracle)


def features(w,t,desired,mode):
    r=(w@t.unsqueeze(-1)).squeeze(-1)
    h=F.one_hot(desired,8).float()
    if mode=='read':return torch.cat((r,h),-1)
    return torch.cat((w.flatten(1),t,r,h),-1)


class Adapter(nn.Module):
    def __init__(self,mode):
        super().__init__();self.mode=mode
        self.net=nn.Sequential(nn.Linear(24 if mode=='read' else 228,64),nn.GELU(),nn.Linear(64,16))
    def forward(self,w,t,desired):return self.net(features(w,t,desired,self.mode))


def fit_adapters(model,seed):
    ws=[world(model,s) for s in range(110000,110064)]
    w,t,d,r=[torch.cat([x[key] for x in ws]) for key in ['w','t','donor','response']]
    dose=float(torch.cat([x['oracle'].norm(dim=(-2,-1)) for x in ws]).median())
    models={}; losses={}
    for mode in ['matrix','read']:
        torch.manual_seed(seed+500);m=Adapter(mode);opt=torch.optim.AdamW(m.parameters(),lr=.003)
        rng=torch.Generator().manual_seed(seed+800)
        for _ in range(120):
            j=torch.randint(len(w),(64,),generator=rng)
            pred=m(w[j],t[j],d[j]);l=F.mse_loss(pred,r[j]);opt.zero_grad();l.backward();opt.step()
        with torch.no_grad():losses[mode]=float(F.mse_loss(m(w,t,d),r))
        models[mode]=m.eval()
    return models,dose,losses


@torch.no_grad()
def audit(model,models,dose,seed):
    z=world(model,seed); w,q,t,x,p=[z[j] for j in ['w','q','t','x','p']]
    i=torch.arange(len(q)); idx=z['idx']; desired=z['donor']; orig=z['orig']
    def read(w):return model.readout(w,q).argmax(-1)
    def suffix(w):return advance(model,w,z['k'][:,3:],z['v'][:,3:])
    b0=read(w); b1=read(suffix(w))
    def edit(vec):return dose*unit(vec).unsqueeze(-1)*unit(x).unsqueeze(-2)
    m=models['matrix']; r=models['read']
    vec=m(w,t,desired); vec_read=r(w,t,desired)
    rng=torch.Generator().manual_seed(seed+900000)
    grad=model.decode.weight[desired]-model.decode.weight[b0[i,idx]]
    # Gradient has zero norm when desired is already the current prediction; use a
    # desired row as deterministic fallback, while the strict flip stays false.
    grad=torch.where(grad.norm(dim=-1,keepdim=True)>1e-8,grad,model.decode.weight[desired])
    changes={'matrix':edit(vec),'read':edit(vec_read),'wrong':edit(m(w,t,z['wrong'])),
             'random1':edit(torch.randn(vec.shape,generator=rng)),
             'random2':edit(torch.randn(vec.shape,generator=rng)),
             'gradient':edit(grad),'oracle':edit(z['response']),
             'identity':torch.zeros_like(w),'natural':z['h']}
    # Audit input-coordinate gauge: W'=W R^T, t'=Rt, x'=Rx. Read-vector
    # adapter sees Wt unchanged. Matrix adapter sees a different coordinate chart.
    R=torch.linalg.qr(torch.randn(12,12,generator=rng)).Q
    wr=w@R.mT;tr=t@R.mT;xr=x@R.mT
    rv=r(wr,tr,desired);mv=m(wr,tr,desired)
    gauge=dict(read_max=float((rv-vec_read).abs().max()),matrix_cos=float(F.cosine_similarity(mv,vec).mean()),
               geometry_max=float(((dose*unit(rv).unsqueeze(-1)*unit(xr).unsqueeze(-2))@R-changes['read']).abs().max()))
    rows=[]
    for arm,d in changes.items():
        p0=read(w+d);p1=read(suffix(w+d));
        for stage,b,pred,truth in [('immediate',b0,p0,z['yp']),('suffix',b1,p1,z['y'])]:
            other=truth!=-100;other[i,idx]=False
            lost=((b==truth)&other&(pred!=truth)).sum(-1);den=other.sum(-1)
            flip=(b[i,idx]==orig)&(pred[i,idx]==desired)
            for j in range(len(q)):
                rows.append(dict(root=seed,case=j,arm=arm,stage=stage,flip=int(flip[j]),lost=int(lost[j]),den=int(den[j]),joint=int(flip[j] and lost[j]==0),base_correct=int(b[j,idx[j]]==orig[j]),dose=float(d[j].norm()),protected=float((d[j]@p[j]).norm())))
    return rows,gauge


def test():
    torch.manual_seed(19);m=Writer('ridge',2).eval();z=world(m,73)
    k,v,q=z['k'],z['v'],z['q'];w=z['w']
    with torch.no_grad():
        _,ref=m(k,v,q,True); assert torch.equal(advance(m,w,k[:,3:],v[:,3:]),ref)
        assert (z['x'].unsqueeze(-2)@z['p']).abs().max()<1e-5
        assert torch.allclose((z['t']*z['x']).sum(-1),torch.ones(len(q)),atol=1e-5)
        rows,gauge=audit(m,{'read':Adapter('read'),'matrix':Adapter('matrix')},.7,73)
        assert len(rows)==288 and gauge['geometry_max']<1e-5
        assert max(abs(x['dose']-.7) for x in rows if x['arm'] not in ['identity','natural'])<1e-5
    print('PASS: suffix replay, no target overwrite, projection, fixed dose, coordinate geometry',flush=True)


def run(out):
    out.mkdir(parents=True,exist_ok=True); allrows=[];meta=[]
    for seed in [19,29,39]:
        torch.manual_seed(seed); model=Writer('ridge',2); opt=torch.optim.AdamW(model.parameters(),lr=.003)
        for step in range(192):
            k,v,q,y,_=batch(100000+step,32);opt.zero_grad();l=loss(model(k,v,q),y);l.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        model.eval();models,dose,losses=fit_adapters(model,seed)
        gauge=[]
        for root in range(81000,81064):
            rows,g=audit(model,models,dose,root);allrows.extend(dict(fit=seed,**r) for r in rows);gauge.append(g)
        info=dict(fit=seed,dose=dose,train_mse=losses,gauge=dict(read_max=max(g['read_max'] for g in gauge),geometry_max=max(g['geometry_max'] for g in gauge),matrix_cos=sum(g['matrix_cos'] for g in gauge)/len(gauge)))
        meta.append(info);print(json.dumps(info),flush=True)
        torch.save(dict(writer=model.state_dict(),**{k:m.state_dict() for k,m in models.items()}),out/f'fit{seed}.pt')
    with (out/'rows.jsonl').open('w') as f:
        for r in allrows:f.write(json.dumps(r,sort_keys=True)+'\n')
    (out/'meta.json').write_text(json.dumps(dict(torch=torch.__version__,fits=meta),indent=2,sort_keys=True)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('run'));p.add_argument('--test-only',action='store_true');a=p.parse_args();torch.set_num_threads(1);test()
    if not a.test_only:run(a.out)
