"""RFW-04 development gym: suffix-aware retention and editing. No sealed readout."""
import argparse, hashlib, importlib.util, json, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

spec = importlib.util.spec_from_file_location('rfw02', Path(__file__).resolve().parent.parent/'rfw02'/'gym.py')
old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
Writer, unit, cap = old.Writer, old.unit, old.cap
FITS=(19,29,39); HORIZONS=(1,3,6)
ARMS=('editor','editor_wrong','jepa','jepa_wrong','margin','margin_wrong','future_grad','future_wrong','random1','random2','oracle','natural','identity')


def episode(seed,n,device,shared=False):
    k,v,q,_,a=old.batch(seed,n,packets=9,shared=shared)
    r=torch.Generator().manual_seed(seed+10_000_000)
    idx=a[:,2,0]; scores=torch.rand(n,6,q.shape[1],generator=r)
    scores.scatter_(2,idx[:,None,None].expand(-1,6,1),2.)
    a[:,3:]=scores.argsort(-1)[...,:4]
    ks=q.gather(1,a[:,3:].reshape(n,-1,1).expand(-1,-1,12)).reshape(n,6,4,12)
    k[:,3:]=unit(ks+.04*torch.randn(ks.shape,generator=r))
    orig=v[:,2,0]; desired=(orig+torch.randint(1,8,(n,),generator=r))%8
    wrong=(desired+torch.randint(1,7,(n,),generator=r))%8
    wrong=torch.where(wrong==orig,(desired+7)%8,wrong)
    wrong=torch.where(wrong==orig,(desired+1)%8,wrong)
    assert (wrong!=orig).all() and (wrong!=desired).all() and not (a[:,3:]==idx[:,None,None]).any()
    return {name:t.to(device) for name,t in locals().copy().items() if name in ('k','v','q','a','idx','orig','desired','wrong')}


def labels(z,h):
    y=torch.full(z['q'].shape[:2],-100,dtype=torch.long,device=z['q'].device)
    for j in range(3+h): y.scatter_(1,z['a'][:,j],z['v'][:,j])
    return y


def advance(m,w,k,v):
    # Identical ridge-2 recurrence to RFW-02; keeps gradient through W.
    for j in range(k.shape[1]):
        a=k[:,j].mT; h=m.key_in(k[:,j])+m.value(v[:,j])
        for _ in range(m.loops):
            h=m.block(h+m.read((w@a).mT)); e=(m.target(h).mT-w@a)*m.gate(h).sigmoid().mT
            g=e@a.mT; b=g.norm(dim=(-2,-1),keepdim=True)
            gram=a.mT@a+.1*torch.eye(a.shape[-1],dtype=a.dtype,device=a.device)
            w=w+cap(torch.linalg.solve(gram,e.mT).mT@a.mT,b)
    return w


def prefix(m,z,values=None):
    return advance(m,z['q'].new_zeros(len(z['q']),m.m,12),z['k'][:,:3],(z['v'] if values is None else values)[:,:3])


def suffix(m,w,z,h): return advance(m,w,z['k'][:,3:3+h],z['v'][:,3:3+h])

def target_read(w,t): return (w@t.unsqueeze(-1)).squeeze(-1)

def target_logits(m,w,t): return m.decode(target_read(w,t))

def target_key(z): return z['q'][torch.arange(len(z['q']),device=z['q'].device),z['idx']]


@torch.no_grad()
def geometry(z,rho=10.):
    q=z['q']; i=torch.arange(len(q),device=q.device); t=target_key(z)
    p=q[i[:,None],z['a'][:,2,1:]].mT; eye=torch.eye(12,device=q.device)
    Q=eye-p@torch.linalg.pinv(p); mask=labels(z,0)!=-100; mask[i,z['idx']]=False
    u=q*mask.unsqueeze(-1); x=Q@torch.linalg.solve(eye+rho*Q@u.mT@u@Q,Q@t.unsqueeze(-1))
    den=t.unsqueeze(-2)@x
    if not (den>1e-7).all(): raise RuntimeError('degenerate protected direction')
    return t,p,(x/den).squeeze(-1)


def edit(vec,x,dose):
    if (vec.norm(dim=-1)<1e-8).any(): raise RuntimeError('zero edit direction')
    return dose*unit(vec).unsqueeze(-1)*unit(x).unsqueeze(-2)


@torch.no_grad()
def donor(m,z,w,t,x):
    v=z['v'].clone();v[:,2,0]=z['desired']; h=prefix(m,z,v)-w
    r=target_read(h,t); d=cap(r.unsqueeze(-1)*x.unsqueeze(-2),h.norm(dim=(-2,-1),keepdim=True))
    return h,r,d


class Editor(nn.Module):
    def __init__(self,m=16):
        super().__init__(); self.enc=nn.Sequential(nn.Linear(m+9,64),nn.GELU(),nn.Linear(64,64),nn.GELU())
        self.response=nn.Linear(64,m); self.predict=nn.Linear(64+m,m)
    def forward(self,w,t,c,h):
        f=torch.cat((target_read(w,t),F.one_hot(c,8).to(w.dtype),w.new_full((len(w),1),h/6)),dim=-1)
        e=self.enc(f); v=self.response(e)
        return v,self.predict(torch.cat((e,unit(v)),dim=-1))


def editor_loss(m,ed,z,h,dose,jepa):
    with torch.no_grad():
        t,_,x=geometry(z);w=prefix(m,z); b=suffix(m,w,z,h); bl=m.readout(b,z['q']); truth=labels(z,h)
    vec,pred=ed(w,t,z['desired'],h); d=edit(vec,x,dose); wf=suffix(m,w+d,z,h)
    logits=m.readout(wf,z['q']); tl=target_logits(m,wf,t); i=torch.arange(len(w),device=w.device)
    mask=truth!=-100; mask[i,z['idx']]=False
    kl=F.kl_div(logits.log_softmax(-1),bl.softmax(-1),reduction='none').sum(-1)
    latent=F.mse_loss(pred,target_read(wf,t).detach())
    return F.cross_entropy(tl,z['desired'])+2.*(kl*mask).sum()/mask.sum().clamp_min(1)+jepa*latent


def grad_direction(m,w,z,t,x,c,h):
    with torch.enable_grad():
        v=torch.zeros_like(target_read(w,t),requires_grad=True)
        f=suffix(m,w+v.unsqueeze(-1)*unit(x).unsqueeze(-2),z,h)
        obj=F.cross_entropy(target_logits(m,f,t),c,reduction='sum')
        return -torch.autograd.grad(obj,v)[0].detach()


def audit(m,eds,z,h,dose,root):
    with torch.no_grad():
        t,p,x=geometry(z);w=prefix(m,z);b=suffix(m,w,z,h); i=torch.arange(len(w),device=w.device)
        base0=m.readout(w,z['q']).argmax(-1);base=m.readout(b,z['q']).argmax(-1)
        c=z['desired'];cw=z['wrong'];bclass=base0[i,z['idx']]
        def margin(c):
            u=m.decode.weight[c]-m.decode.weight[bclass]
            return torch.where(u.norm(dim=-1,keepdim=True)>1e-8,u,m.decode.weight[c])
        vec={a:eds[a](w,t,c,h)[0] for a in ('editor','jepa')}
        vec.update({a+'_wrong':eds[a](w,t,cw,h)[0] for a in ('editor','jepa')})
        r=torch.Generator().manual_seed(root+20_000_000)
        vec.update(margin=margin(c),margin_wrong=margin(cw),random1=torch.randn(len(w),m.m,generator=r).to(w.device),random2=torch.randn(len(w),m.m,generator=r).to(w.device))
        natural,response,_=donor(m,z,w,t,x);vec['oracle']=response
    vec['future_grad']=grad_direction(m,w,z,t,x,c,h);vec['future_wrong']=grad_direction(m,w,z,t,x,cw,h)
    with torch.no_grad():
        changes={a:edit(v,x,dose) for a,v in vec.items()}; changes.update(natural=natural,identity=torch.zeros_like(w))
        rows=[]
        for arm in ARMS:
            d=changes[arm]; f=suffix(m,w+d,z,h); pred=m.readout(f,z['q']).argmax(-1)
            for stage,bp,pr,truth in [('immediate',base0,m.readout(w+d,z['q']).argmax(-1),labels(z,0)),('suffix',base,pred,labels(z,h))]:
                other=truth!=-100;other[i,z['idx']]=False
                flip=(bp[i,z['idx']]==z['orig'])&(pr[i,z['idx']]==c)
                lost=((bp==truth)&other&(pr!=truth)).sum(-1);den=other.sum(-1)
                data=torch.stack((flip.int(),lost,den,(bp[i,z['idx']]==z['orig']).int(),(pr[i,z['idx']]==c).int()),-1).cpu().tolist()
                dn=d.norm(dim=(-2,-1)).cpu().tolist();pn=(d@p).norm(dim=(-2,-1)).cpu().tolist()
                for j,(fl,ls,de,bc,dh) in enumerate(data):
                    rows.append(dict(root=root,case=j,horizon=h,arm=arm,stage=stage,flip=fl,lost=ls,den=de,base_correct=bc,desired_hit=dh,joint=int(fl and ls==0),dose=dn[j],protected=pn[j]))
        return rows


def guard(start,device,args):
    if time.monotonic()-start>args.hours*3600: raise RuntimeError('time budget exceeded; retain partial outputs')
    if device.type=='cuda' and torch.cuda.max_memory_reserved(device)>args.vram_gib*2**30: raise RuntimeError('VRAM reserve budget exceeded')


def run(args):
    device=torch.device(args.device);out=args.out;out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    fits=FITS[:1] if args.smoke else FITS; roots=2 if args.smoke else 64; n=4 if args.smoke else 16
    steps=2 if args.smoke else args.writer_steps; es=2 if args.smoke else args.editor_steps; bs=4 if args.smoke else args.batch
    meta=dict(stage='smoke' if args.smoke else 'development',torch=torch.__version__,device=str(device),fits=list(fits),roots=roots,n=n,writer_steps=steps,editor_steps=es,batch=bs,completed=[])
    def save_meta(): (out/'meta.json').write_text(json.dumps(meta,indent=2)+'\n')
    save_meta()
    with (out/'rows.jsonl').open('w') as sink:
        for fit in fits:
            dose=None
            for mode in ('control','retention'):
                torch.manual_seed(fit);m=Writer('ridge',2).to(device);opt=torch.optim.AdamW(m.parameters(),lr=.003)
                for step in range(steps):
                    z=episode(200000+10000*fit+step,bs,device);h=HORIZONS[step%3];w=prefix(m,z);f=suffix(m,w,z,h)
                    t=target_key(z);l=old.loss(m.readout(f,z['q']),labels(z,h))
                    if mode=='retention':l=l+F.cross_entropy(target_logits(m,f,t),z['orig'])
                    opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();guard(start,device,args)
                m.eval();m.requires_grad_(False); del opt
                if dose is None:
                    with torch.no_grad():
                        ds=[]
                        for j in range(2 if args.smoke else 16):
                            z=episode(3000000+1000*fit+j,16,device,True);t,p,x=geometry(z);w=prefix(m,z)
                            ds.append(donor(m,z,w,t,x)[2].norm(dim=(-2,-1)))
                        dose=float(torch.cat(ds).median());assert dose>0
                eds={}
                for arm,jepa in [('editor',0.),('jepa',.1)]:
                    torch.manual_seed(fit+500);ed=Editor().to(device);opt=torch.optim.AdamW(ed.parameters(),lr=.003)
                    for step in range(es):
                        z=episode(4000000+10000*fit+step,bs,device);h=HORIZONS[step%3]
                        l=editor_loss(m,ed,z,h,dose,jepa);opt.zero_grad();l.backward();nn.utils.clip_grad_norm_(ed.parameters(),1.);opt.step();guard(start,device,args)
                    eds[arm]=ed.eval();del opt
                ck=out/f'{fit}_{mode}.pt';torch.save(dict(writer=m.state_dict(),**{a:e.state_dict() for a,e in eds.items()}),ck)
                for root in range(82000,82000+roots):
                    z=episode(root,n,device,True)
                    for h in HORIZONS:
                        for row in audit(m,eds,z,h,dose,root):sink.write(json.dumps(dict(fit=fit,writer=mode,**row),sort_keys=True)+'\n')
                        sink.flush();guard(start,device,args)
                info=dict(fit=fit,writer=mode,dose=dose,checkpoint=ck.name,sha256=hashlib.sha256(ck.read_bytes()).hexdigest());meta['completed'].append(info);save_meta();print(info,flush=True)
    meta['elapsed_s']=time.monotonic()-start;meta['peak_reserved_bytes']=torch.cuda.max_memory_reserved(device) if device.type=='cuda' else None;save_meta()


def test():
    torch.manual_seed(19);m=Writer('ridge',2);z=episode(700,4,'cpu',True);t,p,x=geometry(z);w=prefix(m,z)
    assert torch.allclose((t*x).sum(-1),torch.ones(4),atol=1e-5) and (x.unsqueeze(-2)@p).abs().max()<1e-5
    _,ref=m(z['k'][:,:6],z['v'][:,:6],z['q'],True);assert torch.equal(suffix(m,w,z,3),ref)
    assert torch.equal(labels(z,6)[torch.arange(4),z['idx']],z['orig'])
    m.requires_grad_(False);e=Editor();l=editor_loss(m,e,z,3,.5,.1);l.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in e.parameters())
    R=torch.linalg.qr(torch.randn(12,12)).Q;assert torch.allclose(e(w,t,z['desired'],3)[0],e(w@R.mT,t@R.mT,z['desired'],3)[0],atol=1e-5)
    rows=audit(m,{'editor':e,'jepa':e},z,3,.5,700);assert len(rows)==4*len(ARMS)*2
    assert all(abs(r['dose']-.5)<2e-5 and r['protected']<2e-5 for r in rows if r['arm'] not in ('natural','identity'))
    print('PASS: labels, suffix parity, geometry, gradients, gauge, matched-dose controls',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('run'));p.add_argument('--device',default='cpu');p.add_argument('--writer-steps',type=int,default=192);p.add_argument('--editor-steps',type=int,default=128);p.add_argument('--batch',type=int,default=16);p.add_argument('--hours',type=float,default=3.5);p.add_argument('--vram-gib',type=float,default=3.4);p.add_argument('--test-only',action='store_true');p.add_argument('--smoke',action='store_true');args=p.parse_args();torch.set_num_threads(1);test()
    if not args.test_only:run(args)
