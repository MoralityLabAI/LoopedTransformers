"""RFW-05: CPU-only protected recurrent writes, exposed development roots."""
import argparse
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

spec=importlib.util.spec_from_file_location('rfw04',Path(__file__).resolve().parent.parent/'rfw04'/'gym.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
old=prev.old
FITS=(19,29,39)
H=(1,3,6,12,24)
ARMS=('plain','hard_post','hard_ridge','soft_half','polar_projected','dose_plain','wrong','random1','random2')


def proj(p):
    """Orthogonal complement of columns; SVD rank tolerance is explicit."""
    eye=torch.eye(p.shape[-2],dtype=p.dtype,device=p.device)
    if p.shape[-1]==0:return eye.expand(*p.shape[:-2],*eye.shape).clone()
    rank=torch.linalg.matrix_rank(p,rtol=1e-6)
    Q=eye-p@torch.linalg.pinv(p,rtol=1e-6)
    return torch.where((rank==p.shape[-2])[...,None,None],torch.zeros_like(Q),Q)


def ridge(a,e):
    return torch.linalg.solve(a.mT@a+.1*torch.eye(a.shape[-1],dtype=a.dtype,device=a.device),e.mT).mT@a.mT


def update(a,e,Q=None,mode='plain'):
    g=e@a.mT;b=g.norm(dim=(-2,-1),keepdim=True)
    if mode=='delta':return g
    if mode=='hard_ridge':return old.cap(ridge(Q@a,e)@Q,b)
    if mode=='polar_projected':return old.cap(old.polar(g@Q)@Q,b,True)
    d=old.cap(ridge(a,e),b)
    if mode=='hard_post':return d@Q
    if mode=='soft_half':return .5*d+.5*(d@Q)
    if mode=='plain':return d
    raise ValueError(mode)


def episode(seed,n,packets=27,shared=True):
    k,v,q,_,a=old.batch(seed,n,packets=packets,shared=shared)
    rng=torch.Generator().manual_seed(seed+30_000_000)
    reserved=a[:,2,:].clone();idx=reserved[:,0];i=torch.arange(n)
    scores=torch.rand(n,packets-3,20,generator=rng)
    scores.scatter_(2,reserved[:,None,:].expand(-1,packets-3,-1),2.)
    a[:,3:]=scores.argsort(-1)[...,:4]
    ks=q.gather(1,a[:,3:].reshape(n,-1,1).expand(-1,-1,12)).reshape(n,packets-3,4,12)
    k[:,3:]=old.unit(ks+.04*torch.randn(ks.shape,generator=rng))
    orig=v[:,2,0];desired=(orig+torch.randint(1,8,(n,),generator=rng))%8
    assert not (a[:,3:,:,None]==reserved[:,None,None,:]).any()
    return dict(k=k,v=v,q=q,a=a,idx=idx,orig=orig,desired=desired,reserved=reserved)


def packet(m,w,k,v,Q=None,mode='plain',schedule=None):
    a=k.mT;h=m.key_in(k)+m.value(v);doses=[]
    for j in range(m.loops):
        h=m.block(h+m.read((w@a).mT));e=(m.target(h).mT-w@a)*m.gate(h).sigmoid().mT
        d=update(a,e,Q,mode)
        if schedule is not None:
            # Controlled norm-matched lane. Can exceed this trajectory's natural cap.
            b=schedule[j];norm=d.norm(dim=(-2,-1),keepdim=True)
            if ((norm<1e-9)&(b>1e-7)).any():raise RuntimeError('unmatched zero direction')
            d=old.cap(d,b,True)
            if (d.norm(dim=(-2,-1),keepdim=True)-b).abs().max()>5e-5:raise RuntimeError('dose mismatch')
        doses.append(d.norm(dim=(-2,-1),keepdim=True));w=w+d
    return w,doses


def train(fit,mode,steps):
    torch.manual_seed(fit);m=old.Writer('delta' if mode=='delta' else 'ridge',2);opt=torch.optim.AdamW(m.parameters(),lr=.003)
    for step in range(steps):
        h=(1,3,6)[step%3];z=episode(6_000_000+fit*10000+step,16,3+h,False)
        w=z['q'].new_zeros(16,16,12)
        for j in range(3+h):w,_=packet(m,w,z['k'][:,j],z['v'][:,j],mode='delta' if mode=='delta' else 'plain')
        l=old.loss(m.readout(w,z['q']),prev.labels(z,h))
        if mode=='retention':l=l+F.cross_entropy(prev.target_logits(m,w,prev.target_key(z)),z['orig'])
        opt.zero_grad();l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    return m.eval().requires_grad_(False)


def pre(m,z,mode):
    w=z['q'].new_zeros(len(z['q']),16,12)
    for j in range(3):w,_=packet(m,w,z['k'][:,j],z['v'][:,j],mode=mode)
    return w


@torch.no_grad()
def dose_calibrate(m,fit,mode):
    ds=[]
    for s in range(16):
        z=episode(7_000_000+fit*1000+s,16,4);w=pre(m,z,mode);t,_,x=prev.geometry(z)
        vd=z['v'].clone();vd[:,2,0]=z['desired'];zd=dict(z,v=vd)
        d=pre(m,zd,mode)-w;r=prev.target_read(d,t)
        ds.append(old.cap(r.unsqueeze(-1)*x.unsqueeze(-2),d.norm(dim=(-2,-1),keepdim=True)).norm(dim=(-2,-1)))
    return float(torch.cat(ds).median())


@torch.no_grad()
def audit(m,z,dose,root,mode):
    n=len(z['q']);i=torch.arange(n);q=z['q'];t,_,x=prev.geometry(z);Q=proj(t.unsqueeze(-1));w=pre(m,z,mode)
    base=m.readout(w,q).argmax(-1);u=m.decode.weight[z['desired']]-m.decode.weight[base[i,z['idx']]]
    u=torch.where(u.norm(dim=-1,keepdim=True)>1e-8,u,m.decode.weight[z['desired']]);d=prev.edit(u,x,dose)
    w0=torch.cat((w,w+d));tt=torch.cat((t,t));qq=torch.cat((q,q));idx=z['idx'];rng=torch.Generator().manual_seed(root+40_000_000)
    def twice(x):return torch.cat((x,x))
    qs={'hard_post':Q,'hard_ridge':Q,'soft_half':Q,'polar_projected':Q,'wrong':proj(q[i,z['reserved'][:,1]].unsqueeze(-1)),
        'random1':proj(old.unit(torch.randn(t.shape,generator=rng)).unsqueeze(-1)),
        'random2':proj(old.unit(torch.randn(t.shape,generator=rng)).unsqueeze(-1))}
    arms=ARMS if mode=='plain' else ('plain',)
    states={a:w0.clone() for a in arms};rows=[];auth=[];initial=prev.target_read(w0,tt)
    initial_flip=(base[i,idx]==z['orig'])&(m.readout(w+d,q).argmax(-1)[i,idx]==z['desired'])
    if 'hard_ridge' in states:
        # Separate release trajectory, initially identical to the hard-protected lane.
        release=w0.clone();locked=w0.clone();new=(z['desired']+1)%8
    for step in range(1,25):
        k=twice(z['k'][:,step+2]);v=twice(z['v'][:,step+2]);schedule=None
        if 'hard_ridge' in states:
            if step==13:release=states['hard_ridge'].clone();locked=release.clone()
            states['hard_ridge'],schedule=packet(m,states['hard_ridge'],k,v,twice(Q),'hard_ridge')
        for arm in arms:
            if arm=='hard_ridge':continue
            matched=arm in ('dose_plain','wrong','random1','random2')
            op='plain' if arm in ('plain','dose_plain') else ('hard_ridge' if matched else arm)
            if mode=='delta':op='delta'
            states[arm],_=packet(m,states[arm],k,v,twice(qs[arm]) if arm in qs else None,op,schedule if matched else None)
        if 'hard_ridge' in states and step>=13:
            if step==13:
                # Explicit release/rebind packet: exact target key, new class, three ordinary writes.
                # Packet contents identical in the release and locked paths.
                kk=k.clone();vv=v.clone();kk[:,0]=tt;vv[:,0]=twice(new)
                before=prev.target_read(locked,tt)
                release,_=packet(m,release,kk,vv,mode='plain');locked,_=packet(m,locked,kk,vv,twice(Q),'hard_ridge')
                release_read=prev.target_read(release,tt);locked_read=prev.target_read(locked,tt)
                lock_drift=(locked_read-before).abs().amax(-1)
            else:
                release,_=packet(m,release,k,v,twice(Q),'hard_ridge');locked,_=packet(m,locked,k,v,twice(Q),'hard_ridge')
            if step in (13,24):
                pr=m.readout(release,qq).argmax(-1);pl=m.readout(locked,qq).argmax(-1);ii=torch.arange(2*n);ix=twice(idx);target=twice(new)
                for j in range(n):
                    j2=j+n;auth.append(dict(root=root,case=j,h=step,released_new=int(pr[j2,ix[j2]]==target[j2]),locked_new=int(pl[j2,ix[j2]]==target[j2]),locked_drift=float(lock_drift[j2]),released_drift=float((prev.target_read(release,tt)[j2]-release_read[j2]).abs().max()),locked_after_drift=float((prev.target_read(locked,tt)[j2]-locked_read[j2]).abs().max())))
        if step not in H:continue
        y=prev.labels(z,step);other=y!=-100;other[i,idx]=False;den=other.sum(-1)
        plain=m.readout(states['plain'],qq).argmax(-1)[:n];plain_correct=(plain==y)&other
        for arm in arms:
            state=states[arm];pred=m.readout(state,qq).argmax(-1);bp,ep=pred[:n],pred[n:]
            bc=bp[i,idx]==z['orig'];dh=ep[i,idx]==z['desired'];fl=bc&dh
            lost=((bp==y)&other&(ep!=y)).sum(-1);total_lost=(plain_correct&(ep!=y)).sum(-1)
            policy_lost=(plain_correct&(bp!=y)).sum(-1)
            drift=(prev.target_read(state,tt)-initial).abs().amax(-1)[n:]
            acc=((ep==y)&other).sum(-1);baseacc=((bp==y)&other).sum(-1)
            for j in range(n):rows.append(dict(root=root,case=j,h=step,arm=arm,flip=int(fl[j]),initial_flip=int(initial_flip[j]),persistent_initial=int(initial_flip[j]&dh[j]),base_correct=int(bc[j]),desired_hit=int(dh[j]),lost=int(lost[j]),total_lost=int(total_lost[j]),policy_lost=int(policy_lost[j]),den=int(den[j]),other_correct=int(acc[j]),base_other_correct=int(baseacc[j]),joint=int(fl[j] and lost[j]==0),read_drift=float(drift[j]),edit_dose=dose))
    return rows,auth


def capacity():
    rows=[]
    for seed in range(64):
        rng=torch.Generator().manual_seed(8_000_000+seed);q=torch.linalg.qr(torch.randn(12,12,generator=rng,dtype=torch.float64)).Q
        k=old.unit(torch.randn(4,12,generator=rng,dtype=torch.float64)).mT;e=torch.randn(16,4,generator=rng,dtype=torch.float64)
        for rank in (0,1,3,6,9,11,12):
            p=q[:,:rank];Q=proj(p);a=Q@k;b=(e@k.mT).norm();d=update(k,e,Q,'hard_ridge');pol=update(k,e,Q,'polar_projected')
            # Exact zero-ridge residual floor for rank-restricted write geometry (no dose cap).
            effective_rank=int(torch.linalg.matrix_rank(a,atol=1e-10,rtol=0));ap=torch.linalg.pinv(a,atol=1e-10,rtol=0)
            floor=float((e-e@ap@a).square().sum()/e.square().sum())
            rows.append(dict(root=seed,rank=rank,free=12-rank,effective_rank=effective_rank,least_residual=floor,ridge_residual=float((d@k-e).square().sum()/e.square().sum()),polar_residual=float((pol@k-e).square().sum()/e.square().sum()),protection=float((d@p).norm()),polar_protection=float((pol@p).norm()),budget_ratio=float(d.norm()/b)))
    return rows


def test():
    torch.manual_seed(3);p=torch.randn(12,3,dtype=torch.float64);Q=proj(p);k=torch.randn(12,4,dtype=p.dtype);e=torch.randn(16,4,dtype=p.dtype)
    assert (Q@p).abs().max()<1e-10 and (Q@Q-Q).abs().max()<1e-10
    for a in ['hard_ridge','hard_post','polar_projected']:
        d=update(k,e,Q,a);assert (d@p).abs().max()<1e-9 and d.norm()<=(e@k.mT).norm()+1e-8
    # Repeated/redundant columns consume rank, not count.
    assert torch.allclose(Q,proj(torch.cat((p,p[:,:1]),-1)),atol=1e-10)
    # Exact free rank and oracle feasibility checks.
    r=capacity();assert len(r)==448 and max(x['protection'] for x in r)<1e-10 and max(x['polar_protection'] for x in r)<1e-10
    assert all(x['effective_rank']==min(4,x['free']) for x in r)
    assert all(x['ridge_residual']>=x['least_residual']-1e-10 for x in r)
    m=old.Writer('ridge',2).eval();z=episode(5,4);w=pre(m,z,'plain');ref=m(z['k'][:,:3],z['v'][:,:3],z['q'],True)[1]
    assert torch.equal(w,ref)
    rr,aa=audit(m,z,.5,5,'plain');assert len(rr)==4*5*9 and len(aa)==8
    assert max(x['read_drift'] for x in rr if x['arm']=='hard_ridge')<5e-5
    assert max(x['locked_after_drift'] for x in aa)<5e-5
    print('PASS: projection, redundant keys, rank/capacity, cap, parent replay, matched dose and release/relock',flush=True)


def run(out,steps,roots,n,fits):
    out.mkdir(parents=True,exist_ok=False);start=time.monotonic();meta=dict(stage='development_only',confirmation_authorized=False,torch=str(torch.__version__),steps=steps,roots=roots,n=n,fits=list(fits),completed=[])
    (out/'capacity.json').write_text(json.dumps(capacity(),indent=2)+'\n')
    with (out/'rows.jsonl').open('w') as f,(out/'authorization.jsonl').open('w') as a:
        for fit in fits:
            dose=None
            for writer in ['control','retention','delta']:
                m=train(fit,writer,steps);mode='delta' if writer=='delta' else 'plain'
                if dose is None:dose=dose_calibrate(m,fit,mode)
                ck=out/f'{fit}_{writer}.pt';torch.save(m.state_dict(),ck)
                for root in range(83000,83000+roots):
                    z=episode(root,n);rr,aa=audit(m,z,dose,root,mode)
                    for r in rr:f.write(json.dumps(dict(fit=fit,writer=writer,**r),sort_keys=True)+'\n')
                    for r in aa:a.write(json.dumps(dict(fit=fit,writer=writer,**r),sort_keys=True)+'\n')
                    f.flush();a.flush()
                meta['completed'].append(dict(fit=fit,writer=writer,dose=dose,sha256=hashlib.sha256(ck.read_bytes()).hexdigest()));meta['elapsed_s']=time.monotonic()-start
                (out/'meta.json').write_text(json.dumps(meta,indent=2)+'\n');print(meta['completed'][-1],meta['elapsed_s'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('run'));p.add_argument('--steps',type=int,default=192);p.add_argument('--roots',type=int,default=64);p.add_argument('--cases',type=int,default=16);p.add_argument('--threads',type=int,default=1);p.add_argument('--test-only',action='store_true');p.add_argument('--smoke',action='store_true');a=p.parse_args();torch.set_num_threads(a.threads);test()
    if not a.test_only:run(a.out,2 if a.smoke else a.steps,2 if a.smoke else a.roots,4 if a.smoke else a.cases,FITS[:1] if a.smoke else FITS)
