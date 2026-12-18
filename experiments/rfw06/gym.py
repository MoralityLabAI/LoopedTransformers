"""RFW-06A: equal-payload two-plane recurrent memory with a learned XOR consumer."""
import argparse, hashlib, json, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

FITS=(19,29,39); H=(1,3,6,12,24); MODES=('ridge','projected','orthogonal','sidecar')
LANES={'ridge':('ridge','posthoc_projection'), 'projected':('projected','projected_bypass'),
       'orthogonal':('orthogonal',), 'sidecar':('sidecar','sidecar_bypass','sidecar_wrong','sidecar_random1','sidecar_random2')}


def unit(x):return F.normalize(x,dim=-1,eps=1e-8)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def world(seed,n,h=24,shared=False):
    r=torch.Generator().manual_seed(seed); b=1 if shared else n
    centers=unit(torch.randn(b,4,12,generator=r));q=unit(centers[:,torch.arange(20)%4]+.65*torch.randn(b,20,12,generator=r)).expand(n,-1,-1).clone()
    order=torch.rand(n,20,generator=r).argsort(-1);target=order[:,0];out=order[:,1]
    mask=torch.zeros(n,20,dtype=torch.bool);mask.scatter_(1,order[:,:2],True)
    scores=torch.rand(n,3+h,20,generator=r).masked_fill(mask[:,None,:],2.)
    a=scores.argsort(-1)[...,:4].clone();a[:,2,0]=target;a[:,3:,0]=out[:,None]
    v=torch.randint(8,a.shape,generator=r);orig=v[:,2,0];desired=(orig+torch.randint(1,8,(n,),generator=r))%8
    wrong=(desired+1)%8;wrong=torch.where(wrong==orig,(wrong+1)%8,wrong)
    op=torch.randint(8,(n,h),generator=r)
    assert not (a[:,3:]==target[:,None,None]).any() and (a[:,3:,0]==out[:,None]).all()
    return dict(q=q,a=a,v=v,target=target,out=out,orig=orig,desired=desired,wrong=wrong,op=op,
                noise=.04*torch.randn(n,3+h,4,12,generator=r))


def labels(z,h,edited=False):
    y=torch.full(z['q'].shape[:2],-100,dtype=torch.long);v=z['v'].clone()
    if edited:v[:,2,0]=z['desired']
    for j in range(3+h):
        value=v[:,j].clone()
        if j>=3:value[:,0]=v[:,2,0]^z['op'][:,j-3]
        y.scatter_(1,z['a'][:,j],value)
    return y


class Model(nn.Module):
    def __init__(self,mode):
        super().__init__();self.mode=mode;self.d=11 if mode=='sidecar' else 12
        self.key=nn.Parameter(torch.eye(12)+.02*torch.randn(12,12));self.code=nn.Embedding(8,16)
        self.decode=nn.Linear(16,8);self.consumer=nn.Sequential(nn.Linear(24,64),nn.GELU(),nn.Linear(64,64),nn.GELU(),nn.Linear(64,8));self.gate=nn.Parameter(torch.tensor(1.))
    def keys(self,q):return unit((q@self.key)[:,:,:self.d])
    def read(self,w,t):return (w@t.unsqueeze(-1)).squeeze(-1)
    def read_all(self,w,q):return self.decode((w@q.mT).mT)
    def inputs(self,z):
        n=len(z['q']);q=self.keys(z['q']);a=z['a'];raw=z['q'].gather(1,a.reshape(n,-1,1).expand(-1,-1,12)).reshape(*a.shape,12)
        k=unit(((raw+z['noise'])@self.key)[...,:self.d]);t=q[torch.arange(n),z['target']];return q,k,t
    def write(self,w,k,prob,t=None):
        a=k.mT;e=(self.code.weight.mT@prob.mT-w@a)*self.gate.sigmoid();b=(e@a.mT).norm(dim=(-2,-1),keepdim=True)
        if t is not None:
            Q=torch.eye(self.d)-t.unsqueeze(-1)*t.unsqueeze(-2);a=Q@a
        d=torch.linalg.solve(a.mT@a+.1*torch.eye(a.shape[-1]),e.mT).mT@a.mT
        if t is not None:d=d@Q
        return w+d*(b/d.norm(dim=(-2,-1),keepdim=True).clamp_min(1e-8)).clamp(max=1)
    def prefix(self,z,k,donor=False):
        w=k.new_zeros(len(k),16,self.d);v=z['v'].clone()
        if donor:v[:,2,0]=z['desired']
        for j in range(3):w=self.write(w,k[:,j],F.one_hot(v[:,j],8).float())
        return w
    def operation(self,read,op):return self.consumer(torch.cat((read,F.one_hot(op,8).float()),-1))
    def payload(self):return 4*16*self.d+8+(4*16 if self.mode=='sidecar' else 0)


def simulate(m,z,q,k,t,w,slot,policy,h,trace=False):
    outs={};ops=[];protect=policy=='projected';use_slot=policy=='sidecar'
    for j in range(h):
        r=slot if use_slot else m.read(w,t);p=m.operation(r,z['op'][:,j]);ops.append(p)
        values=torch.cat((p.softmax(-1)[:,None,:],F.one_hot(z['v'][:,j+3,1:],8).float()),1)
        w=m.write(w,k[:,j+3],values,t if protect else None)
        if trace and j+1 in H:outs[j+1]=(m.read_all(w,q),m.decode(slot if use_slot else m.read(w,t)),p)
    return w,ops,outs


def train(mode,fit,steps,batch):
    torch.manual_seed(fit);m=Model(mode);opt=torch.optim.AdamW(m.parameters(),lr=.003)
    for step in range(steps):
        h=(1,3,6)[step%3];z=world(11_000_000+fit*10000+step,batch,h);q,k,t=m.inputs(z);w=m.prefix(z,k);s=m.read(w,t)
        policy='sidecar' if mode=='sidecar' else ('projected' if mode in ('projected','orthogonal') else 'plain')
        wf,ops,_=simulate(m,z,q,k,t,w,s,policy,h);y=labels(z,h);target=z['orig'];idx=torch.arange(batch)
        logits=m.read_all(wf,q);r=s if policy=='sidecar' else m.read(wf,t)
        # Designated target read is slot-selected for sidecar. Other readouts use the matrix.
        loss=F.cross_entropy(logits.flatten(0,1),y.masked_fill(torch.arange(20)[None,:]==z['target'][:,None],-100).flatten())
        loss=loss+F.cross_entropy(m.decode(r),target)+F.cross_entropy(m.decode(s),target)
        loss=loss+torch.stack([F.cross_entropy(p,target^z['op'][:,j]) for j,p in enumerate(ops)]).mean()
        if mode=='orthogonal':
            # Penalize protected/mutable key coherence; same slow parameters, different objective.
            cos=(q@t.unsqueeze(-1)).squeeze(-1);mask=torch.arange(20)[None,:]!=z['target'][:,None]
            loss=loss+2*(cos.square()*mask).sum()/mask.sum()
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    return m.eval().requires_grad_(False)


@torch.no_grad()
def calibration(m,fit):
    values=[]
    for j in range(16):
        z=world(12_000_000+fit*1000+j,16,1,True);q,k,t=m.inputs(z);w=m.prefix(z,k);d=m.prefix(z,k,True)-w
        values.append(m.read(d,t).norm(dim=-1))
    return float(torch.cat(values).median())


def direction(q,t,z):
    n=len(q);i=torch.arange(n);p=q[i[:,None],z['a'][:,2,1:]].mT;eye=torch.eye(q.shape[-1]);Q=eye-p@torch.linalg.pinv(p,rtol=1e-6)
    mask=labels(z,0)!=-100;mask[i,z['target']]=False;u=q*mask.unsqueeze(-1)
    x=Q@torch.linalg.solve(eye+10*Q@u.mT@u@Q,Q@t.unsqueeze(-1))
    assert (t.unsqueeze(-2)@x>1e-7).all();return unit(x.squeeze(-1)),p


@torch.no_grad()
def audit(m,z,root,dose,reference=None,root_ids=None,cases_per_root=None):
    q,k,t=m.inputs(z);w=m.prefix(z,k);s=m.read(w,t);n=len(w);i=torch.arange(n);x,p=direction(q,t,z)
    c0=m.decode(s).argmax(-1)
    def margin(c):
        v=m.decode.weight[c]-m.decode.weight[c0];return torch.where(v.norm(dim=-1,keepdim=True)>1e-8,v,m.decode.weight[c])
    if root_ids is None:root_ids=[root];cases_per_root=n
    noise1=[];noise2=[]
    for rid in root_ids:
        rng=torch.Generator().manual_seed(rid+60_000_000)
        noise1.append(torch.randn(cases_per_root,16,generator=rng));noise2.append(torch.randn(cases_per_root,16,generator=rng))
    directions={'desired':margin(z['desired']),'wrong':margin(z['wrong']),'random1':torch.cat(noise1),'random2':torch.cat(noise2)}
    policies={a:('sidecar' if a.startswith('sidecar') and a!='sidecar_bypass' else 'projected' if a in ('posthoc_projection','projected','orthogonal') else 'plain') for a in LANES[m.mode]}
    trajectories={};init={};doses={}
    # Each lane's unedited trajectory uses the same policy as its edited one.
    for a,policy in policies.items():
        name=a.removeprefix('sidecar_');v=dose*unit(directions[name if name in ('wrong','random1','random2') else 'desired'])
        if policy=='sidecar':we=w;se=s+v;actual=v.norm(dim=-1)
        else:delta=v.unsqueeze(-1)*x.unsqueeze(-2);we=w+delta;se=m.read(we,t);actual=delta.norm(dim=(-2,-1));assert (delta@p).abs().max()<5e-5
        assert (actual-dose).abs().max()<5e-5
        init[a]=((c0==z['orig'])&(m.decode(se).argmax(-1)==z['desired']))
        doses[a]=actual
        if policy not in trajectories:trajectories[policy]=simulate(m,z,q,k,t,w,s,policy,max(H),True)[2]
        trajectories[a+'__edit']=simulate(m,z,q,k,t,we,se,policy,max(H),True)[2]
    if m.mode=='ridge':reference={h:trajectories['plain'][h][0].argmax(-1) for h in H}
    rows=[]
    for a,policy in policies.items():
        for h in H:
            y=labels(z,h);ye=labels(z,h,True);other=y!=-100;other[i,z['target']]=False;other[i,z['out']]=False;den=other.sum(-1)
            b,bt,bo=trajectories[policy][h];f,ft,fo=trajectories[a+'__edit'][h];bp=b.argmax(-1);fp=f.argmax(-1)
            out0=bp[i,z['out']]==y[i,z['out']];out1=fp[i,z['out']]==ye[i,z['out']];flip=out0&out1
            op0=bo.argmax(-1)==y[i,z['out']];op1=fo.argmax(-1)==ye[i,z['out']]
            storage=(bt.argmax(-1)==z['orig'])&(ft.argmax(-1)==z['desired']);lost=((bp==y)&other&(fp!=y)).sum(-1);total=((reference[h]==y)&other&(fp!=y)).sum(-1)
            other_ok=((fp==y)&other).sum(-1);base_ok=((bp==y)&other).sum(-1)
            arr=torch.stack((flip.int(),out0.int(),out1.int(),(op0&op1).int(),storage.int(),init[a].int(),lost,total,den,other_ok,base_ok),-1).tolist()
            for j,r in enumerate(arr):rows.append(dict(root=root_ids[j//cases_per_root],case=j%cases_per_root,h=h,arm=a,**dict(zip(('flip','base_program','edited_program','op_pair','storage_pair','initial_flip','lost','total_lost','den','other_correct','base_other_correct'),r)),dose=float(doses[a][j])))
    return rows,reference


def test():
    torch.manual_seed(19);z=world(5,4,24,True);i=torch.arange(4)
    for h in H:
        y=labels(z,h);ye=labels(z,h,True);assert torch.equal(y[i,z['out']],z['orig']^z['op'][:,h-1]);assert torch.equal(ye[i,z['out']],z['desired']^z['op'][:,h-1]);assert (y[i,z['out']]!=ye[i,z['out']]).all()
    reference=None;total=0
    for mode in MODES:
        m=Model(mode).eval();assert m.payload()==776;q,k,t=m.inputs(z);w=m.prefix(z,k);slot=m.read(w,t)
        wf,_,_=simulate(m,z,q,k,t,w,slot,'projected',24);assert (m.read(wf,t)-slot).abs().max()<5e-5
        if mode=='sidecar':
            a=slot.clone();simulate(m,z,q,k,t,w,slot,'sidecar',24);assert torch.equal(a,slot)
        rows,reference=audit(m,z,5,.7,reference);total+=len(rows)
    assert total==4*5*sum(map(len,LANES.values()));print('PASS: byte accounting, XOR label oracle, exact projection, sidecar immutability, dose and all-lane grid',flush=True)


def run(out,steps,roots,n,fits,batch,root_batch=8,reuse=None):
    out.mkdir(parents=True,exist_ok=False);start=time.monotonic();meta=dict(stage='development_only',confirmation_authorized=False,torch=str(torch.__version__),fits=list(fits),steps=steps,batch=batch,roots=roots,n=n,checkpoints=[])
    with (out/'rows.jsonl').open('w') as sink:
        for fit in fits:
            models={}
            for mode in MODES:
                if reuse is not None and (reuse/f'{fit}_{mode}.pt').exists():
                    m=Model(mode);m.load_state_dict(torch.load(reuse/f'{fit}_{mode}.pt',weights_only=True));models[mode]=m.eval().requires_grad_(False)
                else:models[mode]=train(mode,fit,steps,batch)
            dose=calibration(models['ridge'],fit);assert dose>0
            for mode,m in models.items():
                ck=out/f'{fit}_{mode}.pt';torch.save(m.state_dict(),ck);meta['checkpoints'].append(dict(fit=fit,mode=mode,path=ck.name,sha256=sha(ck),params=sum(p.numel() for p in m.parameters()),payload=m.payload(),dose=dose))
            for root in range(85000,85000+roots,root_batch):
                root_ids=list(range(root,min(root+root_batch,85000+roots)));zs=[world(r,n,24,True) for r in root_ids]
                z={key:torch.cat([zz[key] for zz in zs]) for key in zs[0]};ref=None
                for mode,m in models.items():
                    rows,ref=audit(m,z,root,dose,ref,root_ids,n)
                    for r in rows:sink.write(json.dumps(dict(fit=fit,**r),sort_keys=True)+'\n')
                sink.flush()
            meta['elapsed_s']=time.monotonic()-start;(out/'meta.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n');print(f'fit {fit} completed in {meta["elapsed_s"]:.2f}s, dose {dose:.5f}',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('run'));p.add_argument('--test-only',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--threads',type=int,default=1);p.add_argument('--fit',type=int,choices=FITS);p.add_argument('--root-batch',type=int,default=8);p.add_argument('--reuse',type=Path);a=p.parse_args();torch.set_num_threads(a.threads);test()
    if not a.test_only:run(a.out,2 if a.smoke else 256,2 if a.smoke else 64,4 if a.smoke else 16,(a.fit,) if a.fit else FITS[:1] if a.smoke else FITS,4 if a.smoke else 32,a.root_batch,a.reuse)
