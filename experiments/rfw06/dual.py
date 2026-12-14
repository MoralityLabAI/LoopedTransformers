"""RFW-06B: target and output slots, with independent mutable write path."""
import argparse,json,time
from pathlib import Path
import torch
from torch.nn import functional as F
from gym import Model,world,labels,unit,FITS,H,sha,simulate

ARMS=('ridge','one_slot','two_slot','two_wrong','two_random1','two_random2')

class Dual(Model):
    def __init__(self):super().__init__('sidecar');self.d=10
    def payload(self):return 4*16*self.d+8+2*4*16


def dual_sim(m,z,q,k,t,w,slot,h,trace=False):
    outs={};ops=[];output=slot.new_zeros(slot.shape);i=torch.arange(len(w))
    for j in range(h):
        p=m.operation(slot,z['op'][:,j]);ops.append(p)
        output=p.softmax(-1)@m.code.weight
        w=m.write(w,k[:,j+3,1:],F.one_hot(z['v'][:,j+3,1:],8).float())
        if trace and j+1 in H:
            pred=m.read_all(w,q);pred[i,z['out']]=m.decode(output)
            outs[j+1]=(pred,m.decode(slot),p)
    return w,output,ops,outs


def train(fit):
    torch.manual_seed(fit);m=Dual();opt=torch.optim.AdamW(m.parameters(),lr=.003)
    for step in range(256):
        h=(1,3,6)[step%3];z=world(11_000_000+fit*10000+step,32,h);q,k,t=m.inputs(z);w=m.prefix(z,k);s=m.read(w,t)
        wf,out,ops,_=dual_sim(m,z,q,k,t,w,s,h);y=labels(z,h);mask=(torch.arange(20)[None,:]==z['target'][:,None])|(torch.arange(20)[None,:]==z['out'][:,None]);yo=y[torch.arange(len(y)),z['out']]
        loss=F.cross_entropy(m.read_all(wf,q).flatten(0,1),y.masked_fill(mask,-100).flatten())+2*F.cross_entropy(m.decode(s),z['orig'])+F.cross_entropy(m.decode(out),yo)
        loss+=torch.stack([F.cross_entropy(p,z['orig']^z['op'][:,j]) for j,p in enumerate(ops)]).mean()
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    return m.eval().requires_grad_(False)


@torch.no_grad()
def audit(models,z,roots,n,dose):
    trajectories={};rows=[];i=torch.arange(len(z['q']));noise1=[];noise2=[]
    for root in roots:
        rng=torch.Generator().manual_seed(root+60_000_000);noise1.append(torch.randn(n,16,generator=rng));noise2.append(torch.randn(n,16,generator=rng))
    r1,r2=torch.cat(noise1),torch.cat(noise2)
    from gym import direction
    for mode,m in models.items():
        q,k,t=m.inputs(z);w=m.prefix(z,k);s=m.read(w,t);c0=m.decode(s).argmax(-1)
        def margin(c):
            v=m.decode.weight[c]-m.decode.weight[c0];return torch.where(v.norm(dim=-1,keepdim=True)>1e-8,v,m.decode.weight[c])
        def rollout(w,s):
            if mode=='two_slot':return dual_sim(m,z,q,k,t,w,s,max(H),True)[3]
            return simulate(m,z,q,k,t,w,s,'sidecar' if mode=='one_slot' else 'plain',max(H),True)[2]
        base=rollout(w,s)
        if mode=='ridge':ref={h:base[h][0].argmax(-1) for h in H}
        dirs={mode:margin(z['desired'])}
        if mode=='two_slot':dirs.update(two_wrong=margin(z['wrong']),two_random1=r1,two_random2=r2)
        for arm,v in dirs.items():
            d=dose*unit(v);assert (d.norm(dim=-1)-dose).abs().max()<5e-5
            if mode=='ridge':
                x,p=direction(q,t,z);delta=d.unsqueeze(-1)*x.unsqueeze(-2);assert (delta@p).abs().max()<5e-5
                we=w+delta;se=m.read(we,t)
            else:we=w;se=s+d
            edited=rollout(we,se)
            initial=(c0==z['orig'])&(m.decode(se).argmax(-1)==z['desired'])
            if mode=='two_slot':
                wb,_,_,_=dual_sim(m,z,q,k,t,w,s,max(H));wf,_,_,_=dual_sim(m,z,q,k,t,we,se,max(H));assert torch.equal(wb,wf)
            for h in H:
                y=labels(z,h);ye=labels(z,h,True);other=y!=-100;other[i,z['target']]=False;other[i,z['out']]=False;den=other.sum(-1)
                b,bt,bo=base[h];f,ft,fo=edited[h];bp=b.argmax(-1);fp=f.argmax(-1);out0=bp[i,z['out']]==y[i,z['out']];out1=fp[i,z['out']]==ye[i,z['out']];flip=out0&out1
                op_pair=(bo.argmax(-1)==y[i,z['out']])&(fo.argmax(-1)==ye[i,z['out']]);storage=(bt.argmax(-1)==z['orig'])&(ft.argmax(-1)==z['desired'])
                lost=((bp==y)&other&(fp!=y)).sum(-1);total=((ref[h]==y)&other&(fp!=y)).sum(-1);ok=((fp==y)&other).sum(-1);bok=((bp==y)&other).sum(-1)
                if mode=='two_slot':assert (bp[other]==fp[other]).all() and not lost.any()
                arr=torch.stack((flip.int(),out0.int(),out1.int(),op_pair.int(),storage.int(),initial.int(),lost,total,den,ok,bok),-1).tolist()
                for j,r in enumerate(arr):rows.append(dict(root=roots[j//n],case=j%n,h=h,arm=arm,**dict(zip(('flip','base_program','edited_program','op_pair','storage_pair','initial_flip','lost','total_lost','den','other_correct','base_other_correct'),r)),dose=float(d[j].norm())))
    return rows


def run(parent,out,fit):
    torch.set_num_threads(1);out.mkdir(parents=True,exist_ok=False);start=time.monotonic();p=parent/f'dev{fit}';meta=json.loads((p/'meta.json').read_text());dose=meta['checkpoints'][0]['dose'];models={};source={}
    for mode,old in [('ridge','ridge'),('one_slot','sidecar')]:
        ck=p/f'{fit}_{old}.pt';m=Model(old);m.load_state_dict(torch.load(ck,weights_only=True));models[mode]=m.eval().requires_grad_(False);source[mode]=sha(ck)
    models['two_slot']=train(fit);ck=out/f'{fit}_dual.pt';torch.save(models['two_slot'].state_dict(),ck)
    assert {m.payload() for m in models.values()}=={776} and len({sum(p.numel() for p in m.parameters()) for m in models.values()})==1
    with (out/'rows.jsonl').open('w') as f:
        for root in range(86000,86064,8):
            roots=list(range(root,root+8));zs=[world(r,16,24,True) for r in roots];z={key:torch.cat([zz[key] for zz in zs]) for key in zs[0]}
            for r in audit(models,z,roots,16,dose):f.write(json.dumps(dict(fit=fit,**r),sort_keys=True)+'\n')
    info=dict(fit=fit,stage='development_only',confirmation_authorized=False,dose=dose,checkpoint=ck.name,sha256=sha(ck),source_checkpoints=source,payload=776,elapsed_s=time.monotonic()-start)
    (out/'meta.json').write_text(json.dumps(info,indent=2,sort_keys=True)+'\n');print(info,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,default=Path('.'));p.add_argument('--out',type=Path,required=True);p.add_argument('--fit',type=int,choices=FITS,required=True);a=p.parse_args();run(a.parent,a.out,a.fit)
