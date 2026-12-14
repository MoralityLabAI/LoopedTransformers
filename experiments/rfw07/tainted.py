"""RFW-07B: dynamic value-dependent addresses and integrated release/rebind."""
import argparse,json,time
from pathlib import Path
import torch
from torch.nn import functional as F
from gym import FITS,Model,unit,world,truth,sha,read,direction

H=(1,6,12,13,24)
ARMS=('plain','shadow_u8','shadow_wrong_route')
POLICIES=('authorized','denied')


def select_tag(z,c):return z['pool'].gather(1,(c.long()%2)[:,None]).squeeze(1).to(torch.uint8)


def key_at(m,z,addr,j):
    raw=z['q'][torch.arange(len(addr)),addr.long()]
    return unit((raw+z['noise'][:,j+3,0])@m.key)


def matrix_reset(m,z,w,q,reset):
    tag=select_tag(z,reset)
    return m.write(w,q[torch.arange(len(w)),tag.long()][:,None,:],F.one_hot(reset,8).float()[:,None,:]),tag


def matrix_run(m,z,q,k,w,reset,authorized):
    tag=z['target'].to(torch.uint8);snap={}
    for j in range(24):
        if j==12 and authorized:w,tag=matrix_reset(m,z,w,q,reset)
        p=m.operation(read(m,w,q,tag),z['op'][:,j]);dest=select_tag(z,p.argmax(-1));kk=torch.cat((key_at(m,z,dest,j)[:,None,:],k[:,j+3,1:]),1)
        vv=torch.cat((p.softmax(-1)[:,None,:],F.one_hot(z['v'][:,j+3,1:],8).float()),1)
        w=m.write(w,kk,vv);tag=dest
        snap[j+1]=(w.clone(),m.read_all(w,q).argmax(-1),tag.clone())
    return snap


def lookup(m,w,q,query,t,tc,a,ac):
    # All persistent addresses/codes are uint8; temporary Long casts only for lookup.
    value=read(m,w,q,query)
    value=torch.where((query==t)[:,None],m.code(tc.long()),value)
    value=torch.where(((query==a)&(a!=255))[:,None],m.code(ac.long()),value)
    return value


def rebind(z,t,a,ac,addr,val,authorized):
    # Atomic release/rebind; verify tag belongs to the reserved output pool.
    # Denied writes or invalid destinations are no-ops.
    valid=(addr==z['pool'][:,0])|(addr==z['pool'][:,1]);valid=valid&(addr!=t)&(a!=255)&(val<8)
    allow=valid&authorized
    return torch.where(allow,addr,a),torch.where(allow,val.to(torch.uint8),ac),allow


def pack(w,base_tag,t,tc,a,ac):
    assert w.dtype==torch.float32 and w.shape[1:]==(16,12)
    codes=(base_tag,t,tc,a,ac);assert all(x.dtype==torch.uint8 for x in codes)
    payload=torch.cat((w.contiguous().view(torch.uint8).reshape(len(w),768),torch.stack(codes,1)),1)
    assert payload.shape==(len(w),773)
    # No numerical encode/decode: bytewise lossless state round-trip.
    back=payload[:,:768].contiguous().view(torch.float32).reshape_as(w)
    assert torch.equal(back,w) and all(torch.equal(payload[:,768+i],x) for i,x in enumerate(codes))
    return payload


def shadow_run(m,z,q,k,w0,base,slot,reset,authorized,wrong_route=False):
    t=z['target'].to(torch.uint8);tc=slot.to(torch.uint8);a=torch.full_like(t,255);ac=torch.zeros_like(tc);w=w0;bt=t;out={};reset_receipt=None;stale=0
    for j in range(24):
        if j==12:
            olda=a.clone();oldc=ac.clone();addr=select_tag(z,reset)
            a,ac,allow=rebind(z,t,a,ac,addr,reset,authorized)
            assert bool(allow.all())==authorized
            # Attempt an invalid destination even with authorization, must reject.
            bad_a,bad_c,bad_allow=rebind(z,t,a,ac,t,reset,True)
            assert not bad_allow.any() and torch.equal(a,bad_a) and torch.equal(ac,bad_c)
            if authorized:
                assert torch.equal(ac.long(),reset) and torch.equal(a,addr)
                # Released stale address resolves to matrix if distinct from new tag.
                moved=olda!=a
                if moved.any():assert torch.equal(lookup(m,w,q,olda,t,tc,a,ac)[moved],read(m,w,q,olda)[moved])
                # Shadow matrix follows the same original reset event.
                w,bt=matrix_reset(m,z,w,q,reset)
            else:assert torch.equal(a,olda) and torch.equal(ac,oldc)
            reset_receipt=(allow.clone(),(a!=olda),oldc,ac.clone())
        query=t if j==0 else a
        if wrong_route and j==0:query=z['pool'][:,0].to(torch.uint8)
        p=m.operation(lookup(m,w,q,query,t,tc,a,ac),z['op'][:,j]);newc=p.argmax(-1).to(torch.uint8);dest=select_tag(z,newc)
        olda=a;a=dest;ac=newc
        # Independently advance the unedited shadow from its own cursor and W.
        # Reference snapshots are audit-only and never drive this recurrence.
        bp=m.operation(read(m,w,q,bt),z['op'][:,j]);bt=select_tag(z,bp.argmax(-1))
        kk=torch.cat((key_at(m,z,bt,j)[:,None,:],k[:,j+3,1:]),1)
        vv=torch.cat((bp.softmax(-1)[:,None,:],F.one_hot(z['v'][:,j+3,1:],8).float()),1)
        w=m.write(w,kk,vv);refw,ref,refbt=base[j+1]
        assert torch.equal(w,refw) and torch.equal(bt,refbt)
        moved=(olda!=255)&(olda!=a)
        if moved.any():
            assert torch.equal(lookup(m,w,q,olda,t,tc,a,ac)[moved],read(m,w,q,olda)[moved]);stale+=int(moved.sum())
        if j+1 in H:
            payload=pack(w,bt,t,tc,a,ac);pred=ref.clone();i=torch.arange(len(w));pred[i,a.long()]=ac.long();pred[i,t.long()]=tc.long();assert torch.equal(pred[~z['owned']],ref[~z['owned']])
            out[j+1]=(pred,a.clone(),ac.clone(),payload[:,0:768].clone())
    return out,reset_receipt,stale


def expected(z,h,reset,authorized,edited):
    c=z['desired'].clone() if edited else z['orig'].clone()
    for j in range(h):
        if j==12 and authorized:c=reset.clone()
        c=c^z['op'][:,j]
    return c,select_tag(z,c)


@torch.no_grad()
def audit(m,z,root,dose):
    q,k,t=m.inputs(z);w=m.prefix(z,k);s=m.read(w,t);c0=m.decode(s).argmax(-1)
    v=m.decode.weight[z['desired']]-m.decode.weight[c0];v=torch.where(v.norm(dim=-1,keepdim=True)>1e-8,v,m.decode.weight[z['desired']]);d=dose*unit(v);ce=m.decode(s+d).argmax(-1)
    x,p=direction(q,t,z);delta=d.unsqueeze(-1)*x.unsqueeze(-2);assert (delta@p).abs().max()<5e-5
    rng=torch.Generator().manual_seed(root+81_000_000);reset=torch.randint(8,(len(w),),generator=rng);rows=[];stale_checks=0;i=torch.arange(len(w))
    for policy in POLICIES:
        auth=policy=='authorized';base=matrix_run(m,z,q,k,w,reset,auth);edited=matrix_run(m,z,q,k,w+delta,reset,auth)
        b,br,bs=shadow_run(m,z,q,k,w,base,c0,reset,auth);e,er,es=shadow_run(m,z,q,k,w,base,ce,reset,auth);wrong,wr,ws=shadow_run(m,z,q,k,w,base,ce,reset,auth,True);stale_checks+=bs+es+ws
        for h in H:
            y,_,_=truth(z,h);mask=y!=-100;den=mask.sum(-1);ref=base[h][1];eb,tb=expected(z,h,reset,auth,False);ee,te=expected(z,h,reset,auth,True)
            for arm in ARMS:
                if arm=='plain':
                    bp=ref;fp=edited[h][1];ba=base[h][2];fa=edited[h][2];bv=bp[i,ba.long()];fv=fp[i,fa.long()]
                else:
                    bp,ba,bv,pay=b[h];fp,fa,fv,fpay=(e if arm=='shadow_u8' else wrong)[h];assert torch.equal(pay,fpay)
                bval=bv.long()==eb;fval=fv.long()==ee;broute=ba==tb;froute=fa==te;paired=bval&fval&broute&froute;lost=((bp==y)&mask&(fp!=y)).sum(-1);total=((ref==y)&mask&(fp!=y)).sum(-1);acc=((fp==y)&mask).sum(-1)
                if arm.startswith('shadow'):assert not total.any() and not lost.any()
                r=torch.stack((paired.int(),bval.int(),fval.int(),broute.int(),froute.int(),(ba!=fa).int(),(bv!=fv).int(),lost,total,den,acc),-1).tolist()
                for j,a in enumerate(r):rows.append(dict(root=root,case=j,policy=policy,h=h,arm=arm,**dict(zip(('paired','base_value','edited_value','base_route','edited_route','route_diverged','value_diverged','lost','total_lost','den','other_correct'),a))))
    return rows,stale_checks


@torch.no_grad()
def run(parent,out,fits=FITS,roots=64,ncases=16):
    out.mkdir(parents=True,exist_ok=False);start=time.monotonic();meta=dict(stage='secondary_development_only',confirmation_authorized=False,roots=[88000,88000+roots-1],cases=ncases,fits=list(fits),payload={'plain':770,'shadow_u8':773},checkpoints=[],stale_lookup_checks=0)
    with (out/'rows.jsonl').open('w') as f:
        for fit in fits:
            p=parent/f'dev{fit}';ck=p/f'{fit}_ridge.pt';c=next(x for x in json.loads((p/'meta.json').read_text())['checkpoints'] if x['mode']=='ridge');assert sha(ck)==c['sha256'];m=Model('ridge');m.load_state_dict(torch.load(ck,weights_only=True));m.eval().requires_grad_(False);meta['checkpoints'].append(dict(fit=fit,sha256=sha(ck),dose=c['dose']))
            for root in range(88000,88000+roots):
                rows,n=audit(m,world(root,ncases),root,c['dose']);meta['stale_lookup_checks']+=n
                for row in rows:f.write(json.dumps(dict(fit=fit,**row),sort_keys=True)+'\n')
            f.flush();print(f'fit {fit}, elapsed {time.monotonic()-start:.2f}s',flush=True)
    meta['elapsed_s']=time.monotonic()-start;(out/'meta.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--fit',type=int,choices=FITS);p.add_argument('--smoke',action='store_true');a=p.parse_args();torch.set_num_threads(1);run(a.parent,a.out,(a.fit,) if a.fit else FITS,2 if a.smoke else 64,4 if a.smoke else 16)
