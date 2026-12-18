"""RFW-07: frozen codebook, chained consumer, dynamic tags, copy-on-write overlay."""
import argparse, hashlib, itertools, json, time
from pathlib import Path
import torch
from torch.nn import functional as F
from parent_gym import Model, unit, direction

FITS=(19,29,39); H=(1,3,6,12,24)
ARMS=('plain','isolated_u8','shadow_u8','shadow_wrong','shadow_random1','shadow_random2','shadow_wrong_route','shadow_f32')
# Exact logical payload, not PyTorch allocator bytes. Tag 255 means invalid.
PAYLOAD={'plain':770,'isolated_u8':772,'shadow_u8':772,'shadow_wrong':772,'shadow_random1':772,'shadow_random2':772,'shadow_wrong_route':772,'shadow_f32':898}


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def world(seed,n,h=24):
    r=torch.Generator().manual_seed(seed)
    centers=unit(torch.randn(1,4,12,generator=r));q=unit(centers[:,torch.arange(20)%4]+.65*torch.randn(1,20,12,generator=r)).expand(n,-1,-1).clone()
    order=torch.rand(n,20,generator=r).argsort(-1);target=order[:,0];pool=order[:,1:3]
    owned=torch.zeros(n,20,dtype=torch.bool);owned.scatter_(1,order[:,:3],True)
    scores=torch.rand(n,3+h,20,generator=r).masked_fill(owned[:,None,:],2.);a=scores.argsort(-1)[...,:4].clone();a[:,2,0]=target
    op=torch.randint(8,(n,h),generator=r);tags=pool.gather(1,op%2);a[:,3:,0]=tags
    v=torch.randint(8,a.shape,generator=r);orig=v[:,2,0];desired=(orig+torch.randint(1,8,(n,),generator=r))%8
    wrong=(desired+1)%8;wrong=torch.where(wrong==orig,(wrong+1)%8,wrong)
    assert not owned.gather(1,a[:,3:,1:].reshape(n,-1)).any()
    return dict(q=q,a=a,v=v,target=target,out=tags[:,0],pool=pool,owned=owned,tags=tags,orig=orig,desired=desired,wrong=wrong,op=op,noise=.04*torch.randn(n,3+h,4,12,generator=r))


def truth(z,h):
    # All program-owned addresses excluded from unrelated loss. Register output is separate.
    y=torch.full(z['q'].shape[:2],-100,dtype=torch.long)
    for j in range(3+h):
        y.scatter_(1,z['a'][:,j],z['v'][:,j])
    y.masked_fill_(z['owned'],-100)
    xor=torch.zeros_like(z['orig'])
    for j in range(h):xor=xor^z['op'][:,j]
    return y,z['orig']^xor,z['desired']^xor


def read(m,w,q,addr):return m.read(w,q[torch.arange(len(w)),addr.long()])


def matrix_roll(m,z,q,k,w):
    # Same mutable recurrence serves as ordinary unedited reference and shadow.
    acc_tag=z['target'].to(torch.uint8);out={}
    for j in range(max(H)):
        p=m.operation(read(m,w,q,acc_tag),z['op'][:,j]);probs=torch.cat((p.softmax(-1)[:,None,:],F.one_hot(z['v'][:,j+3,1:],8).float()),1)
        w=m.write(w,k[:,j+3],probs);acc_tag=z['tags'][:,j].to(torch.uint8)
        if j+1 in H:out[j+1]=(w.clone(),m.read_all(w,q).argmax(-1),acc_tag.clone())
    return out


def isolated_roll(m,z,q,k,w):
    out={}
    for j in range(max(H)):
        w=m.write(w,k[:,j+3,1:],F.one_hot(z['v'][:,j+3,1:],8).float())
        if j+1 in H:out[j+1]=(w.clone(),m.read_all(w,q).argmax(-1),z['tags'][:,j].to(torch.uint8))
    return out


def overlay(m,z,q,w0,base,slot,code=True,wrong_route=False):
    # Persist exactly two slots and their tags. No stored list/history of outputs.
    # The snapshot dictionary used in this audit is instrumentation, not model state.
    target=slot.clone();target_tag=z['target'].to(torch.uint8)
    acc=slot.clone();tag=torch.full_like(target_tag,255);out={}
    for j in range(max(H)):
        # Actual read route follows previous program destination; wrong route at first read
        # swaps target tag for a different program-owned address. Missing slot reads base W.
        query=target_tag if j==0 else z['tags'][:,j-1].to(torch.uint8)
        if wrong_route and j==0:query=z['pool'][:,0].to(torch.uint8)
        tr= m.code(target.long()) if code else target
        ar= m.code(acc.long()) if code else acc
        r=torch.where((query==target_tag)[:,None],tr,read(m,w0,q,query))
        r=torch.where((query==tag)[:,None],ar,r)
        p=m.operation(r,z['op'][:,j])
        acc=p.argmax(-1).to(torch.uint8) if code else p.softmax(-1)@m.code.weight
        tag=z['tags'][:,j].to(torch.uint8) # prior tag expires; target stays active
        if j+1 in H:
            w,bp,_=base[j+1];pred=bp.clone();i=torch.arange(len(w));v=acc.long() if code else m.decode(acc).argmax(-1)
            pred[i,tag.long()]=v;pred[i,target_tag.long()]=target.long() if code else m.decode(target).argmax(-1)
            assert torch.equal(pred[~z['owned']],bp[~z['owned']])
            out[j+1]=(pred,tag.clone(),v.clone())
    return out


def matched_codes(c0,ce,z,seed):
    # All discrete controls write exactly the same number of code bytes as primary.
    # Wrong class prefers requested wrong, deterministic fallback excludes original & delivered.
    values=torch.arange(8)[None,:].expand(len(c0),-1);eligible=(values!=c0[:,None])&(values!=ce[:,None]);changed=c0!=ce
    pref=torch.where(eligible, -(values-z['wrong'][:,None]).abs().float(),torch.full_like(values,-100.,dtype=torch.float))
    rng=torch.Generator().manual_seed(seed+70_000_000)
    arms=[pref.argmax(-1)]+[torch.rand(values.shape,generator=rng).masked_fill(~eligible,-1.).argmax(-1) for _ in range(2)]
    out=[torch.where(changed,v,c0) for v in arms]
    assert all(torch.equal(v!=c0,changed) for v in out)
    assert all(((v!=ce)|~changed).all() for v in out)
    return out


def audit(m,z,root,dose):
    q,k,t=m.inputs(z);w=m.prefix(z,k);s=m.read(w,t);c0=m.decode(s).argmax(-1);n=len(w);i=torch.arange(n)
    v=m.decode.weight[z['desired']]-m.decode.weight[c0];v=torch.where(v.norm(dim=-1,keepdim=True)>1e-8,v,m.decode.weight[z['desired']]);d=dose*unit(v)
    assert (d.norm(dim=-1)-dose).abs().max()<5e-5
    ce=m.decode(s+d).argmax(-1);wrong,r1,r2=matched_codes(c0,ce,z,root)
    # Matrix update uses same norm but different geometry; equal total physical dose is not asserted.
    x,p=direction(q,t,z);delta=d.unsqueeze(-1)*x.unsqueeze(-2);assert (delta@p).abs().max()<5e-5
    base=matrix_roll(m,z,q,k,w);plain_edit=matrix_roll(m,z,q,k,w+delta);iso=isolated_roll(m,z,q,k,w)
    shadow_base=overlay(m,z,q,w,base,c0.to(torch.uint8));isolated_base=overlay(m,z,q,w,iso,c0.to(torch.uint8));f32base=overlay(m,z,q,w,base,s,False)
    policy={'shadow_u8':(shadow_base,overlay(m,z,q,w,base,ce.to(torch.uint8)),ce),'isolated_u8':(isolated_base,overlay(m,z,q,w,iso,ce.to(torch.uint8)),ce),'shadow_wrong':(shadow_base,overlay(m,z,q,w,base,wrong.to(torch.uint8)),wrong),'shadow_random1':(shadow_base,overlay(m,z,q,w,base,r1.to(torch.uint8)),r1),'shadow_random2':(shadow_base,overlay(m,z,q,w,base,r2.to(torch.uint8)),r2),'shadow_wrong_route':(shadow_base,overlay(m,z,q,w,base,ce.to(torch.uint8),wrong_route=True),ce),'shadow_f32':(f32base,overlay(m,z,q,w,base,s+d,False),ce)}
    rows=[]
    for h in H:
        y,orig,desired=truth(z,h);other=y!=-100;den=other.sum(-1);ref=base[h][1];tag=z['tags'][:,h-1]
        for arm in ARMS:
            if arm=='plain':
                bp=ref;fp=plain_edit[h][1];bt=base[h][2];ft=plain_edit[h][2];bc=bp[i,tag];fc=fp[i,tag];code_change=(m.decode(m.read(w+delta,t)).argmax(-1)!=c0)
            else:
                b,f,c=policy[arm];bp,bt,bc=b[h];fp,ft,fc=f[h];code_change=c!=c0
            b_ok=(bc==orig)&(bt.long()==tag);f_ok=(fc==desired)&(ft.long()==tag);flip=b_ok&f_ok
            lost=((bp==y)&other&(fp!=y)).sum(-1);total=((ref==y)&other&(fp!=y)).sum(-1);acc=((fp==y)&other).sum(-1);refacc=((ref==y)&other).sum(-1)
            if arm.startswith('shadow'):
                assert torch.equal(ref[other],fp[other]) and not lost.any() and not total.any()
            values=torch.stack((flip.int(),b_ok.int(),f_ok.int(),(c0==z['orig']).int(),(ce==z['desired']).int(),code_change.int(),lost,total,den,acc,refacc,(bt.long()==tag).int(),(ft.long()==tag).int()),-1).tolist()
            for j,a in enumerate(values):rows.append(dict(root=root,case=j,h=h,arm=arm,**dict(zip(('flip','base_program','edited_program','base_capture','edited_capture','changed_code','lost','total_lost','den','other_correct','ref_other_correct','base_route','edited_route'),a))))
    return rows


def tag_transition(state,op,addr,val,authorized,owned=(2,3,4)):
    # Finite semantic slot contract, two slots. slot 0 protected, slot 1 accumulator.
    t,s,a,c=state
    if op=='edit':return (t,val,a,c) if authorized and addr==t else state
    if op=='rebind':return (t,s,addr,val) if authorized and addr in owned and addr!=t else state
    if op=='release':return (t,s,255,0) if authorized and addr==a and a!=255 else state
    return state


def tag_audit():
    n=0;released=0
    for t,s,a,c,op,addr,val,auth in itertools.product((2,3,4),range(8),(2,3,4,255),range(8),('edit','rebind','release','unknown'),(0,2,3,4,255),range(8),(False,True)):
        if a==t:continue
        st=(t,s,a,c);new=tag_transition(st,op,addr,val,auth);n+=1
        assert new[0]==t and new[2] in (2,3,4,255) and new[2]!=t
        if not auth or op=='unknown':assert new==st
        if op=='edit':assert new[2:]==st[2:] and new[1]==(val if auth and addr==t else s)
        if op=='rebind':assert new[:2]==st[:2] and new[2:]==((addr,val) if auth and addr in (2,3,4) and addr!=t else st[2:])
        if op=='release':
            assert new[:2]==st[:2] and new[2:]==((255,0) if auth and addr==a and a!=255 else st[2:])
            released+=int(new!=st)
    return dict(states_and_events=n,release_transitions=released,scope='exhaustive finite Python contract, not integrated authorization or cryptography')


def code_audit(m):
    c=torch.arange(8).repeat_interleave(8);o=torch.arange(8).repeat(8);p=m.operation(m.code(c),o).argmax(-1)
    return dict(transitions=int((p==(c^o)).sum()),total=64,code_decode=int((m.decode(m.code(torch.arange(8))).argmax(-1)==torch.arange(8)).sum()))


@torch.no_grad()
def run(parent,out,roots,n,fits):
    out.mkdir(parents=True,exist_ok=False);start=time.monotonic();meta=dict(stage='development_only',confirmation_authorized=False,torch=str(torch.__version__),fits=list(fits),roots=roots,n=n,payload=PAYLOAD,checkpoints=[],tag_audit=tag_audit())
    with (out/'rows.jsonl').open('w') as f:
        for fit in fits:
            p=parent/f'dev{fit}';ck=p/f'{fit}_ridge.pt';rec=json.loads((p/'meta.json').read_text());c=next(x for x in rec['checkpoints'] if x['mode']=='ridge');assert sha(ck)==c['sha256'];dose=c['dose'];m=Model('ridge');m.load_state_dict(torch.load(ck,weights_only=True));m.eval();m.requires_grad_(False)
            ca=code_audit(m);meta['checkpoints'].append(dict(fit=fit,sha256=sha(ck),dose=dose,code_audit=ca,params=sum(p.numel() for p in m.parameters())))
            for root in range(87000,87000+roots):
                z=world(root,n)
                for r in audit(m,z,root,dose):f.write(json.dumps(dict(fit=fit,**r),sort_keys=True)+'\n')
            f.flush();print(f'fit {fit}: {ca}, elapsed {time.monotonic()-start:.2f}s',flush=True)
    meta['elapsed_s']=time.monotonic()-start;(out/'meta.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n')


def test():
    a=tag_audit();assert a['states_and_events']==3*8*3*8*4*5*8*2
    torch.manual_seed(19);m=Model('ridge').eval();z=world(4,4)
    assert (z['tags'][:,0]!=z['target']).all()
    for h in H:
        y,b,c=truth(z,h);assert (b!=c).all() and (y[z['owned']]==-100).all()
    with torch.no_grad():rows=audit(m,z,4,.7)
    assert len(rows)==4*len(H)*len(ARMS)
    assert all(r['lost']==r['total_lost']==0 for r in rows if r['arm'].startswith('shadow'))
    assert all(PAYLOAD[x]<=776 for x in ARMS if x!='shadow_f32')
    print('PASS: tag contract, chained labels, exact shadow isolation, matched code changes, payload',a,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parent',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('run'));p.add_argument('--test-only',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--fit',type=int,choices=FITS);a=p.parse_args();torch.set_num_threads(1);test()
    if not a.test_only:run(a.parent,a.out,2 if a.smoke else 64,4 if a.smoke else 16,(a.fit,) if a.fit else FITS[:1] if a.smoke else FITS)
