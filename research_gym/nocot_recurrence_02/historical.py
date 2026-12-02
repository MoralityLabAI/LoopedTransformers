"""Replay three historical checkpoint families with their original readout interfaces."""
import hashlib
import json
from pathlib import Path
import random
import sys

import torch
from torch.nn import functional as F


def load(path,digest):
    assert hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==digest
    return torch.load(path,weights_only=True,map_location='cpu')


def clocks(root):
    from research_gym.interp import molt_typed_clock as native
    bank=native.make_worlds(841901,8,128,native.make_worlds(121001,4,512))
    x,y=native.tensor_worlds(bank)
    original=json.loads((root/'clock/receipt.json').read_text())
    fit=json.loads((root/'bpd/receipt.json').read_text())
    results=[]
    for rec in original['rows']:
        model=native.TypedClockDecoder(rec['arm']).eval()
        model.load_state_dict(load(root/'clock'/rec['checkpoint_file'],rec['checkpoint_sha256']))
        logits,_=model.rollout(x[:64])
        correct=int((logits[:,-1].argmax(-1)==y[:64,-1]).sum())
        row={'arm':rec['arm'],'seed':rec['seed'],'sha256':rec['checkpoint_sha256'],
             'historical_gate':rec['competence_gate_passed'],'correct':correct,'n':64,'uniform_chance':1/17,
             'threshold':52,'rows':[]}
        results.append(row)
        if correct<52:
            continue
        lin=model.get_submodule(native.SITE)
        w=lin.weight.detach().clone()
        mats={'dense':w,'reset':w}
        if fit['checkpoint_sha256']==rec['checkpoint_sha256']:
            factors=load(root/'bpd/factors.pt',fit['factor_sha256'])
            v,u=factors['V'],factors['U']
            rank=4
            best=(v.norm(dim=0)*u.norm(dim=1)).argsort(descending=True)[:rank]
            rand=torch.randperm(v.shape[1],generator=torch.Generator().manual_seed(1927))[:rank]
            a,s,b=torch.linalg.svd(w,full_matrices=False)
            recw=(v@u).T
            mats.update(bpd_keep=(v[:,best]@u[best]).T,bpd_ablate=w-(v[:,best]@u[best]).T,
                random_keep=(v[:,rand]@u[rand]).T,random_ablate=w-(v[:,rand]@u[rand]).T,
                svd_keep=(a[:,:rank]*s[:rank])@b[:rank],sham=recw+(w-recw),reconstruction=recw)
            row['factor_sha256']=fit['factor_sha256']
        for arm,mat in mats.items():
            lin.weight.copy_(mat)
            state=F.one_hot(x[64:,0],native.MOD).float()
            initial=state
            visits=[]
            hook=model.decoder.blocks[0].register_forward_hook(lambda *_:visits.append(1))
            for d in range(1,17):
                logits,state=model.stage(initial if arm=='reset' else state,x[64:,d])
                if d in (1,2,3,4,6,8,16):
                    assert len(visits)==d
                    for i,pred in enumerate(logits.argmax(-1).tolist()):
                        row['rows'].append(dict(root=list(bank[64+i]),arm=arm,consumed_operations=d,
                            visits=d,prediction=pred,terminal_target=int(y[64+i,-1]),prefix_target=int(y[64+i,d-1])))
            hook.remove()
        lin.weight.copy_(w)
    return results


def auxiliary(root):
    from research_gym.interp.models import build_model
    from research_gym.interp.tasks import FAMILIES,pack,structure_hash
    rows=[]
    for path in sorted(root.glob('*/model.pt')):
        rec=json.loads((path.parent/'receipt.json').read_text())
        is_trm=rec['arm']=='AUX-ATTN-TRM'
        if is_trm:
            from research_gym.interp.aux_gym_v2_trm import AuxTokenTRM
            model=AuxTokenTRM(width=rec['width'],low_cycles=rec['low_cycles']).eval()
            depth=rec['commits']
        else:
            depth=rec['visits']
            model=build_model(rec['arm'],visits=depth).eval()
        model.load_state_dict(load(path,rec['checkpoint_sha256']))
        family=FAMILIES[rec['family']]
        rng=random.Random(842911)
        # Fresh, longer independent programs. Training-bank signatures alone exclude reuse.
        excluded=set()
        for p in (root/'data/train').glob(rec['family']+'.jsonl'):
            for line in p.open():
                item=json.loads(line)
                if 'semantic' in item:
                    excluded.add(structure_hash(family,item['semantic']))
        roots=[]
        while len(roots)<128:
            semantic=family.sample(rng,4+(len(roots)%3))
            key=structure_hash(family,semantic)
            if key not in excluded:
                excluded.add(key)
                roots.append((key,pack(family.name,family.encode(semantic)),family.solve(semantic).target_token))
        def predict(bank,d):
            return torch.cat([(model(a,commits=d).logits if is_trm else model(a,depth_visits=d).logits[:,-1]).argmax(-1)
                              for a in torch.tensor([r[1] for r in bank]).split(4)]).tolist()
        q=predict(roots[:64],depth)
        score=sum(p==r[2] for p,r in zip(q,roots[:64],strict=True))
        row={'arm':path.parent.name,'seed':rec['seed'],'sha256':rec['checkpoint_sha256'],
             'original':rec,'correct':score,'n':64,'uniform_chance':1/17,'threshold':32,'rows':[]}
        if score>=32:
            for d in (1,2,3,4,6,8,16):
                for r,p in zip(roots[64:],predict(roots[64:],d),strict=True):
                    row['rows'].append(dict(root=r[0],depth=d,target=r[2],prediction=p,correct=p==r[2]))
        rows.append(row)
    return rows


def policies(root):
    from lbf20d_learning import Net,signature,feature,N
    from lbf20d_dp import minimal,Problem
    original=json.loads((root/'summary.json').read_text())
    source=json.loads((root/'tasks.json').read_text())
    seen={signature(len(p['components'][0]),p['masks']) for bank in source.values() for p in bank}
    rng=random.Random(842813)
    roots=[]
    for _ in range(100000):
        masks=minimal(sum(1<<g for g in rng.sample(range(6),rng.randint(2,5))) for _ in range(rng.randint(4,8)))
        sig=signature(6,masks)
        if sig in seen or len(masks)<2 or not all(any(m&(1<<i) for m in masks) for i in range(6)):
            continue
        seen.add(sig)
        a=[rng.choice((.12,.22,.35,.65,.78,.88)) for _ in range(6)]
        mix=rng.choice((.25,.4,.6,.75))
        p=Problem(masks,[a,[1-v if rng.random()<.8 else v for v in a]],[mix,1-mix])
        p.solve()
        costs=p.q[0,0]
        optimum=min(costs.values())
        roots.append((str(sig),feature(p,0,0),[i for i,v in costs.items() if v-optimum<1e-6]))
        if len(roots)==128:
            break
    assert len(roots)==128
    x=torch.tensor([r[1] for r in roots])
    results=[]
    for rec in original['fits']:
        arm,seed=rec['architecture'],rec['seed']
        model=Net(arm).eval()
        model.load_state_dict(load(root/f'{arm}_{seed}.pt',rec['checkpoint_sha256']))
        pred=model(x).masked_fill(torch.arange(N)>=6,1e9).argmin(-1).tolist()
        score=sum(p in r[2] for p,r in zip(pred[:64],roots[:64],strict=True))
        row={'arm':arm,'seed':seed,'sha256':rec['checkpoint_sha256'],'correct':score,'n':64,'threshold':32,
             'chance':sum(len(r[2])/6 for r in roots[:64])/64,'rows':[]}
        if score>=32 and arm=='recur3':
            h=torch.tanh(model.entry(x[64:]))
            for d in range(1,17):
                h=torch.tanh(h+model.blocks[0](h))
                if d in (1,2,3,4,6,8,16):
                    for r,p in zip(roots[64:],model.head(h)[:,:6].argmin(-1).tolist(),strict=True):
                        row['rows'].append(dict(root=r[0],depth=d,target=r[2],prediction=p,correct=p in r[2]))
        results.append(row)
    return results


if __name__=='__main__':
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    mode=sys.argv[1]
    with torch.no_grad():
        result={'clock':clocks,'auxiliary':auxiliary,'policy':policies}[mode](Path('historical'))
    Path('capture/capture.json').write_text(json.dumps({'kind':mode,'entries':result,'ncri':None,'ncki':None}))
