"""Recover the historical LOOP-T task heads and test input-dependent competence."""
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
from research_gym.interp.models import build_model
from research_gym.interp.tasks import FAMILIES
from research_gym.nocot_recurrence_01.adapters_lt import GYMS, _examples, _fit_native_bpd
from research_gym.nocot_recurrence_01.native_contract import tensor_state_hash
from .factorial import sweep


def main(gym,seed):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    base=Path('handoff/captures')/gym/f'seed-{seed}'
    old=json.loads((base/'report.json').read_text())
    diag=old['diagnostics']
    def load(suffix,digest):
        file=base/'checkpoints'/f'{gym}-seed{seed}{suffix}.pt'
        assert hashlib.file_digest(file.open('rb'),'sha256').hexdigest()==digest
        return torch.load(file,weights_only=True,map_location='cpu')
    saved=load('',diag['checkpoint_file_sha256'])
    factors=load('-bpd-factors',diag['native_bpd']['factor_sha256'])
    model=build_model('LOOP-T',hidden_size=32,num_heads=4,visits=4)
    state=saved['model_state'].copy()
    site='blocks.0.mlp.2.'
    # Handoff serialized the wrapped teacher after factor fitting. Its target
    # buffer contains the original linear weight; the receipt binds the dense model.
    if site+'W_target' in state:
        original=state[site+'W_target']
        state={k:v for k,v in state.items() if not k.startswith(site)}
        state[site+'weight']=original
    model.load_state_dict(state)
    assert tensor_state_hash(model)==saved['teacher_sha256']
    family=FAMILIES[GYMS[gym]]
    td=old['metadata']['task_depths']
    previous={r['root_id'] for r in (json.loads(l) for l in (base/'rows.jsonl').read_text().splitlines())}
    raw=_examples(family,160,'development',84001,td)
    fresh=[r for r in raw if r['root_id'] not in previous]
    assert len(fresh)>=128
    gate,dev=fresh[:64],fresh[64:128]
    train=_examples(family,512,'train',84101,td)
    assert not {r['root_id'] for r in train}&{r['root_id'] for r in fresh}
    x=torch.tensor([r['tokens'] for r in train])
    y=torch.tensor([r['target'] for r in train])
    modal=Counter(y.tolist()).most_common(1)[0][0]
    classes={'sudoku4':4,'modular_recurrence':17,'pointer_chase':16,'reachability':2,
             'masked_pointer_chase':17,'gated_pointer_chase':17}
    report={'gym':gym,'seed':seed,'stages':[],'historical':old['metadata'],'ncri':None,'ncki':None}
    out=Path('capture')
    for stage in ('historical','continued'):
        if stage=='continued':
            model.train()
            opt=torch.optim.AdamW(model.parameters(),lr=.002)
            rng=torch.Generator().manual_seed(seed+701)
            for _ in range(512):
                ids=torch.randint(len(train),(16,),generator=rng)
                logits=model(x[ids],depth_visits=4).logits[:,-1]
                loss=F.cross_entropy(logits,y[ids])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                opt.step()
            torch.save({'state_dict':model.state_dict(),'source':saved['teacher_sha256']},out/'continued.pt')
        model.eval()
        with torch.no_grad():
            qx=torch.tensor([r['tokens'] for r in gate])
            pred=torch.cat([model(a,depth_visits=4).logits[:,-1].argmax(-1) for a in qx.split(8)]).tolist()
        truth=[r['target'] for r in gate]
        score=sum(a==b for a,b in zip(pred,truth,strict=True))
        constant=truth.count(modal)
        passed=score>=32 and score>=constant+7
        res={'stage':stage,'checkpoint_sha256':tensor_state_hash(model),'rows':[],
             'gate':{'n':64,'correct':score,'constant_correct':constant,'passed':passed,
                     'uniform_chance':1/classes[family.name],'roots':[r['root_id'] for r in gate],
                     'predictions':pred,'targets':truth}}
        report['stages'].append(res)
        if passed:
            if stage=='continued':
                _,bpd,info=_fit_native_bpd(copy.deepcopy(model),x,{'bpd_native_root':'.deps/bpd',
                    'bpd_components':8,'bpd_steps':32},max_depth=4,seed=seed)
                w=bpd.wrappers['blocks.0.mlp.2']
                factors={'V':w.V.detach(),'U':w.U.detach()}
                torch.save(factors,out/'factors.pt')
                res['factor_fit']=info
            roots=[(r['root_id'],torch.tensor([r['tokens']]),r['target']) for r in dev]
            res['rows'],res['factors']=sweep(model,roots,factors['V'],factors['U'],seed)
        (out/'capture.json').write_text(json.dumps(report))
        if passed:
            break


if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]))
