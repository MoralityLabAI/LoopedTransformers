"""Independent receipt audit; finite-pool corrections and training-seed sensitivity."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def walk(g,s):
    path=[s]
    for _ in range(12): path.append(g[path[-1]])
    return path


def audit(receipt, policy_bytes):
    policy=json.loads(policy_bytes)
    assert hashlib.sha256(policy_bytes).hexdigest()==receipt['policy_sha256']
    assert policy==receipt['policy']
    assert [r['seed'] for r in receipt['runs']]==policy['test_seeds']
    assert not set(policy['fit_seeds'])&set(policy['test_seeds'])
    risk=[]; predictions=0; variants=0; seen_all=set(); across_duplicates=0
    for r in receipt['runs']:
        seen=set()
        for groups in [r['readout'],*r['worlds']]:
            for i,group in enumerate(groups):
                for x in group:
                    g,c,h,s=(x[k] for k in ('g','c','h','s')); path=walk(g,s); on=set(path[:-1])
                    assert len(on)>=5 and min(2,len(on)-5)==i
                    assert path[-1]==x['y']==walk(h,s)[-1] and walk(c,s)[-1]==x['yc']!=x['y']
                    ce=[j for j in range(10) if g[j]!=c[j]]; he=[j for j in range(10) if g[j]!=h[j]]
                    assert len(ce)==len(he)==1 and ce[0] in on and he[0] not in on
                    for v in (g,c,h):
                        key=tuple(v); assert key not in seen; seen.add(key)
                        across_duplicates+=int(key in seen_all); seen_all.add(key)
        assert len(seen)==r['verified_variants']; variants+=len(seen)
        rows=[x for group in r['readout'] for x in group]
        y=np.array([[x[k] for x in rows] for k in ('y','yc','y')])
        for a in [r['baseline'],*r['arms'].values()]:
            pred=np.array(a['pred']); hit=pred==y; predictions+=pred.size
            assert a['accuracy']==hit[0].mean() and a['paired']==(hit[0]&hit[1]).mean() and a['sham_correct']==(hit[0]&hit[2]).mean()
        for t,h in enumerate(r['arms']['static']['history']):
            pool=np.asarray(h['root_responses'])[:,8:]; assert pool.shape==(3,72,3)
            v=pool.var(1).sum(1); rec=r['risk'][t]; rr={}; fpc={}
            assert np.allclose(v,rec['pool_var'])
            for k,z in rec['risks'].items():
                n=np.array(rec['counts'][k]); assert sum(n)==(48 if k=='fresh' else 72) and min(n)>=4 and max(n)<=72
                if k in policy['plans']: assert n.tolist()==policy['plans'][k][t]
                rr[k]=float(sum(v/n)/9); assert np.isclose(z,rr[k],rtol=1e-12,atol=1e-14)
                fpc[k]=float(sum(v*72/71*(1/n-1/72))/9)
            risk.append(dict(seed=r['seed'],block=t,risk=rr,finite_population_risk=fpc))
        for name,arm in r['arms'].items():
            for t,h in enumerate(arm['history']):
                n=h['n']; assert sum(n)==(48 if name=='fresh' else 72)
                assert all(len(set(ids))==k and min(ids)>=0 and max(ids)<72 for ids,k in zip(h['indices'],n))
                assert min(h['weights'])>=0 and np.isclose(sum(h['weights']),1)
                if name in policy['plans']: assert n==policy['plans'][name][t]
    keys=risk[0]['risk']; means={k:float(np.mean([r['risk'][k] for r in risk])) for k in keys}
    fpc={k:float(np.mean([r['finite_population_risk'][k] for r in risk])) for k in keys}
    def ratio(rows): return sum(r['risk']['stage'] for r in rows)/sum(r['risk']['equal'] for r in rows)
    seeds=policy['test_seeds']; per_seed={s:ratio([r for r in risk if r['seed']==s]) for s in seeds}
    leave_one={s:ratio([r for r in risk if r['seed']!=s]) for s in seeds}
    return dict(verified_variants=variants,across_seed_duplicate_variants=across_duplicates,verified_predictions=predictions,conditional_risk=means,finite_population_risk=fpc,stage_ratio_by_seed=per_seed,leave_one_seed_out_ratios=leave_one,stage_ratio_without_first_two=ratio([r for r in risk if r['seed'] not in seeds[:2]]),checkpoints=risk,evidence='descriptive finite-pool audit; leave-two-out is retrospective, not a new hypothesis test')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('receipt',type=Path);p.add_argument('policy',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=audit(json.loads(a.receipt.read_text()),a.policy.read_bytes())
    with a.out.open('x') as f:json.dump(result,f,allow_nan=False,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='checkpoints'},indent=2))
