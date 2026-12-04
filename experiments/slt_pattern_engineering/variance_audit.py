"""Audit SLT-05 allocations, prediction receipts, and full-cost variance."""
import argparse
import json
from pathlib import Path

import numpy as np
from variance import ARMS, BUDGET, PILOT, allocation, audit_roots, walk


def audit(receipt):
    rng=np.random.default_rng(99105); checks=0
    for _ in range(1000):
        v=np.exp(rng.normal(size=3)*3); n=allocation(v)
        opt=min(sum(v/np.array([i,j,BUDGET-i-j])) for i in range(4,BUDGET-7) for j in range(4,BUDGET-i-3))
        assert np.isclose(sum(v/n),opt,rtol=1e-12,atol=1e-12); checks+=1
    rows=[]; predictions=0; variants=0
    for run in receipt['runs']:
        variants+=audit_roots([r for groups in [run['readout'],*run['worlds']] for g in groups for r in g])
        roots=[r for g in run['readout'] for r in g]
        y=np.array([[r[k] for r in roots] for k in ('y','yc','y')])
        for arm in [run['baseline'],*[run['arms'][a] for a in ARMS]]:
            pred=np.array(arm['pred']); hit=pred==y; pair=hit[0]&hit[1]
            assert arm['paired']==pair.mean() and arm['accuracy']==hit[0].mean() and arm['sham_correct']==(hit[0]&hit[2]).mean()
            assert np.allclose(arm['stratum_pair'],pair.reshape(3,-1).mean(1));predictions+=pred.size
        for h in run['arms']['static']['history']:
            pool=np.array(h['root_responses'])[:,PILOT:]; v=pool.var(1).sum(1); w=BUDGET+3*PILOT
            # Exact conditional risk for the finite pool; independent pilot resampling estimates expected plug-in allocation risk.
            pilots=np.stack([g[rng.integers(len(g),size=(2048,PILOT))] for g in pool],axis=1)
            pv=pilots.var(2,ddof=1).sum(2); risks={}
            for shrink in (0.,.25,.5,.75,1.):
                vv=(1-shrink)*pv+shrink*pv.mean(1,keepdims=True); n=np.full((len(vv),3),4,dtype=int)
                for _ in range(BUDGET-12): n[np.arange(len(n)),np.argmax(vv/(n*(n+1)),axis=1)]+=1
                risks[str(shrink)]=float(np.mean(np.sum(v/n,axis=1)/9))
            rows.append(dict(seed=run['seed'],block=h['block'],equal48=float(v.sum()/144),equal72=float(v.sum()/216),iid72=float(pool.reshape(-1,3).var(0).sum()/w),oracle48=float(sum(v/allocation(v))/9),oracle72=float(sum(v/allocation(v,w))/9),shrink=risks))
        for a in ARMS:
            for h in run['arms'][a]['history']:
                x=np.array(h['root_responses']); v=x[:,:PILOT].var(1,ddof=1).sum(1)
                if a=='neyman': assert h['n']==allocation(v).tolist()
                if a in ('shrunk','gated'): assert h['n']==allocation(.25*v+.75*v.mean()).tolist()
                assert sum(h['n'])==48 and all(len(set(ids))==n for ids,n in zip(h['indices'],h['n']))
                assert np.isclose(sum(h['weights']),1) and min(h['weights'])>=0
    means={k:float(np.mean([r[k] for r in rows])) for k in ('equal48','equal72','iid72','oracle48','oracle72')}
    means['shrink']={k:float(np.mean([r['shrink'][k] for r in rows])) for k in rows[0]['shrink']}
    # No current-pilot cost: transfer variance shape from earlier paid samples or other development runs.
    pools=np.array([[np.array(h['root_responses'])[:,PILOT:] for h in r['arms']['static']['history']] for r in receipt['runs']])
    variances=pools.var(3).sum(3); transfer=[]
    if len(pools)>=2:
        for i in range(len(pools)):
            for t in range(1,len(pools[i])):
                v=variances[i,t]; old=variances[i,t-1]; other=np.delete(variances[:,t],i,0)
                prior=(other/np.maximum(other.mean(1,keepdims=True),1e-15)).mean(0)
                # Historical equal allocation has 24 paid draws/stratum; sample variance uncertainty included.
                old_sample=np.array([g[rng.integers(len(g),size=(2048,24))].var(1,ddof=1).sum(1) for g in pools[i,t-1]]).T
                estimates={}
                for s in (0.,.5,.75,1.):
                    vv=(1-s)*old_sample+s*old_sample.mean(1,keepdims=True); n=np.full((len(vv),3),4,dtype=int)
                    for _ in range(72-12): n[np.arange(len(n)),np.argmax(vv/(n*(n+1)),axis=1)]+=1
                    estimates[str(s)]=dict(previous_paid=float(np.mean(np.sum(v/n,1)/9)),previous_oracle=float(sum(v/allocation((1-s)*old+s*old.mean(),72))/9),other_seed_oracles=float(sum(v/allocation((1-s)*prior+s*prior.mean(),72))/9))
                transfer.append(dict(seed=receipt['runs'][i]['seed'],block=t,equal72=float(v.sum()/216),estimates=estimates))
    transfer_summary={}
    if transfer:
        transfer_summary['equal72']=float(np.mean([r['equal72'] for r in transfer]))
        transfer_summary['shrink']={s:{k:float(np.mean([r['estimates'][s][k] for r in transfer])) for k in transfer[0]['estimates'][s]} for s in transfer[0]['estimates']}
    return dict(evidence='finite pool exact conditional risk for fixed allocations; expected adaptive allocation risk estimated with 2048 pilot resamples per checkpoint; descriptive across seeds',integer_allocation_tests=checks,verified_graph_variants=variants,verified_predictions=predictions,mean_risk=means,checkpoints=rows,transfer_summary=transfer_summary,transfer=transfer)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('receipt',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    with a.out.open('x') as f:json.dump(audit(json.loads(a.receipt.read_text())),f,indent=2,allow_nan=False)
