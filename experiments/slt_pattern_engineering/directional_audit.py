"""Replay SLT-09 policy, conditional regret, action receipts and oracle labels."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from directional import ARMS, BUDGET, DOSE, FIT, K, M, Q, TEST, decide, fit, sample, selected_policy, summarize
from symmetry import verify
from amortized import walk


def audit(receipt, policy, fit_receipt):
    assert policy == fit(fit_receipt)
    assert tuple(r['seed'] for r in receipt['runs']) == TEST
    assert not set(FIT) & set(TEST)
    variants=predictions=decisions=selected=0; target_norms=[]; errors=[]; action_errors=[]
    for run in receipt['runs']:
        seen=set()
        for t,world in enumerate(run['worlds']):
            for si,group in enumerate(world):
                assert len(group)==K
                for root in group:
                    for j,variant in enumerate(root['variants']):
                        verify(root['root'],variant,[(v+j)%M for v in root['perm']],si)
                        for k in ('g','c','h'):
                            g=tuple(variant[k]);assert g not in seen;seen.add(g);variants+=1
            h=run['atlas'][t];pool=np.asarray(h['root_responses']);assert pool.shape==(3,K,M,3)
            s=sample(pool,run['seed']*100+t)
            assert s['metrics']==h['metrics'] and s['target']==h['target']
            target_norms.append(float(np.linalg.norm(s['target'])))
            a=h['fd_audit'];idx=np.linalg.norm(pool,axis=-1).reshape(3,-1).argmax(1)
            assert idx.tolist()==a['indices']
            ref=np.stack([pool[i].reshape(-1,3)[j] for i,j in enumerate(idx)])
            assert np.array_equal(ref,a['coarse']);fine=np.asarray(a['fine'])
            assert np.allclose(np.linalg.norm(ref-fine,axis=1)/np.maximum(np.linalg.norm(fine,axis=1),1e-15),a['relative_error'])
            for arm in ARMS:
                row=run['arms'][arm]['history'][t];m,method=selected_policy(arm,policy)
                assert row['m']==m and row['method']==method
                x=np.asarray(row['root_responses']);assert x.shape==(3,BUDGET//m,3)
                for si,ids in enumerate(row['indices']):
                    assert len(ids)==BUDGET and len({tuple(i) for i in ids})==BUDGET
                    for chunk in np.array(ids).reshape(-1,m,2):
                        assert len(set(chunk[:,0]))==1 and len(set(chunk[:,1]%(M//m)))==1
                        assert chunk[:,0].min()>=0 and chunk[:,0].max()<K and chunk[:,1].min()>=0 and chunk[:,1].max()<M
                    if arm=='static':
                        expected=np.array([pool[si,j,k] for j,k in ids]).reshape(-1,m,3).mean(1)
                        errors.append(float(np.max(np.abs(expected-x[si]))))
                z=np.asarray(row['direction']);assert np.linalg.norm(z)<=1+1e-12
                if arm=='static': assert np.all(z==0)
                elif arm=='sham':assert np.isclose(np.linalg.norm(z),1)
                else:action_errors.append(float(np.max(np.abs(z-decide(x,method,method=='gate')))))
                assert np.allclose(row['weights'],.25+DOSE*Q@z,atol=1e-12,rtol=1e-12)
                assert min(row['weights'])>=0;decisions+=1;selected+=3*BUDGET
        roots=[x for g in run['readout'] for x in g]
        for r in roots:
            assert walk(r['g'],r['s'])[-1]==r['y']==walk(r['h'],r['s'])[-1]
            assert walk(r['c'],r['s'])[-1]==r['yc']!=r['y']
            for k in ('g','c','h'):
                g=tuple(r[k]);assert g not in seen;seen.add(g);variants+=1
        labels=np.array([[r[k] for r in roots] for k in ('y','yc','y')])
        for a in [run['baseline'],*run['arms'].values()]:
            hit=np.asarray(a['pred'])==labels;predictions+=hit.size
            assert a['accuracy']==hit[0].mean() and a['paired']==(hit[0]&hit[1]).mean() and a['sham_correct']==(hit[0]&hit[2]).mean()
    assert summarize(receipt['runs'],policy)==receipt['summary']
    assert max(errors)<1e-6 and max(action_errors)<1e-12 and min(target_norms)>1e-15
    return dict(replay_exact=True,verified_graph_variants=variants,verified_predictions=predictions,decisions=decisions,selected_labeled_roots=selected,static_atlas_max_error=max(errors),action_max_error=max(action_errors),min_target_norm=min(target_norms),evidence='receipt consistency and numerical step-size diagnostic; not independent gradient reproduction or confirmation')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('receipt',type=Path);p.add_argument('policy',type=Path);p.add_argument('fit_receipt',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    raw=a.policy.read_bytes();r=json.loads(a.receipt.read_bytes());assert hashlib.sha256(raw).hexdigest()==r['policy_sha256']
    result=audit(r,json.loads(raw),a.fit_receipt)
    with a.out.open('x') as f:json.dump(result,f,allow_nan=False,indent=2)
    print(json.dumps(result,indent=2))
