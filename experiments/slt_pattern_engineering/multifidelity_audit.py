"""Replay SLT-07 conditional risk; retrospective joint integer-budget audit."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from multifidelity import ARMS, FIT, TEST, BUDGET, POOL, cv_risk, moments, prior, plan, assess, fit
from amortized import audit


def joint(v,budget):
    # Exact dynamic program: minimize fitted sum of stratum trace risks, with
    # integer costs (paired high/low=3, additional independent low=1).
    options=[]
    for h,l,c in v:
        row=[]
        for n in range(4,min(POOL,budget//3)+1):
            for m in [0,*range(4,min(POOL,budget-3*n)+1)]:
                cost=3*n+m
                if cost>budget:continue
                beta=m/(n+m)*c/max(l,1e-15) if m else 0.
                row.append((cost,cv_risk((h,l,c),n,m,beta),(n,m,float(beta))))
        best={}
        for cost,err,pl in row:
            if cost not in best or err<best[cost][0]:best[cost]=(err,pl)
        options.append([(cost,err,pl) for cost,(err,pl) in best.items()])
    dp={0:(0.,[])}
    for opts in options:
        out={}
        for spent,(risk,pl) in dp.items():
            for cost,err,p in opts:
                j=spent+cost;val=risk+err
                if j<=budget and (j not in out or val<out[j][0]):out[j]=(val,pl+[p])
        dp=out
    return min(dp.values(),key=lambda x:x[0])[1]


def run(receipt,policy,fit_atlas):
    assert policy==fit(fit_atlas['runs'])
    assert tuple(r['seed'] for r in fit_atlas['runs'])==FIT
    assert tuple(r['seed'] for r in receipt['runs'])==TEST
    variants=0; diag_count=0
    for run in fit_atlas['runs']+receipt['runs']:
        rows=run['records']; groups=[r['groups'] for r in rows]
        count=audit(groups);assert count==run['verified_graph_variants'];variants+=count
        seen={tuple(r[k]) for gs in groups for g in gs for r in g for k in ('g','c','h')}
        for r in rows:
            for g in r['diagnostic_graphs']:
                assert tuple(g) not in seen;seen.add(tuple(g));diag_count+=1
    replay=json.loads(json.dumps(assess(policy,receipt['runs'])))
    assert replay['summary']==receipt['summary'] and replay['records']==receipt['records']
    rs=[];rhos=[];n_cv=0
    for run in receipt['runs']:
        for row in run['records']:
            v=moments(np.array(row['pool']));r2=v[:,2]**2/np.maximum(v[:,0]*v[:,1],1e-30);rhos.extend(r2.tolist())
            estimates={'oracle_joint':v,'global_joint':prior(policy,row,'global'),'age_joint':prior(policy,row,'age'),'state_joint':prior(policy,row,'state')}
            risk={};plans={}
            for k,z in estimates.items():
                pl=joint(z,213 if k=='state_joint' else 216)
                risk[k]=float(sum(cv_risk(s,n,m,b) for s,(n,m,b) in zip(v,pl))/9)
                plans[k]=pl;assert sum(3*n+m for n,m,b in pl)<= (213 if k=='state_joint' else 216)
                if k=='oracle_joint':n_cv+=sum(m>0 for n,m,b in pl)
            risk['equal']=float(v[:,0].sum()/216)
            rs.append(dict(seed=row['seed'],stage=row['stage'],risk=risk,plans=plans,rho_squared=r2.tolist()))
    means={k:float(np.mean([r['risk'][k] for r in rs])) for k in rs[0]['risk']}
    return dict(verified_graph_variants=variants,verified_diagnostic_graphs=diag_count,replay_exact=True,mean_rho_squared=float(np.mean(rhos)),rho_squared_above_one_third=sum(x>1/3 for x in rhos),max_rho_squared=max(rhos),stratum_checkpoints=len(rhos),oracle_joint_low_active=n_cv,joint_risk=means,joint_relative_risk={k:v/means['equal'] for k,v in means.items()},records=rs,evidence='retrospective secondary audit on public test checkpoints; not confirmation')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('receipt',type=Path);p.add_argument('policy',type=Path);p.add_argument('fit_atlas',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    raw=a.policy.read_bytes();receipt=json.loads(a.receipt.read_bytes());assert hashlib.sha256(raw).hexdigest()==receipt['policy_sha256']
    r=run(receipt,json.loads(raw),json.loads(a.fit_atlas.read_bytes()))
    with a.out.open('x') as f:json.dump(r,f,allow_nan=False,indent=2)
    print(json.dumps({k:v for k,v in r.items() if k!='records'},indent=2))
