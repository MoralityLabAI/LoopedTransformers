"""SLT-07: developmental-state allocation and multifidelity response estimates."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.func import functional_call

from amortized import EPS, H, N, Q, U, Pointer, allocation, audit, make, rollout, strata, tensors, walk

FIT = tuple(range(131, 137))
TEST = tuple(range(141, 149))
AGES = (36, 44, 52, 60)
BLOCKS, POOL, DIAG, BUDGET, REPS, K = 4, 72, 24, 72, 256, 6
ARMS = ('equal','global','stage','age','state','global_cv','age_cv','state_cv','oracle')


def paired_margin(logits, labels):
    correct=logits.gather(1,labels[:,None]).squeeze(1)
    other=logits.masked_fill(nn.functional.one_hot(labels,N).bool(),-torch.inf).logsumexp(1)
    margin=(correct-other).reshape(3,-1)
    return -.25*torch.logsumexp(-margin[:2]/.25,dim=0)


def response(model,p,block,groups):
    g,s,y=tensors(groups); rows=[r for group in groups for r in group]
    y4=torch.tensor([walk(r[k],r['s'],4)[-1] for k in ('g','c','h') for r in rows])
    assert all(walk(r['h'],r['s'],4)[-1]==walk(r['g'],r['s'],4)[-1] for r in rows)
    cols=[]
    for v in torch.tensor(Q).T:
        values=[]
        for sign in (-1,1):
            q=rollout(model,p,block,U+sign*EPS*v)
            with torch.no_grad():
                z=functional_call(model,q,(g,s,12))
                values.append(torch.stack([paired_margin(z[:,-1],y),paired_margin(z[:,3],y4)],-1))
        cols.append(((values[1]-values[0])/(2*EPS)).numpy())
    return np.stack(cols,axis=1).reshape(3,POOL,3,2)


def features(model,p,data):
    g,s,y=data
    with torch.no_grad():
        z=functional_call(model,p,(g,s,4)); hits=(z.argmax(-1)==y).double().mean(0)
        ce=nn.functional.cross_entropy(z.transpose(1,2),y,reduction='none').mean(0)
    return [float(ce[0]),float(hits[0]),float(hits[0]-hits[3]),float(ce[3])]


def atlas(seed,age):
    torch.set_num_threads(1);torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(seed+1);prng=random.Random(seed+700);seen=set()
    worlds=[strata(rng,prng,seen,POOL) for _ in range(BLOCKS)]
    diag=[make(rng,DIAG,0,seen,4) for _ in range(BLOCKS)]
    verified=audit(worlds); model=Pointer();opt=torch.optim.Adam(model.parameters(),lr=.012)
    for t in range(age):
        g,s,y=make(rng,32,t%4,seen,4);opt.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(model(g,s,4).transpose(1,2),y).backward();opt.step()
    model=model.double();p={k:v.detach().clone().requires_grad_() for k,v in model.named_parameters()};records=[]
    for t,groups in enumerate(worlds):
        f=features(model,p,diag[t]);block=[[make(rng,8,j,seen,4) for j in range(4)] for _ in range(H)]
        a=response(model,p,block,groups);assert np.isfinite(a).all()
        records.append(dict(seed=seed,stage=t,age=age+t*H,features=f,pool=a.tolist(),groups=groups,diagnostic_graphs=diag[t][0].tolist()))
        p=rollout(model,p,block,U)
    return dict(seed=seed,start_age=age,verified_graph_variants=verified,records=records)


def moments(a):
    z=a-a.mean(1,keepdims=True)
    return np.stack([(z[:,:,:,0]**2).sum(2).mean(1),(z[:,:,:,1]**2).sum(2).mean(1),(z[:,:,:,0]*z[:,:,:,1]).sum(2).mean(1)],1)


def fit(runs):
    rows=[x for r in runs for x in r['records']];x=np.array([r['features'] for r in rows]);scale=np.maximum(x.std(0),.05)
    records=[]
    for r in rows:
        m=moments(np.array(r['pool']));m/=max(m[:,0].mean(),1e-15)
        records.append(dict(seed=r['seed'],stage=r['stage'],age=r['age'],features=r['features'],moments=m.tolist()))
    return dict(schema='slt07.frozen.v1',fit_seeds=list(FIT),test_seeds=list(TEST),feature_scale=scale.tolist(),records=records,offline_deep_equivalent=len(rows)*(3*POOL+1),budget=BUDGET,primary='state CV vs equal conditional MSE at matched nominal cost',evidence='PUBLIC_DEVELOPMENT_ONLY')


def prior(policy,row,kind):
    records=policy['records'];x=np.array(row['features']);scale=np.array(policy['feature_scale'])
    if kind=='global':sel=records
    elif kind=='stage':sel=[r for r in records if r['stage']==row['stage']]
    elif kind=='age':sel=sorted(records,key=lambda r:(abs(r['age']-row['age']),r['seed'],r['stage']))[:K]
    else:sel=sorted(records,key=lambda r:(np.linalg.norm((np.array(r['features'])-x)/scale),r['seed'],r['stage']))[:K]
    return np.mean([r['moments'] for r in sel],axis=0)


def cv_risk(v,n,m,beta):
    h,l,c=v
    return h/n if m==0 else h/n+beta*beta*l*(1/n+1/m)-2*beta*c/n


def cv_plan(v,budget):
    choices=[]
    for n in range(4,budget//3+1):
        m=budget-3*n
        if m and m<4:continue
        beta=(m/(n+m))*v[2]/max(v[1],1e-15) if m else 0.
        choices.append((cv_risk(v,n,m,beta),n,m,float(beta)))
    # Allow high-only allocation with unused fractional cost.
    n=budget//3;choices.append((v[0]/n,n,0,0.))
    return min(choices)[1:]


def plan(policy,row,kind):
    if kind=='equal':return [(24,0,0.)]*3
    v=moments(np.array(row['pool'])) if kind=='oracle' else prior(policy,row,kind.replace('_cv',''))
    if kind.endswith('_cv') or kind=='oracle':
        budgets=[71]*3 if kind.startswith('state') else [72]*3
        return [cv_plan(s,b) for s,b in zip(v,budgets)]
    n=allocation(v[:,0],71 if kind=='state' else 72)
    return [(int(k),0,0.) for k in n]


def assess(policy,runs):
    records=[]
    for run in runs:
        for row in run['records']:
            pool=np.array(row['pool']);v=moments(pool);mu=pool[:,:,:,0].mean((0,1));nrng=np.random.default_rng(row['seed']*100+row['stage'])
            ip=nrng.integers(POOL,size=(3,REPS,72));il=nrng.integers(POOL,size=(3,REPS,72));metrics={}
            for arm in ARMS:
                pl=plan(policy,row,arm);estimated=np.zeros((REPS,3));risk=0.
                for i,(n,m,beta) in enumerate(pl):
                    z=pool[i,ip[i,:,:n]];est=z[:,:,:,0].mean(1)
                    if m:est+=beta*(pool[i,il[i,:,:m],:,1].mean(1)-z[:,:,:,1].mean(1))
                    estimated+=est/3;risk+=cv_risk(v[i],n,m,beta)/9
                err=((estimated-mu)**2).sum(1);dot=estimated@mu
                cosine=dot/np.maximum(np.linalg.norm(estimated,axis=1)*np.linalg.norm(mu),1e-15)
                metrics[arm]=dict(plan=pl,risk=float(risk),mc_mse=float(err.mean()),mean_cosine=float(cosine.mean()),wrong_direction=float((dot<=0).mean()),ticks=sum(3*n+m for n,m,b in pl)+(3 if arm.startswith('state') else 0))
                assert metrics[arm]['ticks']<=216
            records.append(dict(seed=row['seed'],stage=row['stage'],age=row['age'],features=row['features'],true_cov=v.tolist(),metrics=metrics))
    means={a:{k:float(np.mean([r['metrics'][a][k] for r in records])) for k in ('risk','mc_mse','mean_cosine','wrong_direction','ticks')} for a in ARMS}
    base=means['equal']['risk'];ratios={a:means[a]['risk']/base for a in ARMS};saved=BUDGET*(1-ratios['state_cv'])
    by_seed={str(s):{a:float(np.mean([r['metrics'][a]['risk'] for r in records if r['seed']==s])/np.mean([r['metrics']['equal']['risk'] for r in records if r['seed']==s])) for a in ARMS} for s in TEST}
    return dict(summary=dict(means=means,relative_risk=ratios,ratios_by_seed=by_seed,offline_deep_equivalent=policy['offline_deep_equivalent'],root_equivalent_saved=saved,modeled_break_even=int(np.ceil(policy['offline_deep_equivalent']/saved)) if saved>0 else None,checkpoints=len(records),conditional_resamples=len(records)*REPS,correlation_mean=float(np.mean([np.mean(np.array(r['true_cov'])[:,2]/np.sqrt(np.maximum(np.array(r['true_cov'])[:,0]*np.array(r['true_cov'])[:,1],1e-30))) for r in records]))),records=records,runs=runs)


def write(path,value):
    with path.open('x') as f:json.dump(value,f,allow_nan=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='cmd',required=True)
    f=sub.add_parser('fit');f.add_argument('--out',type=Path,required=True);f.add_argument('--atlas',type=Path,required=True)
    e=sub.add_parser('evaluate');e.add_argument('policy',type=Path);e.add_argument('--out',type=Path,required=True)
    a=p.parse_args();t=time.monotonic()
    if a.cmd=='fit':
        if a.out.exists() or a.atlas.exists():p.error('fresh outputs required')
        runs=[atlas(s,AGES[i%len(AGES)]) for i,s in enumerate(FIT)];policy=fit(runs);write(a.atlas,dict(runs=runs,elapsed_seconds=time.monotonic()-t));write(a.out,policy)
        print(json.dumps({'fit_seeds':list(FIT),'offline_cost':policy['offline_deep_equivalent'],'elapsed_seconds':time.monotonic()-t}),flush=True)
    else:
        if a.out.exists():p.error('fresh output required')
        raw=a.policy.read_bytes();policy=json.loads(raw);assert policy['schema']=='slt07.frozen.v1' and policy['fit_seeds']==list(FIT) and policy['test_seeds']==list(TEST)
        runs=[]
        for i,s in enumerate(TEST):
            runs.append(atlas(s,AGES[i%len(AGES)]));print('completed seed',s,flush=True)
        result=assess(policy,runs);result.update(policy_sha256=hashlib.sha256(raw).hexdigest(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),elapsed_seconds=time.monotonic()-t,evidence='PUBLIC_DEVELOPMENT_ONLY; static checkpoint risk; no downstream training effect measured');write(a.out,result);print(json.dumps(result['summary'],indent=2),flush=True)
