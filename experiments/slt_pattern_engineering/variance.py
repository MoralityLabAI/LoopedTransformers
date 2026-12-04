"""SLT-05: finite-pool allocation and matched public curriculum control."""
import argparse
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.func import functional_call
from discover import EPS, H, LR, Q, audit_roots, gen, tensors, walk
from horizon import rollout
from pointer import N, Pointer, losses, make

PILOT, BUDGET, POOL, REPS = 8, 48, 48, 256
ARMS = ('static','iid','balanced','neyman','shrunk','gated','sham')
U = torch.full((4,), .25, dtype=torch.double)


def stratify(rng, prng, seen, n):
    groups = [[], [], []]
    for _ in range(20000):
        if all(len(g)==n for g in groups): return groups
        r=gen(rng,prng,1,seen,0,12,long=True)[0]
        i=min(2,len(set(walk(r['g'],r['s'],12)[:-1]))-5)
        if len(groups[i])<n: groups[i].append(r)
    raise RuntimeError('stratum generation cap')


def margin(model,p,data):
    g,s,y=data
    l=functional_call(model,p,(g,s,12))[:,-1]
    m=(l.gather(1,y[:,None]).squeeze(1)-l.masked_fill(torch.nn.functional.one_hot(y,N).bool(),-torch.inf).logsumexp(1)).reshape(3,-1)
    return -.25*torch.logsumexp(-m[:2]/.25,dim=0)


def responses(model,p,block,groups):
    data=tensors([r for g in groups for r in g]); cols=[]
    for v in torch.tensor(Q).T:
        states=[rollout(model,p,block,U+sign*EPS*v,LR,False)[-1] for sign in (-1,1)]
        with torch.no_grad(): lo,hi=[margin(model,q,data) for q in states]
        cols.append(((hi-lo)/(2*EPS)).numpy())
    return np.stack(cols,1).reshape(3,-1,3)


def allocation(var,budget=BUDGET,minimum=4):
    # Exact equal-cost integer optimum: take largest remaining marginal decrease.
    if budget<3*minimum or minimum<1: raise ValueError('invalid budget')
    n=np.full(3,minimum,dtype=int); v=np.asarray(var)
    for _ in range(budget-int(n.sum())): n[int(np.argmax(v/(n*(n+1))))]+=1
    return n


def estimate(x):
    return np.mean([a.mean(0) for a in x],0), float(sum(a.var(0,ddof=1).sum()/len(a) for a in x)/9)


def simulation(pool,rng):
    # Conditional finite pool; independent with-replacement resamples, fixed mean.
    mu=pool.mean((0,1)); var=pool.var(1).sum(1); flat=pool.reshape(-1,3)
    optimum=allocation(var); equal=np.full(3,BUDGET//3)
    out={k:[] for k in ('iid','balanced','neyman','shrunk','oracle')}; ns=[]
    for _ in range(REPS):
        pilot=[a[rng.integers(len(a),size=PILOT)] for a in pool]
        pv=np.array([a.var(0,ddof=1).sum() for a in pilot]); n=allocation(pv); ns.append(n.tolist()); shrunk=allocation(.25*pv+.75*pv.mean())
        draws=flat[rng.integers(len(flat),size=BUDGET)]
        out['iid'].append((float(np.sum((draws.mean(0)-mu)**2)),float(flat.var(0).sum()/BUDGET)))
        for name,count in [('balanced',equal),('neyman',n),('shrunk',shrunk),('oracle',optimum)]:
            x=[a[rng.integers(len(a),size=k)] for a,k in zip(pool,count)]
            c,v=estimate(x); err=float(np.sum((c-mu)**2)); risk=float(np.sum(var/count)/9)
            action=np.linalg.norm(c)>np.sqrt(v/.1)
            out[name].append((err,risk,err<=risk/.1,err<=v/.1,action,action and c@mu<=0))
    result={}
    for k,vals in out.items():
        a=np.array(vals,dtype=float); d=dict(mse=float(a[:,0].mean()),theoretical_mse=float(a[:,1].mean()))
        if k!='iid': d.update(true_coverage=float(a[:,2].mean()),plugin_coverage=float(a[:,3].mean()),actions=int(a[:,4].sum()),wrong=int(a[:,5].sum()))
        result[k]=d
    return dict(result=result,pool_mean=mu.tolist(),var=var.tolist(),oracle_n=optimum.tolist(),pilot_n=np.mean(ns,0).tolist())


def choose(a,orders,counts,arm,sham):
    pilot,pool=a[:,:PILOT],a[:,PILOT:]; pv=pilot.var(1,ddof=1).sum(1)
    n=allocation(pv) if arm=='neyman' else allocation(.25*pv+.75*pv.mean()) if arm in ('shrunk','gated') else counts if arm=='iid' else np.full(3,BUDGET//3)
    x=[v[o[:k]] for v,o,k in zip(pool,orders,n)]
    if arm=='iid':
        d=np.concatenate(x); c=d.mean(0); v=float(d.var(0,ddof=1).sum()/BUDGET)
    else: c,v=estimate(x)
    norm=float(np.linalg.norm(c)); eps=float(np.sqrt(v/.1)); agree=bool(c@pilot.mean((0,1))>0)
    frac=max(0.,1-eps/max(norm,1e-15)) if arm=='gated' and agree else 0. if arm in ('static','gated') else 1.
    delta=.2*frac*(sham if arm=='sham' else c/max(norm,1e-15))
    return delta,dict(n=n.tolist(),response=c.tolist(),se=float(np.sqrt(v)),epsilon=eps,agree=agree,fraction=frac,indices=[o[:k].tolist() for o,k in zip(orders,n)])


def score(model,p,groups):
    data=tensors([r for g in groups for r in g]);g,s,y=data
    with torch.no_grad():
        pred=functional_call(model,p,(g,s,12))[:,-1].argmax(1).reshape(3,-1); hits=pred==y.reshape(3,-1); pair=(hits[0]&hits[1]).double()
        return dict(paired=float(pair.mean()),accuracy=float(hits[0].double().mean()),sham_correct=float((hits[0]&hits[2]).double().mean()),stratum_pair=pair.reshape(3,-1).mean(1).tolist(),margin=float(margin(model,p,data).mean()),pred=pred.tolist())


def run(seed,blocks):
    torch.set_num_threads(1);torch.manual_seed(seed);rng=torch.Generator().manual_seed(seed+1);prng=random.Random(seed+700);nrng=np.random.default_rng(seed+900);seen=set()
    readout=stratify(rng,prng,seen,48);worlds=[stratify(rng,prng,seen,PILOT+POOL) for _ in range(blocks)]
    verified=audit_roots([r for groups in [readout,*worlds] for g in groups for r in g])
    model=Pointer();opt=torch.optim.Adam(model.parameters(),lr=.012)
    for t in range(50):
        d=make(rng,32,t%4,seen,4);opt.zero_grad(set_to_none=True);losses(model,d).mean().backward();opt.step()
    model=model.double();initial={k:v.detach().clone().requires_grad_() for k,v in model.named_parameters()}
    params={a:{k:v.detach().clone().requires_grad_() for k,v in initial.items()} for a in ARMS};history={a:[] for a in ARMS};res=[]
    for t,groups in enumerate(worlds):
        batch=[[make(rng,8,j,seen,4) for j in range(4)] for _ in range(H)]
        orders=[nrng.permutation(POOL) for _ in range(3)];counts=nrng.multinomial(BUDGET,[1/3]*3);sham=nrng.normal(size=3);sham/=np.linalg.norm(sham)
        for arm,p in params.items():
            a=responses(model,p,batch,groups)
            if arm=='static': res.append(simulation(a[:,PILOT:],np.random.default_rng(seed*100+t)))
            delta,info=choose(a,orders,counts,arm,sham);w=U+torch.tensor(Q@delta)
            assert w.min()>=0 and abs(float(w.sum())-1)<1e-12 and sum(info['n'])==BUDGET
            params[arm]=rollout(model,p,batch,w,LR,False)[-1]
            history[arm].append(dict(block=t,weights=w.tolist(),**info,root_responses=a.tolist()))
    return dict(seed=seed,blocks=blocks,baseline=score(model,initial,readout),arms={a:dict(score(model,p,readout),history=history[a]) for a,p in params.items()},resolution=res,readout=readout,worlds=worlds,verified_eval_variants=verified,reserved_graphs=len(seen),evidence='PUBLIC_DEVELOPMENT_ONLY; finite-pool resampling conditional; plugin screen not certified')


def summarize(runs):
    res=[x for r in runs for x in r['resolution']];out={}
    for k in ('iid','balanced','neyman','shrunk','oracle'):
        vals=[x['result'][k] for x in res];out[k]={f:float(np.mean([v[f] for v in vals])) for f in vals[0]}
        for f in ('actions','wrong'):
            if f in vals[0]:out[k][f]=sum(v[f] for v in vals)
    return dict(seeds=len(runs),checkpoints=len(res),resampling_trials=len(res)*REPS,nominal_root_budget=BUDGET+3*PILOT,resolution=out,pilot_n=np.mean([x['pilot_n'] for x in res],0).tolist(),oracle_n=np.mean([x['oracle_n'] for x in res],0).tolist(),baseline_pair=float(np.mean([r['baseline']['paired'] for r in runs])),arms={a:dict(paired=float(np.mean([r['arms'][a]['paired'] for r in runs])),margin=float(np.mean([r['arms'][a]['margin'] for r in runs])),delta_by_seed=[r['arms'][a]['paired']-r['arms']['static']['paired'] for r in runs],mean_fraction=float(np.mean([h['fraction'] for r in runs for h in r['arms'][a]['history']])),active=sum(h['fraction']>0 for r in runs for h in r['arms'][a]['history'])) for a in ARMS})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=[111,112,113,114]);p.add_argument('--blocks',type=int,default=5);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists() or not 1<=len(set(a.seeds))==len(a.seeds)<=8 or not 1<=a.blocks<=8:p.error('bounded distinct public seeds, fresh path')
    t=time.monotonic();runs=[]
    for seed in a.seeds:
        r=run(seed,a.blocks);runs.append(r);print(json.dumps(summarize([r])),flush=True)
    with a.out.open('x') as f:json.dump(dict(summary=summarize(runs),runs=runs,elapsed_seconds=time.monotonic()-t),f,allow_nan=False)
