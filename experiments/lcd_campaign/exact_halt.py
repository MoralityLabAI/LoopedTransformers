"""Exact-state stopping: independent fit/calibration/test seeds, paired CPU proxy."""
import argparse, gzip, json
from pathlib import Path
import numpy as np
from campaign import halting_data, signed
from learned_halt import features

FIT=tuple(range(88,96)); CAL=tuple(range(104,112)); TEST=tuple(range(112,132))
PENALTIES=(.01,.025,.05,.075,.10,.15,.20,.30)
DEPTHS=np.arange(3,7)


def dataset(seeds,n=64):
    keys=[]; x=[]; y=[]; bits=[]
    for fam,seed,i,t,h in halting_data(seeds,n):
        keys.append((fam,seed,i))
        z=[signed(h[k-2:k+1]) for k in DEPTHS]
        b=np.array([(np.sign(v)==np.sign(t)).mean() for v in z])
        x.append([features(h,k) for k in DEPTHS[:-1]])
        bits.append(b); y.append(b==1)
    return keys,np.array(x),np.array(y,dtype=int),np.array(bits)


def choose(x,w):
    k=np.full(len(x),3,dtype=int)
    for j in reversed(range(3)):
        k=np.where(x[:,j]@w[j]<=0,j,k)
    return k


def fit(x,y,penalty):
    w={}; later=np.full(len(x),3,dtype=int); ix=np.arange(len(x))
    for j in reversed(range(3)):
        z=x[:,j]; d=y[ix,later]-y[:,j]-penalty*(later-j)
        w[j]=np.linalg.solve(z.T@z+.5*np.eye(z.shape[1]),z.T@d)
        later=np.where(z@w[j]<=0,j,later)
    return w


def score(k,y,b):
    i=np.arange(len(k)); return dict(exact=float(y[i,k].mean()),bits=float(b[i,k].mean()),passes=float((k+3).mean()),correct=int(y[i,k].sum()))


def run(out):
    _,x,y,b=dataset(FIT); _,cx,cy,cb=dataset(CAL)
    candidates=[]
    for p in PENALTIES:
        w=fit(x,y,p); s=score(choose(cx,w),cy,cb); candidates.append((p,w,s))
    # Freeze before test generation: maximize calibration exact under 4.5 passes,
    # otherwise choose minimum cost. Break ties toward smaller compute.
    feasible=[a for a in candidates if a[2]['passes']<=4.5]
    p,w,_=max(feasible,key=lambda a:(a[2]['exact'],-a[2]['passes'])) if feasible else min(candidates,key=lambda a:a[2]['passes'])
    bw=fit(x,b,.01)
    keys,tx,ty,tb=dataset(TEST); k=choose(tx,w); bk=choose(tx,bw)
    # Cost-matched permutation of selected depths, label-blind diagnostic.
    # Preserves total calls exactly, removes state-dependent allocation.
    rng=np.random.default_rng(20261130); shuffled=rng.permutation(k)
    ix=np.arange(len(k)); oracle=np.argmax(ty-.0001*np.arange(4),axis=1)
    arms={f'fixed{j+3}':np.full(len(k),j,dtype=int) for j in range(4)}
    arms.update(exact_policy=k,bit_policy=bk,shuffled_budget=shuffled,oracle=oracle)
    scores={a:score(v,ty,tb) for a,v in arms.items()}
    families={f:{a:score(v[m],ty[m],tb[m]) for a,v in arms.items()} for f in sorted({q[0] for q in keys}) for m in [np.array([q[0]==f for q in keys])]}
    d=ty[ix,k]-ty[ix,shuffled]; block=np.array([d[[q[1]==s for q in keys]].mean() for s in TEST]); r=np.random.default_rng(29); ci=np.quantile(r.choice(block,(20000,len(block)),replace=True).mean(axis=1),[.025,.975]).tolist()
    out.mkdir(parents=True,exist_ok=True)
    with gzip.open(out/'exact_halt_cases.jsonl.gz','wt') as stream:
        for i,(fam,seed,j) in enumerate(keys):
            stream.write(json.dumps(dict(family=fam,seed=seed,case=j,exact_by_depth=ty[i].tolist(),bits_by_depth=tb[i].tolist(),depths={a:int(v[i]+3) for a,v in arms.items()}))+'\n')
    result=dict(fit_seeds=FIT,calibration_seeds=CAL,test_seeds=TEST,n_cases=len(keys),selected_penalty=p,calibration=[dict(penalty=a,**s) for a,_,s in candidates],weights={str(j+3):v.tolist() for j,v in w.items()},scores=scores,families=families,exact_vs_shuffled=dict(wins=int((d>0).sum()),losses=int((d<0).sum()),seed_bootstrap_ci=ci),scope='synthetic offline replay, descriptive seed-block interval')
    (out/'exact_halt.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps({k:result[k] for k in ('n_cases','selected_penalty','calibration','scores','exact_vs_shuffled')},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True); run(p.parse_args().out)
