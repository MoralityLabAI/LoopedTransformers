"""CED-LOOP-06: CPU budget-conditioned selector distillation."""
import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path
from statistics import mean

import numpy as np
from value import BASE, BUDGETS, FAMILIES, K, feasible, readout, world

ARMS = ('full','rank','random','round','age','learned','learned_age','shuffled_age','agnostic_age')
FEATURES = ('uncertainty','size','degree','age','visits','last_update','mass','global_abs','remaining','budget','width')


def rollout(w, budget, arm, seed, models=None, target=None, collect=None):
    labels, anchors, edges, initial = w
    h = initial[:]
    groups = [[u for u in range(4*j,4*j+4) if u not in anchors] for j in range(K)]
    costs = [sum(len(edges[u]) for u in g) for g in groups]
    rng = random.Random(seed)
    last, visits, progress = [-1]*K, [0]*K, [0.]*K
    spent = calls = t = probes = selector_ns = 0
    rows = []
    started = time.process_time_ns()
    while spent < budget:
        st = time.process_time_ns()
        q = feasible(budget-spent,K if arm=='full' else 4)
        s = [sum(1-abs(h[u]) for u in g) for g in groups]
        raw = [math.exp(v/2) for v in s]
        p = [v/sum(raw) for v in raw]
        age = [t-v for v in last]
        if arm.startswith('learned') or arm in ('shuffled_age','agnostic_age') or collect is not None:
            avg = sum(map(abs,h))/len(h)
            x = np.array([[s[j]/4,len(g)/4,costs[j]/32,min(age[j],12)/12,min(visits[j],20)/20,
                           progress[j],p[j],avg,(budget-spent)/120,budget/120,q/K] for j,g in enumerate(groups)])
        if arm in ('full','rank'):
            selected = sorted(range(K),key=lambda j:(-p[j],j))[:q]
        elif arm=='random':
            selected = rng.sample(range(K),q)
        elif arm=='round':
            selected = [(calls+i)%K for i in range(q)]
        elif arm=='age':
            selected = sorted(range(K),key=lambda j:(-age[j],-s[j],j))[:q]
        else:
            agnostic = arm=='agnostic_age'
            score = predict(models[int(agnostic)],x,agnostic).tolist()
            if arm=='shuffled_age':
                rng.shuffle(score)
            selected = sorted(range(K),key=lambda j:(-(score[j]+(.10*age[j] if arm.endswith('_age') else 0)),j))[:q]
        selector_ns += time.process_time_ns()-st
        candidates = range(K) if collect is not None else selected
        updates = {j:[(u,h[u]+min(1.,4*p[j])*(sum(sign*h[v] for v,sign in edges[u])/len(edges[u])-h[u]))
                      for u in groups[j]] for j in candidates}
        if collect is not None:
            probes += K
            y = [sum((.5*(h[u]-labels[u])**2+.5*(h[u]-target[u])**2)-
                     (.5*(v-labels[u])**2+.5*(v-target[u])**2) for u,v in updates[j])/4 for j in range(K)]
            collect.append((x,np.array(y)))
        hh = h[:]
        for j in selected:
            progress[j] = sum(abs(v-h[u]) for u,v in updates[j])/max(1,len(updates[j]))
            for u,v in updates[j]:
                hh[u] = v
            last[j] = t
            visits[j] += 1
        h = hh
        spent += BASE+q
        calls += q
        t += 1
        rows.append({'q':q,'selected':selected,'spent':spent})
    elapsed = time.process_time_ns()-started
    exact,bit = readout(h,labels)
    assert spent==budget==BASE*t+calls
    return {'exact':exact,'bit':bit,'calls':calls,'passes':t,'unvisited':sum(v==0 for v in visits),
            'selector_ns':selector_ns,'cpu_ns':elapsed,'supervision_probes':probes,'steps':rows,'state':h}


def data(start,roots):
    batches,ids = [],[]
    teacher_calls = probes = 0
    begin = time.process_time()
    for root in range(start,start+roots):
        for family in FAMILIES:
            w = world(root,family)
            teacher = rollout(w,120,'full',0)
            teacher_calls += teacher['calls']
            for budget in BUDGETS:
                for arm in ('round','random','rank'):
                    local = []
                    r = rollout(w,budget,arm,f'{root}:{family}:{budget}:{arm}',target=teacher['state'],collect=local)
                    probes += r['supervision_probes']
                    batches.extend(local)
                    ids.extend([f'{family}:{root}']*len(local))
    x = np.concatenate([a for a,b in batches]); y = np.concatenate([b for a,b in batches])
    return x,y,np.repeat(np.asarray(ids),K),{'worlds':roots*len(FAMILIES),'rows':len(y),
           'teacher_calls':teacher_calls,'candidate_probes':probes,'cpu_s':time.process_time()-begin}


def basis(x,mu,scale,agnostic):
    z = (x-mu)/scale
    if agnostic:
        z[:,8:] = 0
    # Fixed second-order feature basis; all output coefficients are fitted.
    i,j = np.triu_indices(z.shape[1])
    return np.column_stack((np.ones(len(z)),z,z[:,i]*z[:,j]))


def predict(model,x,agnostic):
    mu,scale,w = model
    return basis(x,mu,scale,agnostic)@w


def fit(x,y,xv,yv,agnostic):
    start = time.process_time()
    mu,scale = x.mean(0),np.maximum(x.std(0),1e-6)
    z = basis(x,mu,scale,agnostic)
    w = np.linalg.solve(z.T@z+np.eye(z.shape[1])*10,z.T@y)
    model = mu,scale,w
    return model,{'validation_mse':float(np.mean((predict(model,xv,agnostic)-yv)**2)),
                  'mean_target_baseline_mse':float(np.mean((y.mean()-yv)**2)),
                  'parameters':len(w),'cpu_s':time.process_time()-start}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--train-roots',type=int,default=32); ap.add_argument('--val-roots',type=int,default=8)
    ap.add_argument('--eval-roots',type=int,default=32); ap.add_argument('--out',type=Path,default=Path('ced06'))
    a=ap.parse_args()
    if not all(1<=n<=10000 for n in (a.train_roots,a.val_roots,a.eval_roots)):
        ap.error('root counts must be in 1..10000')
    a.out.mkdir(parents=True,exist_ok=True)
    x,y,ids,tr=data(600000,a.train_roots); xv,yv,iv,va=data(620000,a.val_roots)
    assert not set(ids)&set(iv)
    np.savez_compressed(a.out/'supervision.npz',train_x=x,train_y=y,train_root=ids,val_x=xv,val_y=yv,val_root=iv,features=FEATURES)
    models=[]; fits=[]
    for agnostic in (False,True):
        model,log=fit(x,y,xv,yv,agnostic); models.append(model); fits.append(log)
    np.savez_compressed(a.out/'selector.npz',**{f'm{i}_{k}':v for i,m in enumerate(models) for k,v in zip(('mu','scale','w'),m)})
    records=[]; rng=random.Random(513)
    for root in range(640000,640000+a.eval_roots):
        for family in FAMILIES:
            w=world(root,family); target=rollout(w,120,'full',0)['state']
            for budget in BUDGETS:
                arms=list(ARMS); rng.shuffle(arms); runs={}
                for arm in arms:
                    r=rollout(w,budget,arm,f'{root}:{family}:{budget}:{arm}',models=models)
                    r['teacher_mse']=mean((u-v)**2 for u,v in zip(r.pop('state'),target))
                    runs[arm]=r
                assert len({tuple(s['q'] for s in r['steps']) for arm,r in runs.items() if arm!='full'})==1
                for arm,r in runs.items():
                    records.append({'root':f'{family}:{root}','family':family,'budget':budget,'arm':arm,**r})
    summary={str(b):{arm:{k:mean(r[k] for r in records if r['budget']==b and r['arm']==arm)
                          for k in ('exact','bit','teacher_mse','calls','passes','unvisited','selector_ns','cpu_ns')}
                     for arm in ARMS} for b in BUDGETS}
    manifest={'experiment':'CED-LOOP-06','unit':'family-specific generated root; one fitted selector per arm',
              'n_eval_units':a.eval_roots*len(FAMILIES),'n_records':len(records),'train':tr,'validation':va,'fits':fits,
              'root_starts':[600000,620000,640000],'features':FEATURES,'age_bonus':.10,'ridge_penalty':10,
              'target':'per-group decrease in 0.5 truth MSE + 0.5 full-width endpoint MSE (training only)',
              'primary_contrast':'learned_age vs age at budget 80','scientific_floor':.05,'planned_comparisons':24,
              'sealed_readout':False,'matched_sham_floor':None,'power':None,'verdict':'PILOT_ONLY',
              'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'generator_sha256':hashlib.sha256(Path(__file__).with_name('value.py').read_bytes()).hexdigest(),
              'numpy':np.__version__}
    for name in ('supervision.npz','selector.npz'):
        manifest[name+'_sha256']=hashlib.sha256((a.out/name).read_bytes()).hexdigest()
    manifest['manifest_sha256']=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    (a.out/'receipt.json').write_text(json.dumps({'manifest':manifest,'summary':summary,'records':records},separators=(',',':'))+'\n')
    print(json.dumps({'manifest':manifest,'summary':summary},indent=2))


if __name__=='__main__':
    main()
