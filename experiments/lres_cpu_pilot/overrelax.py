"""Exploratory LRES-03C: calibration of signed updates under injected faults."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from progress import make_splits, train, onehot, T, MAX, DEPTHS, FAMILIES

# Fault acts only after the original training horizon. Each pair is
# (weight on old state, weight on one-extra-edge proposal).
FAULTS = {
    'lag60': ((.60,0.),)*4,
    'phase_lag': ((.25,0.),(.65,0.),(.75,0.),(.40,0.)),
    'mixed_direction': ((.35,.30),(.45,.20),(.20,.45),(.40,.25)),
}
GRID=(0.,.25,.5,.75,1.,1.25,1.5,1.75,2.,2.25,2.5,3.,3.5,4.)

def candidate(model,h,edges,p,profile,t):
    q=model(h,edges,p)
    if t<=T:return q
    a,b=profile[(t-T-1)%len(profile)]
    extra=torch.zeros_like(q).scatter_add(1,edges,q)
    return (1-a-b)*q+a*h+b*extra

def update(h,q,a):
    z=(h+a*(q-h)).clamp_min(0.)
    return z/z.sum(-1,keepdim=True).clamp_min(1e-12)

@torch.no_grad()
def fit(model,data,profile,seed,shuffle=False):
    edges,y,family=data; p=onehot(y[:,0]); ds=[]; ys=[]
    rng=np.random.default_rng(seed)
    for t in range(T+1,2*T+1):
        # Exact state before the transition, on calibration maps only.
        h=onehot(y[:,t-1]); q=candidate(model,h,edges,p,profile,t)
        target=onehot(y[:,t])
        if shuffle:
            for f in range(len(FAMILIES)):
                ix=np.flatnonzero(family.numpy()==f)
                target[ix]=target[rng.permutation(ix)].clone()
        ds.append(q-h);ys.append(target-h)
    d=torch.stack(ds);v=torch.stack(ys)
    pool=float(((d*v).sum()/d.square().sum().clamp_min(1e-12)).clamp(0,4))
    phase=((d*v).sum((1,2))/d.square().sum((1,2)).clamp_min(1e-12)).clamp(0,4).tolist()
    return pool,phase

@torch.no_grad()
def evaluate(model,data,profile,alphas):
    edges,y,family=data;p=h=onehot(y[:,0]);states=[h];start=time.process_time()
    for t in range(1,MAX+1):
        q=candidate(model,h,edges,p,profile,t)
        h=q if t<=T else update(h,q,alphas[(t-T-1)%len(alphas)])
        states.append(h)
    h=torch.stack(states);ok=h.argmax(-1)==y.T;brier=(h-onehot(y.T)).square().sum(-1)
    return {'late_acc':float(ok[T+1:].float().mean()),'late_brier':float(brier[T+1:].mean()),
            'depth':{str(d):{'acc':float(ok[d].float().mean()),'brier':float(brier[d].mean())} for d in DEPTHS},
            'cpu_s':time.process_time()-start,'core_calls':MAX}

def run(seeds,steps):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);records=[]
    for root in range(seeds):
        seed=10000*(root+1);tr,ca,te=make_splits(seed);model,ts=train(seed+1,tr,steps)
        for name,profile in FAULTS.items():
            a,phase=fit(model,ca,profile,seed+2);_,shuf=fit(model,ca,profile,seed+3,True)
            grid={v:evaluate(model,ca,profile,[v]) for v in GRID}
            best=max(grid,key=lambda k:(grid[k]['late_acc'],-grid[k]['late_brier']))
            choices={'fault_only':[1.],'stop4':[0.],'best_fixed_cal':[best],'convex_phase':[min(x,1.) for x in phase],
                     'signed_pool':[a],'signed_phase':phase,'shuffled_phase':shuf}
            results={k:evaluate(model,te,profile,v) for k,v in choices.items()}
            records.append({'root':root,'fault':name,'train_cpu_s':ts,'pool_alpha':a,'phase_alpha':phase,'shuffled_alpha':shuf,
                            'best_fixed_alpha':best,'cal_grid':grid,'test':results})
        print('root',root,flush=True)
    return {'protocol':'lres03c-exploratory-v1','torch':str(torch.__version__),'seeds':seeds,'steps':steps,'faults':FAULTS,'records':records}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=8);p.add_argument('--steps',type=int,default=160);p.add_argument('--out',type=Path,default=Path('overrelax_receipts.json'));a=p.parse_args()
    a.out.write_text(json.dumps(run(a.seeds,a.steps),indent=2,allow_nan=False)+'\n')
