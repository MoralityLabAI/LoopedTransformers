"""CPU-only terminal LoopCD proxy. Run python gym.py > results.json.
Synthetic fixed-point tasks, not model/LLM performance.
"""
import json
import time
import numpy as np

D = 24
FAMILIES = ('positive','mixed','oscillatory','rotation','nonnormal','nonlinear','unstable')
ARMS = ('base','fixed_015','scalar','guarded_ls','signed_ls','extra_pass','oracle')


def proposals(states):
    a, b, c = states
    u, v = b-a, c-b
    uu, vv = u@u, v@v
    uv = u@v
    lam = uv/max(uu, 1e-30)
    cos = uv/max(np.sqrt(uu*vv), 1e-30)
    delta = v-u
    denom = delta@delta
    raw = lam/(1-lam) if abs(1-lam)>1e-9 else 0.
    ls = -(v@delta)/max(denom, 1e-30)
    # Conservative positive-contraction gate; no truth or extra F call.
    w = float(np.clip(ls, 0., 2.)) if (0.<lam<.95 and cos>=.85 and vv<uu and denom>1e-20) else 0.
    signed = float(np.clip(ls,-.5,2.)) if (abs(lam)<.95 and abs(cos)>=.85 and vv<uu and denom>1e-20 and ls*lam>0) else 0.
    return {'base':c, 'fixed_015':c+.15*v, 'scalar':c+np.clip(raw,-.5,2.)*v,
            'guarded_ls':c+w*v, 'signed_ls':c+signed*v}, w


def task(rng, family):
    target = rng.choice([-1.,1.],D)*rng.uniform(.1,1.0,D)
    q,_ = np.linalg.qr(rng.normal(size=(D,D)))
    if family=='positive': a=np.diag(rng.uniform(.2,.9,D))
    elif family=='mixed': a=np.diag(rng.uniform(-.8,.9,D))
    elif family=='oscillatory': a=np.diag(rng.uniform(-.9,-.2,D))
    elif family=='rotation':
        a=np.zeros((D,D))
        for i in range(0,D,2):
            t=rng.uniform(.3,2.6); r=rng.uniform(.5,.9)
            a[i:i+2,i:i+2]=r*np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    elif family=='nonnormal': a=np.diag(rng.uniform(.25,.75,D))+np.diag(rng.uniform(.4,1.1,D-1),1)
    elif family=='nonlinear': a=np.diag(rng.uniform(.3,1.3,D))
    elif family=='unstable': a=np.diag(rng.uniform(.75,1.35,D))
    else: raise ValueError(family)
    a=q@a@q.T
    def f(x):
        z=a@(x-target)
        return target+(np.tanh(z) if family=='nonlinear' else z)
    return target, target+rng.normal(0,1.5,D), f


def run(seeds=range(8), n=128):
    t0=time.perf_counter(); rows=[]
    for family in FAMILIES:
        for seed in seeds:
            rng=np.random.default_rng(seed)
            stats={k:dict(err=[],bits=[],exact=[],harm=[]) for k in ARMS}; weights=[]
            for _ in range(n):
                target,h,f=task(rng,family)
                h1=f(h); h2=f(h1); h3=f(h2)
                p,w=proposals((h1,h2,h3)); weights.append(w)
                p['extra_pass']=f(h3)
                # Target-aware terminal oracle, only diagnostic; excludes extra pass.
                p['oracle']=min((h3+x*(h3-h2) for x in np.linspace(-.5,2.,51)),key=lambda z: np.linalg.norm(z-target))
                base=np.linalg.norm(h3-target)
                for k,z in p.items():
                    err=np.linalg.norm(z-target)/max(base,1e-30)
                    bits=np.sign(z)==np.sign(target)
                    stats[k]['err'].append(float(err)); stats[k]['bits'].append(float(bits.mean()))
                    stats[k]['exact'].append(float(bits.all())); stats[k]['harm'].append(float(err>1.01))
            rows.append(dict(family=family,seed=seed,n=n,positive_gate_rate=float(np.mean(np.array(weights)>0)),arms={k: {m:float(np.mean(v)) for m,v in s.items()} for k,s in stats.items()}))
    agg={f:{a:{m:float(np.mean([r['arms'][a][m] for r in rows if r['family']==f])) for m in ('err','bits','exact','harm')} for a in ARMS} for f in FAMILIES}
    macro={a:{m:float(np.mean([agg[f][a][m] for f in FAMILIES])) for m in ('err','bits','exact','harm')} for a in ARMS}
    return dict(config=dict(dim=D,seeds=list(seeds),n_per_family_seed=n,passes=3,weight_cap=2.,cos_min=.85,lambda_max=.95),rows=rows,families=agg,macro=macro,elapsed_s=time.perf_counter()-t0)


def self_test():
    for lam in (.2,.5,.65):
        x=np.array([1.,-2.]); t=np.array([.5,1.]); states=[t+lam**i*x for i in (1,2,3)]
        p,w=proposals(states); assert np.allclose(p['guarded_ls'],t); assert np.isclose(w,lam/(1-lam))
    for lam in (-.6,1.2):
        x=np.array([1.,-2.]); p,w=proposals([lam**i*x for i in (1,2,3)]); assert w==0 and np.array_equal(p['guarded_ls'],p['base'])
    x=np.array([1.,-2.]); t=np.array([.5,1.]); p,w=proposals([t+(-.6)**i*x for i in (1,2,3)]); assert np.allclose(p['signed_ls'],t)
    p,w=proposals([np.ones(D)]*3); assert w==0 and np.isfinite(p['scalar']).all()


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument('--seed-start',type=int,default=0); parser.add_argument('--seeds',type=int,default=8); args=parser.parse_args()
    self_test(); print(json.dumps(run(range(args.seed_start,args.seed_start+args.seeds)),indent=2))
