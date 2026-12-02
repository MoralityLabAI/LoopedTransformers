"""Matched-depth terminal vector extrapolation. Requires lcd01/gym.py and NumPy."""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lcd01'))
from gym import FAMILIES, task, proposals

ARMS = ('base3','signed3','anchor_aa3','anchor_guard3','hybrid3','base4','signed4','aa4','guard4','hybrid4','base5')


def aa(states, guarded=False):
    """Three residuals, affine terminal readout; no additional F evaluation."""
    x = np.asarray(states, dtype=np.float64)
    if x.ndim != 2 or len(x) != 4:
        raise ValueError('expected four same-coordinate vectors')
    r = np.diff(x, axis=0)
    norm = np.linalg.norm(r, axis=1)
    base = x[-1]
    if not np.isfinite(x).all() or norm[-1] < 1e-12:
        return base.copy(), False
    B = (r[:-1] - r[-1]).T / norm[-1]
    t = r[-1] / norm[-1]
    g = np.linalg.solve(B.T @ B + 1e-6*np.eye(2), -B.T @ t)
    alpha = np.r_[g, 1.-g.sum()]
    z = alpha @ x[1:]
    gain = np.linalg.norm(alpha @ r)/norm[-1]
    shift = np.linalg.norm(z-base)/norm[-1]
    s = np.linalg.svd(B, compute_uv=False)
    if guarded and not (norm[-1] <= .98*norm[-2] and norm[-2] <= .98*norm[-3]
                        and gain <= .75 and np.abs(alpha).sum() <= 5.
                        and shift <= 2. and s[-1] >= 1e-3*s[0]):
        return base.copy(), False
    if not np.isfinite(z).all():
        return base.copy(), False
    return z, True


def run(seeds, n, families=FAMILIES, generator=task):
    rows=[]; start=time.perf_counter()
    for fam in families:
        for seed in seeds:
            rng=np.random.default_rng(seed)
            sums={k:np.zeros(5) for k in ARMS}
            for _ in range(n):
                target,x,f=generator(rng,fam)
                h=[x]
                for i in range(5): h.append(f(h[-1]))
                aa3,g3=aa(h[:4]); ag3,gg3=aa(h[:4],True)
                aa4,g4=aa(h[1:5]); ag4,gg4=aa(h[1:5],True)
                p3=proposals(h[1:4])[0]['signed_ls']; p4=proposals(h[2:5])[0]['signed_ls']
                ps={'base3':(h[3],False),'signed3':(p3,not np.array_equal(p3,h[3])),
                    'anchor_aa3':(aa3,g3),'anchor_guard3':(ag3,gg3),'hybrid3':(ag3 if gg3 else p3,gg3 or not np.array_equal(p3,h[3])),'base4':(h[4],False),
                    'signed4':(p4,not np.array_equal(p4,h[4])),'aa4':(aa4,g4),'guard4':(ag4,gg4),'hybrid4':(ag4 if gg4 else p4,gg4 or not np.array_equal(p4,h[4])),'base5':(h[5],False)}
                e3=max(np.linalg.norm(h[3]-target),1e-30)
                e4=max(np.linalg.norm(h[4]-target),1e-30)
                for k,(z,gate) in ps.items():
                    e=np.linalg.norm(z-target); bits=np.sign(z)==np.sign(target)
                    matched=e3 if k in ('base3','signed3','anchor_aa3','anchor_guard3','hybrid3') else e4
                    sums[k]+=np.array([e/e3,bits.mean(),bits.all(),e/matched>1.01,gate])
            rows.append(dict(family=fam,seed=seed,n=n,arms={k:dict(zip(('err_vs3','bits','exact','harm_matched','gate'),v/n)) for k,v in sums.items()}))
    macro={k:{m:float(np.mean([r['arms'][k][m] for r in rows])) for m in rows[0]['arms'][k]} for k in ARMS}
    families={f:{k:{m:float(np.mean([r['arms'][k][m] for r in rows if r['family']==f])) for m in rows[0]['arms'][k]} for k in ARMS} for f in families}
    return dict(config=dict(seeds=list(seeds),n_per_family_seed=n,guard=dict(shrink=.98,gain=.75,l1=5,shift=2,sv_ratio=.001,ridge=1e-6)),macro=macro,families=families,rows=rows,elapsed_s=time.perf_counter()-start)


def self_test():
    t=np.array([.3,-.4]); a=np.array([[.5,-.3],[.3,.5]]); h=[t+np.array([2.,3.])]
    for i in range(3): h.append(t+a@(h[-1]-t))
    z,_=aa(h); assert np.linalg.norm(z-t)<1e-4
    z,gate=aa([np.ones(2)]*4,True); assert not gate and np.array_equal(z,np.ones(2))
    h=[np.array([1.,2.])*1.2**i for i in range(4)]; z,gate=aa(h,True); assert not gate and np.array_equal(z,h[-1])
    h=[np.array([1.,2.])*.5**i for i in range(4)]; z,gate=aa(h,True); assert not gate
    try: aa(h[:3]); raise AssertionError('shape accepted')
    except ValueError: pass

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--start',type=int,default=16); p.add_argument('--seeds',type=int,default=8); p.add_argument('--n',type=int,default=128); a=p.parse_args()
    self_test(); print(json.dumps(run(range(a.start,a.start+a.seeds),a.n),indent=2))
