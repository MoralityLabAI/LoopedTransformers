"""Learn a stopping rule from dev-only policy advantage regression. CPU synthetic.
Fresh test seeds 80..87; base comparisons and exact per-case receipt.
"""
import json,gzip,argparse
from pathlib import Path
import numpy as np
from campaign import halting_data,signed,add,aggregate

PENALTY=.01

def features(h,k):
    a,b,c=h[k-2:k+1]; u=b-a; v=c-b; nu=np.linalg.norm(u); nv=np.linalg.norm(v); nc=np.linalg.norm(c)
    ratio=nv/max(nu,1e-12); cos=(u@v)/max(nu*nv,1e-12); z=signed((a,b,c))
    return np.array([1.,np.clip(ratio,0,3),cos,abs(cos),nv/max(nc,1e-12),np.linalg.norm(z-c)/max(nc,1e-12),np.mean(np.abs(c)<.2),np.mean(np.sign(z)!=np.sign(c)),np.mean(np.abs(z)<.2),ratio*abs(cos),ratio**2])

def utility(t,h,k): return np.mean(np.sign(signed(h[k-2:k+1]))==np.sign(t))-.01*(k-3)

def choose(h,weights,start=3):
    for k in range(start,6):
        if features(h,k)@weights[k]<=0: return k
    return 6

def train(dev):
    # Backward recursion: fit realized utility of later learned policy minus stop-now on dev.
    weights={}
    for k in (5,4,3):
        X=np.array([features(h,k) for _,_,_,t,h in dev]); Y=np.array([utility(t,h,choose(h,weights,k+1))-utility(t,h,k) for _,_,_,t,h in dev]);
        weights[k]=np.linalg.solve(X.T@X+np.eye(X.shape[1])*.5,X.T@Y)
    return weights

def run(out):
    dev=list(halting_data(range(56,64),96)); weights=train(dev); rows=[]
    for f,s,i,t,h in halting_data(range(80,88),96):
        k=choose(h,weights); z=signed(h[k-2:k+1]); arms={f'signed{j}':signed(h[j-2:j+1]) for j in (3,4,5,6)}; arms['learned']=z
        add(rows,'learned_halt',f,s,i,arms,t,h[3],{a:k if a=='learned' else int(a[-1]) for a in arms})
    result=dict(dev=list(range(56,64)),test=list(range(80,88)),weights={str(k):v.tolist() for k,v in weights.items()},penalty=PENALTY,study=aggregate(rows)['learned_halt'])
    out.mkdir(exist_ok=True,parents=True); (out/'learned_halt.json').write_text(json.dumps(result,indent=2)+'\n')
    with gzip.open(out/'learned_halt_cases.jsonl.gz','wt') as f:
        for r in rows:f.write(json.dumps(r)+'\n')
    print(json.dumps(result['study']['macro'],indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True); run(p.parse_args().out)
