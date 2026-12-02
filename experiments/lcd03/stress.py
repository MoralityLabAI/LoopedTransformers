"""Out-of-generator stress test: same fixed point, pass-dependent maps."""
import json
import numpy as np
from vector import run, self_test

FAMILIES=('alternating','late_switch','moving_frame','near_neutral')

def task(rng, fam):
    d=24
    target=rng.choice([-1.,1.],d)*rng.uniform(.1,1.,d)
    q,_=np.linalg.qr(rng.normal(size=(d,d)))
    p,_=np.linalg.qr(rng.normal(size=(d,d)))
    a=q@np.diag(rng.uniform(.3,.85,d))@q.T
    b=p@np.diag(rng.uniform(-.9,.85,d))@p.T
    c=q@np.diag(rng.uniform(.92,1.04,d))@q.T
    i=0
    def f(x):
        nonlocal i
        i+=1
        if fam=='alternating': m=a if i%2 else b
        elif fam=='late_switch': m=a if i<=2 else b
        elif fam=='moving_frame': m=(1-min(.8,.17*(i-1)))*a+min(.8,.17*(i-1))*b
        elif fam=='near_neutral': m=c
        else: raise ValueError(fam)
        return target+m@(x-target)
    return target,target+rng.normal(0,1.5,d),f

if __name__=='__main__':
    self_test(); print(json.dumps(run(range(32,40),128,FAMILIES,task),indent=2))
