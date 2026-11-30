"""Independent small-instance DPLL and residual-lifting qualification, plus larger repair screen."""
import itertools, json, random, time
from pathlib import Path
import numpy as np
import search as s

def check():
    r=random.Random(83001);sat=unsat=lift=unique=states=0
    for k in range(128):
        n=6;f=tuple(tuple(sorted(i+1 if r.randrange(2) else -i-1 for i in r.sample(range(n),3))) for _ in range(r.randrange(12,35)))
        vals=list(itertools.product(range(2),repeat=n));truth=any(s.reference(f,x) for x in vals);sat+=truth;unsat+=not truth
        cache={};hint=np.zeros(n,dtype=np.int8);got,*_=s.solve(f,hint,10000,cache);assert got==truth
        again,*_=s.solve(f,1-hint,10000,cache);assert again==truth
        keys=set()
        for _ in range(32):
            prefix={i:r.randrange(2) for i in r.sample(range(n),r.randrange(n+1))};a=[i+1 if v else -i-1 for i,v in prefix.items()];g=s.canonical(f);h=g
            for l in a:g=s.assign(g,l)
            for l in reversed(a):h=s.assign(h,l)
            assert g==h;keys.add(g);states+=1
            for z in vals:
                if all(z[i]==v for i,v in prefix.items()):
                    assert s.reference(f,z)==s.reference(g,z);lift+=1
        unique+=len(keys)
    return {'small_formulas':128,'sat':sat,'unsat':unsat,'sampled_partial_states':states,'residual_keys_within_formula':unique,'exhaustive_completion_checks':lift}

if __name__=='__main__':
    q=check();print(q,flush=True);Path(__file__).with_name('qualification.json').write_text(json.dumps(q,indent=2)+'\n')
    s.N=40;s.M=168;s.CHANGE=16;s.SIZES['val']=64;s.SIZES['test']=128;s.SEEDS['val']=83002;s.SEEDS['test']=83003
    s.main(Path(__file__).with_name('scale40.json'))
