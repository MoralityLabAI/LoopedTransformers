"""Independent transition and orbit enumeration checks."""
import itertools
import numpy as np
import quotient as q


def test_transitions():
    for i,s in enumerate(q.STATES.tolist()):
        for a in range(21):
            z=s.copy()
            if a<16: z[a//4]=a%4
            elif a<20: z[4]=a-16
            else: z[4]=z[z[4]]
            assert np.array_equal(q.STATES[q.TRANS[i,a]],z)


def test_orbits():
    out={}
    for n in range(2,7):
        s=np.array(list(itertools.product(range(n),repeat=n+1)),dtype=np.int16)
        p=s[:,-1].astype(np.int64); row=np.arange(len(s)); orbit=[p.copy()]
        for _ in range(n):
            p=s[row,p];orbit.append(p.copy())
        _,inv=np.unique(np.stack(orbit,axis=1),axis=0,return_inverse=True)
        out[n]=len(np.unique(inv));assert out[n]==q.formula(n)
        if n==4:
            c,_,_,_=q.refine((20,));assert len(np.unique(np.column_stack((c,inv)),axis=0))==out[n]
    return out


def test_witnesses():
    rng=np.random.default_rng(50113)
    for name,acts in q.LANGUAGES.items():
        c,_,_,hist=q.refine(acts)
        for i,j in rng.integers(0,1024,(1024,2)):
            w=q.witness(i,j,acts,hist)
            assert (w is None)==(c[i]==c[j])
            if w is not None:
                assert len(w)==next(k for k,h in enumerate(hist) if h[i]!=h[j])
                for a in w:i,j=q.TRANS[i,a],q.TRANS[j,a]
                assert q.STATES[i,4]!=q.STATES[j,4]


if __name__=='__main__':
    test_transitions();print('21504 transitions exact')
    print('Independent orbit counts:',test_orbits())
    test_witnesses();print('6144 sampled witness checks passed')
