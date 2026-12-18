"""Exact Moore-machine behavioral quotients of finite functional graphs."""
import itertools
import math
import numpy as np

LANGUAGES = {
    'follow': (20,),
    'write0': (20,0,1,2,3),
    'reset0': (20,16),
    'reset_all': (20,16,17,18,19),
    'write_all': (20,*range(16)),
    'full': tuple(range(21)),
}
STATES = np.array(list(itertools.product(range(4),repeat=5)), dtype=np.int64)
WEIGHTS = 4**np.arange(4,-1,-1)

def keys(s):
    return np.asarray(s)@WEIGHTS

def table():
    cols=[]
    for a in range(21):
        z=STATES.copy()
        if a<16: z[:,a//4]=a%4
        elif a<20: z[:,4]=a-16
        else: z[:,4]=z[np.arange(len(z)),z[:,4]]
        cols.append(keys(z))
    return np.stack(cols,axis=1)

TRANS=table()

def refine(actions):
    actions=tuple(actions)
    if not actions or any(a not in range(21) for a in actions): raise ValueError('invalid language')
    c=STATES[:,4].copy(); counts=[len(np.unique(c))]; history=[c.copy()]
    while True:
        sig=np.column_stack([c,c[TRANS[:,actions]]])
        _,new=np.unique(sig,axis=0,return_inverse=True)
        if len(np.unique(new))==counts[-1]: break
        c=new;counts.append(len(np.unique(c)));history.append(c.copy())
    representatives=np.array([np.where(c==i)[0][0] for i in range(counts[-1])])
    # Stable partition is a right congruence and preserves output.
    assert np.array_equal(c[TRANS[:,actions]],c[TRANS[representatives[c]][:,actions]])
    assert np.array_equal(STATES[:,4],STATES[representatives[c],4])
    return c,representatives,counts,history

def witness(i,j,actions,history):
    """Shortest separating word, or None if equivalent under this language."""
    levels=[k for k,c in enumerate(history) if c[i]!=c[j]]
    if not levels:return None
    d=levels[0];word=[]
    while d:
        a=next(a for a in actions if history[d-1][TRANS[i,a]]!=history[d-1][TRANS[j,a]])
        word.append(int(a));i,j=TRANS[i,a],TRANS[j,a];d-=1
    assert STATES[i,4]!=STATES[j,4]
    return word

def formula(n):
    return n*sum(k*math.perm(n-1,k-1) for k in range(1,n+1))

def summary():
    out={}
    for name,acts in LANGUAGES.items():
        c,r,counts,hist=refine(acts);sizes=np.bincount(c)
        out[name]={'actions':list(acts),'counts':counts,'classes':len(r),'max_class_size':int(sizes.max()),'mean_class_size':float(sizes.mean()),'fixed_bits':math.ceil(math.log2(len(r))),'entropy_bits':float(-np.sum(sizes/len(c)*np.log2(sizes/len(c))))}
    assert out['follow']['classes']==formula(4)
    return out

if __name__=='__main__':
    import json
    print(json.dumps(summary(),indent=2))
