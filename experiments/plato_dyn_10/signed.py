"""Verified signed-permutation transport; abstain on ambiguous incidence colors."""
import argparse, hashlib, itertools, json, time, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'plato-dyn-09'))
import benchmark as b

def rename(f,p,e):
    return np.sign(f)*(1-2*e[np.abs(f)-1])*(p[np.abs(f)-1]+1)
def carry(x,p,e):
    y=np.empty_like(x);y[p]=x^e;return y
def compose(p,e,q,d):return q[p],e^d[p]

def recover(f,g,n):
    # A literal-pair graph: sign is represented by the partner edge rather than a fixed color.
    fs=[f,g];neighbors=[]
    for z in fs:
        adj=[[(0,i^1)] for i in range(2*n)]+[[] for _ in z]
        for j,c in enumerate(z):
            for l in c:
                i=2*(abs(int(l))-1)+int(l<0);k=2*n+j
                adj[i].append((1,k));adj[k].append((1,i))
        neighbors.append(adj)
    colors=[[0]*(2*n)+[1]*len(z) for z in fs]
    for _ in range(2*n+2):
        sig=[[(col[i],tuple(sorted((typ,col[j]) for typ,j in ns))) for i,ns in enumerate(adj)] for col,adj in zip(colors,neighbors)]
        table={s:i for i,s in enumerate(sorted(set(sig[0]+sig[1])))};new=[[table[s] for s in ss] for ss in sig]
        ca,cb=new[0][:2*n],new[1][:2*n]
        if len(set(ca))==2*n and set(ca)==set(cb):
            loc={v:i for i,v in enumerate(cb)};pairs=np.array([loc[c] for c in ca]);p=pairs[::2]//2;e=pairs[::2]%2
            if len(set(p.tolist()))!=n or not np.array_equal(pairs[1::2],pairs[::2]^1):return None
            return (p,e) if b.canonical(rename(f,p,e))==b.canonical(g) else None
        if len(set(new[0]+new[1]))==len(set(colors[0]+colors[1])):return None
        colors=new
    return None

def main(out):
    t=time.monotonic();r=np.random.default_rng(100109);results=[];checks=0;comp=0
    for n in (6,20,40):
        for i in range(64):
            x=r.integers(0,2,n,dtype=np.int8);f=[]
            while len(f)<int(4.2*n):
                c=tuple(sorted(map(int,(r.choice(n,3,replace=False)+1)*r.choice([-1,1],3))))
                if c not in f and b.verify([c],x):f.append(c)
            f=np.array(f);p=r.permutation(n);e=r.integers(0,2,n);q=r.permutation(n);d=r.integers(0,2,n);g=rename(f,p,e);r.shuffle(g,axis=0)
            s,fl=compose(p,e,q,d);assert b.canonical(rename(g,q,d))==b.canonical(rename(f,s,fl));assert np.array_equal(carry(carry(x,p,e),q,d),carry(x,s,fl));comp+=1
            vals=itertools.product((0,1),repeat=n) if n==6 else [r.integers(0,2,n) for _ in range(32)]
            for z in vals:
                z=np.array(z);assert b.verify(f,z)==b.verify(g,carry(z,p,e));checks+=1
            a=recover(f,g,n);row={'n':n,'root':i,'accepted':a is not None}
            if a is not None:
                pp,ee=a;assert b.verify(g,carry(x,pp,ee));row.update(exact_identity=bool(np.array_equal(pp,p) and np.array_equal(ee,e)),cert_valid=True)
            results.append(row)
    assert recover(np.array([[1,2,3]]),np.array([[1,2,3]]),3) is None
    out.write_text(json.dumps({'schema':'plato-dyn-10-signed-v1','rows':results,'assignment_checks':checks,'composition_checks':comp,'symmetric_abstained':True,'wall_s':time.monotonic()-t},indent=2)+'\n')
    print('signed',checks,comp,{n:sum(z['accepted'] for z in results if z['n']==n) for n in (6,20,40)})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.out)
