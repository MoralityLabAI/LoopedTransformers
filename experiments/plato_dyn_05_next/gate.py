"""Exact gate, wire IDs and contraction tests; uses DYN-05A partition solver."""
import argparse,itertools,json,math,sys
from pathlib import Path
import numpy as np

def orbit(s):
    g,p=s[:-1],s[-1];path=[]
    while p not in path:path.append(p);p=g[p]
    return tuple(path),path.index(p)

def catalog(n):
    return [(p,j) for k in range(1,n+1) for p in itertools.permutations(range(n),k) for j in range(k)]

def canonical(code,n):
    path,back=code;g=[0]*n
    for a,b in zip(path,path[1:]):g[a]=b
    g[path[-1]]=path[back];return tuple(g+[path[0]])

def orbit_stats(n):
    codes=catalog(n);ids={c:i for i,c in enumerate(codes)};assert len(codes)==n*sum(k*math.perm(n-1,k-1) for k in range(1,n+1))
    counts=np.zeros(len(codes),np.int64)
    for s in itertools.product(range(n),repeat=n+1):
        c=orbit(s);counts[ids[c]]+=1
    for i,c in enumerate(codes):assert ids[orbit(canonical(c,n))]==i and counts[i]==n**(n-len(c[0]))
    # Prefix code: unary k-1 followed by 0 (except k=n), then rank among length-k codes.
    # Fixed-length quotient ID uses ceil(log2(Q)) bits; variable orbit code carries k then rank.
    bits=[(min(len(p),n-1)+(n*math.perm(n-1,len(p)-1)*len(p)-1).bit_length()) for p,j in codes]
    probs=counts/counts.sum();return {'nodes':n,'full_states':int(counts.sum()),'classes':len(codes),'fixed_full_bits':(int(counts.sum())-1).bit_length(),'fixed_orbit_bits':(len(codes)-1).bit_length(),'mean_variable_bits':float(probs@bits),'entropy_bits':float(-np.sum(probs*np.log2(probs))),'mean_sparse_replay_ops':float(sum(probs[i]*(len(p)+1) for i,(p,j) in enumerate(codes))),'full_replay_ops':n+1}

def expand(proj, coarse, trusted_fine=None):
    """Return unique fine class or validate externally authenticated fine evidence."""
    proj=np.asarray(proj)
    if not isinstance(coarse,(int,np.integer)) or coarse<0 or coarse>int(proj.max()):raise ValueError('invalid coarse ID')
    fiber=np.flatnonzero(proj==coarse)
    if trusted_fine is not None:
        if not isinstance(trusted_fine,(int,np.integer)) or trusted_fine<0 or trusted_fine>=len(proj) or proj[trusted_fine]!=coarse:raise ValueError('incompatible evidence')
        return int(trusted_fine)
    return int(fiber[0]) if len(fiber)==1 else None

def main(qpath,out):
    sys.path.insert(0,str(qpath.resolve()));import quotient as q
    names=list(q.LANGUAGES);actions={n:set(q.LANGUAGES[n]) for n in names};part={n:q.refine(q.LANGUAGES[n]) for n in names};edges={};checks=0
    for a,b in itertools.product(names,repeat=2):
        if not actions[a]<=actions[b]:continue
        ca,ra,*_=part[a];cb,rb,*_=part[b];proj=ca[rb];assert np.array_equal(proj[cb],ca)
        fibers=[np.flatnonzero(proj==i) for i in range(len(ra))];size=np.array([len(f) for f in fibers]);assert size.min()>=1
        # Expansion with no evidence allowed iff unique fine class. Trusted evidence
        # is a fine class ID from the source. A membership check alone is not authentication.
        for i,f in enumerate(fibers):
            assert expand(proj,i)==(int(f[0]) if len(f)==1 else None)
            for j in f:assert expand(proj,i,int(j))==j;checks+=1
            bad=np.flatnonzero(proj!=i)
            if len(bad):
                try:expand(proj,i,int(bad[0]))
                except ValueError:pass
                else:raise AssertionError('invalid evidence accepted')
        # Every ambiguous fiber has two representatives distinguished by a word in B.
        witnesses=0
        for i,f in enumerate(fibers):
            if len(f)>1:
                u,v=rb[f[:2]];word=q.witness(u,v,q.LANGUAGES[b],part[b][3]);assert word is not None
                assert ca[u]==ca[v];witnesses+=1
        edges[f'{a}->{b}']={'coarse_classes':len(ra),'fine_classes':len(rb),'ambiguous_classes':int((size>1).sum()),'unique_classes':int((size==1).sum()),'states_requiring_evidence':int((size[ca]>1).sum()),'max_fiber':int(size.max()),'witnesses':witnesses}
    chains=0;state_checks=0
    for a,b,c in itertools.product(names,repeat=3):
        if actions[a]<=actions[b]<=actions[c]:
            ca,ra,*_=part[a];cb,rb,*_=part[b];cc,rc,*_=part[c];assert np.array_equal(ca[rc],ca[rb][cb[rc]]);assert np.array_equal(ca[rc][cc],ca);chains+=1;state_checks+=len(ca)
    result={'edges':edges,'fiber_checks':checks,'nested_chains':chains,'composition_state_checks':state_checks,'orbit_payload':[orbit_stats(n) for n in (4,6)]}
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--quotient',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.quotient,a.out)
