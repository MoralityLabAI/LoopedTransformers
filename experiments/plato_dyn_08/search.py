"""DYN-08: verified certificate repair in planted 3-SAT."""
import argparse, hashlib, json, random, time
from collections import Counter
from pathlib import Path
import numpy as np
N=20; M=84; CHANGE=8; CHILDREN=3
SEEDS={'train':81001,'cal':81002,'val':81003,'test':81004}
SIZES={'train':768,'cal':256,'val':128,'test':256}

def reference(f,x):
    return all(any(bool(x[abs(int(l))-1])==(l>0) for l in c) for c in f)

def canonical(f):return tuple(sorted(set(tuple(sorted(map(int,c))) for c in f)))

def dataset(split):
    r=random.Random(SEEDS[split]);roots=[]
    def sample(xs,count,exclude=None,forbid=()):
        out=set();forbid=set(forbid)
        while len(out)<count:
            c=tuple(sorted((i+1 if r.randrange(2) else -i-1) for i in r.sample(range(N),3)))
            sat=lambda z:any(bool(z[abs(l)-1])==(l>0) for l in c)
            if c not in forbid and all(sat(z) for z in xs) and (exclude is None or not sat(exclude)):out.add(c)
        return sorted(out)
    for _ in range(SIZES[split]):
        p=np.array([r.randrange(2) for _ in range(N)],dtype=np.int8);ys=[]
        for _ in range(CHILDREN):
            y=p.copy();y[r.sample(range(N),4)]^=1;ys.append(y)
        common=sample([p]+ys,M-CHANGE);base=np.array(common+sample([p],CHANGE,forbid=common),dtype=np.int16)
        children=[]
        for y in ys:
            c=common+sample([y],CHANGE,exclude=p);r.shuffle(c);f=np.array(c,dtype=np.int16)
            assert reference(f,y) and not reference(f,p)
            children.append((f,y))
        assert reference(base,p);roots.append((base,p,children))
    return roots

def digest(roots):
    h=hashlib.sha256()
    for f,p,children in roots:
        h.update(f.tobytes());h.update(p.tobytes())
        for g,y in children:h.update(g.tobytes());h.update(y.tobytes())
    return h.hexdigest()

def walksat(f,initial,seed,budget=64):
    """Charge every full CNF score including speculative flips."""
    r=np.random.default_rng(seed);x=initial.copy();used=0;history=[];ix=np.abs(f)-1;sign=f>0
    def score(z):
        nonlocal used
        used+=1;v=np.where(~np.any(z[ix]==sign,axis=1))[0];history.append(len(v));return v
    u=score(x)
    while len(u) and used<budget:
        vs=ix[u[r.integers(len(u))]]
        if r.random()<.2:vs=np.array([vs[r.integers(3)]])
        cand=[]
        for i in vs:
            if used==budget:break
            z=x.copy();z[i]^=1;v=score(z)
            if not len(v):return True,used,history,z
            cand.append((z,v))
        m=min(len(v) for z,v in cand);tie=[(z,v) for z,v in cand if len(v)==m];x,u=tie[r.integers(len(tie))]
    return not len(u),used,history,x

def assign(f,l):return canonical(tuple(v for v in c if v!=-l) for c in f if l not in c)

def solve(f,hint,budget,cache=None):
    """Bounded DPLL; cache only complete SAT/UNSAT residuals, never UNKNOWN."""
    nodes=hits=units=0;unknown=object()
    def go(g):
        nonlocal nodes,hits,units
        if nodes>=budget:return unknown
        nodes+=1
        if cache is not None and g in cache:hits+=1;return cache[g]
        orig=g;prefix={}
        while True:
            if () in g:result=None;break
            if not g:result={};break
            unit=next((c[0] for c in g if len(c)==1),None)
            if unit is None:
                counts=Counter(abs(l) for c in g for l in c);v=max(counts,key=lambda i:(counts[i],-i));first=v if hint[v-1] else -v
                result=None
                for l in (first,-first):
                    z=go(assign(g,l))
                    if z is unknown:result=unknown;break
                    if z is not None:result={**z,v:int(l>0)};break
                break
            units+=1;prefix[abs(unit)]=int(unit>0);g=assign(g,unit)
        if result is not None and result is not unknown:result={**result,**prefix}
        if cache is not None and result is not unknown:cache[orig]=result
        return result
    z=go(canonical(f));ok=z is not None and z is not unknown
    if ok:
        x=hint.copy()
        for i,v in z.items():x[i-1]=v
        assert reference(f,x)
    return ok,nodes,hits,units

def main(out):
    start=time.monotonic();sets={k:dataset(k) for k in ('val','test')};receipts={};allkeys=set()
    for split,roots in sets.items():
        rows=[];bases=[set(map(tuple,b)) for b,p,ch in roots];certs=[p for b,p,ch in roots]
        for i,(base,p,children) in enumerate(roots):
            assert canonical(base) not in allkeys;allkeys.add(canonical(base));cache={}
            for j,(f,y) in enumerate(children):
                key=canonical(f);assert key not in allkeys;allkeys.add(key)
                fset=set(map(tuple,f));scores=[len(fset & b) for b in bases];nearest=max(range(len(scores)),key=lambda k:(scores[k],-k));wrong=max((k for k in range(len(scores)) if k!=i),key=lambda k:(scores[k],-k))
                seed=900000+i*CHILDREN+j;cold=np.random.default_rng(seed).integers(0,2,N,dtype=np.int8);arms={}
                for name,x in [('cold',cold),('parent',p),('retrieval',certs[nearest]),('wrong_root',certs[wrong])]:
                    t=time.process_time();ok,calls,h,z=walksat(f,x,seed)
                    if ok:assert reference(f,z)
                    arms[name]={'correct':ok,'calls':calls,'first_violations':h[0],'cpu_s':time.process_time()-t}
                for name,hint,c in [('dpll_cold',cold,None),('dpll_parent',p,None),('dpll_cached_parent',p,cache)]:
                    t=time.process_time();ok,n,h,u=solve(f,hint,64,c);arms[name]={'correct':ok,'nodes':n,'hits':h,'unit_assignments':u,'cpu_s':time.process_time()-t}
                rows.append({'root':i,'child':j,'nearest_is_parent':nearest==i,'arms':arms})
        receipts[split]={'digest':digest(roots),'rows':rows}
    result={'schema':'plato-dyn-08-search-v1','n':N,'clauses':M,'changed':CHANGE,'children':CHILDREN,'budget_walksat_full_scores':64,'budget_dpll_nodes':64,'splits':receipts,'wall_seconds':time.monotonic()-start};out.write_text(json.dumps(result,separators=(',',':'))+'\n')
    for split,g in receipts.items():
        for a in g['rows'][0]['arms']:
            rows=[z['arms'][a] for z in g['rows']];print(split,a,len(rows),sum(z['correct'] for z in rows),sum(z.get('calls',z.get('nodes',0)) for z in rows),sum(z.get('hits',0) for z in rows),round(sum(z['cpu_s'] for z in rows),3),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.out)
