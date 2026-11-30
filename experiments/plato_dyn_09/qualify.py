"""Check exact rename/residual transport and validation-locked search allocation."""
import argparse, hashlib, itertools, json, time
from pathlib import Path
import numpy as np
import benchmark as b


def residual(f,prefix):
    out=[]
    for c in f:
        if any(abs(l)-1 in prefix and prefix[abs(l)-1]==int(l>0) for l in c):continue
        out.append(tuple(l for l in c if abs(l)-1 not in prefix))
    return b.canonical(out)

def ren_res(f,p):return b.canonical(tuple(tuple(int(np.sign(l))*(int(p[abs(l)-1])+1) for l in c) for c in f))

def checks():
    r=np.random.default_rng(93001);assignments=prefixes=extensions=composition=0
    for _ in range(128):
        n=6;f=np.stack([(r.choice(n,3,replace=False)+1)*r.choice([-1,1],3) for _ in range(16)]);p=r.permutation(n);q=r.permutation(n);g=b.rename(f,p)
        assert b.canonical(b.rename(g,q))==b.canonical(b.rename(f,q[p]));composition+=1
        vals=np.array(list(itertools.product((0,1),repeat=n)),dtype=np.int8)
        for z in vals:
            assert b.verify(f,z)==b.verify(g,b.carry(z,p));assert np.array_equal(b.carry(b.carry(z,p),q),b.carry(z,q[p]));assignments+=1
        for k in range(24):
            ix=r.choice(n,int(r.integers(n+1)),replace=False);pref={int(i):int(r.integers(2)) for i in ix};rp={int(p[i]):v for i,v in pref.items()};rf=residual(f,pref);rg=residual(g,rp);assert ren_res(rf,p)==rg;prefixes+=1
            for z in vals:
                if all(z[i]==v for i,v in pref.items()):
                    assert b.verify(f,z)==b.verify(rf,z)==b.verify(rg,b.carry(z,p));extensions+=1
    # Color-refinement must abstain on deliberately symmetric anchor.
    assert b.anchor_map(np.array([[1,2,3]]),np.array([[1,2,3]]),3) is None
    return dict(formulas=128,assignments=assignments,prefixes=prefixes,extensions=extensions,composition=composition,symmetric_anchor_abstained=True)


def restart(f,warm,cold,seed,k):
    calls=0
    if k:
        ok,c,vi=b.walksat(f,warm,seed,k);calls+=c
        if ok:return True,calls
    if k<64:
        ok,c,vi=b.walksat(f,cold,seed,64-k);calls+=c;return bool(ok),calls
    return False,calls

def cases(split):
    for n in (20,40):
        for d in (1,4,8,n//2):
            for rep in (n//5,2*n//5):
                seed=91000+n*100+d*10+rep+100000*(split=='test');r=np.random.default_rng(seed)
                for i in range(16 if split=='test' else 8):
                    f,p,g,anchor,pi=b.gen(n,d,round(4.2*n),rep,r);s=seed*1000+i;cold=np.random.default_rng(s).integers(0,2,n,dtype=np.int8)
                    t=time.process_time();_,map_=b.align(f,g,n,s);align_time=time.process_time()-t
                    yield n,d,rep,i,g,b.carry(p,map_),cold,s,align_time

def main(out):
    t=time.monotonic();exact=checks();ks=(0,8,16,24,32,48,64);val=[];test=[]
    for n,d,rep,i,g,warm,cold,s,cost in cases('val'):
        arms={k:restart(g,warm,cold,s,k) for k in ks};val.append({'n':n,'d':d,'rep':rep,'root':i,'arms':arms})
    def pick(rows):return max(ks,key=lambda k:(sum(r['arms'][k][0] for r in rows),-sum(r['arms'][k][1] for r in rows),-k))
    global_k=pick(val);by_n={n:pick([r for r in val if r['n']==n]) for n in (20,40)}
    for n,d,rep,i,g,warm,cold,s,cost in cases('test'):
        arms={}
        for name,k in [('cold',0),('warm',64),('equal',32),('validation_global',global_k),('validation_by_n',by_n[n])]:
            start=time.process_time();ok,calls=restart(g,warm,cold,s,k);arms[name]={'success':ok,'calls':calls,'budget_warm':k,'cpu_s':time.process_time()-start+(cost if k else 0)}
        test.append({'n':n,'d':d,'rep':rep,'root':i,'arms':arms})
    result={'schema':'plato-dyn-09-qualify-v1','exact':exact,'validation_global':global_k,'validation_by_n':by_n,'validation':val,'test':test,'wall_seconds':time.monotonic()-t};out.write_text(json.dumps(result,separators=(',',':'))+'\n');print(exact,global_k,by_n)
    for k in test[0]['arms']:print(k,sum(r['arms'][k]['success'] for r in test),sum(r['arms'][k]['calls'] for r in test),sum(r['arms'][k]['cpu_s'] for r in test))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.out)
