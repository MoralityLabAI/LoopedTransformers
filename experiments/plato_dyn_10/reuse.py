"""DYN-10: amortized correspondence, partial transport and drift."""
import argparse, hashlib, json, time, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'plato-dyn-09'))
import benchmark as b
N=40; M=168; REP=16; CHILDREN=16

def clauses(r,p,count,other=None,exclude=False,forbid=()):
    seen=set(); forbid=set(forbid)
    while len(seen)<count:
        c=tuple(sorted(map(int,(r.choice(N,3,replace=False)+1)*r.choice([-1,1],3))))
        if c in forbid or b.verify([c],p)==exclude:continue
        if other is not None and not b.verify([c],other):continue
        seen.add(c)
    return sorted(seen)

def family(r):
    p=r.integers(0,2,N,dtype=np.int8); f=np.array(clauses(r,p,M),dtype=np.int16)
    pi=r.permutation(N); rho=r.permutation(N)
    def child(d,perm):
        while True:
            w=p.copy();w[r.choice(N,d,replace=False)]^=1
            bad=np.flatnonzero(~np.any(w[np.abs(f)-1]==(f>0),axis=1))
            if len(bad)<=REP:break
        keep=np.ones(M,dtype=bool);keep[bad]=False
        keep[r.choice(np.flatnonzero(keep),REP-len(bad),replace=False)]=False
        c=np.array(list(map(tuple,f[keep]))+clauses(r,p,REP,w,True,map(tuple,f)),dtype=np.int16);r.shuffle(c,axis=0)
        assert b.verify(c,w) and not b.verify(c,p)
        return b.rename(c,perm)
    return f,p,pi,rho,child(4,pi),child(4,rho),[(4 if i%2==0 else 8,child(4 if i%2==0 else 8,pi)) for i in range(CHILDREN)],[child(4,rho) for _ in range(4)]

def overlap(f,g,p):return len(set(b.canonical(b.rename(f,p))) & set(b.canonical(g)))
def match(f,g,seed):return b.align(f,g,N,seed)[1]
def timed(fn):
    t=time.process_time(); v=fn(); return v,time.process_time()-t

def partial_order(f,g,p):
    target=set(b.canonical(g)); score=np.zeros(N); total=np.zeros(N)
    for c,d in zip(f,b.rename(f,p)):
        ix=np.abs(c)-1;total[ix]+=1
        if tuple(sorted(map(int,d))) in target:score[ix]+=1
    return np.lexsort((np.arange(N),-score,-score/np.maximum(total,1)))
def partial(parent,p,cold,order,k):
    x=cold.copy();ix=order[:k];x[p[ix]]=parent[ix];return x

def run(split,count,seed,seen):
    rng=np.random.default_rng(seed);rows=[];ledger=[]
    for root in range(count):
        f,p,pi,rho,setup,bridge,children,drift=family(rng);s=seed*10000+root*100
        def digest(g):return hashlib.sha256(np.asarray(b.canonical(g),dtype=np.int16).tobytes()).hexdigest()
        for g in [f,setup,bridge]+[g for _,g in children]+drift:
            key=digest(g);assert key not in seen;seen.add(key)
        cached,setup_t=timed(lambda:match(f,setup,s));order,order_t=timed(lambda:partial_order(f,setup,cached))
        bc,bt=timed(lambda:match(setup,bridge,s+1));ac,at=timed(lambda:match(f,bridge,s+2));composed=bc[cached]
        rec={'parent_sha256':digest(f),'namespace':f'{split}-{root}-B','certificate':p.tolist(),'map':cached.tolist()}
        restored,ser_t=timed(lambda:json.loads(json.dumps(rec,sort_keys=True)));assert restored==rec and b.verify(f,np.array(restored['certificate']))
        ledger.append({'root':root,'setup_cpu_s':setup_t+ser_t,'partial_order_cpu_s':order_t,'bridge_cpu_s':bt,'direct_bridge_cpu_s':at,'cached_map_correct':int((cached==pi).sum()),'composed_map_correct':int((composed==rho).sum()),'direct_bridge_map_correct':int((ac==rho).sum()),'composition_agreement':int((ac==composed).sum()),'cache_record':rec})
        for ns,items in [('stable',children),('drift',[(4,g) for g in drift])]:
            for i,(d,g) in enumerate(items):
                sd=s+(10 if ns=='stable' else 50)+i;cold=np.random.default_rng(sd).integers(0,2,N,dtype=np.int8)
                fresh,ft=timed(lambda:match(f,g,sd));cm,ct=timed(lambda:b.carry(np.array(restored['certificate'],dtype=np.int8),np.array(restored['map'])))
                cand={'cold':cold,'fresh':b.carry(p,fresh),'oracle':b.carry(p,pi if ns=='stable' else rho),'cached' if ns=='stable' else 'stale':cm}
                if ns=='stable':
                    for k in (10,20,30):
                        cand[f'partial_{k}']=partial(p,cached,cold,order,k);cand[f'oracle_partial_{k}']=partial(p,pi,cold,order,k)
                else:cand.update(direct_bridge=b.carry(p,ac),composed=b.carry(p,composed))
                res={}
                for name,x in cand.items():
                    (ok,calls,v),cpu=timed(lambda:b.walksat(g,x,sd,64));res[name]={'success':bool(ok),'calls':calls,'cpu_s':cpu+(ft if name=='fresh' else ct if name in ('cached','stale') else 0),'first_violations':v}
                ov,check_t=timed(lambda:overlap(f,g,cached))
                rows.append({'root':root,'child':i,'d':d,'namespace':ns,'cached_overlap':ov,'cached_map_correct':int((cached==(pi if ns=='stable' else rho)).sum()),'fresh_map_correct':int((fresh==(pi if ns=='stable' else rho)).sum()),'check_cpu_s':check_t,'arms':res})
        if (root+1)%8==0:print(split,root+1,flush=True)
    return {'rows':rows,'ledger':ledger}

def gate_select(val):
    def score(k):return sum(((r['cached_overlap']>=k)==(r['namespace']=='stable'))/(CHILDREN if r['namespace']=='stable' else 4) for r in val['rows'])
    return max(range(M+2),key=lambda k:(score(k),-k))
def summarize(split,threshold):
    out={};setup=sum(r['setup_cpu_s'] for r in split['ledger'])
    for ns in ('stable','drift'):
        rows=[r for r in split['rows'] if r['namespace']==ns];res={}
        for name in rows[0]['arms']:
            vals=[r['arms'][name] for r in rows];res[name]={'correct':sum(v['success'] for v in vals),'calls':sum(v['calls'] for v in vals),'cpu_s':sum(v['cpu_s'] for v in vals)}
        selected=[r['arms']['cached' if ns=='stable' else 'stale'] if r['cached_overlap']>=threshold else r['arms']['fresh'] for r in rows]
        res['overlap_gate']={'correct':sum(v['success'] for v in selected),'calls':sum(v['calls'] for v in selected),'cpu_s_excluding_setup':sum(v['cpu_s']+r['check_cpu_s'] for v,r in zip(selected,rows)),'accepted':sum(r['cached_overlap']>=threshold for r in rows)}
        out[ns]={'n':len(rows),'arms':res}
    out['setup_cpu_s']=setup;out['families']=len(split['ledger']);out['cached_total_cpu_s']=setup+out['stable']['arms']['cached']['cpu_s'];out['gate_total_cpu_s']=setup+sum(out[k]['arms']['overlap_gate']['cpu_s_excluding_setup'] for k in ('stable','drift'))
    out['mapping']={k:sum(r[k] for r in split['ledger']) for k in ('cached_map_correct','direct_bridge_map_correct','composed_map_correct','composition_agreement')};out['bridge_setup_cpu_s']=sum(r['bridge_cpu_s'] for r in split['ledger']);out['direct_bridge_setup_cpu_s']=sum(r['direct_bridge_cpu_s'] for r in split['ledger']);return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--test-families',type=int,default=48);p.add_argument('--val-families',type=int,default=16);a=p.parse_args();start=time.monotonic();seen=set()
    val=run('val',a.val_families,100101,seen);threshold=gate_select(val);test=run('test',a.test_families,100102,seen)
    result={'schema':'plato-dyn-10-reuse-v1','children_per_family':CHILDREN,'threshold':threshold,'distinct_formula_keys':len(seen),'validation':val,'test':test,'summary':{'val':summarize(val,threshold),'test':summarize(test,threshold)},'wall_s':time.monotonic()-start};a.out.write_text(json.dumps(result,separators=(',',':'))+'\n');print(json.dumps(result['summary']['test'],indent=2),flush=True)
if __name__=='__main__':main()
