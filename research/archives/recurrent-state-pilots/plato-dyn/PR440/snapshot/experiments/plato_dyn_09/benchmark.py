"""DYN-09: exact and approximate certificate transport under variable renaming."""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment, quadratic_assignment, milp, Bounds, LinearConstraint

def verify(f,x): return all(any(bool(x[abs(int(l))-1])==(l>0) for l in c) for c in f)
def canonical(f): return tuple(sorted(set(tuple(sorted(map(int,c))) for c in f)))
def rename(f,p): return np.sign(f)*(p[np.abs(f)-1]+1)
def carry(x,p):
    y=np.empty_like(x);y[p]=x;return y

def gen(n,d,m,rep,r,return_witness=False):
    p=r.integers(0,2,n,dtype=np.int8);w=p.copy();w[r.choice(n,d,replace=False)]^=1
    def clauses(k,kind,forbid=()):
        out=set();forbid=set(forbid)
        while len(out)<k:
            v=r.choice(n,3,replace=False)+1;c=tuple(sorted(map(int,v*np.where(r.integers(0,2,3),1,-1))))
            a=any(bool(p[abs(i)-1])==(i>0) for i in c);b=any(bool(w[abs(i)-1])==(i>0) for i in c)
            if (kind=='common' and a and b or kind=='parent' and a or kind=='new' and b and not a) and c not in forbid:out.add(c)
        return sorted(out)
    common=clauses(m-rep,'common');f=np.array(common+clauses(rep,'parent',common),dtype=np.int16)
    g=np.array(common+clauses(rep,'new'),dtype=np.int16);r.shuffle(g,axis=0)
    assert verify(f,p) and verify(g,w) and not verify(g,p)
    pi=r.permutation(n);anchor=rename(f,pi);r.shuffle(anchor,axis=0);child=rename(g,pi)
    assert verify(anchor,carry(p,pi)) and verify(child,carry(w,pi))
    return (f,p,child,anchor,pi,carry(w,pi)) if return_witness else (f,p,child,anchor,pi)

def walksat(f,x0,seed,budget=64):
    r=np.random.default_rng(seed);x=x0.copy();ix=np.abs(f)-1;sign=f>0;used=0
    def score(z):
        nonlocal used;used+=1;return np.where(~np.any(z[ix]==sign,axis=1))[0]
    u=score(x);first=len(u)
    while len(u) and used<budget:
        vs=ix[u[r.integers(len(u))]]
        if r.random()<.2:vs=np.array([vs[r.integers(3)]])
        cand=[]
        for i in vs:
            if used==budget:break
            z=x.copy();z[i]^=1;v=score(z)
            if not len(v):assert verify(f,z);return True,used,first
            cand.append((z,v))
        k=min(len(v) for z,v in cand);tie=[(z,v) for z,v in cand if len(v)==k];x,u=tie[r.integers(len(tie))]
    ok=not len(u)
    if ok:assert verify(f,x)
    return ok,used,first

def adjacency(f,n):
    A=np.zeros((n,n));feat=np.zeros((n,6))
    for c in f:
        v=np.abs(c)-1;sg=c>0
        for i in range(3):
            feat[v[i],int(sg[i])]+=1
            feat[v[i],2+int(sg[i])*2+int(sg.sum()-sg[i]>=1)]+=1
            for j in range(3):
                if i!=j:A[v[i],v[j]]+=1
    return A,feat

def align(f,g,n,seed):
    A,x=adjacency(f,n);B,y=adjacency(g,n)
    def enrich(a,z):return np.hstack((z,a@z/np.maximum(a.sum(1,keepdims=True),1),np.sort(a,axis=1)[:,-6:]))
    x,y=enrich(A,x),enrich(B,y);scale=np.maximum(np.vstack((x,y)).std(0),.5)
    _,p=linear_sum_assignment((((x[:,None]-y[None,:])/scale)**2).mean(-1));P=np.full((n,n),.25/n);P[np.arange(n),p]+=.75
    q=quadratic_assignment(A,B,method='faq',options={'maximize':True,'P0':P,'rng':np.random.default_rng(seed),'maxiter':30}).col_ind
    target=set(canonical(g));score=lambda z:len(set(canonical(rename(f,z)))&target)
    return p,q if score(q)>=score(p) else p

def anchor_map(f,g,n):
    """Joint signed incidence refinement, verify exact correspondence or abstain."""
    fs=[f,g];vs=[np.zeros(n,dtype=int) for _ in fs];cs=[np.ones(len(z),dtype=int) for z in fs]
    for _ in range(n+3):
        sig=[]
        for k,z in enumerate(fs):
            neigh=[[] for i in range(n)]
            for j,c in enumerate(z):
                for l in c:neigh[abs(int(l))-1].append((int(l>0),int(cs[k][j])))
            sig.append(([(0,int(vs[k][i]),tuple(sorted(t))) for i,t in enumerate(neigh)],[(1,int(cs[k][j]),tuple(sorted((int(l>0),int(vs[k][abs(int(l))-1])) for l in c))) for j,c in enumerate(z)]))
        ids={s:i for i,s in enumerate(sorted({s for pair in sig for part in pair for s in part}))}
        vs,cs=[np.array([ids[s] for s in pair[0]]) for pair in sig],[np.array([ids[s] for s in pair[1]]) for pair in sig]
        if len(set(vs[0]))==n and len(set(vs[1]))==n and set(vs[0])==set(vs[1]):
            loc={v:i for i,v in enumerate(vs[1])};p=np.array([loc[v] for v in vs[0]])
            return p if canonical(rename(f,p))==canonical(g) else None
    return None

def integer_solve(f,n):
    A=np.zeros((len(f),n));v=np.abs(f)-1;A[np.arange(len(f))[:,None],v]=np.sign(f)
    # Each clause has sum(pos x) + sum(neg (1-x)) >= 1.
    rhs=1-(f<0).sum(1);res=milp(np.zeros(n),integrality=np.ones(n),bounds=Bounds(0,1),constraints=LinearConstraint(A,rhs,np.inf),options={'time_limit':.25,'node_limit':64})
    ok=res.x is not None and verify(f,np.rint(res.x).astype(np.int8))
    return bool(ok),int(res.status),int(getattr(res,'mip_node_count',0) or 0)

def run_cell(n,d,rep,count,seed,split):
    rows=[];rng=np.random.default_rng(seed)
    for i in range(count):
        f,p,g,anchor,pi=gen(n,d,round(4.2*n),rep,rng);s=seed*1000+i;row={'n':n,'d':d,'replaced':rep,'root':i,'split':split,'seed':seed,'digest':hashlib.sha256(np.asarray(canonical(g),dtype=np.int16).tobytes()).hexdigest(),'arms':{}}
        t=time.process_time();a=anchor_map(f,anchor,n);row['anchor_cpu_s']=time.process_time()-t
        t=time.process_time();deg,match=align(f,g,n,s);row['heuristic_cpu_s']=time.process_time()-t
        r=np.random.default_rng(s);cold=r.integers(0,2,n,dtype=np.int8)
        candidates={'cold':cold,'unmapped':p,'random_map':carry(p,r.permutation(n)),'known_map':carry(p,pi),'degree':carry(p,deg),'graph_match':carry(p,match),'anchor':carry(p,a) if a is not None else cold}
        row['anchor_accepted']=a is not None;row['maps']={k:{'variables_correct':int((v==pi).sum()),'clause_overlap':len(set(canonical(rename(f,v)))&set(canonical(g)))} for k,v in [('degree',deg),('graph_match',match),('known_map',pi)]+([('anchor',a)] if a is not None else [])}
        for name,x in candidates.items():
            t=time.process_time();ok,calls,viol=walksat(g,x,s);row['arms'][name]={'success':bool(ok),'calls':calls,'initial_violations':viol,'cpu_s':time.process_time()-t}
        if split=='test':
            t=time.monotonic();ok,status,nodes=integer_solve(g,n);row['integer']={'success':ok,'status':status,'nodes':nodes,'wall_s':time.monotonic()-t}
        rows.append(row)
    return rows

def main(out,per_cell,val_cell):
    start=time.monotonic();rows=[]
    for n in (20,40):
        for d in (1,4,8,n//2):
            for rep in (n//5,2*n//5):
                for split,count in [('val',val_cell),('test',per_cell)]:
                    seed=91000+n*100+d*10+rep+100000*(split=='test');rows.extend(run_cell(n,d,rep,count,seed,split))
                print(n,d,rep,len(rows),flush=True)
                out.write_text(json.dumps({'schema':'plato-dyn-09-factorial-v1','rows':rows,'wall_seconds':time.monotonic()-start},separators=(',',':'))+'\n')
    assert len({x['digest'] for x in rows})==len(rows)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--per-cell',type=int,default=16);p.add_argument('--val-cell',type=int,default=8);a=p.parse_args();main(a.out,a.per_cell,a.val_cell)
