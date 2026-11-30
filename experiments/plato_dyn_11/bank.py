"""Signed certificate retrieval in banks with unrelated and absent parents."""
import json, time, argparse, hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment, quadratic_assignment
import benchmark as b
N=32; M=134

def adj(f):
    a=np.zeros((N,N)); v=np.abs(f)-1
    for i in range(3):
        for j in range(3):
            if i!=j: np.add.at(a,(v[:,i],v[:,j]),1)
    return a

def fingerprint(a):
    return np.r_[np.sort(a.sum(1)),np.linalg.eigvalsh(a)*2,np.sort((a@a).diagonal())/5]

def feats(a):
    d=a.sum(1);return np.c_[d, a@d/np.maximum(d,1), (a@a).diagonal(),np.sort(a,axis=1)[:,-8:]]

def rename(f,p,e):return np.sign(f)*(1-2*e[np.abs(f)-1])*(p[np.abs(f)-1]+1)
def carry(x,p,e):
    y=np.empty_like(x);y[p]=x^e.astype(x.dtype);return y

def align(f,g,a,c,seed):
    x,y=feats(a),feats(c);scale=np.maximum(np.vstack([x,y]).std(0),.5)
    _,p=linear_sum_assignment((((x[:,None]-y[None,:])/scale)**2).mean(-1))
    P=np.full((N,N),.2/N);P[np.arange(N),p]+=.8
    q=quadratic_assignment(a,c,method='faq',options={'maximize':True,'P0':P,'rng':np.random.default_rng(seed),'maxiter':40}).col_ind
    target={}
    for row in g:
        t=tuple(sorted(abs(int(l)) for l in row));target.setdefault(t,[]).append({abs(int(l))-1:int(l<0) for l in row})
    gset=set(b.canonical(g));best=None
    for pp in (p,q):
        votes=np.zeros((N,2),int)
        for row in f:
            dest=pp[np.abs(row)-1];ts=target.get(tuple(sorted(dest+1)),[])
            if len(ts)!=1:continue
            for l,d in zip(row,dest):votes[abs(l)-1,int(l<0)^ts[0][int(d)]]+=1
        e=votes.argmax(1)
        score=len(set(b.canonical(rename(f,pp,e)))&gset)
        if best is None or score>best[0]:best=(score,pp,e)
    return best

def split(name,count,absent,seed):
    rng=np.random.default_rng(seed); data=[];keys=set()
    for i in range(count+absent):
        f,x,g,anchor,p,w=b.gen(N,4 if i%2==0 else 8,M,8 if i%4<2 else 16,rng,True)
        e=rng.integers(0,2,N)
        g=rename(g,np.arange(N),e[np.argsort(p)]);w=w^e[np.argsort(p)]
        assert b.verify(g,w) and not b.verify(g,carry(x,p,e))
        for z in (f,g):
            k=hashlib.sha256(np.asarray(b.canonical(z),dtype=np.int16).tobytes()).hexdigest();assert k not in keys;keys.add(k)
        data.append((f,x,g,p,e))
    bank=data[:count]; A=[adj(z[0]) for z in bank]; X=np.stack([fingerprint(a) for a in A]);scale=np.maximum(X.std(0),.5)
    rows=[]
    for i,(f,x,g,p,e) in enumerate(data):
        t=time.process_time();C=adj(g);dist=np.linalg.norm((X-fingerprint(C))/scale,axis=1);rank=np.argsort(dist); shortlist=rank[:4];rt=time.process_time()-t
        t=time.process_time();cand=[]
        for j in shortlist:
            score,pm,em=align(bank[j][0],g,A[j],C,seed*1000+i*10+int(j));cand.append((score,int(j),pm,em))
        score,j,pm,em=max(cand,key=lambda z:(z[0],-z[1]));at=time.process_time()-t
        sd=seed*1000+i;cold=np.random.default_rng(sd).integers(0,2,N,dtype=np.int8)
        candidates={'cold':cold,'retrieved':carry(bank[j][1],pm,em),'random_bank':bank[(i+1)%count][1],'known':carry(x,p,e)}
        if i<count:
            t=time.process_time();_,a,z=align(f,g,A[i],C,sd);known_parent_time=time.process_time()-t;candidates['known_parent_inferred']=carry(x,a,z)
        else: known_parent_time=None
        arms={}
        for name_,initial in candidates.items():
            t=time.process_time();ok,calls,viol=b.walksat(g,initial,sd);arms[name_]={'success':bool(ok),'scores':calls,'initial_violations':viol,'cpu_s':time.process_time()-t}
        rows.append({'split':name,'root':i,'present':i<count,'rank1_correct':int(rank[0])==i,'shortlist_correct':i in shortlist,'chosen':j,'chosen_correct':j==i,'overlap':score,'identity_bits':int(((pm==p)&(em==e)).sum()) if j==i else None,'exact_signed_map':bool(np.array_equal(pm,p) and np.array_equal(em,e)) if j==i else False,'retrieval_cpu_s':rt,'alignment_cpu_s':at,'known_parent_alignment_cpu_s':known_parent_time,'arms':arms})
    return rows,keys

def main(out):
    t=time.monotonic();val,k1=split('val',32,16,11101);test,k2=split('test',64,32,11102);assert not k1&k2
    def bal(k):return sum((r['overlap']>=k)==r['present'] for r in val if r['present'])/32+sum((r['overlap']>=k)==r['present'] for r in val if not r['present'])/16
    threshold=max(range(M+2),key=lambda k:(bal(k),k))
    for r in val+test:
        accept=r['overlap']>=threshold;r['accepted']=accept;r['arms']['gate']=dict(r['arms']['retrieved' if accept else 'cold']);r['arms']['gate']['cpu_s']+=r['retrieval_cpu_s']+r['alignment_cpu_s']
    out.write_text(json.dumps({'schema':'dyn11-bank-v1','threshold':threshold,'rows':val+test,'wall_seconds':time.monotonic()-t},indent=2,default=lambda x:x.item())+'\n')
    for present in (True,False):
        rows=[r for r in test if r['present']==present]; print('present',present,'n',len(rows),'top1',sum(r['rank1_correct'] for r in rows),'top4',sum(r['shortlist_correct'] for r in rows),'chosen',sum(r['chosen_correct'] for r in rows),'accepted',sum(r['accepted'] for r in rows),'exact',sum(r['exact_signed_map'] for r in rows),'bits',sum(r['identity_bits'] or 0 for r in rows),flush=True)
        for k in rows[0]['arms']:print(k,sum(r['arms'][k]['success'] for r in rows),sum(r['arms'][k]['scores'] for r in rows),round(sum(r['arms'][k]['cpu_s'] for r in rows),4),flush=True)
    print('threshold',threshold,'seconds',time.monotonic()-t,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.out)
