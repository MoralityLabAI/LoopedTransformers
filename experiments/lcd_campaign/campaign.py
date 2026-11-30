"""CPU-only synthetic LCD campaign; held-out case-level receipts. NumPy only."""
import argparse, gzip, json, time
from pathlib import Path
import numpy as np
D=24

def signed(h):
    a,b,c=np.asarray(h,dtype=float); u,v=b-a,c-b; uu,vv=u@u,v@v
    if min(uu,vv)<1e-20: return c.copy()
    uv=u@v; lam=uv/uu; cos=uv/np.sqrt(uu*vv); q=v-u; w=-(v@q)/max(q@q,1e-30)
    if abs(lam)<.95 and abs(cos)>=.85 and vv<uu and q@q>1e-20 and w*lam>0: return c+np.clip(w,-.5,2)*v
    return c.copy()

def vector(h,ridge=.01,cap=1.):
    x=np.asarray(h); r=np.diff(x,axis=0); n=np.linalg.norm(r,axis=1)
    if n[-1]<1e-12: return x[-1].copy()
    B=(r[:-1]-r[-1]).T/n[-1]; t=r[-1]/n[-1]
    g=np.linalg.solve(B.T@B+ridge*np.eye(len(r)-1),-B.T@t); a=np.r_[g,1-g.sum()]; z=a@x[1:]; shift=z-x[-1]
    if np.any(n[1:]>.99*n[:-1]) or np.linalg.norm(a@r)/n[-1]>.9 or np.abs(a).sum()>5: return x[-1].copy()
    return x[-1]+shift*min(1.,cap/max(np.linalg.norm(shift)/n[-1],1e-30))

def orth(r): return np.linalg.qr(r.normal(size=(D,D)))[0]
def sym(r,lo,hi):
    q=orth(r); return (q*r.uniform(lo,hi,D))@q.T

def start(r):
    t=r.choice([-1.,1.],D)*r.uniform(.1,1,D); return t,t+r.normal(0,1.5,D)

def step(t,x,a,mode=None):
    e=a@(x-t)
    if mode=='tanh': e=np.tanh(e)
    elif mode=='cubic': e=e/(1+.35*e*e)
    return t+e

def traj(t,x,mats,mode=None,quant=None,repair=None):
    h=[x]
    for i,a in enumerate(mats):
        y=step(t,h[-1],a,mode)
        if quant: y=np.round(y/quant)*quant
        if repair is not None and i>=2: y=y+repair@(y-h[-1])
        h.append(y)
    return np.array(h)

def add(rows,study,family,seed,case,arms,t,base,costs):
    b=float(np.linalg.norm(base-t)); vals={}
    for k,z in arms.items():
        e=float(np.linalg.norm(z-t)); hit=np.sign(z)==np.sign(t)
        vals[k]=dict(error=e,ratio=e/max(b,1e-30),bits=float(hit.mean()),exact=int(hit.all()),harm=int(e>1.01*b+1e-12),calls=costs[k])
    rows.append(dict(study=study,family=family,seed=seed,case=case,arms=vals))

def phase(rows,seeds,n):
    for fam in ('stationary','period2','period3','drift','late_switch'):
        for seed in seeds:
            r=np.random.default_rng(seed+10000)
            for i in range(n):
                t,x=start(r); a=sym(r,.25,.85); b=sym(r,-.8,.85); c=sym(r,-.6,.9)
                mats={'stationary':[a]*7,'period2':[a,b]*4,'period3':[a,b,c]*3,'drift':[(1-j/7)*a+j/7*b for j in range(7)],'late_switch':[a]*3+[b]*4}[fam][:7]
                h=traj(t,x,mats); base=h[6]; l1=signed(h[4:7]); l2=signed(h[2:7:2]); l3=signed(h[0:7:3]); declared={'period2':l2,'period3':l3,'stationary':l1}.get(fam,base)
                arms=dict(base6=base,lag1=l1,lag2=l2,lag3=l3,declared=declared,base7=h[7]); add(rows,'phase',fam,seed,i,arms,t,base,{k:7 if k=='base7' else 6 for k in arms})

def nonlinear(rows,seeds,n):
    for fam in ('tanh','cubic','linear','drifting_tanh'):
        for seed in seeds:
            r=np.random.default_rng(seed+20000)
            for i in range(n):
                t,x=start(r); a=sym(r,-.8,1.15); b=sym(r,-.8,.95); mats=[a]*6 if fam!='drifting_tanh' else [(1-j/6)*a+j/6*b for j in range(6)]
                mode='tanh' if 'tanh' in fam else 'cubic' if fam=='cubic' else None
                h=traj(t,x,mats,mode); base=h[4]; z=vector(h[1:5]); u=signed(h[2:5]); fb=step(t,base,mats[4],mode); fz=step(t,z,mats[4],mode)
                gate=np.linalg.norm(fz-z)<=.8*np.linalg.norm(fb-base)
                arms=dict(base4=base,signed4=u,regularized4=z,base5=h[5],base6=h[6],residual_checked6=z if gate else base)
                add(rows,'nonlinear',fam,seed,i,arms,t,base,{k:6 if k.endswith('6') else 5 if k=='base5' else 4 for k in arms})

def repair(rows,seeds,n):
    for fam in ('late_expansion','late_rotation','late_nonnormal'):
        for seed in seeds:
            r=np.random.default_rng(seed+30000); a=sym(r,.2,.8)
            if fam=='late_expansion': b=sym(r,.7,1.3)
            elif fam=='late_rotation':
                q=orth(r); m=np.zeros((D,D))
                for j in range(0,D,2):
                    p=r.uniform(.5,2.5); m[j:j+2,j:j+2]=.9*np.array([[np.cos(p),-np.sin(p)],[np.sin(p),np.cos(p)]])
                b=q@m@q.T
            else: b=np.diag(r.uniform(.2,.8,D))+np.diag(r.uniform(.4,1,D-1),1)
            E=r.normal(size=(192,D)); X=E@(b-np.eye(D)).T; Y=E@(a-b).T
            edit=np.linalg.solve(X.T@X+2*np.eye(D),X.T@Y).T; edit*=min(1.,1./max(np.linalg.norm(edit,2),1e-30)); sham=orth(r)@edit; mats=[a,a,b,b,b]
            for i in range(n):
                t,x=start(r); h=traj(t,x,mats); v=traj(t,x,mats,repair=edit); s=traj(t,x,mats,repair=sham)
                arms=dict(base5=h[5],signed5=signed(h[3:6]),repair5=v[5],repair_signed5=signed(v[3:6]),sham5=s[5],sham_signed5=signed(s[3:6])); add(rows,'repair',fam,seed,i,arms,t,h[5],{k:5 for k in arms})

def quant(rows,seeds,n):
    for q in (.0625,.25,.5):
        for seed in seeds:
            r=np.random.default_rng(seed+40000)
            for i in range(n):
                t,x=start(r); a=sym(r,-.75,.85); h=traj(t,x,[a]*5); v=traj(t,x,[a]*5,quant=q); base=v[4]
                arms=dict(quant4=base,signed4=signed(v[2:5]),vector4=vector(v[1:5]),quant5=v[5],float4=h[4]); add(rows,'quant',str(q),seed,i,arms,t,base,{k:5 if k=='quant5' else 4 for k in arms})

def halting_data(seeds,n):
    for fam in ('positive','mixed','oscillatory','unstable'):
        for seed in seeds:
            r=np.random.default_rng(seed+50000)
            for i in range(n):
                t,x=start(r); lo,hi={'positive':(.2,.85),'mixed':(-.8,.9),'oscillatory':(-.9,-.2),'unstable':(.75,1.25)}[fam]; a=sym(r,lo,hi); yield fam,seed,i,t,traj(t,x,[a]*6)

def adaptive(h,th):
    for k in range(3,7):
        u=h[k-1]-h[k-2]; v=h[k]-h[k-1]; ratio=np.linalg.norm(v)/max(np.linalg.norm(u),1e-30)
        if k==6 or ratio<=th: return signed(h[k-2:k+1]),k

def halt(rows,seeds,n):
    dev=list(halting_data(range(48,56),n)); grid=(.35,.45,.55,.65,.75,.85,.95); vals={}
    for th in grid:
        value=[]
        for _,_,_,t,h in dev:
            z,k=adaptive(h,th); value.append(np.mean(np.sign(z)==np.sign(t))-.01*(k-3))
        vals[str(th)]=float(np.mean(value))
    best=float(max(vals,key=vals.get))
    for fam,seed,i,t,h in halting_data(seeds,n):
        z,k=adaptive(h,best); arms=dict(base3=h[3],signed3=signed(h[1:4]),base4=h[4],signed4=signed(h[2:5]),base6=h[6],signed6=signed(h[4:7]),adaptive=z)
        add(rows,'halting',fam,seed,i,arms,t,h[3],{a:k if a=='adaptive' else int(a[-1]) for a in arms})
    return dict(dev_seeds=list(range(48,56)),grid_scores=vals,chosen=best,cost_penalty=.01)

def aggregate(rows):
    result={}
    for study in sorted(set(r['study'] for r in rows)):
        sr=[r for r in rows if r['study']==study]; arms=sr[0]['arms']; metrics=list(next(iter(arms.values())))
        def ag(rr): return {a:{m:float(np.mean([r['arms'][a][m] for r in rr])) for m in metrics} for a in arms}
        result[study]=dict(n=len(sr),macro=ag(sr),families={f:ag([r for r in sr if r['family']==f]) for f in sorted(set(r['family'] for r in sr))})
    return result

def self_test():
    t=np.array([.5,-.1]); x=np.array([1.,2.]); h=[t+(-.6)**i*x for i in range(3)]
    assert np.allclose(signed(h),t); assert np.array_equal(signed([x]*3),x); assert np.array_equal(vector([x]*4),x)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True); p.add_argument('--n',type=int,default=96); p.add_argument('--start',type=int,default=64); p.add_argument('--seeds',type=int,default=8); a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    self_test(); tick=time.perf_counter(); rows=[]; seeds=tuple(range(a.start,a.start+a.seeds))
    for f in (phase,nonlinear,repair,quant): f(rows,seeds,a.n)
    meta=halt(rows,seeds,a.n)
    with gzip.open(a.out/'cases.jsonl.gz','wt') as f:
        for r in rows: f.write(json.dumps(r,allow_nan=False)+'\n')
    result=dict(seeds=list(seeds),n_per_family_seed=a.n,halting_dev=meta,elapsed_s=time.perf_counter()-tick,studies=aggregate(rows)); (a.out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('cases',len(rows),'elapsed',result['elapsed_s'])
