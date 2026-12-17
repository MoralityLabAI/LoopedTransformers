"""Augmented-state diagnostics vs terminal-only projection, synthetic CPU study."""
import argparse, gzip, json, time
from pathlib import Path
import numpy as np

D=12
SEEDS=tuple(range(132,152))
FAMILIES=('aligned','hidden_nonnormal','coupled_rotation','hidden_expansion','first_pass_shift','hidden_dominant')
ARMS=('base','fixed','terminal_signed','augmented_signed','augmented_rms','terminal_sham','augmented_sham')


def coefficient(x):
    a,b,c=np.asarray(x,dtype=np.float64)
    u,v=b-a,c-b
    uu,vv=u@u,v@v
    if min(uu,vv)<1e-20: return 0.
    uv=u@v; lam=uv/uu; cos=uv/np.sqrt(uu*vv); q=v-u; qq=q@q
    w=-(v@q)/max(qq,1e-30)
    return float(np.clip(w,-.5,2)) if abs(lam)<.95 and abs(cos)>=.85 and vv<uu and qq>1e-20 and w*lam>0 else 0.


def task(r,fam):
    n=2*D; q=np.linalg.qr(r.normal(size=(D,D)))[0]
    t=r.choice([-1.,1.],n)*r.uniform(.15,1,n)
    e=r.normal(size=n); a=np.zeros((n,n))
    if fam=='aligned':
        a=np.diag(r.uniform(-.85,-.3,n) if r.random()<.5 else r.uniform(.25,.85,n))
    elif fam=='hidden_nonnormal':
        a[:D,:D]=np.diag(r.uniform(.25,.85,D))+np.diag(r.uniform(.4,1,D-1),1)
        a[D:,D:]=np.diag(r.uniform(-.8,-.3,D)); a[D:,:D]=r.normal(0,.15,(D,D))
    elif fam=='coupled_rotation':
        for j in range(D):
            p=r.uniform(.4,2.7); rho=r.uniform(.5,.9)
            a[np.ix_([j,j+D],[j,j+D])]=rho*np.array([[np.cos(p),-np.sin(p)],[np.sin(p),np.cos(p)]])
    elif fam=='hidden_expansion':
        a[:D,:D]=np.diag(r.uniform(.85,1.3,D)); a[D:,D:]=np.diag(r.uniform(-.8,-.3,D)); a[D:,:D]=r.normal(0,.12,(D,D))
    elif fam=='first_pass_shift':
        a=np.diag(r.uniform(-.8,.85,n));
    elif fam=='hidden_dominant':
        a[:D,:D]=np.diag(r.uniform(.6,.9,D)); a[D:,D:]=np.diag(r.uniform(-.9,-.4,D)); e[:D]*=5
    else: raise ValueError(fam)
    Q=np.zeros_like(a); Q[:D,:D]=q; Q[D:,D:]=q; a=Q@a@Q.T
    h=[t+e]
    for j in range(3):
        v=a@(h[-1]-t)
        if j==0 and fam=='first_pass_shift': v+=r.normal(0,1,n)
        h.append(t+v)
    return t,np.array(h[1:])


def run(out):
    rows=[]; start=time.perf_counter()
    for fi,fam in enumerate(FAMILIES):
        for seed in SEEDS:
            r=np.random.default_rng(seed+fi*10000)
            for i in range(64):
                t,x=task(r,fam); base=x[-1,D:]; d=x[-1,D:]-x[-2,D:]; target=t[D:]
                wt=coefficient(x[:,D:]); wa=coefficient(x)
                zt=base+wt*d; za=base+wa*d; rms=za*np.linalg.norm(base)/max(np.linalg.norm(za),1e-30)
                u=r.normal(size=D); u/=np.linalg.norm(u)
                arms=dict(base=base,fixed=base+.15*d,terminal_signed=zt,augmented_signed=za,augmented_rms=rms,terminal_sham=base+np.linalg.norm(zt-base)*u,augmented_sham=base+np.linalg.norm(za-base)*u)
                e=np.linalg.norm(base-target); rr={}
                for k,z in arms.items():
                    v=np.linalg.norm(z-target); hit=np.sign(z)==np.sign(target)
                    rr[k]=dict(ratio=float(v/max(e,1e-30)),harm=int(v>1.01*e+1e-12),exact=int(hit.all()),bits=float(hit.mean()),dose=float(np.linalg.norm(z-base)))
                rows.append(dict(family=fam,seed=seed,case=i,terminal_w=wt,augmented_w=wa,arms=rr))
    def ag(rs): return {k:{m:float(np.mean([r['arms'][k][m] for r in rs])) for m in rs[0]['arms'][k]} for k in ARMS}
    def counts(rs):
        return dict(terminal_gate=float(np.mean([r['terminal_w']!=0 for r in rs])),augmented_gate=float(np.mean([r['augmented_w']!=0 for r in rs])),disagreement=float(np.mean([(r['terminal_w']!=0)!=(r['augmented_w']!=0) for r in rs])))
    result=dict(seeds=SEEDS,n=len(rows),families={f:ag([r for r in rows if r['family']==f]) for f in FAMILIES},macro=ag(rows),gates=counts(rows),family_gates={f:counts([r for r in rows if r['family']==f]) for f in FAMILIES},elapsed_s=time.perf_counter()-start)
    out.mkdir(parents=True,exist_ok=True)
    with gzip.open(out/'augmented_cases.jsonl.gz','wt') as s:
        for r in rows: s.write(json.dumps(r,allow_nan=False)+'\n')
    (out/'augmented_summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);run(p.parse_args().out)
