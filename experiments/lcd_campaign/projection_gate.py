"""Projection-aware terminal routing: frozen fit/calibration/test, shifted test generators."""
import argparse,gzip,json
from pathlib import Path
import numpy as np
from augmented_gym import D,FAMILIES,task,coefficient
FIT=range(152,160); CAL=range(160,168); TEST=range(168,188); SHIFT=range(188,208)
OOD=('phase_switch','phase_drift','near_neutral','terminal_nonnormal')
ARMS=('base','terminal','augmented','half_terminal')
RISK_GRID=(.005,.01,.02,.05,.10,.20,1.)
GAIN_GRID=(0.,.01,.025,.05,.10)


def shifted(r,f):
    n=2*D; Q=np.linalg.qr(r.normal(size=(n,n)))[0]; t=r.choice([-1.,1.],n)*r.uniform(.15,1,n); x=t+r.normal(size=n)
    def sym(lo,hi): return (Q*r.uniform(lo,hi,n))@Q.T
    a=sym(.3,.85); b=sym(-.9,.8)
    if f=='phase_switch': mats=[a,a,b]
    elif f=='phase_drift': mats=[a,.5*(a+b),b]
    elif f=='near_neutral': mats=[sym(.8,1.08)]*3
    elif f=='terminal_nonnormal':
        a=np.diag(r.uniform(.3,.85,n))+np.diag(r.uniform(.25,1,n-1),1); mats=[a]*3
    else: raise ValueError(f)
    h=[]
    for a in mats: x=t+a@(x-t); h.append(x)
    return t,np.array(h)


def geo(x):
    a,b,c=x; u=b-a; v=c-b; nu=np.linalg.norm(u); nv=np.linalg.norm(v); nc=np.linalg.norm(c)
    ratio=np.clip(nv/max(nu,1e-12),0,5); cos=np.clip(u@v/max(nu*nv,1e-12),-1,1)
    return [ratio,cos,abs(cos),np.clip(nv/max(nc,1e-12),0,5),ratio*abs(cos),ratio**2,coefficient(x)]


def observation(x):
    h=x[:,:D]; v=x[:,D:]; c=v[-1]; d=c-v[-2]; wt=coefficient(v); wa=coefficient(x)
    z=np.array([c,c+wt*d,c+wa*d,c+.5*wt*d]); scale=max(np.linalg.norm(c),1e-12)
    feats=[1.,*geo(h),*geo(v),*geo(x),np.clip(np.linalg.norm(h[-1]-h[-2])/max(np.linalg.norm(d),1e-12),0,10),abs(wt-wa),float(wt*wa<0),float(wt==0),float(wa==0)]
    for p in z[1:]: feats.extend([np.linalg.norm(p-c)/scale,np.mean(np.sign(p)!=np.sign(c)),np.mean(np.abs(p)<.2)])
    return np.array(feats),z


def dataset(seeds,families,gen):
    keys=[]; X=[]; Y=[]; H=[]; R=[]; B=[]; W=[]
    for j,f in enumerate(families):
        for s in seeds:
            r=np.random.default_rng(s+10000*j)
            for i in range(64):
                t,x=gen(r,f); feat,z=observation(x); target=t[D:]; e=np.linalg.norm(z-target,axis=1); bit=(np.sign(z)==np.sign(target)).mean(axis=1)
                keys.append((f,s,i)); X.append(feat);Y.append(bit==1);H.append(e>1.01*e[0]+1e-12);R.append(e/max(e[0],1e-30));B.append(bit);W.append(np.linalg.norm(z-z[0],axis=1)>1e-12)
    return keys,*map(np.asarray,(X,Y,H,R,B,W))


def train(ds):
    _,x,y,h,*_=ds; mu=x.mean(0); sd=x.std(0); mu[0]=0.; sd[0]=1.; sd=np.maximum(sd,.001); z=(x-mu)/sd
    inv=z.T@z+4*np.eye(z.shape[1]); gain=np.linalg.solve(inv,z.T@(y[:,1:].astype(float)-y[:,:1])); risk=np.linalg.solve(inv,z.T@h[:,1:].astype(float)); return mu,sd,gain,risk


def predict(ds,model,risk_cap,gain_floor):
    _,x,_,_,_,_,active=ds; mu,sd,gain,risk=model; z=(x-mu)/sd; p=z@gain; h=np.clip(z@risk,0,1)
    p=np.where((h<=risk_cap)&(p>gain_floor)&active[:,1:],p,-np.inf)
    a=p.argmax(1)+1; return np.where(np.isfinite(p.max(1)),a,0)


def score(ds,a):
    _,_,y,h,r,b,w=ds; ix=np.arange(len(a));return dict(exact=float(y[ix,a].mean()),harm=float(h[ix,a].mean()),ratio=float(r[ix,a].mean()),bits=float(b[ix,a].mean()),edited=float(w[ix,a].mean()))


def evaluate(ds,model,policy):
    keys,_,y,h,r,b,w=ds;n=len(keys); a=predict(ds,model,*policy);ix=np.arange(n)
    arms={k:np.full(n,j) for j,k in enumerate(ARMS)};arms['learned']=a;arms['oracle']=np.argmax(y.astype(float)-.001*h-.000001*r,axis=1)
    rows=[dict(family=f,seed=s,case=i,actions={k:int(v[j]) for k,v in arms.items()},exact=y[j].astype(int).tolist(),harm=h[j].astype(int).tolist(),ratio=r[j].tolist(),bits=b[j].tolist()) for j,(f,s,i) in enumerate(keys)]
    d=y[ix,a].astype(int)-y[:,1].astype(int); blocks=np.array([d[[k[1]==s for k in keys]].mean() for s in sorted({k[1] for k in keys})]); rng=np.random.default_rng(703)
    ci=np.quantile(rng.choice(blocks,(20000,len(blocks)),replace=True).mean(1),[.025,.975]).tolist()
    return dict(n=n,arms={k:score(ds,v) for k,v in arms.items()},families={f:{k:score(tuple([None]+[q[m] for q in ds[1:]]),v[m]) for k,v in arms.items()} for f in sorted({k[0] for k in keys}) for m in [np.array([k[0]==f for k in keys])]},paired_vs_terminal=dict(wins=int((d>0).sum()),losses=int((d<0).sum()),seed_bootstrap=ci)),rows


def run(out):
    fit=dataset(FIT,FAMILIES,task); cal=dataset(CAL,FAMILIES,task); model=train(fit)
    candidates=[dict(risk_cap=r,gain_floor=g,**score(cal,predict(cal,model,r,g))) for r in RISK_GRID for g in GAIN_GRID]
    safe=[p for p in candidates if p['harm']<=.005]
    selected=max(safe,key=lambda p:(p['exact'],-p['harm'],-p['edited'])) if safe else min(candidates,key=lambda p:(p['harm'],-p['exact']))
    policy=(selected['risk_cap'],selected['gain_floor']); result=dict(fit=list(FIT),cal=list(CAL),test=list(TEST),shift=list(SHIFT),calibration=candidates,selected=selected,weights=[x.tolist() for x in model]);out.mkdir(parents=True,exist_ok=True)
    for name,ds in [('in_distribution',dataset(TEST,FAMILIES,task)),('shifted',dataset(SHIFT,OOD,shifted))]:
        result[name],rows=evaluate(ds,model,policy)
        with gzip.open(out/(name+'.jsonl.gz'),'wt') as f:
            for row in rows: f.write(json.dumps(row,allow_nan=False)+'\n')
    (out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({k:result[k] for k in ('selected','in_distribution','shifted')},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);run(p.parse_args().out)
