"""SLT-04: cross-fitted automated eval discovery on public synthetic graphs."""
import argparse
import hashlib
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call

from horizon import rollout
from pointer import N, Pointer, losses, make

FAMILIES = [(kind, depth) for kind in range(4) for depth in (2, 4, 8)]
NAMES = [f'{k}_R{d}' for k,d in FAMILIES]
ARMS = ('static','base','geometric','crossfit','random','maxnorm','target_anchor')
H, LR, DOSE, EPS, RIDGE = 4, .5, .2, 1e-5, .10
Q = np.array([[1/math.sqrt(2),1/math.sqrt(6),1/math.sqrt(12)],[-1/math.sqrt(2),1/math.sqrt(6),1/math.sqrt(12)],[0,-2/math.sqrt(6),1/math.sqrt(12)],[0,0,-3/math.sqrt(12)]])


def walk(g,s,d):
    path=[s]
    for _ in range(d):
        path.append(g[path[-1]])
    return path


def gen(rng,prng,n,seen,kind,depth,long=False):
    rows=[]
    for attempt in range(10000):
        if len(rows)==n:
            return rows
        g,s,_=make(rng,1,kind,seen,depth)
        g,s=g[0].tolist(),int(s[0]); path=walk(g,s,depth)
        on=set(path[:-1]); off=set(range(N))-on
        if not off or (long and len(on)<5):
            continue
        edits=[[],[]]
        for u in range(N):
            for v in range(N):
                if v==g[u]: continue
                e=g.copy(); e[u]=v
                if tuple(e) in seen: continue
                y=walk(e,s,depth)[-1]
                if u in on and y!=path[-1]: edits[0].append((e,y))
                if u in off and y==path[-1]: edits[1].append((e,y))
        if not all(edits): continue
        c,y=prng.choice(edits[0]); h,z=prng.choice(edits[1])
        seen.update((tuple(c),tuple(h)))
        rows.append(dict(g=g,s=s,c=c,h=h,y=path[-1],yc=y,depth=depth,kind=kind,long=long))
    raise RuntimeError('generation budget exhausted')


def tensors(rows):
    return (torch.tensor([r[k] for k in ('g','c','h') for r in rows]),
            torch.tensor([r['s'] for r in rows]).repeat(3),
            torch.tensor([r[k] for k in ('y','yc','y') for r in rows]))


def observe(model,p,data,d):
    g,s,y=data
    logits=functional_call(model,p,(g,s,d))[:,-1]
    correct=logits.gather(1,y[:,None]).squeeze(1)
    rivals=logits.masked_fill(torch.nn.functional.one_hot(y,N).bool(),-torch.inf)
    margins=(correct-rivals.logsumexp(1)).reshape(3,-1)
    return -torch.nn.functional.softplus(-margins[0]).mean(),(-.25*torch.logsumexp(-margins[:2]/.25,dim=0)).mean()


def grouped(model,p,sets):
    result={}
    for depth,groups in sets.items():
        g,s,y=tuple(torch.cat([v[i] for _,v in groups]) for i in range(3))
        logits=functional_call(model,p,(g,s,depth))[:,-1]
        correct=logits.gather(1,y[:,None]).squeeze(1)
        rivals=logits.masked_fill(torch.nn.functional.one_hot(y,N).bool(),-torch.inf)
        margins=correct-rivals.logsumexp(1)
        offset=0
        for name,v in groups:
            k=len(v[0]); m=margins[offset:offset+k].reshape(3,-1);offset+=k
            result[name]=(-torch.nn.functional.softplus(-m[0]).mean(),(-.25*torch.logsumexp(-m[:2]/.25,dim=0)).mean())
        assert offset==len(g)
    return result


def values(model,states,base,groups):
    future=grouped(model,states[-1],groups)
    return torch.stack([torch.stack([*observe(model,states[0],base[s],4),*[future[(s,i)][1] for i in range(13)]]) for s in range(3)])


def responses(model,p,block,base,groups,audit=False):
    u=torch.full((4,),.25,dtype=torch.double); directions=torch.tensor(Q)
    res=[]
    for v in directions.T:
        states=[rollout(model,p,block,u+sign*EPS*v,LR,False) for sign in (-1,1)]
        with torch.no_grad():
            lo,hi=[values(model,st,base,groups) for st in states]
        res.append((hi-lo)/(2*EPS))
    a=torch.stack(res,-1).numpy()
    err=None
    if audit:
        w=u.clone().requires_grad_(); st=rollout(model,p,block,w,LR,True)
        vals=values(model,st,base,groups)
        errors=[]
        for s,i in [(0,0),(0,2),(1,8),(2,14)]:
            ex=torch.autograd.grad(vals[s,i],w,retain_graph=True)[0]@directions
            errors.append(float(np.max(np.abs(ex.detach().numpy()-a[s,i]))))
        err=max(errors)
        if err>=1e-5: raise AssertionError(('response FD error',err))
    return a,err


def fit(E,c):
    scale=np.maximum(np.linalg.norm(E,axis=1),1e-5)
    A=E/scale[:,None]
    return np.linalg.solve(A@A.T+RIDGE*np.eye(len(A)),A@c)/scale


def relerr(p,c):
    return float(np.linalg.norm(p-c)/max(np.linalg.norm(c),1e-8))


def cosine(p,c):
    return float(np.dot(p,c)/max(np.linalg.norm(p)*np.linalg.norm(c),1e-12))


def selectors(a,random_i):
    A,B,C=a; base=[0,1]; inds=list(range(2,14)); t=14
    proj=np.linalg.pinv(A[base])@A[base]; r=A[t]-proj@A[t]
    geom=[]; cv=[]; gains=[]
    for j in inds:
        v=A[j]-proj@A[j]; denom=float(v@v)
        geom.append(float((r@v)**2/denom) if denom>1e-18 else 0.)
        rows=base+[j]
        cv.append(.5*(relerr(fit(A[rows],A[t])@B[rows],B[t]) + relerr(fit(B[rows],B[t])@A[rows],A[t])))
        gains.append(float(np.linalg.norm((A[j]+B[j])/2)))
    # All non-collinear third rows complete the exact 3D tangent; use the
    # residual row norm as the registered tie-break within numerical tolerance.
    eligible=[i for i,g in enumerate(geom) if g>=max(geom)-1e-12*max(1.,float(A[t]@A[t]))]
    gidx=max(eligible,key=lambda i:np.linalg.norm(A[i+2]-proj@A[i+2]))
    choices={'base':None,'geometric':inds[gidx],'crossfit':inds[int(np.argmin(cv))],
             'random':inds[random_i],'maxnorm':inds[int(np.argmax(gains))]}
    pred={}; metrics={}; ab=(A+B)/2
    for key,j in choices.items():
        rows=base+([] if j is None else [j])
        beta=fit(ab[rows],ab[t]); p=beta@C[rows]
        pred[key]=p; metrics[key]=dict(candidate=None if j is None else NAMES[j-2],relerr=relerr(p,C[t]),cosine=cosine(p,C[t]),coefficients=beta.tolist())
    pred['target_anchor']=ab[t]; metrics['target_anchor']=dict(relerr=relerr(ab[t],C[t]),cosine=cosine(ab[t],C[t]))
    return pred,metrics,dict(geometry=geom,crossfit_error=cv,norm=gains)


def exact_score(model,p,rows):
    with torch.no_grad():
        g,s,y=tensors(rows); l=functional_call(model,p,(g,s,rows[0]['depth']))[:,-1]
        pred=l.argmax(1).reshape(3,-1); hits=pred==y.reshape(3,-1)
        _,margin=observe(model,p,(g,s,y),rows[0]['depth'])
        return dict(accuracy=float(hits[0].double().mean()),paired=float((hits[0]&hits[1]).double().mean()),sham_correct=float((hits[0]&hits[2]).double().mean()),pair_margin=float(margin),pred=pred.tolist())


def audit_roots(allrows):
    seen=set()
    for r in allrows:
        g,c,h,s,d=[r[k] for k in ('g','c','h','s','depth')]; path=walk(g,s,d)
        assert path[-1]==r['y']==walk(h,s,d)[-1]
        assert walk(c,s,d)[-1]==r['yc']!=r['y']
        ce=[i for i in range(N) if g[i]!=c[i]]; he=[i for i in range(N) if g[i]!=h[i]]
        assert len(ce)==len(he)==1 and ce[0] in path[:-1] and he[0] not in path[:-1]
        for v in (g,c,h):
            assert tuple(v) not in seen;seen.add(tuple(v))
    return len(seen)


def run(seed,blocks=5,n=12):
    torch.set_num_threads(1);torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(seed+1); prng=random.Random(seed+700);seen=set()
    base=[]; groups={}; allrows=[]; manifests=[]
    for s in range(3):
        br=gen(rng,prng,2*n,seen,0,4);base.append(tensors(br));allrows.extend(br)
        fs=[]
        for i,(k,d) in enumerate(FAMILIES+[(0,12)]):
            rows=gen(rng,prng,n if i<12 else 3*n,seen,k,d,long=i==12)
            groups.setdefault(d,[]).append(((s,i),tensors(rows)))
            allrows.extend(rows);fs.append(rows)
        manifests.append(dict(base=br,families=fs))
    readout=gen(rng,prng,128,seen,0,12,long=True);allrows.extend(readout)
    eval_unique=audit_roots(allrows)
    model=Pointer();opt=torch.optim.Adam(model.parameters(),lr=.012)
    start=50
    for i in range(start):
        data=make(rng,32,i%4,seen,4);opt.zero_grad(set_to_none=True);losses(model,data).mean().backward();opt.step()
    model=model.double(); initial={k:v.detach().clone().requires_grad_() for k,v in model.named_parameters()}
    params={a:{k:v.detach().clone().requires_grad_() for k,v in initial.items()} for a in ARMS}
    batch=[[[make(rng,8,j,seen,4) for j in range(4)] for _ in range(H)] for _ in range(blocks)]
    history={a:[] for a in ARMS}; u=torch.full((4,),.25,dtype=torch.double); errors=[]
    for t,block in enumerate(batch):
        ri=prng.randrange(12)
        for arm,p in params.items():
            a,err=responses(model,p,block,base,groups,audit=t==0 and arm=='static')
            if err is not None:errors.append(err)
            proxies,metrics,ranking=selectors(a,ri)
            direction=np.zeros(3) if arm=='static' else proxies[arm]
            shift=DOSE*Q@direction/max(np.linalg.norm(direction),1e-14)
            w=u+torch.tensor(shift)
            assert w.min()>=0 and abs(float(w.sum())-1)<1e-12
            params[arm]=rollout(model,p,block,w,LR,False)[-1]
            history[arm].append(dict(block=t,weights=w.tolist(),responses=a.tolist(),metrics=metrics,ranking=ranking))
    return dict(seed=seed,blocks=blocks,n=n,baseline=exact_score(model,initial,readout),arms={a:dict(exact_score(model,p,readout),history=history[a]) for a,p in params.items()},
                manifests=manifests,readout=readout,eval_unique_graphs=eval_unique,total_reserved_graphs=len(seen),max_fd_error=max(errors),
                evidence='PUBLIC_DEVELOPMENT_ONLY',unit='training seed; blocks and graph variants nested',
                settings=dict(start=start,horizon=H,lr=LR,dose=DOSE,eps=EPS,ridge=RIDGE),candidate_names=NAMES,
                selection='A/B target anchors accessible; C target used only for diagnostics, C eval rows for proxy control; readout scored once after training; no sealed confirmation')


def summarize(runs):
    out={'n_seeds':len(runs),'n_readout_roots':sum(len(r['readout']) for r in runs),'n_static_checkpoints':sum(r['blocks'] for r in runs),'max_fd_error':max(r['max_fd_error'] for r in runs),'baseline_pair':float(np.mean([r['baseline']['paired'] for r in runs])),'arms':{},'coverage':{}}
    for a in ARMS:
        out['arms'][a]={k:float(np.mean([r['arms'][a][k] for r in runs])) for k in ('accuracy','paired','sham_correct','pair_margin')}
        out['arms'][a]['delta_vs_static_by_seed']=[r['arms'][a]['paired']-r['arms']['static']['paired'] for r in runs]
    checkpoints=[h for r in runs for h in r['arms']['static']['history']]
    for a in ARMS[1:]:
        ms=[h['metrics'][a] for h in checkpoints]
        out['coverage'][a]={'mean_relative_error':float(np.mean([m['relerr'] for m in ms])),'median_relative_error':float(np.median([m['relerr'] for m in ms])),'mean_cosine':float(np.mean([m['cosine'] for m in ms])),'beats_base':sum(m['relerr']<h['metrics']['base']['relerr'] for m,h in zip(ms,checkpoints)), 'choices':dict(Counter(m.get('candidate') for m in ms if m.get('candidate')))}
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=[91,92,93,94]);p.add_argument('--blocks',type=int,default=5);p.add_argument('--roots',type=int,default=12);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if not 1<=len(set(a.seeds))==len(a.seeds)<=8 or not 1<=a.blocks<=10 or not 6<=a.roots<=32 or a.out.exists():p.error('bounded distinct seeds, blocks 1..10, roots 6..32, fresh output')
    start=time.monotonic(); rows=[]
    for s in a.seeds:
        r=run(s,a.blocks,a.roots);rows.append(r);print(json.dumps(summarize([r])),flush=True)
    result=dict(summary=summarize(rows),runs=rows,elapsed_seconds=time.monotonic()-start,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with a.out.open('x') as f:json.dump(result,f,allow_nan=False)
    print(json.dumps(result['summary'],indent=2))
