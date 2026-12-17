"""Exploratory follow-up: pooled calibration under independent fault mixtures."""
import argparse,json
from pathlib import Path
import torch,numpy as np
from directional import (make_splits, train, profiles, damaged, dictionary, fit, evaluate, onehot,N,T,MAX,RANKS,FAMILIES,GRID)

@torch.no_grad()
def robust_fit(model,data,w,seed,mixes):
    edges,y,family=data;p=onehot(y[:,0]); rng=np.random.default_rng(seed); ds={}; ts=[]; ss=[]
    for t in range(T+1,MAX+1):
        h=onehot(y[:,t-1]);q=damaged(model,h,edges,p,w,t);target=onehot(y[:,t]); shuf=target.clone()
        for f in range(len(FAMILIES)):
            ix=np.flatnonzero(family.numpy()==f);shuf[ix]=target[rng.permutation(ix)]
        ts.append(target-h);ss.append(shuf-h)
        for kind in ('transport','ranked','random_transport'):
            for r in (2,4,8,16):
                key=f'{kind}{r}';ds.setdefault(key,[]).append(dictionary(h,q,edges,kind,r,mixes.get(kind)))
    targets=torch.cat(ts); shuffled=torch.cat(ss)
    result={}
    for k,parts in ds.items():
        x=torch.cat(parts)
        result[k]=fit(x,targets).repeat(T,1)
        if k.startswith('transport'):result[k+'_shuffled']=fit(x,shuffled).repeat(T,1)
    return result

def run(roots,steps):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);records=[]
    for root in range(roots):
        seed=610000+10000*root;tr,ca,te=make_splits(seed);model,ts=train(seed+1,tr,steps)
        g=torch.Generator().manual_seed(seed+2);mixes={'random_transport':torch.linalg.qr(torch.randn(15,15,generator=g)).Q}
        cw=profiles(ca,'unseen_mixture',seed+3);co=robust_fit(model,ca,cw,seed+4,mixes)
        grid={a:evaluate(model,ca,cw,'fixed',a,mixes) for a in GRID};best=max(grid,key=lambda a:(grid[a]['late_acc'],-grid[a]['late_brier']))
        controls={'damaged':None,'fixed':best,'novel_top':None,'stop4':None,'oracle':None}
        results={s:{a:evaluate(model,te,profiles(te,s,seed+5),a,c,mixes) for a,c in {**controls,**co}.items()} for s in ('nominal','phase_shift','unseen_mixture')}
        records.append({'root':root,'seed':seed,'train_cpu_s':ts,'best_fixed_alpha':best,'coeff':{k:v.tolist() for k,v in co.items()},'fixed_grid':grid,'test':results});print(root,*[round(results['unseen_mixture'][f'transport{r}']['late_acc'],3) for r in (2,4,8,16)],flush=True)
    return {'protocol':'lres04b-exploratory-v1','roots':roots,'steps':steps,'torch':str(torch.__version__),'records':records}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--roots',type=int,default=8);p.add_argument('--steps',type=int,default=160);p.add_argument('--out',type=Path,default=Path('robust_receipts.json'));a=p.parse_args();a.out.write_text(json.dumps(run(a.roots,a.steps),indent=2,allow_nan=False)+'\n')
