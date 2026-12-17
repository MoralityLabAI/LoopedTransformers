"""Exploratory LRES-06B: isolate initialization and calibration distribution."""
import argparse,json,time
from pathlib import Path
import torch
from robust_control import (GROUPS,TEST,mixture,make_splits,train,sub,teacher,fit,optimize,val,group_key,GRID)

def run(roots,steps,opt_steps,out):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);rs=[]
    for i in range(roots):
        seed=1300000+10000*i;tr,ca,te=make_splits(seed);m,ts=train(seed+1,tr,steps)
        for p in m.parameters():p.requires_grad_(False)
        g=torch.Generator().manual_seed(seed+2);ix=torch.randperm(len(ca[0]),generator=g);ca,va=sub(ca,ix[:256]),sub(ca,ix[256:]);
        interior={str(j):mixture(ca,'random',seed+3+j) for j in range(3)}
        broad={s:mixture(ca,s,seed+3+j) for j,s in enumerate(GROUPS)}
        vws={s:mixture(va,s,seed+30+j) for j,s in enumerate(GROUPS)}
        tws={s:mixture(te,s,seed+70+j) for j,s in enumerate(TEST)}
        start=time.process_time();xs,ys=zip(*(teacher(m,ca,w,'transport') for w in interior.values()));ridge=fit(torch.cat(xs),torch.cat(ys))
        grid={a:val(m,va,vws,'fixed',a) for a in GRID};fixed=max(grid,key=lambda a:group_key(grid[a]))
        arms={'damaged':('damaged',None),'fixed':('fixed',fixed),'ridge_init':('transport',ridge)};vs={};hs={}
        for regime,ws in [('interior',interior),('broad',broad)]:
            for label,init in [('identity',None),('ridge',ridge)]:
                k=regime+'_'+label;a,v,h=optimize(m,ca,ws,va,vws,'transport',True,'uniform',None,seed+4,opt_steps,init=init);arms[k]=('transport',a);vs[k]=v;hs[k]=h
        for obj in ('worst','cvar'):
            k='broad_ridge_'+obj;a,v,h=optimize(m,ca,broad,va,vws,'transport',True,obj,None,seed+4,opt_steps,init=ridge);arms[k]=('transport',a);vs[k]=v;hs[k]=h
        chosen=max(vs,key=lambda k:group_key(vs[k]));arms['selected']=arms[chosen];fc=time.process_time()-start
        result={a:val(m,te,tws,*v) for a,v in arms.items()};rs.append(dict(root=i,seed=seed,chosen=chosen,train_cpu_s=ts,fit_cpu_s=fc,fixed=fixed,coeff={a:v[1].tolist() if isinstance(v[1],torch.Tensor) else v[1] for a,v in arms.items()},validation=vs,history=hs,test=result));payload=dict(protocol='lres06b-exploratory-v1',roots=len(rs),steps=steps,opt_steps=opt_steps,torch=str(torch.__version__),records=rs);tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n');tmp.replace(out)
        print(i,chosen,[(a,round(result[a]['random']['endpoint'],3),round(result[a]['range_shift']['endpoint'],3)) for a in arms],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--roots',type=int,default=4);p.add_argument('--steps',type=int,default=160);p.add_argument('--opt-steps',type=int,default=12);p.add_argument('--out',type=Path,default=Path('init_factorial_receipts.json'));a=p.parse_args();run(a.roots,a.steps,a.opt_steps,a.out)
