"""LRES-05: open-loop repair calibration on a frozen graph-state proxy."""
import argparse,json,time
from pathlib import Path
import torch
from directional import make_splits,train,profiles,damaged,dictionary,fit,onehot,project,push,N,T,MAX,FAMILIES,GRID
R=8
SCENARIOS=('nominal','phase_shift','random','range_shift')
def weights(data,s,seed):
    if s=='random':return profiles(data,'unseen_mixture',seed)
    if s=='range_shift':
        w=torch.rand(MAX-T,len(data[0]),3,generator=torch.Generator().manual_seed(seed)).square()+.025
        return (w/w.sum(-1,keepdim=True))[...,1:]
    return profiles(data,s,seed)
def sub(data,i):return tuple(x[i] for x in data)
def feats(h,q):return torch.stack((torch.ones_like(h[:,0]),(h*q).sum(-1),q.max(-1).values,h.max(-1).values),-1)
def design(h,q,e,kind,mix,cols):
    d=dictionary(h,q,e,kind,16 if cols is not None else R,mix)
    return d if cols is None else d[...,cols]
def roll(model,data,w,kind,a,mix=None,cols=None,collect=False):
    e,y,_=data;p=h=onehot(y[:,0]);hist=[h];ds=[];ys=[]
    for t in range(1,MAX+1):
        q=damaged(model,h,e,p,w,t)
        if t<=T or kind=='damaged':h=q
        elif kind=='oracle':h=push(h,e)
        elif kind=='fixed':h=project(h+a*(q-h),h)
        elif kind=='stop4':pass
        elif kind=='novel_top':h=onehot(q.masked_fill(h.argmax(-1,keepdim=True)==torch.arange(N),-1).argmax(-1))
        else:
            d=design(h,q,e,kind,mix,cols)
            if collect:ds.append(d.detach());ys.append((onehot(y[:,t])-h).detach())
            v=d@a if a.ndim==1 else (d*(feats(h,q)@a)[:,None,:]).sum(-1)
            h=project(h+v,h)
        hist.append(h)
    return torch.stack(hist),ds,ys
@torch.no_grad()
def teacher(model,data,w,kind,mix=None,cols=None):
    e,y,_=data;p=onehot(y[:,0]);ds=[];ys=[]
    for t in range(T+1,MAX+1):
        h=onehot(y[:,t-1]);q=damaged(model,h,e,p,w,t);ds.append(design(h,q,e,kind,mix,cols));ys.append(onehot(y[:,t])-h)
    return torch.cat(ds),torch.cat(ys)
@torch.no_grad()
def select(model,data,w):
    x,y=teacher(model,data,w,'transport',cols=list(range(16)));s=[0]
    for _ in range(R-1):
        res=y-x[...,s]@fit(x[...,s],y);v=(x*res[...,None]).sum((0,1)).square()/x.square().sum((0,1)).clamp_min(1e-12);v[s]=-1;s.append(int(v.argmax()))
    return s
@torch.no_grad()
def metric(model,data,w,kind,a,mix=None,cols=None):
    start=time.process_time();h,_,_=roll(model,data,w,kind,a,mix,cols);cpu=time.process_time()-start;y=data[1].T;ok=h.argmax(-1)==y;b=(h-onehot(y)).square().sum(-1)
    return dict(late=float(ok[T+1:].float().mean()),endpoint=float(ok[-1].float().mean()),brier=float(b[T+1:].mean()),endpoint_brier=float(b[-1].mean()),survival=float(ok[T+1:].all(0).float().mean()),depth=[float(k.float().mean()) for k in ok],cpu_s=cpu,core_calls=MAX)
def key(m):return ((m['late']+m['endpoint'])/2,-(m['brier']+m['endpoint_brier'])/2)
@torch.no_grad()
def onpolicy(model,ca,w,va,vw,a):
    best=a.clone();bm=metric(model,va,vw,'transport',a);hist=[]
    for _ in range(6):
        _,ds,ys=roll(model,ca,w,'transport',a,collect=True);u=fit(torch.cat(ds),torch.cat(ys),ridge=.01);u=u*min(1.,4./max(float(u.norm()),1e-12));a=.5*a+.5*u;m=metric(model,va,vw,'transport',a);hist.append(m)
        if key(m)>key(bm):best=a.clone();bm=m
    return best,hist
def shuffle(data,g):
    y=data[1].clone()
    for f in range(len(FAMILIES)):
        ids=torch.where(data[2]==f)[0]
        for t in range(T+1,MAX+1):y[ids,t]=data[1][ids[torch.randperm(len(ids),generator=g)],t]
    return data[0],y,data[2]
def optimize(model,ca,w,va,vw,kind,a,mix=None,cols=None,adaptive=False,shuf=False,seed=0,steps=24):
    a=torch.nn.Parameter(torch.cat([a[None],torch.zeros(3,len(a))]) if adaptive else a.clone());opt=torch.optim.Adam([a],lr=.025);g=torch.Generator().manual_seed(seed)
    if shuf:ca,va=shuffle(ca,g),shuffle(va,g)
    best=a.detach().clone();bm=metric(model,va,vw,kind,best,mix,cols);hist=[]
    for s in range(steps):
        ids=torch.randint(len(ca[0]),(48,),generator=g);d=sub(ca,ids);h,_,_=roll(model,d,w[:,ids],kind,a,mix,cols);b=(h[T+1:]-onehot(d[1].T[T+1:])).square().sum(-1);loss=.5*b.mean()+.5*b[-1].mean()+.002*a.square().sum();opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_([a],1.);opt.step()
        with torch.no_grad():a.clamp_(-4,4)
        if (s+1)%6==0:
            m=metric(model,va,vw,kind,a.detach(),mix,cols);hist.append(m)
            if key(m)>key(bm):best=a.detach().clone();bm=m
    return best,hist
def run(roots,steps,opt_steps,out=None):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);records=[]
    for root in range(roots):
        seed=810000+10000*root;tr,ca,te=make_splits(seed);model,ts=train(seed+1,tr,steps)
        for p in model.parameters():p.requires_grad_(False)
        g=torch.Generator().manual_seed(seed+2);mix=torch.linalg.qr(torch.randn(15,15,generator=g)).Q;i=torch.randperm(len(ca[0]),generator=g);ca,va=sub(ca,i[:256]),sub(ca,i[256:]);w=weights(ca,'random',seed+3);vw=weights(va,'random',seed+4);start=time.process_time()
        grid={a:metric(model,va,vw,'fixed',a) for a in GRID};fixed=max(grid,key=lambda a:key(grid[a]));cols=select(model,ca,w)
        arms={k:(k,None,None,None) for k in ('damaged','stop4','novel_top','oracle')};arms['fixed']=('fixed',fixed,None,None);hist={}
        for name,k,m,c in [('transport','transport',None,None),('random','random_transport',mix,None),('selected','transport',None,cols)]:
            x,y=teacher(model,ca,w,k,m,c);a=fit(x,y);arms[name+'_teacher']=(k,a,m,c)
            b,h=optimize(model,ca,w,va,vw,k,a,m,c,seed=seed+5,steps=opt_steps);arms[name+'_trajectory']=(k,b,m,c);hist[name+'_trajectory']=h
            if name=='transport':
                b,h=onpolicy(model,ca,w,va,vw,a);arms['onpolicy_ridge']=(k,b,m,c);hist['onpolicy_ridge']=h
                b,h=optimize(model,ca,w,va,vw,k,a,adaptive=True,seed=seed+5,steps=opt_steps);arms['adaptive_trajectory']=(k,b,m,c);hist['adaptive_trajectory']=h
                b,h=optimize(model,ca,w,va,vw,k,torch.tensor([1.]+[0.]*(R-1)),shuf=True,seed=seed+6,steps=opt_steps);arms['shuffled_trajectory']=(k,b,m,c);hist['shuffled_trajectory']=h
        fc=time.process_time()-start;vs={a:metric(model,va,vw,*v) for a,v in arms.items()};chosen=max(('transport_trajectory','selected_trajectory','onpolicy_ridge','adaptive_trajectory'),key=lambda a:key(vs[a]));arms['cal_selected']=arms[chosen]
        test={s:{a:metric(model,te,weights(te,s,seed+7),*v) for a,v in arms.items()} for s in SCENARIOS}
        records.append(dict(root=root,seed=seed,train_cpu_s=ts,fit_cpu_s=fc,fixed=fixed,selected_columns=cols,chosen=chosen,coeff={a:v[1].tolist() if isinstance(v[1],torch.Tensor) else v[1] for a,v in arms.items()},history=hist,validation=vs,test=test))
        if out is not None: out.write_text(json.dumps(dict(protocol='lres05-v1',roots=len(records),steps=steps,opt_steps=opt_steps,torch=str(torch.__version__),records=records),indent=2,allow_nan=False)+'\n')
        print(root,chosen,*[(a,round(test['random'][a]['late'],3),round(test['random'][a]['endpoint'],3)) for a in ('damaged','fixed','transport_teacher','onpolicy_ridge','transport_trajectory','adaptive_trajectory','selected_trajectory','cal_selected')],flush=True)
    return dict(protocol='lres05-v1',roots=roots,steps=steps,opt_steps=opt_steps,torch=str(torch.__version__),records=records)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--roots',type=int,default=8);p.add_argument('--steps',type=int,default=160);p.add_argument('--opt-steps',type=int,default=24);p.add_argument('--out',type=Path,default=Path('trajectory_receipts.json'));a=p.parse_args();a.out.write_text(json.dumps(run(a.roots,a.steps,a.opt_steps,a.out),indent=2,allow_nan=False)+'\n')
