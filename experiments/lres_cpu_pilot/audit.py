"""Post-hoc LRES-07 ablations and inference-only timings on the same eight roots."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
import hidden as h

@torch.no_grad()
def infer(m,data,params,a=None,kind='native',basis=None,gate=None,threshold=0.):
    init,ops,_=data;x=m.initial(init);pg=pq=x
    for t in range(1,h.MAX+1):
        g,q=h.observed(m,x,ops[:,t-1],params,t);new=q
        if t>h.T and a is not None:
            u=h.dirs(x,g,q,pg,pq,kind,basis);r=x+u@a
            new=r if gate is None else torch.where((h.predict(gate,h.features(m,x,g,q,r))>threshold)[:,None],r,q)
        pg,pq=g,q;x=new
    return m.read(x).argmax(-1)

orig=h.dirs
def dictionary(x,g,q,pg,pq,kind='native',basis=None):
    if kind=='rescale':return torch.stack([q-x,x],-1)
    if kind=='current':return torch.stack([q-x,g-x,x],-1)
    if kind=='history':return torch.stack([q-x,pg-x,pq-x,x],-1)
    if kind=='minimal':return torch.stack([q-x,g-x,pg-x,pq-x,x],-1)
    return orig(x,g,q,pg,pq,kind,basis)
h.dirs=dictionary

def metric(m,data,p,arm):return h.collect(m,data,p,*arm)[1]

def fit(m,ca,va,params,kind):
    rows=[r for s in h.FIT for r in h.collect(m,ca,params(ca,s,10),kind=kind,receipt=True)[0]];a=h.fit_repair(rows)
    rows=[r for s in h.FIT for r in h.collect(m,ca,params(ca,s,10),a,kind,receipt=True)[0]];gate=h.gatefit(rows)
    grid=[-.2,-.1,-.05,0.,.025,.05,.1,.2,1e6];vals={t:{s:metric(m,va,params(va,s,30),(a,kind,None,gate,t)) for s in h.FIT} for t in grid}
    base=metric(m,va,params(va,'clean',30),(None,));eligible=[t for t in grid if all(vals[t]['clean'][k]>=base[k]-.01 for k in ('late','endpoint'))];th=max(eligible,key=lambda t:(sum(vals[t][s]['late']+vals[t][s]['endpoint'] for s in h.FIT[1:]),t));return a,kind,None,gate,th

@torch.no_grad()
def timed(m,te,p,arm,budget=.040):
    n=len(te[0]);count=correct=0;start=time.process_time();i=0
    while time.process_time()-start<budget:
        ids=(torch.arange(128)+128*i)%n;d=h.sub(te,ids);pp=tuple(z[:,ids] for z in p[:3])+(p[3],)
        pred=infer(m,d,pp,*arm);c=int((pred==d[2][:,-1]).sum());
        if time.process_time()-start>budget:break
        count+=len(ids);correct+=c;i+=1
    return {'budget_s':budget,'completed':count,'correct':correct}

def run(source,out,start,end):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);src=json.loads(source.read_text());records=json.loads(out.read_text())['records'] if start else []
    assert len(records)==start
    for r in src['records'][start:end]:
        seed=r['seed'];tr,ca,va,te=h.dataset(seed);m,ts=h.train(seed+1,tr,src['steps']);gen=torch.Generator().manual_seed(seed+2);rot=torch.linalg.qr(torch.randn(h.H,h.H,generator=gen)).Q;newrot=torch.linalg.qr(torch.randn(h.H,h.H,generator=torch.Generator().manual_seed(seed+900))).Q
        params=lambda data,s,o:h.fault_params(seed+o+h.REGIMES.index(s),len(data[0]),s,rot)
        gate=tuple(torch.tensor(z) for z in r['validation']['native']['gate']);a=torch.tensor(r['coeff']['native']);th=r['validation']['native']['threshold'];arms={'damaged':(None,),'best_fixed':(torch.tensor([r['fixed']]),'scalar'),'native_always':(a,'native'),'native_gated':(a,'native',None,gate,th)}
        st=time.process_time();
        for kind in ('rescale','current','history','minimal'):arms[kind]=fit(m,ca,va,params,kind)
        fc=time.process_time()-st;result={};timings={}
        for s in (*h.REGIMES,'new_rotation'):
            p=params(te,s,70) if s!='new_rotation' else h.fault_params(seed+777,len(te[0]),'rotation',newrot)
            result[s]={k:metric(m,te,p,a) for k,a in arms.items()}
            if s in ('lag','rotation','mixed','shifted_lag','new_rotation'):
                timings[s]={k:timed(m,te,p,arms[k]) for k in ('damaged','best_fixed','native_always','native_gated','current')}
        records.append({'root':r['root'],'seed':seed,'train_cpu_s':ts,'fit_cpu_s':fc,'test':result,'timed':timings,'coeff':{k:v[0].tolist() if v[0] is not None else None for k,v in arms.items()},'thresholds':{k:v[4] for k,v in arms.items() if len(v)>4}})
        tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps({'protocol':'lres07-audit-v1','roots':len(records),'records':records},indent=2,allow_nan=False)+'\n');tmp.replace(out)
        print(r['root'],[(s,round(result[s]['damaged']['endpoint'],3),round(result[s]['native_gated']['endpoint'],3),round(result[s]['current']['endpoint'],3)) for s in ('lag','rotation','new_rotation')],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--start',type=int,default=0);p.add_argument('--end',type=int,default=8);a=p.parse_args();run(a.source,a.out,a.start,a.end)
