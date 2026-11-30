"""Post-hoc two-root numerical and throughput audit of fused residual mixing."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
import transformer as t

@torch.no_grad()
def predict(m,d,a,mode):
    h=m.init(d[0]);pg=h
    identity=bool(torch.equal(a,torch.tensor([1.,0.,0.,0.])))
    for j in range(1,t.M+1):
        g,q=m.core(h,d[1][:,j-1]);n=q
        if j>t.T:
            if mode=='stack':n=h+(t.dictionary(h,g,q,pg,'native',None)*a).sum(-1)
            elif mode=='fused' and not identity:
                # q,h,g and previous g are sufficient; no width-four tensor.
                b=1-a[0]-a[1]-a[2]+a[3]
                n=b*h+a[0]*q+a[1]*g+a[2]*pg
        pg,h=g,n
    return m.logits(h)

@torch.no_grad()
def bench(m,d,a,mode,budget=.1):
    start=time.process_time();n=correct=i=0;bs=64
    while time.process_time()-start<budget:
        ids=(torch.arange(bs)+i*bs)%len(d[0]);x=t.sub(d,ids);p=predict(m,x,a,mode).argmax(-1);c=int((p==x[2][:,-1]).sum())
        if time.process_time()-start>budget:break
        n+=bs;correct+=c;i+=1
    return {'maps':n,'correct':correct,'budget_cpu_s':budget}

def run(source,out,roots):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    src=json.loads(source.read_text());records=[]
    for idx in roots:
        r=src['records'][idx];tr,_,_,te=t.dataset(r['seed']);m,ts=t.train(r['seed']+1,tr,src['steps']);a=torch.tensor(r['candidates']['native'][r['grid']['native']]['a']);z=predict(m,te,a,'stack');y=predict(m,te,a,'fused');p=predict(m,te,a,'plain');actual={str(f):float((z.argmax(-1)[te[3]==f]==te[2][te[3]==f,-1]).float().mean()) for f in (0,1)}
        assert all(abs(actual[str(f)]-r['results']['native']['families'][str(f)]['d16'])<1e-8 for f in (0,1))
        rng=np.random.default_rng(r['seed']+9);repeats=[]
        for _ in range(5):
            order=rng.permutation(['plain','stack','fused']).tolist();repeats.append({'order':order,'results':{k:bench(m,te,a,k) for k in order}})
        rec={'root':idx,'seed':r['seed'],'coeff':a.tolist(),'train_cpu_s':ts,'max_logit_delta':float((z-y).abs().max()),'prediction_agreement':float((z.argmax(-1)==y.argmax(-1)).float().mean()),'plain_acc':float((p.argmax(-1)==te[2][:,-1]).float().mean()),'repair_acc':float((y.argmax(-1)==te[2][:,-1]).float().mean()),'repeats':repeats};records.append(rec)
        out.write_text(json.dumps({'protocol':'lres08-fused-audit-exploratory','records':records},indent=2)+'\n');print(idx,rec['max_logit_delta'],rec['prediction_agreement'],[(k,np.mean([v['results'][k]['correct'] for v in repeats])) for k in ('plain','stack','fused')],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--roots',type=int,nargs='+',default=[0,3]);a=p.parse_args();run(a.source,a.out,a.roots)
