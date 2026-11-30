"""Frozen DYN-04G models: policy quotients and calibration-stage transfer."""
import argparse, hashlib, json, sys, time
from pathlib import Path
import torch
import quotient as q

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def mask(x): return hex(sum(int(v)<<i for i,v in enumerate(x.tolist())))[2:]
def ids(s): return s@torch.tensor(q.WEIGHTS)
def ridge(x,y):
    a,b=x.mean(0),y.mean(0); z=x-a
    w=torch.linalg.solve(z.T@z+.1*torch.eye(x.shape[1]),z.T@(y-b))
    return lambda h:(h-a)@w+b

def history(s): return torch.cat((4*torch.arange(4)+s[:,:4],s[:,4:]+16),1)

def cases(run,s,name,seed):
    g=torch.Generator().manual_seed(seed); n=len(s); ix=torch.arange(n)
    words=torch.full((16,8),20,dtype=torch.long); acts=torch.tensor(q.LANGUAGES[name])
    words[:,::2]=acts[torch.randint(len(acts),(16,4),generator=g)]
    wordids=torch.randint(16,(n,),generator=g); suffix=words[wordids]
    target=run.oracle(suffix,s)[:,:,4]; rec=torch.full((n,),-1,dtype=torch.long)
    for k in range(16):
        ii=ix[wordids==k]; tr=run.oracle(words[k:k+1].expand(n,-1),s)[:,:,4]
        eligible=(s[ii,4,None]==s[None,:,4])&(target[ii,None,:]!=tr[None,:,:]).any(2)
        keep=eligible.any(1); rec[ii[keep]]=(torch.rand(len(ii),n,generator=g)*eligible).argmax(1)[keep]
    keep=rec>=0; ii=ix[keep]; rec=rec[keep]; suffix=suffix[keep]; target=target[keep]
    assert (s[ii,4]==s[rec,4]).all()
    assert (run.oracle(suffix,s[rec])[:,:,4]!=target).any(1).all()
    return ii,rec,suffix,target

@torch.no_grad()
def evaluate(run,models):
    (xc,sc),_,(xt,st)=run.make_cases(); hc=[m.run(xc)[:,-1] for m in models]; ht=[m.run(xt)[:,-1] for m in models]
    stage=[m.step(h,torch.full((len(xc),),20,dtype=torch.long)) for m,h in zip(models,hc)]
    mixed=[torch.where((torch.arange(len(xc))%2==0)[:,None],h,s) for h,s in zip(hc,stage)]
    names=('follow','reset0','write0','full'); qs={}
    for name in names:
        c,r,*_=q.refine(q.LANGUAGES[name]); qs[name]=(torch.tensor(c),torch.tensor(q.STATES[r]))
    prepared={name:cases(run,st,name,51000+i) for i,name in enumerate(names)}
    rows={}; stage_rows={}
    for i,j in [(k,k^1) for k in range(len(models))]:
        a,b=models[i],models[j]; _,dec,_,pair,_=run.fit(hc[i],hc[j],sc,51100+i)
        initial=ridge(hc[i],hc[j]); aligned=ridge(stage[i],stage[j]); mix=ridge(mixed[i],mixed[j])
        ds=dec(ht[i]); full=b.run(history(ds))[:,-1]; patches={}; covers={}; canon={}
        for name,(c,reps) in qs.items():
            ic=c[ids(sc)]; it=c[ids(ds)]; counts=torch.bincount(ic,minlength=len(reps)); cent=torch.zeros(len(reps),hc[j].shape[1]); cent.index_add_(0,ic,hc[j]); cent/=counts.clamp_min(1)[:,None]
            canon[name]=reps[it]; patches[name]=b.run(history(canon[name]))[:,-1]; covers[name]=(cent[it],counts[it]>0)
        for name,(ix,rec,suffix,target) in prepared.items():
            h=ht[i][ix]; native=ht[j][ix]; factual=ht[j][rec]; ftrue=run.oracle(suffix,st[rec])[:,:,4]
            def trace(m,z): return m.logits(m.run(suffix,z))[:,:,4].argmax(-1)
            comp=(trace(a,h)==target).all(1)&(trace(b,native)==target).all(1)&(trace(b,factual)==ftrue).all(1)
            centroid,covered=covers[name]
            arms={'native':native,'unpatched':factual,'ridge':initial(h),'ridge_mixed':mix(h),'pairwise':pair(ds[ix]),'full_replay':full[ix],'quotient_replay':patches[name][ix],'quotient_centroid':centroid[ix],'follow_quotient_replay':patches['follow'][ix]}
            result={}
            for k,z in arms.items():
                ok=(trace(b,z)==target).all(1)
                if k=='quotient_centroid': ok&=covered[ix]
                result[k]={'correct':int(ok.sum()),'competent_correct':int((ok&comp).sum()),'mask':mask(ok)}
            exact={k:int((run.oracle(suffix,canon[k][ix])[:,:,4]==target).all(1).sum()) for k in (name,'follow')}
            rows[f'{name}:{i}->{j}']={'n':len(ix),'competent':int(comp.sum()),'competent_mask':mask(comp),'decoded_state_correct':int((ds[ix]==st[ix]).all(1).sum()),'centroid_coverage':int(covered[ix].sum()),'canonical_oracle_trace':exact,'arms':result}
        for depth in (0,1,4):
            if depth:
                pre=torch.full((len(st),depth),20,dtype=torch.long); u=a.run(pre,ht[i])[:,-1]; v=b.run(pre,ht[j])[:,-1]; s=run.oracle(pre,st)[:,-1]
            else: u,v,s=ht[i],ht[j],st
            suffix=torch.full((len(st),8),20,dtype=torch.long); target=run.oracle(suffix,s)[:,:,4]
            def score(h): return (b.logits(b.run(suffix,h))[:,:,4].argmax(-1)==target).all(1)
            norm=(hc[j]-hc[j].mean(0)).square().mean().sqrt(); res={}
            for k,f in [('initial',initial),('aligned',aligned),('mixed',mix)]:
                patch=f(u); ok=score(patch); defect=(f(a.step(u,suffix[:,0]))-b.step(patch,suffix[:,0])).square().mean().sqrt()/norm
                res[k]={'correct':int(ok.sum()),'step_defect':float(defect),'mask':mask(ok)}
            stage_rows[f'{i}->{j}@{depth}']={'n':len(st),'native':int(score(v).sum()),'arms':res}
    return rows,stage_rows

def main():
    p=argparse.ArgumentParser(); p.add_argument('--source',type=Path,required=True); p.add_argument('--weights',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args(); torch.set_num_threads(1)
    sys.path.insert(0,str(a.source.resolve())); import run
    start=time.monotonic(); models=[]; hashes={}
    for seed in range(340,348):
        f=a.weights/f'model-{seed}.pt'; hashes[str(seed)]=digest(f); m=run.Loop(64); m.load_state_dict(torch.load(f,weights_only=True)); models.append(m.eval())
    rows,stage=evaluate(run,models)
    data={'schema':'plato-dyn-05-v0','torch':torch.__version__,'source_sha256':digest(a.source/'run.py'),'weights_sha256':hashes,'quotients':q.summary(),'wall_seconds':time.monotonic()-start,'rows':rows,'stage_rows':stage}
    a.out.write_text(json.dumps(data,separators=(',',':'))+'\n'); print('seconds',data['wall_seconds'])
if __name__=='__main__': main()
