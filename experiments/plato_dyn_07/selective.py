"""Frozen DYN-06 cohort, fresh graph-disjoint validation/test and symbolic controls."""
import argparse, hashlib, json, time, sys
from pathlib import Path
import torch

def mask(x):return ''.join('1' if z else '0' for z in x.tolist())
def cases(r,old,n,seed):
    g=torch.Generator().manual_seed(seed);rows=[]
    while len(rows)<n:
        for z in torch.randint(r.N,(n,r.N+1),generator=g).tolist():
            key=tuple(z[:-1])
            if key in old or sum(key)%r.N!=r.HOLD:continue
            old.add(key);rows.append(z)
            if len(rows)==n:break
    s=torch.tensor(rows);order=torch.rand(n,r.N,generator=g).argsort(1)
    return torch.cat((r.N*order+s[:,:r.N].gather(1,order),r.N*r.N+s[:,r.N:]),1),s

def choose(val,cap):
    # Shared selector, fitted exclusively on validation. Native confidence requires native rollout.
    conf,lens,nat,sparse=val
    best=None
    for l in range(0,7):
        for t in range(0,101,5):
            use=(lens<=l)&(conf<=t/100)
            if float(use.float().mean())>cap:continue
            correct=int(torch.where(use,sparse,nat).sum());cost=int(use.sum())
            key=(correct,-cost,-l,-t)
            if best is None or key>best[0]:best=(key,l,t)
    return best[1:]

@torch.no_grad()
def main(source,out):
    sys.path.insert(0,str(source.resolve()));import run as r;import gate_eval as ge
    torch.set_num_threads(1);start=time.monotonic();(xc,sc),(xv0,sv0),(xt0,st0)=r.split_cases();_,sg=ge.fresh_cases(st0)
    old=set(map(tuple,torch.cat((sc,sv0,st0,sg))[:,:r.N].tolist()));xv,sv=cases(r,old,512,71111);xt,st=cases(r,old,768,71112)
    models=[];hashes={}
    for seed in r.SEEDS:
        f=source/'output'/f'model-{seed}-1500.pt';hashes[str(seed)]=hashlib.sha256(f.read_bytes()).hexdigest();m=r.Model();m.load_state_dict(torch.load(f,weights_only=True));models.append(m.eval())
    hc=[m.run(xc)[:,-1] for m in models];probes=[r.ridge(h,r.feat(sc)) for h in hc];read={};multi={}
    for label,(x,s) in [('val',(xv,sv)),('test',(xt,st))]:
        word=torch.full((len(s),8),r.FOL,dtype=torch.long);target=r.oracle(word,s)[:,:,r.N];rows=[];details=[]
        for i,m in enumerate(models):
            h=m.run(x)[:,-1];ds=probes[i](h).reshape(-1,r.N+1,r.N).argmax(-1);lens=torch.tensor([len(r.code(z)[0]) for z in ds.tolist()]);ph,sem=r.replay(m,r.sequences(ds)['sparse_path']);logits=m.logits(m.run(word,h))[:,:,r.N];prob=logits.softmax(-1).max(-1).values.min(-1).values;nat=(logits.argmax(-1)==target).all(1);sparse=(m.logits(m.run(word,ph))[:,:,r.N].argmax(-1)==target).all(1);symbolic=(r.oracle(word,ds)[:,:,r.N]==target).all(1)
            rows.append((prob,lens,nat,sparse));details.append({'seed':r.SEEDS[i],'n':len(s),'graph_correct':int((ds==s).all(1).sum()),'native':int(nat.sum()),'sparse':int(sparse.sum()),'symbolic':int(symbolic.sum()),'native_mask':mask(nat),'sparse_mask':mask(sparse),'symbolic_mask':mask(symbolic),'confidence':prob.tolist(),'orbit_lengths':lens.tolist()})
        read[label]={'features':tuple(torch.cat(z) for z in zip(*rows)),'rows':details}
    settings={}
    for cap in (.25,.5,1.):
        l,t=choose(read['val']['features'],cap);results={}
        for label in read:
            conf,lens,nat,sparse=read[label]['features'];use=(lens<=l)&(conf<=t/100);sel=torch.where(use,sparse,nat);results[label]={'n':len(sel),'correct':int(sel.sum()),'replayed':int(use.sum()),'repairs':int((sel&~nat).sum()),'regressions':int((~sel&nat).sum()),'selected_mask':mask(use),'correct_mask':mask(sel)}
        settings[str(cap)]={'max_orbit_length':l,'max_min_native_confidence':t/100,'results':results}
    # Online multi-operation test: actions disclosed one at a time, no future suffix used in repair.
    g=torch.Generator().manual_seed(71113);words=torch.full((len(st),24),r.FOL,dtype=torch.long);words[:,::4]=torch.randint(r.N*r.N,(len(st),6),generator=g);words[:,2::4]=torch.where(torch.rand(len(st),6,generator=g)<.5,r.N*r.N+torch.randint(r.N,(len(st),6),generator=g),r.FOL)
    target=r.oracle(words,st)[:,:,r.N];follow=words==r.FOL
    for i,m in enumerate(models):
        h=m.run(xt)[:,-1];ds=probes[i](h).reshape(-1,r.N+1,r.N).argmax(-1);ph,_=r.replay(m,r.sequences(ds)['sparse_path']);nat=m.logits(m.run(words,h))[:,:,r.N].argmax(-1);initial=m.logits(m.run(words,ph))[:,:,r.N].argmax(-1);symbolic=r.oracle(words,ds)[:,:,r.N];s=ds.clone();pred=[];ops=0;tic=time.monotonic()
        for t,a in enumerate(words.T):
            # For a FOLLOW, write just the current decoded edge and reset to current decoded pointer.
            # Actual next-pointer prediction is made by the recipient GRU, while the controller
            # independently updates its semantic state from the decoded graph and current action.
            ix=torch.where(a==r.FOL)[0];z=torch.zeros(len(st),dtype=torch.long)
            if len(ix):
                u=s[ix,r.N];v=s[ix].gather(1,u[:,None])[:,0];init=torch.stack((r.N*u+v,r.N*r.N+u),1);hh=m.run(init)[:,-1];z[ix]=m.logits(m.run(a[ix,None],hh)[:,-1])[:,r.N].argmax(-1);ops+=2*len(ix)
            s=r.step(s,a);z[a!=r.FOL]=s[a!=r.FOL,r.N];pred.append(z)
        local=torch.stack(pred,1);elapsed=time.monotonic()-tic;arms={}
        for k,p in [('native',nat),('initial_sparse',initial),('decoded_symbolic',symbolic),('online_one_edge',local)]:
            ok=(p==target)|~follow;arms[k]={'trace':int(ok.all(1).sum()),'follow_correct':int(((p==target)&follow).sum()),'mask':mask(ok.all(1))}
        multi[str(r.SEEDS[i])]={'n':len(st),'follow_n':int(follow.sum()),'reconstruction_ops':ops,'online_wall_seconds':elapsed,'arms':arms}
    result={'schema':'plato-dyn-07-frozen-v1','torch':torch.__version__,'weight_sha256':hashes,'source_sha256':hashlib.sha256((source/'run.py').read_bytes()).hexdigest(),'new_validation_graphs':len(sv),'new_test_graphs':len(st),'test_case_sha256':hashlib.sha256(torch.cat((xt,st,words),1).numpy().tobytes()).hexdigest(),'read':{k:v['rows'] for k,v in read.items()},'selective':settings,'multi':multi,'wall_seconds':time.monotonic()-start};out.write_text(json.dumps(result,separators=(',',':'))+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.source,a.out)
