"""Neural composition on frozen DYN-04G cohort; actual sparse replay for DYN-05D."""
import argparse,json,sys,time
from pathlib import Path
import torch
import scale

@torch.no_grad()
def main(base,out):
    sys.path.insert(0,str((base/'plato-dyn-04g').resolve()));import run
    sys.path.insert(0,str((base/'plato-dyn-05').resolve()));import quotient as q
    torch.set_num_threads(1);start=time.monotonic();(xc,sc),_,(xt,st)=run.make_cases();ms=[]
    for seed in range(340,348):
        m=run.Loop(64);m.load_state_dict(torch.load(base/'plato-dyn-04g'/'output'/f'model-{seed}.pt',weights_only=True));ms.append(m.eval())
    hs=[m.run(xc)[:,-1] for m in ms];ht=[m.run(xt)[:,-1] for m in ms];ds=[scale.ridge(h,scale.feat(sc,4)) for h in hs];weights=torch.tensor(q.WEIGHTS)
    c,r,*_=q.refine(q.LANGUAGES['reset0']);cf,rf,*_=q.refine(q.LANGUAGES['follow']);c,r,cf,rf=map(torch.tensor,(c,q.STATES[r],cf,q.STATES[rf]));
    dec=lambda i,h:ds[i](h).reshape(-1,5,4).argmax(-1)
    follow=lambda s:rf[cf[s@weights]]
    replay=lambda m,s:m.run(torch.cat((4*torch.arange(4)+s[:,:4],16+s[:,4:]),1))[:,-1]
    suffix=torch.full((len(st),8),20,dtype=torch.long);target=run.oracle(suffix,st)[:,:,4];rows=[]
    for i in range(8):
        j=(i+2)%8;k=i^1;source=dec(i,ht[i]);mid_state=r[c[source@weights]];mid_h=replay(ms[j],mid_state);mid_dec=dec(j,mid_h);direct=follow(source);composed=follow(mid_dec)
        pred=lambda z:ms[k].logits(ms[k].run(suffix,replay(ms[k],z)))[:,:,4].argmax(-1)
        direct_ok=(pred(direct)==target).all(1);composed_ok=(pred(composed)==target).all(1)
        rows.append({'source':i+340,'mid':j+340,'target':k+340,'n':len(st),'direct':int(direct_ok.sum()),'composed':int(composed_ok.sum()),'same_follow_class':int((direct==composed).all(1).sum()),'mid_reset_class_correct':int((c[mid_state@weights]==c[mid_dec@weights]).sum()),'direct_mask':''.join(str(int(x)) for x in direct_ok),'composed_mask':''.join(str(int(x)) for x in composed_ok)})
    sparse=[]
    for kind in ('six','strict'):
        n,w,arch,*_=scale.CFG[kind];g=torch.Generator().manual_seed(56601+n);cal=scale.sample(n,False,g,512);test=scale.sample(n,True,g,min(512,n**n));xc=scale.history(cal,n,g);xt=scale.history(test,n,g);models=[]
        for seed in (510,511):
            m=scale.Model(n,w,arch);m.load_state_dict(torch.load(out/'output'/f'{kind}-{seed}.pt',weights_only=True));models.append(m.eval())
        x=torch.full((len(test),8),n*n+n,dtype=torch.long);y=scale.oracle(x,n,test)[:,:,n]
        for i,j in ((0,1),(1,0)):
            a,b=models[i],models[j];dec=scale.ridge(a.run(xc)[:,-1],scale.feat(cal,n));s=dec(a.run(xt)[:,-1]).reshape(-1,n+1,n).argmax(-1);codes=[scale.code(z) for z in s.tolist()];hidden=torch.zeros(len(s),w);ops=[]
            for length in range(1,n+1):
                ids=[k for k,(p,_) in enumerate(codes) if len(p)==length]
                if not ids:continue
                seq=[]
                for k in ids:
                    path,back=codes[k];seq.append([n*u+v for u,v in zip(path,path[1:])]+[n*path[-1]+path[back],n*n+path[0]])
                seq=torch.tensor(seq);hidden[ids]=b.run(seq)[:,-1];ops.extend([length+1]*len(ids))
            ok=(b.logits(b.run(x,hidden))[:,:,n].argmax(-1)==y).all(1);sparse.append({'kind':kind,'pair':f'{i}->{j}','n':len(test),'correct':int(ok.sum()),'mean_ops':sum(ops)/len(ops),'mask':''.join(str(int(z)) for z in ok)})
    result={'neural_chains':rows,'sparse_replay':sparse,'seconds':time.monotonic()-start};(out/'composition.json').write_text(json.dumps(result,separators=(',',':')));print({k:sum(r[k] for r in rows) for k in ['n','direct','composed','same_follow_class','mid_reset_class_correct']});print([{k:v for k,v in r.items() if k!='mask'} for r in sparse]);print(result['seconds'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.base,a.out)
