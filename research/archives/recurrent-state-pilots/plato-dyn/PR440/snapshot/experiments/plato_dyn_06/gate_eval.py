"""Exploratory follow-up: exact one-rewrite expansion gate and policy-specific replay.
Uses frozen DYN-06 models, fresh never-exposed graph topologies, known rewrite token.
"""
import argparse, json, time, hashlib
from pathlib import Path
import torch
import run as r


def fresh_cases(old):
    g=torch.Generator().manual_seed(6112691);seen=set(map(tuple,old[:,:r.N].tolist()));rows=[]
    while len(rows)<768:
        for z in torch.randint(r.N,(768,r.N+1),generator=g).tolist():
            key=tuple(z[:r.N])
            if key in seen or sum(key)%r.N!=r.HOLD:continue
            seen.add(key);rows.append(z)
            if len(rows)==768:break
    s=torch.tensor(rows);order=torch.rand(len(s),r.N,generator=g).argsort(1)
    return torch.cat((r.N*order+s[:,:r.N].gather(1,order),r.N*r.N+s[:,r.N:]),1),s


def policy_sequences(s,write):
    g=torch.Generator().manual_seed(6112693);names=['minimal','minimal_shuffled','minimal_padded','random_matched','original_sparse','full_graph'];seq={name:[] for name in names};allow=[];missing=[]
    for z,a in zip(s.tolist(),write.tolist()):
        path,_=r.code(z);p=z[-1];u,v=divmod(a,r.N)
        # The gate trusts the decoded pointer/orbit. If the rewrite addresses a
        # different vertex, conservatively request the full state (invalid prediction).
        safe=(u==p and v in path);allow.append(safe)
        post=z.copy();post[u]=v;postpath,_=r.code(post)
        edges=[r.N*w+z[w] for w in postpath if w!=u];start=r.N*r.N+p
        orig=[r.N*w+z[w] for w in path];off=[w for w in postpath if w not in path and w!=u];missing.append(len(off))
        seq['minimal'].append(edges+[start]);seq['minimal_shuffled'].append([edges[i] for i in torch.randperm(len(edges),generator=g).tolist()]+[start]);seq['minimal_padded'].append(edges+[r.N*u+z[u]]*(r.N-len(edges))+[start]);seq['random_matched'].append([r.N*w+z[w] for w in torch.randperm(r.N,generator=g).tolist()[:len(edges)]]+[start]);seq['original_sparse'].append(orig+[start]);seq['full_graph'].append([r.N*w+z[w] for w in range(r.N)]+[start])
    return seq,torch.tensor(allow),missing


@torch.no_grad()
def evaluate(out):
    start=time.monotonic();(xc,sc),_,(_,old)=r.split_cases();xt,st=fresh_cases(old);ix,rec,x,y=r.contrast(st,1);st=st[ix];xt=xt[ix];write=x[:,0]
    # r.contrast indexes the original test table; save factual histories before filtering.
    _,all_st=fresh_cases(old);all_xt,_=fresh_cases(old);fr=all_st[rec];fx=all_xt[rec]
    exact_seq,exact_gate,_=policy_sequences(st,write)
    models=[]
    for seed in r.SEEDS:
        m=r.Model();m.load_state_dict(torch.load(out/f'model-{seed}-1500.pt',weights_only=True));models.append(m.eval())
    hc=[m.run(xc)[:,-1] for m in models];ht=[m.run(xt)[:,-1] for m in models];rows={}
    for i,a in enumerate(models):
        j=i^1;b=models[j];ds=r.ridge(hc[i],r.feat(sc))(ht[i]).reshape(-1,r.N+1,r.N).argmax(-1);seq,allow,missing=policy_sequences(ds,write);patch={k:r.replay(b,z) for k,z in seq.items()};patch['oracle_minimal']=r.replay(b,exact_seq['minimal']);h0,s0=patch['original_sparse'];h1,s1=patch['minimal'];patch['adaptive']=torch.where(allow[:,None],h0,h1),torch.where(allow[:,None],s0,s1)
        patch['native']=ht[j],st;patch['unpatched']=b.run(fx)[:,-1],fr
        src=a.logits(a.run(x,ht[i]))[:,1:,r.N].argmax(-1);nat=b.logits(b.run(x,ht[j]))[:,1:,r.N].argmax(-1);factual=r.oracle(x,fr)[:,1:,r.N];fact=b.logits(b.run(x,patch['unpatched'][0]))[:,1:,r.N].argmax(-1);comp=(src==y).all(1)&(nat==y).all(1)&(fact==factual).all(1)
        arms={}
        for name,(h,s) in patch.items():
            pred=b.logits(b.run(x,h))[:,1:,r.N].argmax(-1);ok=(pred==y).all(1);symbolic=(r.oracle(x,s)[:,1:,r.N]==y).all(1)
            arms[name]={'correct':int(ok.sum()),'symbolic':int(symbolic.sum()),'competent_correct':int((ok&comp).sum()),'accepted_correct':int((ok&allow).sum()),'accepted_symbolic':int((symbolic&allow).sum()),'mask':r.mask(ok)}
        rows[f'{r.SEEDS[i]}->{r.SEEDS[j]}']={'n':len(st),'decoded':int((ds==st).all(1).sum()),'gate_agrees':int((allow==exact_gate).sum()),'accepted':int(allow.sum()),'exact_accepted':int(exact_gate.sum()),'competent':int(comp.sum()),'mean_missing_edges_on_rejection':sum(m for m,ok in zip(missing,allow.tolist()) if not ok)/max(1,int((~allow).sum())),'mean_minimal_ops':sum(map(len,seq['minimal']))/len(st),'arms':arms}
    result={'schema':'plato-dyn-06-gate-exploratory-v0','case_sha256':hashlib.sha256(torch.cat((xt.flatten(),st.flatten(),x.flatten())).numpy().tobytes()).hexdigest(),'new_test_graphs':768,'eligible_per_direction':len(st),'rows':rows,'seconds':time.monotonic()-start};(out/'gate-eval.json').write_text(json.dumps(result,separators=(',',':'))+'\n');print('gate',result['seconds'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);evaluate(a.out)
