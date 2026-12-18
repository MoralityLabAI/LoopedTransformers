"""Posthoc direction ablation on already exposed RFW-02 roots; no confirmation."""
import json
from pathlib import Path
import torch
from gym import Writer, batch, cap, unit


@torch.no_grad()
def run(out):
    model=Writer('ridge',2)
    model.load_state_dict(torch.load(out/'ridge_2_seed19.pt',weights_only=True))
    rows=[]
    for seed in range(80000,80064):
        k,v,q,y,a=batch(seed,16,shared=True); ix=torch.arange(len(k)); idx=a[:,-1,0]
        target=q[ix,idx]; donor=(v[:,-1,0]+1+seed%7)%8; vd=v.clone();vd[:,-1,0]=donor
        z,w=model(k,v,q,True); _,wd=model(k,vd,q,True); base=z.argmax(-1)
        natural=wd-w; budget=natural.norm(dim=(-2,-1),keepdim=True)
        p=q[ix[:,None],a[:,-1,1:]].mT
        Q=torch.eye(q.shape[-1])-p@torch.linalg.pinv(p)
        other=(y!=-100);other[ix,idx]=False
        u=q*other.unsqueeze(-1); C=Q@u.mT@u@Q
        response=(natural@target.unsqueeze(-1))
        for rho in [0.,1.,10.,100.]:
            x=torch.linalg.solve(torch.eye(q.shape[-1])+rho*C,Q@target.unsqueeze(-1)); x=Q@x
            x=x/(target.unsqueeze(-2)@x).clamp_min(1e-6)
            change=cap(response@x.mT,budget)
            pred=model.readout(w+change,q).argmax(-1)
            flip=(base[ix,idx]==v[:,-1,0])&(pred[ix,idx]==donor)
            lost=((base==y)&other&(pred!=y)).sum(-1)
            for i in range(len(k)):
                rows.append(dict(root_id=str(seed),case_id=f'{seed}:{i}',rho=rho,flip=int(flip[i]),lost=int(lost[i]),unrelated=int(other[i].sum()),dose=float(change[i].norm()),delivery=float((change[i]@target[i]).norm()/response[i].norm().clamp_min(1e-8)),protected=float((change[i]@p[i]).norm())))
    with (out/'leakage.jsonl').open('w') as f:
        for r in rows:f.write(json.dumps(r,sort_keys=True)+'\n')
    for rho in [0.,1.,10.,100.]:
        r=[x for x in rows if x['rho']==rho];print(rho,sum(x['flip'] for x in r)/len(r),sum(x['lost'] for x in r)/sum(x['unrelated'] for x in r),sum(x['delivery'] for x in r)/len(r), max(x['protected'] for x in r))

if __name__=='__main__':
    import sys
    torch.set_num_threads(1);run(Path(sys.argv[1]))
