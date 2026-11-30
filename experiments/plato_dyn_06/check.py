"""Independent oracle, split and exact one-rewrite gate checks."""
import itertools, json, random
import torch
import run as r
import gate_eval as ge
from pathlib import Path


def ref_step(s,a,n):
    g=list(s[:-1]);p=s[-1]
    if a<n*n:g[a//n]=a%n
    elif a<n*n+n:p=a-n*n
    else:p=g[p]
    return tuple(g+[p])


def gate_check(n):
    fibers={};checks=0
    for s in itertools.product(range(n),repeat=n+1):
        path,back=r.code(s);p=s[-1]
        for v in range(n):
            if v==s[p]:continue
            z=ref_step(s,n*p+v,n);tr=[]
            for _ in range(8):z=ref_step(z,n*n+n,n);tr.append(z[-1])
            key=(tuple(path),back,v);safe=v in path;rec=fibers.setdefault(key,[safe,set()]);assert rec[0]==safe;rec[1].add(tuple(tr));checks+=1
    for safe,traces in fibers.values():assert safe==(len(traces)==1)
    return {'state_rewrite_checks':checks,'fibers':len(fibers),'safe_fibers':sum(safe for safe,_ in fibers.values())}


def main():
    torch.set_num_threads(1);rng=random.Random(6112695);pairs=[(tuple(rng.randrange(r.N) for _ in range(r.N+1)),rng.randrange(r.FOL+1)) for _ in range(30000)]
    s=torch.tensor([z for z,a in pairs]);a=torch.tensor([a for z,a in pairs]);assert r.step(s,a).tolist()==[list(ref_step(z,a,r.N)) for z,a in pairs]
    sets=r.split_cases();_,new=ge.fresh_cases(sets[2][1]);groups=[set(map(tuple,s[:,:r.N].tolist())) for _,s in sets]+[set(map(tuple,new[:,:r.N].tolist()))]
    assert [len(x) for x in groups]==[2048,512,768,768]
    assert all(not groups[i]&groups[j] for i in range(len(groups)) for j in range(i))
    assert all(sum(z)%r.N==r.HOLD for group in groups[2:] for z in group)
    assert all(sum(z)%r.N!=r.HOLD for group in groups[:2] for z in group)
    for x,s in sets:assert torch.equal(r.oracle(x)[:,-1],s)
    out={'sampled_six_node_transitions':len(pairs),'topology_sets':[len(x) for x in groups],'disjoint':True,'gate_exhaustive_n4':gate_check(4)}
    Path('output/checks.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
if __name__=='__main__':main()
