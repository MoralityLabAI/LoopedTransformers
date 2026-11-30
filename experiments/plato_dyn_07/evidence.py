"""Lazy graph-state evidence protocol. Source values must be correct and snapshot-bound."""
from itertools import product
import random, json, argparse, time
from pathlib import Path

def simulate(graph,p,word,mode='lazy'):
    n=len(graph); cache={}; requests=[]; initial=0; trace=[]
    if mode=='eager':cache=dict(enumerate(graph));initial=n
    elif mode=='orbit':
        u=p
        while u not in cache:cache[u]=graph[u];u=graph[u]
        initial=len(cache)
    elif mode!='lazy':raise ValueError(mode)
    for op in word:
        if op<n*n:
            u,v=divmod(op,n);cache[u]=v
        elif op<n*n+n:p=op-n*n
        elif op==n*n+n:
            if p not in cache:
                requests.append(p);cache[p]=graph[p]
            p=cache[p]
        else:raise ValueError(op)
        trace.append(p)
    return tuple(trace),initial,tuple(requests)

def reference(graph,p,word):
    n=len(graph);g=list(graph);trace=[];written=set();needed=set()
    for a in word:
        if a<n*n:u,v=divmod(a,n);g[u]=v;written.add(u)
        elif a<n*n+n:p=a-n*n
        elif a==n*n+n:
            if p not in written:needed.add(p)
            p=g[p]
        else:raise ValueError(a)
        trace.append(p)
    return tuple(trace),needed

def qualify():
    n=3;exhaustive=0
    for s in product(range(n),repeat=n+1):
        for word in product(range(n*n+n+1),repeat=3):
            truth,needed=reference(s[:-1],s[-1],word)
            got,_,req=simulate(s[:-1],s[-1],word)
            assert got==truth and set(req)==needed and len(req)==len(needed)
            exhaustive+=1
    return exhaustive

def sample(n,count,kind,seed):
    r=random.Random(seed);modes=('lazy','orbit','eager');res={k:{'correct':0,'initial':0,'requests':0,'data_values':0,'bits':0,'zero_fetch':0} for k in modes};hist={str(i):0 for i in range(n+1)}
    for _ in range(count):
        g=tuple(r.randrange(n) for _ in range(n));p=r.randrange(n);word=[]
        for t in range(24):
            if kind=='follow':a=n*n+n
            elif kind=='rewrites':a=r.randrange(n*n) if t%4==0 else n*n+n
            elif kind=='mixed':a=r.randrange(n*n+n) if t%3==0 else n*n+n
            else:raise ValueError(kind)
            word.append(a)
        target,needed=reference(g,p,word);hist[str(len(needed))]+=1
        for mode in modes:
            pred,ini,req=simulate(g,p,word,mode);assert pred==target
            if mode=='lazy':assert set(req)==needed and len(req)==len(needed)
            v=res[mode];v['correct']+=1;v['initial']+=ini;v['requests']+=len(req);v['data_values']+=ini+len(req)
            b=(n-1).bit_length()
            # Cost model: initial pointer; eager uses fixed positional values;
            # orbit initial edges are address/value pairs, queries address/value pairs.
            v['bits']+=b+b*(ini if mode=='eager' else 2*ini)+2*b*len(req)
            v['zero_fetch']+=not req
    return {'n':n,'kind':kind,'cases':count,'ops':24,'query_count_hist':hist,'modes':res}

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();t=time.monotonic();ex=qualify();rows=[sample(n,10000,kind,71000+n*10+i) for n in (4,6,8,16) for i,kind in enumerate(('follow','rewrites','mixed'))];a.out.write_text(json.dumps({'schema':'plato-dyn-07-evidence-v1','exhaustive_n3_words3':ex,'sampled':rows,'wall_seconds':time.monotonic()-t},indent=2)+'\n')
if __name__=='__main__':main()
