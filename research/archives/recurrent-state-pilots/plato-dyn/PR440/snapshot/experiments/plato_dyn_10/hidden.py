"""Hidden deterministic transition discovery: budgeted planning with versioned evidence."""
import argparse, collections, hashlib, json, time
from pathlib import Path
import numpy as np

def solve(query,start,goal,n,cache,budget):
    queue=collections.deque([(start,())]);seen={start};calls=0
    while queue:
        s,path=queue.popleft()
        if s==goal:return path,calls
        for a in range(3):
            key=(s,a)
            if key not in cache:
                if calls==budget:continue
                cache[key]=query(s,a);calls+=1
            t=cache[key]
            if t not in seen:seen.add(t);queue.append((t,path+(a,)))
    return None,calls

def verify(table,start,goal,path):
    if path is None:return False
    for a in path:start=int(table[start,a])
    return start==goal

def main(out):
    r=np.random.default_rng(100110);rows=[];start=time.monotonic();n=32
    for root in range(64):
        table=np.column_stack([r.permutation(n) for _ in range(3)]);cache={};stale={};old=None
        for episode in range(24):
            if episode==16:
                old=table.copy();table=table.copy();ix=r.choice(n,8,replace=False);table[ix,0]=np.roll(table[ix,0],1);stale=cache.copy();cache={}
            s,g=map(int,r.choice(n,2,replace=False));query=lambda u,a:int(table[u,a]);arms={}
            for name,c,budget in [('cold',{},32),('persistent',cache,32),('full_oracle',{},3*n)]+([('stale',stale,32)] if old is not None else []):
                p,calls=solve(query,s,g,n,c,budget);ok=verify(table,s,g,p);arms[name]={'success':ok,'proposed':p is not None,'queries':calls,'path_length':len(p) if p is not None else None,'cache_size':len(c)}
            # Persistent cache is valid only because the simulator announces a snapshot version change.
            for (u,a),v in cache.items():assert v==table[u,a]
            rows.append({'root':root,'episode':episode,'version':int(episode>=16),'snapshot':hashlib.sha256(table.tobytes()).hexdigest(),'arms':arms})
    out.write_text(json.dumps({'schema':'plato-dyn-10-hidden-v1','roots':64,'states':n,'rows':rows,'wall_s':time.monotonic()-start},separators=(',',':'))+'\n')
    for name in ('cold','persistent','full_oracle','stale'):
        a=[x['arms'][name] for x in rows if name in x['arms']];print(name,len(a),sum(x['success'] for x in a),sum(x['queries'] for x in a),sum(x['proposed'] and not x['success'] for x in a))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.out)
