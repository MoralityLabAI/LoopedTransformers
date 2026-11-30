"""Causal training-only trajectories, including abstentions; tool observations are context."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import memory as m

def main(out):
    records=[];successes=queries=0
    for root in range(32):
        cache={};rng=np.random.default_rng(312000+root)
        for t,(table,start,goal) in enumerate(m.environment(112000+root)):
            initial=[{'state':s,'action':a,'target':v,'observed_episode':u,'access_count':c} for (s,a),(v,u,c) in sorted(cache.items())]
            r,_=m.run_episode(table,start,goal,t,cache,'selective',48,'lru',rng=rng,trace=True)
            transcript=[];fresh={}
            for e in r['events']:
                if e['kind']=='query':
                    k=(e['state'],e['action']);assert k not in fresh and int(table[k])==e['observed'];fresh[k]=e['observed']
                    transcript.extend([{'role':'agent','type':'query','state':k[0],'action':k[1]}, {'role':'environment','type':'observation','target':e['observed']}])
            assert len(fresh)==r['queries']<=m.BUDGET;queries+=len(fresh)
            if r['success']:
                s=start
                for a in r['path']:assert (s,a) in fresh;s=fresh[s,a]
                assert s==goal;successes+=1;terminal={'role':'agent','type':'verified_plan','actions':r['path']}
            else:terminal={'role':'agent','type':'abstain','reason':'no verified plan within this run'}
            transcript.append(terminal)
            records.append({'schema':'plato-dyn11-causal-v1','metadata':{'group':f'train-{root:02d}','episode':t,'split':'train'},'input':{'states':m.N,'actions':m.A,'query_budget':m.BUDGET,'episode':t,'start':start,'goal':goal,'prior_observations':initial},'transcript':transcript})
    assert len(records)==1024 and successes==892 and queries==22948
    out.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in records));print(len(records),successes,queries,out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.out)
