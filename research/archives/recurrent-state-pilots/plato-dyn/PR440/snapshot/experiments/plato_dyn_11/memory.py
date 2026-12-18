"""Version-blind evidence repair under a total live-query budget. Train-only rollout export."""
import argparse, collections, hashlib, json, time
from pathlib import Path
import numpy as np
N=32; A=3; EP=32; BUDGET=32

def environment(seed):
    rng=np.random.default_rng(seed);g=np.column_stack([rng.permutation(N) for _ in range(A)]);rows=[]
    # Unannounced changes of varying scope and action; never pass version to controller.
    changes={int(t):int(rng.choice([4,8,12])) for t in (7,15,23)}
    for t in range(EP):
        if t in changes:
            g=g.copy();a=int(rng.choice([0,0,1,2]));ix=rng.choice(N,changes[t],replace=False);g[ix,a]=np.roll(g[ix,a],1)
        s,z=map(int,rng.choice(N,2,replace=False));rows.append((g.copy(),s,z))
    return rows

def features(entry,key,t,miss):
    # No snapshot, true age of change, or target labels enter the predictor.
    return [1.,min(t-entry[1],32)/8.,float(key[1]==0),float(key[1]==1),min(entry[2],10)/5.,min(miss,4)]

def fit_risk(samples):
    x=np.array([s[0] for s in samples]);y=np.array([s[1] for s in samples]);w=np.zeros(x.shape[1]);
    for _ in range(300):
        p=1/(1+np.exp(-np.clip(x@w,-25,25)));grad=x.T@(p-y)/len(y)+.005*w;w-=.3*grad
    return w

def pack(key,entry,source):
    p={'state':key[0],'action':key[1],'target':entry[0],'observed_episode':entry[1],'sender':source}
    p['digest']=hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest();return p

def unpack(p):
    q={k:v for k,v in p.items() if k!='digest'}
    if hashlib.sha256(json.dumps(q,sort_keys=True).encode()).hexdigest()!=p['digest']:raise ValueError('packet digest')
    if not(0<=q['state']<N and 0<=q['action']<A and 0<=q['target']<N):raise ValueError('packet range')
    return (q['state'],q['action']),(q['target'],q['observed_episode'],0)

def run_episode(table,start,goal,t,cache,mode,capacity,eviction,weight=None,audits=0,rng=None,imports=(),trace=False):
    fresh={};calls=0;changes=0;miss=0;stats=collections.Counter();events=[];samples=[]
    def record(kind,**kw):
        if trace:events.append({'kind':kind,**kw})
    def evict():
        if capacity is None:return
        while len(cache)>capacity:
            key=min(cache,key=lambda k:(cache[k][2],cache[k][1],k) if eviction=='lfu' else (cache[k][1],cache[k][2],k))
            del cache[key];stats['evictions']+=1;record('evict',state=key[0],action=key[1])
    if mode=='cold':cache.clear()
    if mode=='ttl':
        for k,v in list(cache.items()):
            if t-v[1]>3:del cache[k];stats['expired']+=1
    for packet in imports:
        key,entry=unpack(packet)
        if key not in cache or entry[1]>cache[key][1]:cache[key]=entry;stats['imported']+=1;record('import',packet=packet)
    evict()
    def query(key,kind):
        nonlocal calls,changes,miss
        if key in fresh:return fresh[key]
        if calls>=BUDGET:return None
        old=cache.get(key);z=int(table[key]);calls+=1;fresh[key]=z;stats[kind]+=1
        if old is not None:
            changed=int(old[0]!=z);samples.append((features(old,key,t,miss),changed));changes+=changed;miss+=changed
            if changed:
                record('mismatch',state=key[0],action=key[1],previous=old[0],observed=z)
                if mode=='flush':cache.clear();stats['flushes']+=1
        cache[key]=(z,t,(old[2] if old is not None else 0)+1);evict()
        record('query',state=key[0],action=key[1],observed=z,purpose=kind)
        return z
    # Proactive acquisition before planning. All audits consume live queries.
    if audits:
        keys=list(cache)
        if mode=='learned':keys.sort(key=lambda k:float(np.dot(features(cache[k],k,t,0),weight)),reverse=True)
        elif mode=='oldest':keys.sort(key=lambda k:(cache[k][1],k))
        elif mode=='random_audit':rng.shuffle(keys)
        for k in keys[:audits]:query(k,'audit')
    def proposal():
        # Preserve at least four queries for path validation if possible. Existing evidence costs no calls.
        queue=collections.deque([(start,())]);seen={start}
        while queue:
            s,path=queue.popleft()
            if s==goal:return path
            for a in range(A):
                k=(s,a)
                if k in fresh:z=fresh[k]
                elif k in cache:z=cache[k][0];stats['cache_reads']+=1;old=cache[k];cache[k]=(old[0],old[1],old[2]+1)
                elif calls<BUDGET-4:z=query(k,'discover')
                else:continue
                if z is not None and z not in seen:seen.add(z);queue.append((z,path+(a,)))
        return None
    accepted=None;attempts=0;invalid=0
    while attempts<8:
        p=proposal()
        if p is None:break
        attempts+=1;s=start;bad=False
        # Fresh query evidence certifies every edge of the actual proposed path in the current episode.
        for a in p:
            k=(s,a);expected=fresh[k] if k in fresh else cache[k][0] if k in cache else None
            z=query(k,'verify')
            if z is None:bad=True;break
            if expected is not None and z!=expected:bad=True;invalid+=1;break
            s=z
        if not bad and s==goal:accepted=p;break
        if not bad:invalid+=1
        if calls==BUDGET:break
    # Independent replay of accepted candidate; assertion does not supply planning evidence.
    if accepted is not None:
        s=start
        for a in accepted:
            assert (s,a) in fresh and fresh[s,a]==int(table[s,a]);s=int(table[s,a])
        assert s==goal
    assert calls<=BUDGET and (capacity is None or len(cache)<=capacity)
    record('finish',success=accepted is not None,path=list(accepted) if accepted is not None else None,queries=calls)
    result={'success':accepted is not None,'queries':calls,'invalid_proposals_detected':invalid,'mismatches':changes,'attempts':attempts,'cache_size':len(cache),'path':list(accepted) if accepted is not None else None,'stats':dict(stats)}
    if trace:result['events']=events
    return result,samples

def campaign(roots,base,mode,cap=None,eviction='lru',weight=None,audits=0,exchange=False,dual=False,export=False):
    rows=[];samples=[];rollouts=[]
    for root in range(roots):
        rng=np.random.default_rng(base+root+200000);caches=[{},{}]
        for t,(table,start,goal) in enumerate(environment(base+root)):
            agent=t%2 if dual or exchange else 0;cache=caches[agent];other=caches[1-agent];packets=[]
            if exchange:
                # Only evidence acquired in preceding episodes; peer queries count in the same campaign.
                eligible=[k for k,v in other.items() if k not in cache or v[1]>cache[k][1]]
                eligible.sort(key=lambda k:(other[k][1],other[k][2]),reverse=True)
                packets=[pack(k,other[k],1-agent) for k in eligible[:8]]
            rec,s=run_episode(table,start,goal,t,cache,mode,cap,eviction,weight,audits,rng,packets,export);samples.extend(s)
            rec.update(root=root,episode=t,agent=agent,start=start,goal=goal,packets=len(packets));rows.append(rec)
            if export and rec['success']:
                rollouts.append({'schema':'plato-dyn11-verified-rollout-v1','root_seed':base+root,'episode':t,'agent':agent,'start':start,'goal':goal,'snapshot_sha256':hashlib.sha256(table.tobytes()).hexdigest(),'verified_path':rec['path'],'live_queries':rec['queries'],'events':rec['events'],'verifier':'independent_transition_replay'})
    return rows,samples,rollouts

def aggregate(rows):
    return {'n':len(rows),'success':sum(r['success'] for r in rows),'queries':sum(r['queries'] for r in rows),'invalid_proposals_detected':sum(r['invalid_proposals_detected'] for r in rows),'mismatches':sum(r['mismatches'] for r in rows),'mean_cache_size':sum(r['cache_size'] for r in rows)/len(rows),'packets':sum(r['packets'] for r in rows),'audits':sum(r['stats'].get('audit',0) for r in rows),'evictions':sum(r['stats'].get('evictions',0) for r in rows),'verified':sum(r['stats'].get('verify',0) for r in rows)}

def main(out):
    out.mkdir(exist_ok=True,parents=True);start=time.monotonic()
    training,samples,rollouts=campaign(32,112000,'selective',cap=48,export=True);w=fit_risk(samples)
    assert sum(y for x,y in samples)>0
    # Choose audit count on independent validation environments. Compare to zero-audit baseline.
    val={};vrows={}
    for mode in ('learned','oldest','random_audit'):
        for k in (0,2,4):
            rows,_,_=campaign(16,113000,mode,cap=48,weight=w,audits=k);name=f'{mode}_{k}';val[name]=aggregate(rows);vrows[name]=rows
    chosen={m:max((0,2,4),key=lambda k:(val[f'{m}_{k}']['success'],-val[f'{m}_{k}']['queries'],-k)) for m in ('learned','oldest','random_audit')}
    configs={'cold':dict(mode='cold'),'full_flush':dict(mode='flush'),'selective_unbounded':dict(mode='selective'),'ttl3':dict(mode='ttl'),'lru16':dict(mode='selective',cap=16),'lru48':dict(mode='selective',cap=48),'lfu48':dict(mode='selective',cap=48,eviction='lfu'),'dual_isolated':dict(mode='selective',cap=48,dual=True),'dual_exchange':dict(mode='selective',cap=48,exchange=True)}
    for mode,k in chosen.items():configs[mode]=dict(mode=mode,cap=48,weight=w,audits=k)
    # Fixed audit-count comparison avoids attributing budget tuning to learning.
    for mode in ('learned','oldest','random_audit'):configs[mode+'_fixed2']=dict(mode=mode,cap=48,weight=w,audits=2)
    test={};summary={}
    for name,c in configs.items():
        rows,_,_=campaign(48,114000,**c);test[name]=rows;summary[name]=aggregate(rows);print(name,summary[name],flush=True)
    # Packet integrity only, not authentication; altered payload without updating digest is rejected.
    p=pack((1,0),(2,3,0),0);assert unpack(p)==((1,0),(2,3,0));p['target']=4
    try:unpack(p)
    except ValueError:pass
    else:raise AssertionError('corrupt packet accepted')
    (out/'train_rollouts.jsonl').write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rollouts))
    (out/'memory.json').write_text(json.dumps({'schema':'plato-dyn11-memory-v1','training':aggregate(training),'risk_fit_samples':len(samples),'risk_positive':sum(y for _,y in samples),'risk_weights':w.tolist(),'validation':val,'chosen':chosen,'test_summary':summary,'test':test,'train_rollouts':len(rollouts),'wall_s':time.monotonic()-start},separators=(',',':'))+'\n')
    print('train',len(samples),sum(y for _,y in samples),'rollouts',len(rollouts),'validation selected',chosen,'seconds',time.monotonic()-start)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.out)
