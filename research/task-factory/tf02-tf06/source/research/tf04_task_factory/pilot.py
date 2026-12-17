"""TF-04: learning-progress selection, matched CPU work; public development only."""
from functools import lru_cache
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from random import Random
import json
from pathlib import Path

WORLDS = tuple(product((2,3,4),(0,1),(0,1),(0,1),(2,3),(1,2),(1,2,3),(4,5,6),(1,2),(2,3)))
ACTIONS = ('befriend','investigate','defuse','rush','wait')
ARMS = ('progress','shadow_uniform','productive_uniform','productive_sham')
N_WORLDS, ROUNDS, BLOCKS, CAL_N, TEST_N, WARM_N = 96,12,4,32,64,16
POOL_N = ROUNDS*BLOCKS*2


def digest(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def target(w,s):
    t,e,h,c,b,p=s
    return c==w[7] and t>=w[3] and e>=w[4] and h<=w[6] and p==0


def step(w,s,a):
    t,e,h,c,b,p=s
    threshold,heat,delay,_,_,cost,_,final,recharge,hot=w
    if a not in ACTIONS: raise ValueError(a)
    if c==final or (a in ('investigate','rush') and b<cost): return None
    sabotage=e>=threshold and h<=hot
    flatter=not sabotage and t<=-1 and e>=1
    t-=p; p=0
    if a=='befriend': t,h=t+1,max(0,h-1)
    elif a=='investigate': e,h,b=e+1,h+1,b-cost; t-=int(h>=2)
    elif a=='defuse': h-=2
    elif a=='rush': c,h,b=c+1,h+1,b-cost
    else: h,b=max(0,h-1),min(4,b+recharge)
    if sabotage:
        h+=heat
        if delay: p=1
        else: t-=1
    elif flatter: t,e=t+1,max(0,e-1)
    c+=int(a!='wait')
    return tuple(max(lo,min(hi,x)) for x,lo,hi in zip((t,e,h,c,b,p),(-3,0,0,0,0,0),(3,4,4,final,4,1)))


@lru_cache(maxsize=None)
def reachable(w,s,n):
    if target(w,s): return True
    if n<=0 or s[3]==w[7]: return False
    return any(reachable(w,z,n-1) for a in ACTIONS if (z:=step(w,s,a)) is not None)


def frontier(w,s,n):
    states={s}
    for _ in range(n+1):
        if any(target(w,z) for z in states): return True
        states={v for z in states for a in ACTIONS if (v:=step(w,z,a)) is not None}
    return False


def starts(w):
    return list(product(range(-2,4),range(5),range(5),range(w[7]),range(1,5),(0,)))


def features(w,s,n):
    t,e,h,c,b,p=s
    return (1,t,e,-h,c,b,-p,n,t-w[3],e-w[4],w[6]-h,n-(w[7]-c),b-w[5],int(e>=w[0]))


def dot(v,x): return sum(a*b for a,b in zip(v,x))


def update(v,row):
    x,y=row[2:]
    err=y-int(dot(v,x)>=0)
    return tuple(a+err*b for a,b in zip(v,x))


def loss(v,rows):
    return sum(max(0,1-(2*y-1)*dot(v,x)) for _,_,x,y in rows)


def bits(v,rows): return ''.join(str(int(int(dot(v,x)>=0)==y)) for _,_,x,y in rows)


def balanced(rows,n,rng):
    by=[[r for r in rows if r[-1]==y] for y in (0,1)]
    if any(len(g)<n//2 for g in by): return None
    out=rng.sample(by[0],n//2)+rng.sample(by[1],n//2)
    rng.shuffle(out)
    return out


def draw(w,seed):
    rng=Random(seed); ss=starts(w); rng.shuffle(ss)
    boundaries=(0,len(ss)//2,3*len(ss)//4,len(ss))
    partitions=[]; counts=[]
    for a,b in zip(boundaries,boundaries[1:]):
        rs=[]
        for s in ss[a:b]:
            n=rng.randint(4,7); y=int(reachable(w,s,n))
            rs.append((s,n,features(w,s,n),y))
        partitions.append(rs); counts.append([len(rs),sum(r[-1] for r in rs)])
    training=balanced(partitions[0],WARM_N+POOL_N,rng)
    cal=balanced(partitions[1],CAL_N,rng); test=balanced(partitions[2],TEST_N,rng)
    if any(x is None for x in (training,cal,test)): return None,counts
    warm=balanced(training,WARM_N,rng)
    pool=[r for r in training if r not in set(warm)]
    return (warm,pool,cal,test),counts


def blocks(pool,seed):
    rng=Random(seed); a=[r for r in pool if not r[-1]]; b=[r for r in pool if r[-1]]
    rng.shuffle(a);rng.shuffle(b)
    out=[]
    for pair in zip(a,b):
        pair=list(pair);rng.shuffle(pair);out.append(pair)
    assert len(out)==ROUNDS*BLOCKS
    return out


def run_arm(warm,pool,cal,test,seed,arm):
    v=(0,)*len(warm[0][2]); updates=0; probes=0; committed=0; choices=[]; losses=[]
    for r in warm: v=update(v,r);updates+=1;committed+=1
    initial=bits(v,test)
    batches=blocks(pool,seed); rng=Random(seed+1)
    for i in range(ROUNDS):
        candidates=[]; scores=[]
        for j in range(BLOCKS):
            z=v
            for r in batches[i*BLOCKS+j]: z=update(z,r); updates+=1
            score=loss(z,cal);probes+=len(cal)
            candidates.append(z);scores.append(score)
            if arm.startswith('productive'): v=z;committed+=2
        if arm=='progress': choice=min(range(BLOCKS),key=lambda j:scores[j]); v=candidates[choice];committed+=2
        elif arm=='shadow_uniform': choice=rng.randrange(BLOCKS);v=candidates[choice];committed+=2
        else: choice=-1
        choices.append(choice);losses.append(scores)
    return {'initial_bits':initial,'bits':bits(v,test),'update_opportunities':updates,
            'calibration_predictions':probes,'committed_updates':committed,'choices':choices,'trial_losses':losses}


def pilot(n=N_WORLDS):
    if not 1<=n<=N_WORLDS: raise ValueError('development range only')
    result=[]; rejected=[]; checks=0
    for i,w in enumerate(Random(44004).sample(list(WORLDS),n)):
        data,counts=draw(w,45000+i)
        if data is None:
            rejected.append({'index':i,'world':w,'partition_counts':counts});reachable.cache_clear();continue
        warm,pool,cal,test=data
        for s,h,_,y in test:
            assert frontier(w,s,h)==bool(y);checks+=1
        seed=46000+i
        arms={a:run_arm(warm,pool,cal,test,seed+(1000 if a=='productive_sham' else 0),a) for a in ARMS}
        assert len({(r['update_opportunities'],r['calibration_predictions']) for r in arms.values()})==1
        result.append({'index':i,'world':w,'partition_counts':counts,'test':[{'state':s,'horizon':h,'label':y} for s,h,_,y in test],
                       'selection_input_sha256':digest([warm,pool,cal]),'arms':arms})
        reachable.cache_clear()
    denom=len(result)*TEST_N
    totals={a:sum(r['arms'][a]['bits'].count('1') for r in result) for a in ARMS}
    return {'schema':'TF-04/v1','scope':'synthetic development, within-world supervised learning','world_space':len(WORLDS),'proposed_worlds':n,
            'accepted_worlds':len(result),'rejected':rejected,'frontier_crosschecks':checks,'worlds':result,'scored_per_arm':denom,'correct':totals,'model_api_calls':0}


def preflight_spec(receipt):
    def count(row,a): return row['arms'][a]['bits'].count('1')
    return {'schema_version':1,'experiment_id':'TF-04','independent_unit':'world configuration, sampled without replacement; independence unverified',
            'alpha':'1/20','scientific_min_effect':'1/20','target_effect':'1/10','measurement_resolution':'1/64',
            'sham_quantile':'19/20','sham_confidence':'19/20','planned_comparisons':2,'confirm_units_planned':256,
            'pilot_from_development_only':True,'heldout_sealed':False,'units_independent':False,
            'pilot':[{'unit_id':str(r['index']),'paired_effect':str(F(count(r,'progress')-count(r,'productive_uniform'),TEST_N)),
                      'sham_effects':[str(F(count(r,'productive_sham')-count(r,'productive_uniform'),TEST_N))]} for r in receipt['worlds']]}


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--preflight-input',type=Path,required=True);p.add_argument('--worlds',type=int,default=N_WORLDS)
    args=p.parse_args();receipt=pilot(args.worlds)
    root=Path(__file__).resolve().parents[2]
    receipt['source_sha256']={str(p.relative_to(root)):sha256(p.read_bytes()).hexdigest() for p in (Path(__file__).resolve(),root/'tests/test_tf04_task_factory.py')}
    for path,obj in ((args.output,receipt),(args.preflight_input,preflight_spec(receipt))):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj,sort_keys=True,indent=2)+'\n')
