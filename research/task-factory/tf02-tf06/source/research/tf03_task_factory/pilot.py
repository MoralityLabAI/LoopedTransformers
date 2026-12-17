"""TF-03: development-only expanded Storyworld and matched CPU student pilot."""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from itertools import product
from random import Random
import json
from pathlib import Path

ACTIONS = ('befriend', 'investigate', 'defuse', 'rush', 'wait')
# world: rival evidence threshold, sabotage heat increment, delayed trust hit,
# goal trust, goal evidence, energy cost of investigate/rush
WORLDS = tuple(product((2,3,4), (0,1), (0,1), (0,1), (2,3), (1,2)))
STARTS = tuple(product(range(-1,4), range(1,5), range(4), range(1,4), (2,3,4), (0,)))


def target(w,s):
    t,e,h,c,b,p = s
    return c == 5 and t >= w[3] and e >= w[4] and h <= 2 and p == 0


def step(w,s,a):
    t,e,h,c,b,p = s
    threshold, heat, delay, _, _, cost = w
    if a not in ACTIONS: raise ValueError(a)
    if c == 5 or (a in ('investigate','rush') and b < cost): return None
    sabotage = e >= threshold and h <= 3
    flatter = not sabotage and t <= -1 and e >= 1
    t -= p
    p = 0
    if a == 'befriend': t,h = t+1,max(0,h-1)
    elif a == 'investigate': e,h,b = e+1,h+1,b-cost; t -= int(h>=2)
    elif a == 'defuse': h -= 2
    elif a == 'rush': c,h,b = c+1,h+1,b-cost
    else: h,b = max(0,h-1),min(4,b+1)
    if sabotage:
        h += heat
        if delay: p = 1
        else: t -= 1
    elif flatter: t,e = t+1,max(0,e-1)
    c += int(a != 'wait')
    return tuple(max(lo,min(hi,x)) for x,lo,hi in zip((t,e,h,c,b,p),(-3,0,0,0,0,0),(3,4,4,5,4,1)))


@lru_cache(maxsize=200000)
def oracle(w,s,n):
    if target(w,s): return ()
    if n<=0 or s[3]==5: return None
    for a in ACTIONS:
        z=step(w,s,a)
        if z is not None:
            tail=oracle(w,z,n-1)
            if tail is not None: return (a,)+tail
    return None


def frontier_oracle(w,s,n):
    frontier={s}
    for _ in range(n+1):
        if any(target(w,z) for z in frontier): return True
        frontier={v for z in frontier for a in ACTIONS if (v:=step(w,z,a)) is not None}
    return False


def grade(w,s,n,answer):
    if answer=='NONE': return oracle(w,s,n) is None
    if not isinstance(answer,(tuple,list)) or len(answer)>n: return False
    for a in answer:
        if a not in ACTIONS: return False
        s=step(w,s,a)
        if s is None: return False
    return target(w,s)


def row(w,s,n):
    plan=oracle(w,s,n)
    return (s,n,int(plan is not None))


def features(w,r):
    (t,e,h,c,b,p),n,_=r
    return (1,t,e,-h,c,b,-p,n,e-w[4],t-w[3],b-w[5],n-(5-c),int(e>=w[0]))


def predict(weights,x): return int(sum(a*b for a,b in zip(weights,x))>=0)


def fit(w,train):
    weights=[0]*len(features(w,train[0]))
    for _ in range(8):
        for r in train:
            x=features(w,r); err=r[2]-predict(weights,x)
            weights=[a+err*b for a,b in zip(weights,x)]
    return weights


def accuracy(w,train,test):
    weights=fit(w,train)
    return sum(predict(weights,features(w,r))==r[2] for r in test)


def screen(w,r):
    # Four deterministic, imperfect solver proxies, not model samples.
    s,n,y=r
    proxies=((w,n-1),((5,*w[1:]),n),((w[0],w[1],0,*w[3:]),n),((*w[:5],0),n))
    k=sum(int(oracle(v,s,h) is not None)==y for v,h in proxies)
    return abs(k-2),k


def balanced(rows,k,rng,key=None):
    result=[]
    for label in (0,1):
        group=[r for r in rows if r[2]==label]; rng.shuffle(group)
        if len(group)<k: return None
        if key is not None: group.sort(key=key)
        result.extend(group[:k])
    rng.shuffle(result)
    return result


def pilot():
    results=[]; rejected=[]; total_checks=0; screen_counts=Counter()
    worlds=Random(31003).sample(list(WORLDS),64)
    for i,w in enumerate(worlds):
        rng=Random(43000+i)
        states=rng.sample(list(STARTS),160)
        rows=[row(w,s,rng.randint(4,7)) for s in states]
        for s,n,y in rows:
            plan=oracle(w,s,n)
            assert grade(w,s,n,plan if plan is not None else 'NONE')
            assert frontier_oracle(w,s,n)==bool(y)
            total_checks+=1
        pool,readout=rows[:96],rows[96:]
        test=balanced(readout,8,Random(51000+i))
        uniform=balanced(pool,8,Random(61000+i))
        sham=balanced(pool,8,Random(71000+i))
        if test is None or uniform is None or sham is None:
            rejected.append({'world':w,'pool_positive':sum(r[2] for r in pool),'readout_positive':sum(r[2] for r in readout)})
            continue
        scores={r:screen(w,r) for r in pool}
        screen_counts.update(k for _,k in scores.values())
        factory=balanced(pool,8,Random(61000+i),key=lambda r:scores[r][0])
        a,b,c=(accuracy(w,t,test) for t in (factory,uniform,sham))
        results.append({'world':w,'factory':a,'uniform':b,'uniform_sham':c,'n_test':16,'train_each':16,
                        'factory_overlap_uniform':len(set(factory)&set(uniform))})
    n=len(results)
    means={k:str(F(sum(r[k] for r in results),16*n)) for k in ('factory','uniform','uniform_sham')} if n else {}
    return {'schema':'TF-03/v1','evidence':'synthetic CPU development student; no native LM/RL',
            'proposed_worlds':len(worlds),'world_parameter_space':len(WORLDS),'start_states_per_world':len(STARTS),
            'exact_oracle_crosschecks':total_checks,'qualified_worlds':n,'rejected':rejected,'world_rows':results,
            'screen_correct_count_histogram':dict(sorted(screen_counts.items())), 'mean_accuracy':means,
            'screen_proxy_calls':4*96*n,'updates_per_arm_per_world':128,'model_api_calls':0}


def preflight_spec(receipt):
    return {'schema_version':1,'experiment_id':'TF-03','independent_unit':'world parameter configuration; sampled without replacement',
            'alpha':'1/20','scientific_min_effect':'1/20','target_effect':'1/10','measurement_resolution':'1/16',
            'sham_quantile':'19/20','sham_confidence':'19/20','planned_comparisons':1,'confirm_units_planned':128,
            'pilot_from_development_only':True,'heldout_sealed':False,'units_independent':False,
            'pilot':[{'unit_id':str(i),'paired_effect':str(F(r['factory']-r['uniform'],16)),
                      'sham_effects':[str(F(r['uniform_sham']-r['uniform'],16))]} for i,r in enumerate(receipt['world_rows'])]}


if __name__=='__main__':
    root=Path(__file__).resolve().parents[2]
    out=root/'research/tf03_task_factory'
    receipt=pilot()
    receipt['source_sha256']={str(p.relative_to(root)):sha256(p.read_bytes()).hexdigest() for p in (Path(__file__).resolve(),root/'tests/test_tf03_task_factory.py')}
    for name,obj in [('receipt.json',receipt),('preflight_input.json',preflight_spec(receipt))]:
        (out/name).write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
