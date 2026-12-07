"""TF-06: low-cost label acquisition on disjoint transition groups (development)."""
from collections import defaultdict
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
import json
from research.tf04_task_factory import pilot as base
from research.tf05_task_factory import pilot as prior

N_BLOCKS, WARM, ROUNDS, WIDTH, TEST = 72,24,64,6,64
QUERIES=WARM+ROUNDS
POOL=WARM+ROUNDS*WIDTH
PROBES=ROUNDS*WIDTH
WORK=3*QUERIES+PROBES
ARMS=('margin','uniform','reallocated','reallocated_sham')


def transition_key(w):
    return tuple(w[i] for i in (0,1,2,5,7,8,9))


def transition_signature(w):
    # Fixed finite diagnostic: domain extent plus transition witnesses; target ignored.
    states=product((-1,1),(1,2,3,4),(0,2,3,4),(0,3),(0,1,2,3),(0,1))
    return base.digest([w[7],[[s,[base.step(w,s,a) for a in base.ACTIONS]] for s in states]])


def groups(n=N_BLOCKS):
    old=set(Random(44004).sample(list(base.WORLDS),96))
    old.update(w for w in base.WORLDS if w[6:]==(2,5,1,3))
    old.update(w for b in prior.groups(prior.N_BLOCKS) for w in b)
    by=defaultdict(list)
    for w in base.WORLDS:
        if w not in old: by[transition_key(w)].append(w)
    rng=Random(66006); chosen=[]; seen=set()
    for key in rng.sample(sorted(by),len(by)):
        w=rng.choice(by[key]); sig=transition_signature(w)
        if sig in seen: continue
        seen.add(sig);chosen.append(w)
    if len(chosen)<4*n: raise ValueError(f'only {len(chosen)} distinct transition signatures')
    return [chosen[i:i+4] for i in range(0,4*n,4)]


def candidates(worlds,seed):
    rng=Random(seed);out=[]
    for w in worlds:
        for s in rng.sample(base.starts(w),POOL//2):
            h=rng.randint(4,7);out.append((w,s,h,base.features(w,s,h)+w))
    rng.shuffle(out);return out


def query(row):
    w,s,h,x=row
    return s,h,x,int(base.reachable(w,s,h))


def train_arm(pool,test,seed,arm,lookup=query):
    rng=Random(seed);v=(0,)*len(pool[0][-1]);acc=v; labeled=[];chosen=[];updates=probes=0
    def learn(row):
        nonlocal v,acc,updates
        v=base.update(v,row);acc=tuple(a+b for a,b in zip(acc,v));updates+=1
    def acquire(i):
        row=lookup(pool[i]);labeled.append(row);chosen.append(i);learn(row)
    for i in range(WARM): acquire(i)
    initial=base.bits(acc,test)
    for t in range(ROUNDS):
        indices=range(WARM+t*WIDTH,WARM+(t+1)*WIDTH)
        if arm=='margin':
            j=min(indices,key=lambda i:abs(base.dot(acc,pool[i][-1])));probes+=WIDTH
        else:j=rng.choice(indices)
        acquire(j)
    if arm.startswith('reallocated'):
        extra=PROBES//3
        r=Random(seed+(200 if arm.endswith('sham') else 100))
        while extra:
            order=r.sample(labeled,len(labeled));take=min(extra,len(order))
            for row in order[:take]: learn(row)
            extra-=take
    return {'initial_bits':initial,'bits':base.bits(acc,test),'raw_bits':base.bits(v,test),
            'queries':len(labeled),'positive_queries':sum(row[-1] for row in labeled),'chosen':chosen,'queried_labels':[r[-1] for r in labeled],
            'updates':updates,'probes':probes,'work':3*updates+probes}


def pilot(n=N_BLOCKS):
    if not 1<=n<=N_BLOCKS: raise ValueError('development only')
    records=[];rejected=[];checks=0
    for i,worlds in enumerate(groups(n)):
        draws=[prior.draw(w,TEST,67000+2*i+j) for j,w in enumerate(worlds[2:])]
        if any(rows is None for rows,_ in draws):
            rejected.append({'index':i,'worlds':worlds,'readout_counts':[c for _,c in draws]});continue
        test=[r for rows,_ in draws for r in rows]
        for w,(rows,_) in zip(worlds[2:],draws):
            for s,h,_,y in rows: assert base.frontier(w,s,h)==bool(y);checks+=1
        pool=candidates(worlds[:2],68000+i)
        arms={a:train_arm(pool,test,69000+i,a) for a in ARMS}
        assert all(r['queries']==QUERIES for r in arms.values())
        assert all(arms[a]['work']==WORK for a in ARMS if a!='uniform')
        records.append({'index':i,'worlds':worlds,'readout_counts':[c for _,c in draws],
                        'pool_sha256':base.digest(pool),'readout':[[s,h,y] for s,h,_,y in test], 'arms':arms})
        base.reachable.cache_clear()
    return {'schema':'TF-06/v1','scope':'synthetic public development supervised active learning',
            'proposed_blocks':n,'accepted_blocks':len(records),'rejected':rejected,'blocks':records,
            'oracle_crosschecks':checks,'scored_per_arm':len(records)*2*TEST,'model_api_calls':0,
            'correct':{a:sum(r['arms'][a]['bits'].count('1') for r in records) for a in ARMS},
            'raw_correct':{a:sum(r['arms'][a]['raw_bits'].count('1') for r in records) for a in ARMS},
            'initial_correct':sum(r['arms']['margin']['initial_bits'].count('1') for r in records)}


def preflight_spec(r):
    def score(x,a):return x['arms'][a]['bits'].count('1')
    return {'schema_version':1,'experiment_id':'TF-06','independent_unit':'four distinct transition-signature worlds per block; independence unverified',
            'alpha':'1/20','scientific_min_effect':'1/20','target_effect':'1/10','measurement_resolution':'1/128',
            'sham_quantile':'19/20','sham_confidence':'19/20','planned_comparisons':2,'confirm_units_planned':256,
            'pilot_from_development_only':True,'heldout_sealed':False,'units_independent':False,
            'pilot':[{'unit_id':str(x['index']),'paired_effect':str(F(score(x,'margin')-score(x,'reallocated'),2*TEST)),
                      'sham_effects':[str(F(score(x,'reallocated_sham')-score(x,'reallocated'),2*TEST))]} for x in r['blocks']]}


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--preflight-input',type=Path,required=True);p.add_argument('--blocks',type=int,default=N_BLOCKS)
    a=p.parse_args();r=pilot(a.blocks);root=Path(__file__).resolve().parents[2]
    paths=(Path(__file__).resolve(),root/'tests/test_tf06_task_factory.py',root/'research/tf04_task_factory/pilot.py',root/'research/tf05_task_factory/pilot.py')
    r['source_sha256']={str(p.relative_to(root)):sha256(p.read_bytes()).hexdigest() for p in paths}
    for path,obj in ((a.output,r),(a.preflight_input,preflight_spec(r))):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj,sort_keys=True,indent=2)+'\n')
