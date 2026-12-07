"""TF-05: cross-world learning-progress selection vs reallocated training work."""
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from random import Random
import json
from research.tf04_task_factory import pilot as base

N_BLOCKS, ROUNDS, CANDIDATES, PAIR_N, PANEL_N = 64, 8, 4, 4, 16
TRAIN_N, WARM_N, TEST_N = 160, 32, 128
ARMS = ('rotating', 'fixed', 'shadow', 'uniform160', 'reallocated', 'reallocated_sham')
PROBES = ROUNDS*CANDIDATES*PANEL_N
WORK = 2*TRAIN_N+PROBES


def groups(n):
    old = set(Random(44004).sample(list(base.WORLDS),96))
    old.update(w for w in base.WORLDS if w[6:]==(2,5,1,3))
    worlds = Random(55005).sample([w for w in base.WORLDS if w not in old],7*n)
    return [worlds[i:i+7] for i in range(0,len(worlds),7)]


def draw(w,n,seed):
    """Uniform state order; stop at balanced quotas; record selection exposure."""
    rng=Random(seed); starts=base.starts(w); rng.shuffle(starts)
    counts=[0,0]; bins=[[],[]]
    for s in starts:
        h=rng.randint(4,7); y=int(base.reachable(w,s,h)); counts[y]+=1
        if len(bins[y])<n//2:
            bins[y].append((s,h,base.features(w,s,h)+w,y))
        if all(len(b)==n//2 for b in bins): break
    base.reachable.cache_clear()
    if any(len(b)!=n//2 for b in bins): return None,counts
    rows=bins[0]+bins[1]; rng.shuffle(rows)
    return rows,counts


def balanced_order(rows,seed):
    rng=Random(seed); a=[r for r in rows if not r[-1]]; b=[r for r in rows if r[-1]]
    assert len(a)==len(b)
    rng.shuffle(a);rng.shuffle(b);out=[]
    for x,y in zip(a,b):
        pair=[x,y];rng.shuffle(pair);out.extend(pair)
    return out


def train_arm(train,cal,test,seed,arm):
    data=balanced_order(train,seed); v=(0,)*len(data[0][2]); updates=probes=committed=0
    for r in data[:WARM_N]: v=base.update(v,r); updates+=1;committed+=1
    init=base.bits(v,test); choices=[]; losses=[]
    if arm in ('rotating','fixed','shadow'):
        rng=Random(seed+1); panels=balanced_order(cal,seed+2)
        for i in range(ROUNDS):
            panel=panels[(i if arm!='fixed' else 0)*PANEL_N:][:PANEL_N]
            trials=[]; scores=[]
            for j in range(CANDIDATES):
                z=v; k=WARM_N+(i*CANDIDATES+j)*PAIR_N
                for r in data[k:k+PAIR_N]: z=base.update(z,r);updates+=1
                trials.append(z); scores.append(base.loss(z,panel));probes+=len(panel)
            choice=rng.randrange(CANDIDATES) if arm=='shadow' else min(range(CANDIDATES),key=lambda j:scores[j])
            v=trials[choice];committed+=PAIR_N;choices.append(choice);losses.append(scores)
    else:
        for r in data[WARM_N:]: v=base.update(v,r);updates+=1;committed+=1
        if arm.startswith('reallocated'):
            rng=Random(seed+(400 if arm.endswith('sham') else 300))
            extra=WORK//2-TRAIN_N
            while extra:
                order=balanced_order(train,rng.randrange(2**31)); take=min(extra,len(order))
                for r in order[:take]: v=base.update(v,r);updates+=1;committed+=1
                extra-=take
    return {'initial_bits':init,'bits':base.bits(v,test),'updates':updates,'probes':probes,
            'work':2*updates+probes,'committed':committed,'choices':choices,'losses':losses}


def pilot(n=N_BLOCKS):
    if not 1<=n<=N_BLOCKS: raise ValueError('development only')
    records=[]; rejected=[]; checks=0
    for i,worlds in enumerate(groups(n)):
        sizes=[40]*4+[ROUNDS*PANEL_N]+[TEST_N]*2
        draws=[draw(w,k,56000+i*7+j) for j,(w,k) in enumerate(zip(worlds,sizes))]
        if any(r is None for r,_ in draws):
            rejected.append({'index':i,'worlds':worlds,'counts':[c for _,c in draws]});continue
        train=[r for rows,_ in draws[:4] for r in rows];cal=draws[4][0];test=[r for rows,_ in draws[5:] for r in rows]
        for w,(rows,_) in zip(worlds[5:],draws[5:]):
            for s,h,_,y in rows: assert base.frontier(w,s,h)==bool(y);checks+=1
        out={a:train_arm(train,cal,test,57000+i,a) for a in ARMS}
        assert all(out[a]['work']==WORK for a in ARMS if a!='uniform160')
        records.append({'index':i,'worlds':worlds,'counts':[c for _,c in draws],
                        'input_hash':base.digest([train,cal,test]),'readout':[[s,h,y] for s,h,_,y in test],'arms':out})
    denom=len(records)*2*TEST_N
    return {'schema':'TF-05/v1','scope':'synthetic cross-world development supervised classification','blocks_proposed':n,
            'blocks_accepted':len(records),'rejected':rejected,'blocks':records,'scored_per_arm':denom,'oracle_crosschecks':checks,
            'correct':{a:sum(r['arms'][a]['bits'].count('1') for r in records) for a in ARMS},
            'initial_correct':sum(r['arms']['rotating']['initial_bits'].count('1') for r in records), 'model_api_calls':0}


def preflight_spec(r):
    def score(x,a): return x['arms'][a]['bits'].count('1')
    return {'schema_version':1,'experiment_id':'TF-05','independent_unit':'disjoint seven-configuration training/calibration/readout block; independence unverified',
            'alpha':'1/20','scientific_min_effect':'1/20','target_effect':'1/10','measurement_resolution':'1/256',
            'sham_quantile':'19/20','sham_confidence':'19/20','planned_comparisons':3,'confirm_units_planned':256,
            'pilot_from_development_only':True,'heldout_sealed':False,'units_independent':False,
            'pilot':[{'unit_id':str(x['index']),'paired_effect':str(F(score(x,'rotating')-score(x,'reallocated'),2*TEST_N)),
                      'sham_effects':[str(F(score(x,'reallocated_sham')-score(x,'reallocated'),2*TEST_N))]} for x in r['blocks']]}


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--preflight-input',type=Path,required=True);p.add_argument('--blocks',type=int,default=N_BLOCKS)
    a=p.parse_args();r=pilot(a.blocks);root=Path(__file__).resolve().parents[2]
    r['source_sha256']={str(p.relative_to(root)):sha256(p.read_bytes()).hexdigest() for p in (Path(__file__).resolve(),root/'tests/test_tf05_task_factory.py',root/'research/tf04_task_factory/pilot.py')}
    for path,obj in ((a.output,r),(a.preflight_input,preflight_spec(r))):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj,sort_keys=True,indent=2)+'\n')
