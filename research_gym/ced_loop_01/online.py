"""CED-LOOP-03: causal online allocation on synthetic frozen-router worlds."""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from statistics import mean

from run import FAMILIES, K, STEPS, apply_map, argmax, calibrate, depth, mix, world

ARMS = ('full', 'static', 'feedback', 'fixed', 'quota', 'quota_renorm', 'quota_sham')


def allocate(p, theta, target, spent, step, horizon, strict):
    """Only the current route, prior spend, and known horizon enter the decision."""
    # Cumulative debt adjusts threshold before observing the next decision.
    effective = min(0.5, max(0., theta + 0.06*(spent-target*step)/max(1, math.sqrt(step))))
    q = depth(p, effective)
    if strict:
        remaining = round(target*horizon)-spent
        future = horizon-step-1
        q = max(1, remaining-K*future, min(q, remaining-future))
    assert 1 <= q <= K
    return q, effective


def evaluate(w, theta, target, arm, seed):
    start, n, steps = w
    h = [float(i == start) for i in range(n)]
    truth, spent = start, 0
    rows = []
    rng = random.Random(seed)
    for t, (f, ids, p, maps, shared) in enumerate(steps):
        if arm == 'full':
            q, effective = K, 0.
        elif arm == 'static':
            q, effective = depth(p, theta), theta
        elif arm == 'fixed':
            q, effective = target, None
        else:
            q, effective = allocate(p, theta, target, spent, t, len(steps), arm != 'feedback')
        idx = list(range(q))
        if arm == 'quota_sham':
            idx = sorted(rng.sample(range(K), q))
        y = mix(h, maps, p, idx, arm == 'quota_renorm')
        h = [0.2*a+0.8*b for a,b in zip(apply_map(h, shared), y)]
        mass = sum(h)
        h = [v/mass for v in h]
        truth = f[truth]
        spent += q
        rows.append({'step':t, 'count':q, 'threshold':effective, 'selected':[ids[j] for j in idx],
                     'retained_mass':sum(p[j] for j in idx), 'state':h, 'correct':int(argmax(h)==truth)})
    if arm in ('fixed','quota','quota_renorm','quota_sham'):
        assert spent == target*len(steps)
    return {'calls':spent,'final_correct':rows[-1]['correct'],'steps':rows}


def test():
    rng = random.Random(903)
    checks = 0
    for target in range(1,K+1):
        for _ in range(100):
            horizon = rng.randint(1,30)
            spent = 0
            for t in range(horizon):
                p = sorted([rng.random()+0.001 for _ in range(K)], reverse=True)
                q,_ = allocate(p,.15,target,spent,t,horizon,True)
                spent += q
                assert t+1 <= spent <= (t+1)*K
                assert horizon-t-1 <= target*horizon-spent <= K*(horizon-t-1)
                checks += 1
            assert spent == target*horizon
    return checks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--roots',type=int,default=64)
    ap.add_argument('--target',type=int,default=3,choices=range(1,K+1))
    ap.add_argument('--out',type=Path,default=Path('ced_online.json'))
    args = ap.parse_args()
    if args.roots < 1:
        ap.error('positive roots required')
    checks = test()
    theta = calibrate([world(r,f) for r in range(12) for f in FAMILIES],args.target)
    records, summary = [], {}
    for sharpness in (.5,1.,2.):
        for r in range(200000,200000+args.roots):
            for f in FAMILIES:
                w = world(r,f,sharpness)
                runs = {a:evaluate(w,theta,args.target,a,f'{f}:{r}') for a in ARMS}
                assert [x['selected'] for x in runs['quota']['steps']] == [x['selected'] for x in runs['quota_renorm']['steps']]
                for a,res in runs.items():
                    for s,ref in zip(res['steps'],runs['full']['steps']):
                        s['l1_from_full'] = sum(abs(x-y) for x,y in zip(s['state'],ref['state']))
                    records.append({'root':f'{f}:{r}','sharpness':sharpness,'arm':a,**res})
        summary[str(sharpness)] = {}
        for a in ARMS:
            rr = [x for x in records if x['sharpness']==sharpness and x['arm']==a]
            errors = [abs(x['calls']-args.target*STEPS) for x in rr]
            summary[str(sharpness)][a] = {'accuracy':mean(x['final_correct'] for x in rr),
                'calls':mean(x['calls'] for x in rr),'mean_abs_budget_error':mean(errors),
                'max_abs_budget_error':max(errors),
                'mean_l1':mean(s['l1_from_full'] for x in rr for s in x['steps'])}
    manifest = {'experiment':'CED-LOOP-03','unit':'family-specific root; shifts paired','n_units':args.roots*len(FAMILIES),
        'n_records':len(records),'target_calls_per_step':args.target,'theta':theta,'quota_property_checks':checks,
        'primary_contrast':'quota vs quota_renorm at identical realized indices','scientific_floor':.05,
        'sham_floor':None,'planned_comparisons':6,'sealed_readout':False,'verdict':'PILOT_ONLY',
        'root_start':200000,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'generator_sha256':hashlib.sha256(Path(__file__).with_name('run.py').read_bytes()).hexdigest()}
    manifest['manifest_sha256'] = hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps({'manifest':manifest,'summary':summary,'records':records},separators=(',',':'))+'\n')
    print(json.dumps({'manifest':manifest,'summary':summary},indent=2))


if __name__ == '__main__':
    main()
