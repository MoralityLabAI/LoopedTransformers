"""CED-LOOP-01: synthetic frozen-router recurrent transition pilot (stdlib only)."""
import argparse
import hashlib
import json
import math
import random
import time
from collections import OrderedDict
from pathlib import Path

K = 8
STEPS = 12
FAMILIES = ('pointer', 'register', 'dyck', 'boolean')
ARMS = ('full', 'fixed', 'ced_renorm', 'ced_native', 'late', 'margin', 'cache', 'oracle')


def depth(p, theta):
    mass = p[0]
    for j in range(1, len(p)):
        mass += p[j]
        if p[j] / mass <= theta:
            return j
    return len(p)


def world(root, family, sharpness=1.0):
    rng = random.Random(f'{root}:{family}')
    n = 9 if family == 'dyck' else 16
    start = rng.randrange(n) if family != 'dyck' else 0
    pointer = [rng.randrange(n) for _ in range(n)]
    steps = []
    for t in range(STEPS):
        a, b = rng.randrange(4), rng.randrange(4)
        if family == 'pointer':
            f = pointer[:]
        elif family == 'register':
            # two base-four registers; overwrite, copy, xor or swap
            f = [(a*4+x%4 if b == 0 else x//4*4+a if b == 1 else
                  x//4*4+(x//4 ^ x%4) if b == 2 else x%4*4+x//4)
                 for x in range(n)]
        elif family == 'dyck':
            op = 1 if rng.random() < 0.55 else -1
            f = [x+op if x != 8 and 0 <= x+op < 8 else 8 for x in range(n)]
        else:
            f = [x ^ (1 << a) if b == 0 else x ^ (((x >> a) & 1) << ((a+1)%4))
                 if b == 1 else x & ~(1 << a) if b == 2 else x | (1 << a) for x in range(n)]
        ids = list(range(K))
        rng.shuffle(ids)
        p = sorted([math.exp(-sharpness*rng.uniform(0, 4)) for _ in ids], reverse=True)
        p = [x/sum(p) for x in p]
        # Frozen imperfect transition maps. Ranked experts have a weak quality prior.
        experts = [[y if rng.random() < 0.88-0.065*j else rng.randrange(n) for y in f]
                   for j in range(K)]
        shared = [y if rng.random() < 0.72 else rng.randrange(n) for y in f]
        steps.append((f, ids, p, experts, shared))
    return start, n, steps


def apply_map(h, mapping):
    out = [0.0]*len(h)
    for i, v in enumerate(h):
        out[mapping[i]] += v
    return out


def mix(h, maps, p, indices, renorm=False):
    den = sum(p[j] for j in indices) if renorm else 1.0
    out = [0.0]*len(h)
    for j in indices:
        for i, v in enumerate(apply_map(h, maps[j])):
            out[i] += p[j]*v/den
    return out


def argmax(h):
    return max(range(len(h)), key=h.__getitem__)


def calibrate(dev, target):
    traces = [s[2] for _, _, steps in dev for s in steps]
    # Deterministic grid search; no labels or evaluation roots.
    scores = [(abs(sum(depth(p, i/1000) for p in traces)/len(traces)-target), i)
              for i in range(501)]
    return min(scores)[1]/1000


def run(w, theta, arm, cache_slots=4):
    start, n, steps = w
    h = [float(i == start) for i in range(n)]
    truth = start
    counts = [depth(s[2], theta) for s in steps]
    total = K*len(steps) if arm == 'full' else sum(counts)
    remaining = total
    cache = OrderedDict()
    calls = misses = oracle_probes = 0
    rows = []
    cpu = time.process_time()
    for t, (f, ids, p, maps, shared) in enumerate(steps):
        left = len(steps)-t-1
        q = counts[t]
        if arm == 'full':
            q = K
        elif arm == 'fixed':
            q = total//len(steps) + int(t < total%len(steps))
        elif arm == 'late':
            q = max(1, remaining-K*left)
        elif arm == 'margin':
            top = sorted(h, reverse=True)
            q = counts[t] + (1 if top[0]-top[1] < 0.25 else -1)
            q = min(K, max(1, q), remaining-left)
            q = max(q, remaining-K*left)
        indices = list(range(q))
        if arm == 'cache':
            indices = sorted(range(K), key=lambda j: (-(p[j]/(1 if ids[j] in cache else 2)), j))[:q]
        if arm == 'oracle':
            # Diagnostic only: ranks expert contributions toward the exact next state.
            target = f[truth]
            scores = [p[j]*apply_map(h, maps[j])[target] for j in range(K)]
            oracle_probes += K
            indices = sorted(range(K), key=lambda j: (-scores[j], j))[:q]
        for j in indices:
            eid = ids[j]
            if eid not in cache:
                misses += 1
                cache[eid] = True
                if len(cache) > cache_slots:
                    cache.popitem(last=False)
            else:
                cache.move_to_end(eid)
        y = mix(h, maps, p, indices, arm == 'ced_renorm')
        base = apply_map(h, shared)
        # Shared path plus native routed branch; no branch renormalization.
        h = [0.2*u+0.8*v for u, v in zip(base, y)]
        # Stabilize state scale identically across arms. Relative shared/routed gain survives.
        mass = sum(h)
        h = [v/mass for v in h]
        truth = f[truth]
        calls += q
        remaining -= q
        rows.append({'step': t, 'q': q, 'selected': [ids[j] for j in indices],
                     'correct': int(argmax(h) == truth), 'target': truth,
                     'prediction': argmax(h), 'state': h, 'retained_mass': sum(p[j] for j in indices)})
    assert remaining == 0 and calls == total
    return {'calls': calls, 'cache_misses': misses, 'oracle_probe_calls': oracle_probes,
            'cpu_seconds': time.process_time()-cpu, 'final_correct': rows[-1]['correct'], 'steps': rows}


def self_test():
    rng = random.Random(11)
    checked = 0
    for _ in range(500):
        raw = sorted([rng.random()+0.001 for _ in range(K)], reverse=True)
        p = [v/sum(raw) for v in raw]
        maps = [[rng.randrange(5) for _ in range(5)] for _ in range(K)]
        h = [0.2]*5
        full = mix(h, maps, p, list(range(K)))
        prev = K
        for theta in (0, .02, .1, .2, .3, .5):
            q = depth(p, theta)
            assert q <= prev and q >= 1
            prev = q
            if theta:
                assert q <= max(1, math.ceil(1/theta)-1)
            idx = list(range(q))
            alpha = 1-sum(p[:q])
            for renorm in (False, True):
                y = mix(h, maps, p, idx, renorm)
                assert sum(abs(a-b) for a,b in zip(full,y)) <= (2 if renorm else 1)*alpha+1e-12
            if q == K:
                assert mix(h, maps, p, idx) == full
            checked += 1
    w = world(7, 'pointer')
    rs = {a: run(w,.2,a) for a in ARMS}
    assert len({rs[a]['calls'] for a in ARMS if a != 'full'}) == 1
    assert rs['ced_native']['steps'] == run(w,.2,'ced_native')['steps']
    assert rs['full']['steps'] == run(w,0,'ced_native')['steps']
    return checked


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--roots', type=int, default=24, help='development evaluation roots per family')
    ap.add_argument('--dev-roots', type=int, default=12)
    ap.add_argument('--target', type=float, default=3.0)
    ap.add_argument('--sharpness', type=float, default=1.0, help='evaluation router-shift multiplier')
    ap.add_argument('--out', type=Path, default=Path('ced_loop_01.json'))
    args = ap.parse_args()
    if args.roots < 1 or args.dev_roots < 1 or not 1 <= args.target <= K or args.sharpness <= 0:
        ap.error('positive roots and sharpness; target in [1,8] required')
    checks = self_test()
    dev = [world(r,f) for r in range(args.dev_roots) for f in FAMILIES]
    theta = calibrate(dev,args.target)
    records = []
    for r in range(100000,100000+args.roots):
        for f in FAMILIES:
            w = world(r,f,args.sharpness)
            runs = {a: run(w,theta,a) for a in ARMS}
            for a, res in runs.items():
                for row, ref in zip(res['steps'],runs['full']['steps']):
                    row['l1_from_full'] = sum(abs(x-y) for x,y in zip(row['state'],ref['state']))
                records.append({'root': f'{f}:{r}', 'family': f, 'arm': a, **res})
    summary = {}
    for a in ARMS:
        rr = [x for x in records if x['arm'] == a]
        summary[a] = {key: sum(x[key] for x in rr)/len(rr) for key in
                      ('final_correct','calls','cache_misses','oracle_probe_calls','cpu_seconds')}
        summary[a]['mean_step_l1_from_full'] = sum(s['l1_from_full'] for x in rr for s in x['steps'])/(len(rr)*STEPS)
    manifest = {'experiment_id':'CED-LOOP-01','evidence_class':'development synthetic pilot',
                'unit':'family-specific generated world','n_units':args.roots*len(FAMILIES),
                'n_cases':len(records),'calibration_roots_per_family':args.dev_roots,
                'evaluation_root_start':100000,'target_calls':args.target,'theta':theta,
                'sharpness':args.sharpness,'primary_contrast':'ced_native vs ced_renorm',
                'physical_dose':'identical expert indices and call counts','scientific_floor':0.05,
                'matched_sham_floor':None,'estimated_power':None,'planned_comparisons':7,
                'sealed_readout':False,'hypothesis_preregistered':False,'verdict':'PILOT_ONLY',
                'cache_cost_model':'4 expert IDs, LRU, misses not physical bytes',
                'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'bound_checks':checks}
    manifest['manifest_sha256'] = hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps({'manifest':manifest,'summary':summary,'records':records},indent=2)+'\n')
    print(json.dumps({'manifest':manifest,'summary':summary},indent=2))


if __name__ == '__main__':
    main()
