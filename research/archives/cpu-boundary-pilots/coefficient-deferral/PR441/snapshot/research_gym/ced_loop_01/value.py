"""CED-LOOP-05: online marginal-value/coverage allocation, synthetic CPU pilot."""
import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path
from statistics import mean

K, N, BASE = 8, 32, 2
FAMILIES = ('ring2', 'shortcut4', 'irregular8', 'noisy2')
BUDGETS = (40, 80, 120)
ARMS = ('rank4', 'random4', 'round4', 'age4', 'lazy4', 'lazy_age4',
        'full', 'fair_joint', 'lazy_joint', 'lazy_age_joint', 'charged_residual4')


def world(root, family):
    rng = random.Random(f'ced05:{root}:{family}')
    order = list(range(N))
    rng.shuffle(order)
    labels = [rng.choice((-1, 1)) for _ in order]
    count = int(family[-1])
    anchors = set(rng.sample(order, count))
    adj = [set() for _ in order]
    for i, u in enumerate(order):
        offsets = (1, 5) if family == 'shortcut4' else (1,)
        for off in offsets:
            v = order[(i+off) % N]
            adj[u].add(v)
            adj[v].add(u)
    if family in ('irregular8', 'noisy2'):
        for _ in range(24 if family == 'irregular8' else 8):
            u, v = rng.sample(order, 2)
            adj[u].add(v)
            adj[v].add(u)
    edges = [[(v, labels[u]*labels[v]) for v in sorted(adj[u])] for u in range(N)]
    h = [rng.uniform(-.65, .65) if family == 'noisy2' else 0. for _ in order]
    for u in anchors:
        h[u] = float(labels[u])
    return labels, anchors, edges, h


def feasible(remaining, proposed):
    valid = [q for q in range(1, K+1) if remaining >= BASE+q and remaining-BASE-q not in (1, 2)]
    return min(valid, key=lambda q: (abs(q-proposed), -q))


def readout(h, labels):
    pred = [1 if x >= 0 else -1 for x in h]
    return int(pred == labels), sum(x == y for x, y in zip(pred, labels))/N


def evaluate(w, arm, budget, seed):
    labels, anchors, edges, h = w
    h = h[:]
    rng = random.Random(seed)
    groups = [[u for u in range(j*4, j*4+4) if u not in anchors] for j in range(K)]
    cost = [sum(len(edges[u]) for u in g) for g in groups]
    visits, last, observed = [0]*K, [-1]*K, [None]*K
    spent = calls = probes = reads = 0
    rows = []
    started = time.process_time()
    while spent < budget:
        t, rem = len(rows), budget-spent
        uncertainty = [sum(1-abs(h[u]) for u in g) for g in groups]
        raw = [math.exp(x/2) for x in uncertainty]
        p = [x/sum(raw) for x in raw]
        age = [t-x for x in last]
        lazy = [((observed[j] if observed[j] is not None else 1.)*len(groups[j])) / max(1, cost[j]) for j in range(K)]
        if arm == 'full':
            proposed = K
        elif arm.endswith('joint'):
            proposed = 6 if max(age) >= 3 or mean(uncertainty) >= 2.4 else 3
        else:
            proposed = 4
        charge = feasible(rem, K if arm == 'charged_residual4' else proposed)
        q = min(4, charge) if arm == 'charged_residual4' else charge
        candidates = {}

        def proposal(j):
            nonlocal reads
            if j not in candidates:
                updates = []
                alpha = min(1., 4*p[j])
                for u in groups[j]:
                    v = sum(sign*h[n] for n, sign in edges[u])/len(edges[u])
                    updates.append((u, h[u]+alpha*(v-h[u])))
                    reads += len(edges[u])
                candidates[j] = updates
            return candidates[j]

        if arm == 'charged_residual4':
            # Pay for all candidate evaluations. Tail: choose only charge candidates by age.
            pool = sorted(range(K), key=lambda j: (-age[j], j))[:charge]
            for j in pool:
                proposal(j)
            selected = sorted(pool, key=lambda j: (-sum(abs(v-h[u]) for u,v in candidates[j])/max(1,cost[j]), j))[:q]
        elif arm == 'random4':
            selected = rng.sample(range(K), q)
        elif arm == 'round4':
            selected = [(calls+i)%K for i in range(q)]
        elif arm in ('age4', 'fair_joint'):
            selected = sorted(range(K), key=lambda j: (-age[j], -uncertainty[j], j))[:q]
        elif arm.startswith('lazy'):
            weight = .18 if 'age' in arm else 0.
            selected = sorted(range(K), key=lambda j: (-(lazy[j]+weight*age[j]), j))[:q]
        else:
            selected = sorted(range(K), key=lambda j: (-p[j], j))[:q]
        hh = h[:]
        for j in selected:
            updates = proposal(j)
            observed[j] = sum(abs(v-h[u]) for u,v in updates)/max(1, len(updates))
            for u,v in updates:
                hh[u] = v
            visits[j] += 1
            last[j] = t
        h = hh
        calls += q
        probes += len(candidates)
        assert len(candidates) == charge
        spent += BASE+charge
        assert all(-1-1e-12 <= x <= 1+1e-12 for x in h)
        exact, bit = readout(h, labels)
        rows.append({'q':q,'charged':charge,'selected':selected,'spent':spent,'exact':exact,'bit':bit})
    assert spent == budget == BASE*len(rows)+probes
    return {'exact':exact,'bit':bit,'passes':len(rows),'calls':calls,'charged_experts':probes,
            'edge_reads':reads,'unvisited':sum(v==0 for v in visits),'min_visits':min(visits),
            'cpu_s':time.process_time()-started,'steps':rows}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--roots',type=int,default=48)
    ap.add_argument('--out',type=Path,default=Path('value_receipt.json'))
    a = ap.parse_args()
    if a.roots<1:
        ap.error('positive roots required')
    checks=0
    for b in range(3,201):
        for q in range(1,K+1):
            r=b
            while r:
                r-=BASE+feasible(r,q)
                assert r==0 or r>=3
                checks+=1
    records=[]
    for root in range(400000,400000+a.roots):
        for family in FAMILIES:
            w=world(root,family)
            for budget in BUDGETS:
                schedule=None
                for arm in ARMS:
                    res=evaluate(w,arm,budget,f'{root}:{family}:{budget}')
                    if arm=='rank4':
                        schedule=[s['q'] for s in res['steps']]
                    if arm.endswith('4') and arm!='charged_residual4':
                        assert schedule==[s['q'] for s in res['steps']]
                    records.append({'root':f'{family}:{root}','family':family,'budget':budget,'arm':arm,**res})
    summary={str(b):{arm:{k:mean(r[k] for r in records if r['budget']==b and r['arm']==arm)
                            for k in ('exact','bit','passes','calls','charged_experts','edge_reads','unvisited','min_visits','cpu_s')}
                     for arm in ARMS} for b in BUDGETS}
    manifest={'experiment':'CED-LOOP-05','unit':'family-specific graph root','n_units':a.roots*len(FAMILIES),
              'n_records':len(records),'root_start':400000,'base_cost':BASE,'expert_eval_cost':1,
              'budgets':BUDGETS,'primary_contrast':'lazy_age4 vs age4 at budget 80','scientific_floor':.05,
              'planned_comparisons':30,'sealed_readout':False,'matched_sham_floor':None,'power':None,
              'verdict':'PILOT_ONLY','feasibility_checks':checks,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    manifest['manifest_sha256']=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps({'manifest':manifest,'summary':summary,'records':records},separators=(',',':'))+'\n')
    print(json.dumps({'manifest':manifest,'summary':summary},indent=2))


if __name__=='__main__':
    main()
