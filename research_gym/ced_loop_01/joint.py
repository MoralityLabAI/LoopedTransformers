"""CED-LOOP-04: joint depth/width on anchored parity graphs (stdlib)."""
import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path
from statistics import mean

K, N, BASE = 8, 32, 2
BUDGETS = (40, 80, 120)
FAMILIES = ('cycle', 'shortcut', 'noisy')
ARMS = ('full_width', 'width6', 'width3', 'width2', 'joint', 'joint_renorm', 'joint_sham')


def world(root, family):
    rng = random.Random(f'ced04:{root}:{family}')
    order = list(range(N))
    rng.shuffle(order)
    labels = [rng.choice((-1, 1)) for _ in range(N)]
    anchors = set(order[::8])
    offsets = (1,) if family == 'cycle' else (1, 5)
    adj = [set() for _ in order]
    for i, u in enumerate(order):
        for off in offsets:
            v = order[(i+off)%N]
            adj[u].add(v)
            adj[v].add(u)
    edges = [[(v, labels[u]*labels[v]) for v in sorted(adj[u])] for u in range(N)]
    h = [rng.uniform(-.7,.7) if family == 'noisy' else 0. for _ in order]
    for u in anchors:
        h[u] = float(labels[u])
    return labels, anchors, edges, h


def readout(h, labels, edges):
    pred = [1 if x >= 0 else -1 for x in h]
    return {'exact': int(pred == labels), 'bit_accuracy': sum(a==b for a,b in zip(pred,labels))/N,
            'edge_accuracy': sum(pred[u]*pred[v]==s for u, row in enumerate(edges) for v,s in row)/sum(map(len,edges))}


def route(h, anchors):
    scores = [sum(1-abs(h[u]) for u in range(j*4,j*4+4) if u not in anchors) for j in range(K)]
    raw = [math.exp(s/2) for s in scores]
    p = [x/sum(raw) for x in raw]
    return p, sorted(range(K), key=lambda j: (-p[j],j)), scores


def feasible_width(remaining, proposed):
    valid = [q for q in range(1,K+1) if remaining>=BASE+q and remaining-BASE-q not in (1,2)]
    return min(valid, key=lambda q:(abs(q-proposed),-q))


def evaluate(w, arm, budget, seed, forced=None):
    labels, anchors, edges, initial = w
    h = initial[:]
    rng = random.Random(seed)
    spent = calls = edge_reads = 0
    rows = []
    t0 = time.process_time()
    while spent < budget:
        p, ranked, scores = route(h, anchors)
        remaining = budget-spent
        if forced is not None:
            q = len(forced[len(rows)])
        elif arm.startswith('width') or arm == 'full_width':
            q = feasible_width(remaining, K if arm=='full_width' else int(arm[5:]))
        else:
            total = sum(scores)
            concentration = max(scores)/total if total else 1/K
            q = feasible_width(remaining, 6 if concentration < .17 else 3 if concentration < .27 else 1)
        assert BASE+q <= remaining and remaining-BASE-q not in (1,2)
        selected = ranked[:q]
        if arm == 'joint_sham':
            selected = rng.sample(range(K),q)
        if forced is not None and arm == 'joint_renorm':
            selected = forced[len(rows)][:]
        next_h = h[:]
        mass = sum(p[j] for j in selected)
        for j in selected:
            alpha = min(1., 4*p[j]/mass) if arm=='joint_renorm' else min(1.,4*p[j])
            for u in range(4*j,4*j+4):
                if u in anchors:
                    continue
                v = sum(sign*h[n] for n,sign in edges[u])/len(edges[u])
                next_h[u] = (1-alpha)*h[u]+alpha*v
                edge_reads += len(edges[u])
        h = next_h
        calls += q
        spent += BASE+q
        assert all(-1-1e-12 <= x <= 1+1e-12 for x in h)
        rows.append({'spent':spent,'q':q,'selected':selected,'retained_mass':mass,
                     **readout(h,labels,edges)})
    assert spent == budget and calls+BASE*len(rows)==budget
    return {'passes':len(rows),'expert_calls':calls,'edge_reads':edge_reads,'cpu_seconds':time.process_time()-t0,
            'steps':rows,**rows[-1]}


def test():
    checks=0
    for b in range(3,201):
        for proposed in range(1,K+1):
            r=b
            while r:
                q=feasible_width(r,proposed)
                assert 1<=q<=K and r>=BASE+q and r-BASE-q not in (1,2)
                r-=BASE+q
                checks+=1
    for family in FAMILIES:
        w=world(0,family)
        for arm in ARMS:
            r=evaluate(w,arm,40,0)
            assert r['spent']==40
        labels,anchors,edges,h=w
        assert readout(labels,labels,edges)['exact']==1
        assert all(labels[u]*labels[v]==s for u,row in enumerate(edges) for v,s in row)
    return checks


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--roots',type=int,default=32)
    ap.add_argument('--out',type=Path,default=Path('joint_receipt.json'))
    a=ap.parse_args()
    if a.roots<1:
        ap.error('positive root count required')
    checks=test()
    records=[]
    for root in range(300000,300000+a.roots):
        for family in FAMILIES:
            w=world(root,family)
            for b in BUDGETS:
                schedule=None
                for arm in ARMS:
                    res=evaluate(w,arm,b,f'{root}:{family}',schedule if arm in ('joint_renorm','joint_sham') else None)
                    if arm=='joint':
                        schedule=[s['selected'] for s in res['steps']]
                    if arm=='joint_renorm':
                        assert schedule==[s['selected'] for s in res['steps']]
                    if arm=='joint_sham':
                        assert list(map(len,schedule))==[s['q'] for s in res['steps']]
                    records.append({'root':f'{family}:{root}','family':family,'budget':b,'arm':arm,**res})
    summary={}
    for b in BUDGETS:
        summary[str(b)]={}
        for arm in ARMS:
            rs=[r for r in records if r['budget']==b and r['arm']==arm]
            summary[str(b)][arm]={k:mean(r[k] for r in rs) for k in ('exact','bit_accuracy','passes','expert_calls','edge_reads','cpu_seconds')}
    manifest={'experiment':'CED-LOOP-04','unit':'family-specific graph root','n_units':a.roots*len(FAMILIES),
              'n_records':len(records),'budgets':BUDGETS,'base_cost':BASE,'expert_cost':1,
              'primary_contrast':'joint vs width3 at budget 80','scientific_floor':.05,
              'planned_comparisons':18,'sealed_readout':False,'sham_floor':None,'power':None,
              'verdict':'PILOT_ONLY','quota_checks':checks,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    manifest['manifest_sha256']=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps({'manifest':manifest,'summary':summary,'records':records},separators=(',',':'))+'\n')
    print(json.dumps({'manifest':manifest,'summary':summary},indent=2))


if __name__=='__main__':
    main()
