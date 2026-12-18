"""CED-LOOP-05B: CPU-deadline sensitivity, development only."""
import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path
from statistics import mean

from value import FAMILIES, K, readout, world

ARMS = ('full', 'rank4', 'round4', 'age4', 'lazy_age4')
DEADLINES = (400_000, 800_000)


def run(w, arm, deadline):
    labels, anchors, edges, initial = w
    h = initial[:]
    groups = [[u for u in range(4*j, 4*j+4) if u not in anchors] for j in range(K)]
    cost = [max(1, sum(len(edges[u]) for u in g)) for g in groups]
    last, progress = [-1]*K, [1.]*K
    t = calls = reads = accepted_ns = 0
    start = time.process_time_ns()
    while True:
        uncertainty = [sum(1-abs(h[u]) for u in g) for g in groups]
        raw = [math.exp(x/2) for x in uncertainty]
        p = [x/sum(raw) for x in raw]
        if arm == 'full':
            selected = range(K)
        elif arm == 'rank4':
            selected = sorted(range(K), key=lambda j: (-p[j], j))[:4]
        elif arm == 'round4':
            selected = [(calls+i)%K for i in range(4)]
        elif arm == 'age4':
            selected = sorted(range(K), key=lambda j: (last[j], -uncertainty[j], j))[:4]
        else:
            selected = sorted(range(K), key=lambda j: (-(progress[j]*len(groups[j])/cost[j]+.18*(t-last[j])), j))[:4]
        hh = h[:]
        attempted_reads = 0
        for j in selected:
            alpha = min(1., 4*p[j])
            delta = 0.
            for u in groups[j]:
                v = sum(s*h[n] for n,s in edges[u])/len(edges[u])
                hh[u] = h[u]+alpha*(v-h[u])
                delta += abs(hh[u]-h[u])
                attempted_reads += len(edges[u])
            progress[j] = delta/max(1,len(groups[j]))
            last[j] = t
        elapsed = time.process_time_ns()-start
        if elapsed > deadline:
            break
        h = hh
        accepted_ns = elapsed
        t += 1
        calls += len(selected)
        reads += attempted_reads
    exact, bit = readout(h, labels)
    assert accepted_ns <= deadline < elapsed
    return {'exact':exact,'bit':bit,'passes':t,'calls':calls,'edge_reads':reads,
            'accepted_ns':accepted_ns,'elapsed_ns':elapsed,'overshoot_ns':elapsed-deadline,
            'discarded_calls':len(selected),'discarded_edge_reads':attempted_reads}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--roots',type=int,default=32)
    ap.add_argument('--repeats',type=int,default=3)
    ap.add_argument('--out',type=Path,default=Path('timed_receipt.json'))
    a=ap.parse_args()
    if min(a.roots,a.repeats)<1:
        ap.error('positive counts required')
    rng=random.Random(551)
    for arm in ARMS:
        run(world(0,'ring2'),arm,DEADLINES[0])
    records=[]
    for root in range(500000,500000+a.roots):
        for family in FAMILIES:
            w=world(root,family)
            jobs=[(d,rep,arm) for d in DEADLINES for rep in range(a.repeats) for arm in ARMS]
            rng.shuffle(jobs)
            for d,rep,arm in jobs:
                records.append({'root':f'{family}:{root}','family':family,'deadline_ns':d,'rep':rep,'arm':arm,**run(w,arm,d)})
    summary={str(d):{arm:{k:mean(x[k] for x in records if x['deadline_ns']==d and x['arm']==arm)
                           for k in ('exact','bit','passes','calls','edge_reads','accepted_ns','elapsed_ns','overshoot_ns')}
                     for arm in ARMS} for d in DEADLINES}
    manifest={'experiment':'CED-LOOP-05B','unit':'family-specific graph root; timing repeats clustered',
              'n_units':a.roots*len(FAMILIES),'n_records':len(records),'repeats':a.repeats,'root_start':500000,
              'deadline_ns':DEADLINES,'primary_contrast':'round4 vs full at 800us','scientific_floor':.05,
              'planned_comparisons':8,'sealed_readout':False,'power':None,'matched_sham_floor':None,
              'verdict':'PILOT_ONLY','source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'generator_sha256':hashlib.sha256(Path(__file__).with_name('value.py').read_bytes()).hexdigest()}
    manifest['manifest_sha256']=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps({'manifest':manifest,'summary':summary,'records':records},separators=(',',':'))+'\n')
    print(json.dumps({'manifest':manifest,'summary':summary},indent=2))


if __name__=='__main__':
    main()
