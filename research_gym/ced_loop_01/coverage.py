"""CED-LOOP-04B: coverage controls with replayed adaptive width schedules."""
import hashlib
import json
import random
import time
from pathlib import Path
from statistics import mean

from joint import BASE, K, readout, route, world

ARMS = ('rank', 'random', 'round_robin', 'oldest', 'age_uncertainty')


def evaluate(w, schedule, arm, seed):
    labels, anchors, edges, h = w
    h = h[:]
    rng = random.Random(seed)
    last = [-1]*K
    visits = [0]*K
    cursor = 0
    rows = []
    spent = edge_reads = 0
    start = time.process_time()
    for t, q in enumerate(schedule):
        p, ranked, scores = route(h, anchors)
        age = [t-x for x in last]
        if arm == 'rank':
            selected = ranked[:q]
        elif arm == 'random':
            selected = rng.sample(range(K),q)
        elif arm == 'round_robin':
            selected = [(cursor+i)%K for i in range(q)]
            cursor = (cursor+q)%K
        elif arm == 'oldest':
            selected = sorted(range(K),key=lambda j:(-age[j],-scores[j],j))[:q]
        else:
            selected = sorted(range(K),key=lambda j:(-(scores[j]+age[j]),j))[:q]
        hh = h[:]
        for j in selected:
            last[j] = t
            visits[j] += 1
            alpha = min(1.,4*p[j])
            for u in range(4*j,4*j+4):
                if u not in anchors:
                    v = sum(sign*h[n] for n,sign in edges[u])/len(edges[u])
                    hh[u] = (1-alpha)*h[u]+alpha*v
                    edge_reads += len(edges[u])
        h = hh
        spent += BASE+q
        rows.append({'spent':spent,'selected':selected,'visits':visits[:],'max_age':max(t-x for x in last),
                     **readout(h,labels,edges)})
    assert sum(visits)==sum(schedule)
    return {'steps':rows,'visits':visits,'never_visited':sum(v==0 for v in visits),
            'min_visits':min(visits),'max_visits':max(visits),'peak_age':max(s['max_age'] for s in rows),
            'edge_reads':edge_reads,'cpu_seconds':time.process_time()-start,**rows[-1]}


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pilot',type=Path,required=True)
    ap.add_argument('--out',type=Path,default=Path('coverage_receipt.json'))
    a=ap.parse_args()
    payload=json.loads(a.pilot.read_text())
    source=[x for x in payload['records'] if x['arm']=='joint']
    records=[]
    for r in source:
        family,root=r['root'].split(':')
        schedule=[s['q'] for s in r['steps']]
        w=world(int(root),family)
        for arm in ARMS:
            res=evaluate(w,schedule,arm,f'{root}:{family}')
            assert res['spent']==r['budget']
            if arm=='rank':
                assert res['exact']==r['exact'] and res['bit_accuracy']==r['bit_accuracy']
                assert [s['selected'] for s in res['steps']]==[s['selected'] for s in r['steps']]
            if arm=='round_robin':
                assert max(res['visits'])-min(res['visits'])<=1
            records.append({'root':r['root'],'family':family,'budget':r['budget'],'arm':arm,**res})
    summary={}
    for b in sorted({r['budget'] for r in records}):
        summary[str(b)]={}
        for arm in ARMS:
            rs=[r for r in records if r['budget']==b and r['arm']==arm]
            summary[str(b)][arm]={k:mean(r[k] for r in rs) for k in ('exact','bit_accuracy','never_visited','min_visits','max_visits','peak_age','edge_reads','cpu_seconds')}
    manifest={'experiment':'CED-LOOP-04B','unit':'reused development graph root','n_units':len({r['root'] for r in records}),
              'n_records':len(records),'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'pilot_sha256':hashlib.sha256(a.pilot.read_bytes()).hexdigest(),'width_schedule':'replay native joint per root',
              'primary_contrast':'age_uncertainty vs rank at budget 80','scientific_floor':.05,'planned_comparisons':12,
              'sealed_readout':False,'sham_floor':None,'power':None,'verdict':'POST_HOC_DEVELOPMENT_ONLY'}
    manifest['manifest_sha256']=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    a.out.write_text(json.dumps({'manifest':manifest,'summary':summary,'records':records},separators=(',',':'))+'\n')
    print(json.dumps({'manifest':manifest,'summary':summary},indent=2))


if __name__=='__main__':
    main()
