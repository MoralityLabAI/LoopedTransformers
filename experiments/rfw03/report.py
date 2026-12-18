"""Audit raw paired outcomes and build development-only EvalMath planning input."""
import argparse
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path
import statistics

ARMS=['matrix','read','gradient','oracle','wrong','random1','random2','identity','natural']
FITS=[19,29,39]
STAGES=['immediate','suffix']
SHAMS=['wrong','random1','random2']


def score(path):
    rows=[json.loads(s) for s in (path/'rows.jsonl').open()]
    meta=json.loads((path/'meta.json').read_text())
    doses={x['fit']:x['dose'] for x in meta['fits']}
    by=defaultdict(list); keys=set()
    for r in rows:
        key=tuple(r[k] for k in ['fit','root','case','arm','stage'])
        assert key not in keys;keys.add(key)
        assert r['fit'] in FITS and 81000<=r['root']<81064 and 0<=r['case']<16 and r['arm'] in ARMS and r['stage'] in STAGES
        assert r['flip'] in (0,1) and r['joint']==int(r['flip'] and r['lost']==0) and 0<=r['lost']<=r['den'] and r['den']>0
        assert r['flip']<=r['base_correct']
        if r['arm'] not in ['identity','natural']:
            assert abs(r['dose']-doses[r['fit']])<2e-5 and r['protected']<2e-5
        if r['arm']=='identity':assert r['dose']==r['flip']==r['lost']==0
        by[r['root'],r['arm'],r['stage']].append(r)
    assert len(keys)==3*64*16*9*2 and all(len(v)==48 for v in by.values())
    def metric(rr):
        return dict(n=len(rr),flip=sum(r['flip'] for r in rr)/len(rr),collateral=sum(r['lost'] for r in rr)/sum(r['den'] for r in rr),joint=sum(r['joint'] for r in rr)/len(rr))
    summary={stage:{arm:metric([r for r in rows if r['stage']==stage and r['arm']==arm]) for arm in ARMS} for stage in STAGES}
    fit_summary={str(f):{stage:{arm:metric([r for r in rows if r['fit']==f and r['stage']==stage and r['arm']==arm]) for arm in ARMS} for stage in STAGES} for f in FITS}
    counts=[];pilot=[]
    for root in range(81000,81064):
        c={a:sum(r['flip'] for r in by[root,a,'suffix']) for a in ARMS}
        counts.append(dict(root=root,**c))
        v=[c[a] for a in SHAMS]
        pilot.append(dict(unit_id=str(root),paired_effect=str(Fraction(c['matrix']-max(v),48)),sham_effects=[str(Fraction(v[i]-v[j],48)) for i,j in [(0,1),(0,2),(1,2)]]))
    effects={a:[(c[a]-max(c[s] for s in SHAMS))/48 for c in counts] for a in ['matrix','read','gradient','oracle']}
    res=dict(n_rows=len(rows),n_roots=64,fit_count=3,summary=summary,fit_summary=fit_summary,root_effects={a:dict(mean=statistics.mean(v),sd=statistics.stdev(v),positive=sum(x>0 for x in v)) for a,v in effects.items()},max_matched_dose_error=max(abs(r['dose']-doses[r['fit']]) for r in rows if r['arm'] not in ['identity','natural']),max_protected_response=max(r['protected'] for r in rows if r['arm'] not in ['identity','natural']))
    spec=dict(schema_version=1,experiment_id='RFW-03-matrix-suffix-dev',independent_unit='dictionary root averaged over 3 fixed fits, 16 paired episodes per fit',alpha='0.05',scientific_min_effect='0.10',target_effect='0.30',measurement_resolution='1/48',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=3,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=pilot)
    for name,x in [('summary',res),('pilot',spec),('root_counts',counts)]:
        (path/(name+'.json')).write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
    print('PASS: complete paired grid, unique cases, dose, protected response, identity, endpoint audit')
    print(json.dumps(res['root_effects'],indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=Path('run'));score(p.parse_args().run)
