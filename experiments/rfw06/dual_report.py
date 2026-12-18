"""Audit the RFW-06B secondary fresh-development grid."""
import argparse,json,statistics
from pathlib import Path
from collections import defaultdict
from fractions import Fraction
from gym import FITS,H,sha
from dual import ARMS
from report import metric,FIELDS,COUNTS


def run(path):
    keys=set();by=defaultdict(list);counts=defaultdict(int);meta=[]
    for f in FITS:
        p=path/f'dual{f}';m=json.loads((p/'meta.json').read_text());meta.append(m);assert m['fit']==f and m['payload']==776 and sha(p/m['checkpoint'])==m['sha256']
        assert all(sha(path/f'dev{f}'/f'{f}_{old}.pt')==m['source_checkpoints'][mode] for mode,old in [('ridge','ridge'),('one_slot','sidecar')])
        for line in (p/'rows.jsonl').open():
            r=json.loads(line);k=tuple(r[x] for x in ('fit','root','case','h','arm'));assert k not in keys and r['fit']==f and 86000<=r['root']<86064 and 0<=r['case']<16 and r['arm'] in ARMS and r['h'] in H;keys.add(k)
            assert r['flip']==r['base_program']*r['edited_program'] and all(r[x] in (0,1) for x in FIELDS)
            assert r['den']>0 and all(0<=r[x]<=r['den'] for x in COUNTS) and abs(r['dose']-m['dose'])<5e-5
            if r['arm'].startswith('two_'):assert r['lost']==0 and r['base_other_correct']==r['other_correct']
            by[f,r['h'],r['arm']].append(r);counts[r['root'],r['h'],r['arm']]+=r['flip']
    assert len(keys)==3*64*16*len(H)*len(ARMS) and all(len(v)==1024 for v in by.values())
    summary={f'{h}/{a}':metric([r for f in FITS for r in by[f,h,a]]) for h in H for a in ARMS}
    perfit={str(f):{f'{h}/{a}':metric(by[f,h,a]) for h in H for a in ARMS} for f in FITS}
    roots=[];pilot=[];gains=[]
    for root in range(86000,86064):
        c={a:counts[root,6,a] for a in ARMS};roots.append(dict(root=root,**c));v=[c[a] for a in ('two_wrong','two_random1','two_random2')]
        pilot.append(dict(unit_id=str(root),paired_effect=str(Fraction(c['two_slot']-max(v),48)),sham_effects=[str(Fraction(v[i]-v[j],48)) for i,j in ((0,1),(0,2),(1,2))]));gains.append((c['two_slot']-c['one_slot'])/48)
    collat={str(f):{k:perfit[str(f)]['6/two_slot'][k] for k in ('lost','total_lost','other_correct')} for f in FITS}
    res=dict(n_rows=len(keys),n_roots=64,fit_count=3,meta=meta,summary=summary,per_fit=perfit,collateral_by_fit=collat,two_vs_one_root_mean=statistics.mean(gains),engineering_pass=False,confirmation_authorized=False,stage='secondary_development_only')
    spec=dict(schema_version=1,experiment_id='RFW-06B-dual-H6-dev',independent_unit='dictionary root averaged over three fixed fits; 16 cases per fit',alpha='0.05',scientific_min_effect='0.10',target_effect='0.30',measurement_resolution='1/48',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=4,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=pilot)
    for name,x in [('dual_summary',res),('dual_root_counts',roots),('dual_pilot',spec)]: (path/(name+'.json')).write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
    print('PASS:',len(keys),'unique paired rows; matched dose, checkpoint, endpoint and zero edit collateral audit');print(json.dumps(dict(two_vs_one=res['two_vs_one_root_mean'],collateral_by_fit=collat),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=Path('.'));run(p.parse_args().run)
