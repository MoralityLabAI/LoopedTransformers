"""Validate the complete RFW-05 grid; emit development-only root counts and planning input."""
import argparse
from collections import defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from statistics import mean,stdev
from gym import ARMS,H,FITS


def summarize(out):
    meta=json.loads((out/'meta.json').read_text());fits=meta['fits'];n=meta['n'];roots=range(83000,83000+meta['roots'])
    writers=('control','retention','delta');complete={(x['fit'],x['writer']):x for x in meta['completed']}
    assert set(complete)=={(f,w) for f in fits for w in writers}
    for (f,w),x in complete.items():assert hashlib.sha256((out/f'{f}_{w}.pt').read_bytes()).hexdigest()==x['sha256']
    assert all(len({complete[f,w]['dose'] for w in writers})==1 for f in fits)
    keys=set();by=defaultdict(list);root_counts=defaultdict(int);drift=0.;nr=0
    for line in (out/'rows.jsonl').open():
        r=json.loads(line);f,w,root,case,h,arm=(r[k] for k in ('fit','writer','root','case','h','arm'));key=(f,w,root,case,h,arm)
        assert key not in keys and f in fits and w in writers and root in roots and 0<=case<n and h in H and arm in (('plain',) if w=='delta' else ARMS)
        keys.add(key);nr+=1
        assert r['flip']==r['base_correct']*r['desired_hit'] and r['persistent_initial']==r['initial_flip']*r['desired_hit'] and r['joint']==int(r['flip'] and r['lost']==0)
        assert r['den']>0 and all(0<=r[k]<=r['den'] for k in ('lost','total_lost','policy_lost','other_correct','base_other_correct'))
        assert r['edit_dose']==complete[f,w]['dose']
        if arm in ('hard_ridge','hard_post','polar_projected'):drift=max(drift,r['read_drift'])
        by[f,w,h,arm].append(r);root_counts[root,w,h,arm]+=r['flip']
    expected=len(fits)*len(roots)*n*len(H)*(2*len(ARMS)+1);assert nr==expected
    assert drift<5e-4
    def metric(rs):
        den=sum(r['den'] for r in rs);num=len(rs)
        return {**{k:sum(r[k] for r in rs)/num for k in ('flip','initial_flip','persistent_initial','joint','base_correct','desired_hit')},**{k:sum(r[k] for r in rs)/den for k in ('lost','total_lost','policy_lost','other_correct','base_other_correct')},'n':num,'max_drift':max(r['read_drift'] for r in rs)}
    per_fit=[dict(fit=f,writer=w,h=h,arm=a,**metric(rs)) for (f,w,h,a),rs in sorted(by.items())]
    agg={}
    for w in writers:
        for h in H:
            for a in (('plain',) if w=='delta' else ARMS):agg[f'{w}/{h}/{a}']=metric([r for f in fits for r in by[f,w,h,a]])
    auth=defaultdict(list);ak=set()
    for line in (out/'authorization.jsonl').open():
        r=json.loads(line);f,w,root,case,h=(r[k] for k in ('fit','writer','root','case','h'));key=(f,w,root,case,h)
        assert key not in ak and f in fits and w in ('control','retention') and root in roots and 0<=case<n and h in (13,24)
        ak.add(key);assert max(r[k] for k in ('locked_drift','released_drift','locked_after_drift'))<5e-4;auth[w,h].append(r)
    assert len(ak)==len(fits)*2*len(roots)*n*2
    auth_summary={f'{w}/{h}':{k:mean(r[k] for r in rs) for k in ('released_new','locked_new')}|{k:max(r[k] for r in rs) for k in ('locked_drift','released_drift','locked_after_drift')} for (w,h),rs in auth.items()}
    cap=json.loads((out/'capacity.json').read_text());assert len(cap)==448
    capacity=[dict(rank=k,**{key:mean(r[key] for r in cap if r['rank']==k) for key in ('least_residual','ridge_residual','polar_residual','budget_ratio')}) for k in (0,1,3,6,9,11,12)]
    den=len(fits)*n;primary=[];plain_effect=[];counts=[];sham=('wrong','random1','random2')
    for root in roots:
        c={a:root_counts[root,'retention',3,a] for a in ARMS};v=[c[a] for a in sham]
        counts.append(dict(root=root,**c));primary.append(dict(unit_id=str(root),paired_effect=str(Fraction(c['hard_ridge']-max(v),den)),sham_effects=[str(Fraction(v[i]-v[j],den)) for i,j in ((0,1),(0,2),(1,2))]));plain_effect.append((c['hard_ridge']-c['dose_plain'])/den)
    collat={str(f):{k:next(r[k] for r in per_fit if r['fit']==f and r['writer']=='retention' and r['h']==3 and r['arm']=='hard_ridge') for k in ('lost','total_lost','policy_lost')} for f in fits}
    gate=dict(development_only=True,confirmation_authorized=False,primary='retention H3 hard_ridge vs strongest matched rank-one sham',norm_matched_plain_gain=mean(plain_effect),gain_target=.05,collateral_by_fit=collat,collateral_ceiling=.02,engineering_pass=mean(plain_effect)>=.05 and all(x['lost']<=.02 and x['total_lost']<=.02 for x in collat.values()))
    full=(fits==list(FITS) and meta['roots']==64 and n==16 and meta['steps']==192)
    spec=dict(schema_version=1,experiment_id='RFW-05-protected-recurrence-dev',independent_unit=f'dictionary root averaged over {len(fits)} fixed fits, {n} paired episodes per fit',alpha='0.05',scientific_min_effect='0.10',target_effect='0.30',measurement_resolution=str(Fraction(1,den)),sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=4,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=primary)
    summary=dict(n_rows=nr,n_authorization=len(ak),full_protocol=full,n_roots=len(roots),fit_count=len(fits),max_hard_drift=drift,aggregate=agg,per_fit=per_fit,authorization=auth_summary,capacity=capacity,gate=gate)
    for name,value in [('summary',summary),('root_counts',counts),('development_gate',gate),('pilot',spec)]: (out/(name+'.json')).write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')
    print(f'PASS: {nr} unique rows, {len(ak)} release rows, checkpoint/dose/endpoint/drift audit; full={full}',flush=True)
    print(json.dumps(gate,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);summarize(p.parse_args().run)
