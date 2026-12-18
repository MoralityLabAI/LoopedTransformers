"""Validate complete RFW-04 dev/smoke grid; emit root-level planning input, never confirmation."""
import argparse,json,hashlib,statistics
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from gym import ARMS,HORIZONS,FITS


def analyze(path):
    meta=json.loads((path/'meta.json').read_text()); smoke=meta['stage']=='smoke'
    fits=list(FITS[:1] if smoke else FITS); roots=2 if smoke else 64; n=4 if smoke else 16
    assert meta['fits']==fits and meta['roots']==roots and meta['n']==n
    complete={(x['fit'],x['writer']):x for x in meta['completed']}; assert len(complete)==2*len(fits)
    for x in complete.values(): assert hashlib.sha256((path/x['checkpoint']).read_bytes()).hexdigest()==x['sha256']
    assert all(complete[f,'control']['dose']==complete[f,'retention']['dose'] for f in fits)
    rows=[];keys=set();by=defaultdict(list); groups=defaultdict(list)
    for line in (path/'rows.jsonl').open():
        r=json.loads(line);f,w,root,c,h,a,s=(r[k] for k in ('fit','writer','root','case','horizon','arm','stage'))
        key=(f,w,root,c,h,a,s);assert key not in keys;keys.add(key)
        assert (f,w) in complete and 82000<=root<82000+roots and 0<=c<n and h in HORIZONS and a in ARMS and s in ('immediate','suffix')
        assert r['flip']==r['base_correct']*r['desired_hit'] and r['joint']==int(r['flip'] and r['lost']==0) and 0<=r['lost']<=r['den'] and r['den']>0
        if a not in ('natural','identity'): assert abs(r['dose']-complete[f,w]['dose'])<5e-5 and r['protected']<5e-5
        if a=='identity':assert r['dose']==r['flip']==r['lost']==0
        rows.append(r);by[w,root,h,a,s].append(r);groups[f,w,h,a,s].append(r)
    assert len(keys)==len(fits)*2*roots*n*len(HORIZONS)*len(ARMS)*2
    def metrics(rr):return dict(n=len(rr),flip=sum(x['flip'] for x in rr)/len(rr),base_correct=sum(x['base_correct'] for x in rr)/len(rr),desired_hit=sum(x['desired_hit'] for x in rr)/len(rr),joint=sum(x['joint'] for x in rr)/len(rr),collateral=sum(x['lost'] for x in rr)/sum(x['den'] for x in rr))
    table=[dict(fit=f,writer=w,horizon=h,arm=a,stage=s,**metrics(rr)) for (f,w,h,a,s),rr in sorted(groups.items())]
    (path/'summary.json').write_text(json.dumps(dict(stage=meta['stage'],n_rows=len(rows),n_roots=roots,fit_count=len(fits),confirmation_authorized=False,table=table),indent=2)+'\n')
    print(f'PASS: {len(rows)} unique rows, complete paired grid, checkpoint hashes, endpoint and matched dose/protection')
    if smoke:return
    # One scientific primary: retention writer, ordinary suffix-trained editor, horizon 3.
    # Strong baseline comparison and shams evaluated in same root family; all other rows secondary.
    def counts(root,a):return sum(x['flip'] for x in by['retention',root,3,a,'suffix'])
    ncase=n*len(fits);pilot=[]; contrasts=[]
    for root in range(82000,82000+roots):
        c=counts(root,'editor');v=[counts(root,a) for a in ('editor_wrong','random1','random2')]
        pilot.append(dict(unit_id=str(root),paired_effect=str(Fraction(c-max(v),ncase)),sham_effects=[str(Fraction(v[i]-v[j],ncase)) for i,j in ((0,1),(0,2),(1,2))]))
        contrasts.append((c-counts(root,'margin'))/ncase)
    spec=dict(schema_version=1,experiment_id='RFW-04-retention-editor-dev',independent_unit='dictionary root, averaged over three fixed fits; 16 episodes per fit',alpha='0.05',scientific_min_effect='0.10',target_effect='0.30',measurement_resolution='1/48',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=4,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=pilot)
    (path/'pilot.json').write_text(json.dumps(spec,indent=2)+'\n')
    collateral={str(f):metrics(groups[f,'retention',3,'editor','suffix'])['collateral'] for f in fits}
    verdict=dict(development_only=True,confirmation_authorized=False,editor_vs_margin_root_mean=statistics.mean(contrasts),editor_vs_margin_target=0.05,collateral_by_fit=collateral,collateral_ceiling=0.02,engineering_pass=statistics.mean(contrasts)>=0.05 and all(x<=0.02 for x in collateral.values()))
    (path/'development_gate.json').write_text(json.dumps(verdict,indent=2)+'\n');print(verdict)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);analyze(p.parse_args().run)
