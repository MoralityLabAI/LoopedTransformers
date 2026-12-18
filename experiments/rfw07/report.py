"""Audit raw RFW-07 A/B grids, checkpoint provenance and development-only gate."""
import argparse,json,hashlib,statistics
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from gym import ARMS,H,FITS,PAYLOAD,sha
from tainted import H as BH, ARMS as BA, POLICIES


def metric(rs,bins,counts):
    n=len(rs);den=sum(r['den'] for r in rs)
    return dict(n=n,**{k:sum(r[k] for r in rs)/n for k in bins},**{k:sum(r[k] for r in rs)/den for k in counts})


def group(path,fields,keys,bin_fields,count_fields,endpoint,validate):
    by=defaultdict(list);seen=set();lookup={}
    for f in path:
        for s in f.open():
            r=json.loads(s);k=tuple(r[a] for a in keys)
            assert k not in seen;seen.add(k);validate(r)
            assert all(r[x] in (0,1) for x in bin_fields) and r[endpoint] in (0,1)
            assert r['den']>0 and all(0<=r[x]<=r['den'] for x in count_fields)
            by[tuple(r[a] for a in fields)].append(r);lookup[k]=r
    return by,lookup


def main(path,parent):
    m=json.loads((path/'run/meta.json').read_text());assert m['roots']==64 and m['n']==16 and m['fits']==list(FITS) and m['payload']==PAYLOAD
    assert m['tag_audit']['states_and_events']==184320
    for c in m['checkpoints']:
        f=c['fit'];ck=parent/f'dev{f}'/f'{f}_ridge.pt';assert sha(ck)==c['sha256'];assert c['code_audit']==dict(transitions=64,total=64,code_decode=8) and c['params']==6689
    af=('fit','h','arm');ak=('fit','root','case','h','arm');ab=('flip','base_program','edited_program','base_capture','edited_capture','changed_code','base_route','edited_route');ac=('lost','total_lost','other_correct','ref_other_correct')
    def av(r):
        assert r['fit'] in FITS and 87000<=r['root']<87064 and 0<=r['case']<16 and r['h'] in H and r['arm'] in ARMS
        assert r['flip']==r['base_program']*r['edited_program']
        if r['arm'].startswith('shadow'):assert r['lost']==r['total_lost']==0 and r['other_correct']==r['ref_other_correct']
    a,al=group([path/'run/rows.jsonl'],af,ak,ab,ac,'flip',av);assert len(al)==3*64*16*5*8 and len(a)==3*5*8 and all(len(rs)==1024 for rs in a.values())
    for f in FITS:
        for root in range(87000,87064):
            for j in range(16):
                for h in H:
                    v=al[f,root,j,h,'shadow_u8']['changed_code']
                    assert all(al[f,root,j,h,s]['changed_code']==v for s in ('shadow_wrong','shadow_random1','shadow_random2'))
    aagg={f'{h}/{arm}':metric([r for f in FITS for r in a[f,h,arm]],ab,ac) for h in H for arm in ARMS}
    aper={str(f):{f'{h}/{arm}':metric(a[f,h,arm],ab,ac) for h in H for arm in ARMS} for f in FITS}
    counts=[];pilot=[];gains=[];shams=('shadow_wrong','shadow_random1','shadow_random2')
    for root in range(87000,87064):
        c={arm:sum(al[f,root,j,6,arm]['flip'] for f in FITS for j in range(16)) for arm in ARMS};counts.append(dict(root=root,**c));v=[c[s] for s in shams]
        pilot.append(dict(unit_id=str(root),paired_effect=str(Fraction(c['shadow_u8']-max(v),48)),sham_effects=[str(Fraction(v[i]-v[j],48)) for i,j in ((0,1),(0,2),(1,2))]));gains.append((c['shadow_u8']-c['plain'])/48)
    collat={str(f):{k:aper[str(f)]['6/shadow_u8'][k] for k in ('lost','total_lost')} for f in FITS}
    gate=dict(development_only=True,confirmation_authorized=False,root_macro_gain_vs_plain=statistics.mean(gains),gain_target=.05,collateral_by_fit=collat,collateral_ceiling=.02,engineering_pass=statistics.mean(gains)>=.05 and all(max(v.values())<=.02 for v in collat.values()),scope='Known program-owned address mask, counterfactual shadow and finite 8-class codec; no population confirmation')
    spec=dict(schema_version=1,experiment_id='RFW-07A-shadow-codebook-H6-dev',independent_unit='dictionary root averaged over 3 fixed reused fits, 16 episodes per fit',alpha='0.05',scientific_min_effect='0.10',target_effect='0.30',measurement_resolution='1/48',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=4,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=pilot)
    bf=('fit','policy','h','arm');bk=('fit','root','case','policy','h','arm');bb=('paired','base_value','edited_value','base_route','edited_route','route_diverged','value_diverged');bc=('lost','total_lost','other_correct')
    bm=[json.loads((path/f'tainted{f}/meta.json').read_text()) for f in FITS]
    for f,meta in zip(FITS,bm):assert meta['fits']==[f] and meta['roots']==[88000,88063] and meta['cases']==16 and meta['checkpoints'][0]['sha256']==next(x['sha256'] for x in m['checkpoints'] if x['fit']==f) and meta['payload']=={'plain':770,'shadow_u8':773}
    def bv(r):
        assert r['fit'] in FITS and 88000<=r['root']<88064 and 0<=r['case']<16 and r['h'] in BH and r['arm'] in BA and r['policy'] in POLICIES
        assert r['paired']==r['base_value']*r['edited_value']*r['base_route']*r['edited_route']
        if r['arm'].startswith('shadow'):assert r['lost']==r['total_lost']==0
    b,bl=group([path/f'tainted{f}/rows.jsonl' for f in FITS],bf,bk,bb,bc,'paired',bv);assert len(bl)==3*64*16*2*5*3 and len(b)==3*2*5*3 and all(len(rs)==1024 for rs in b.values())
    for r in bl.values():
        if r['arm']=='shadow_u8':
            assert r['paired']==1
            if r['policy']=='authorized' and r['h']>=13:assert r['route_diverged']==r['value_diverged']==0
            else:assert r['value_diverged']==1
    bagg={f'{p}/{h}/{arm}':metric([r for f in FITS for r in b[f,p,h,arm]],bb,bc) for p in POLICIES for h in BH for arm in BA}
    partial=dict(complete_rows=0,malformed=0,mismatched_rows=0)
    old=path/'tainted_partial/rows.jsonl'
    if old.exists():
        for s in old.open():
            try:r=json.loads(s)
            except json.JSONDecodeError:partial['malformed']+=1;continue
            k=tuple(r[x] for x in bk);partial['complete_rows']+=1;partial['mismatched_rows']+=int(r!=bl[k])
        assert partial['mismatched_rows']==0
    summary=dict(stage='development_only',confirmation_authorized=False,n_a=len(al),n_b=len(bl),n_total=len(al)+len(bl),A=aagg,A_per_fit=aper,B=bagg,gate=gate,A_meta=m,B_meta=bm,stale_lookups=sum(x['stale_lookup_checks'] for x in bm),superseded_partial=partial)
    for name,x in [('summary',summary),('root_counts',counts),('development_gate',gate),('pilot',spec)]: (path/(name+'.json')).write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
    print('PASS:',len(al),'A rows,',len(bl),'B rows, complete grids, checkpoint hashes, matched code changes, endpoint and zero collateral checks, release convergence; partial replay',partial)
    print(json.dumps(gate,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=Path('.'));p.add_argument('--parent',type=Path,required=True);a=p.parse_args();main(a.run,a.parent)
