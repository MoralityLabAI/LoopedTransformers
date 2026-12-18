"""Audit RFW-06A full grid, matched outcomes, root-level planning and partial replay."""
import argparse,json,hashlib,statistics
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from gym import FITS,H,LANES,MODES

ARMS=tuple(a for modes in LANES.values() for a in modes)
FIELDS=('flip','base_program','edited_program','op_pair','storage_pair','initial_flip')
COUNTS=('lost','total_lost','other_correct','base_other_correct')

def metric(rs):
    n=len(rs);den=sum(r['den'] for r in rs)
    return dict(n=n,**{k:sum(r[k] for r in rs)/n for k in FIELDS},**{k:sum(r[k] for r in rs)/den for k in COUNTS})

def report(path):
    by=defaultdict(list);counts=defaultdict(int);keys=set();replay={};meta=[];canonical={}
    for fit in FITS:
        p=path/f'dev{fit}';m=json.loads((p/'meta.json').read_text());meta.append(m);assert m['fits']==[fit] and m['steps']==256 and m['batch']==32 and m['roots']==64 and m['n']==16
        assert {c['mode'] for c in m['checkpoints']}==set(MODES) and len({c['dose'] for c in m['checkpoints']})==1 and len({c['params'] for c in m['checkpoints']})==1
        for c in m['checkpoints']:
            assert c['fit']==fit and c['payload']==776 and hashlib.sha256((p/c['path']).read_bytes()).hexdigest()==c['sha256']
        dose=m['checkpoints'][0]['dose']
        for line in (p/'rows.jsonl').open():
            r=json.loads(line);key=tuple(r[k] for k in ('fit','root','case','h','arm'));assert key not in keys and r['fit']==fit and 85000<=r['root']<85064 and 0<=r['case']<16 and r['h'] in H and r['arm'] in ARMS;keys.add(key)
            assert all(r[k] in (0,1) for k in FIELDS) and r['flip']==r['base_program']*r['edited_program']
            assert r['den']>0 and all(0<=r[k]<=r['den'] for k in COUNTS) and abs(r['dose']-dose)<5e-5
            by[fit,r['h'],r['arm']].append(r);counts[r['root'],r['h'],r['arm']]+=r['flip']
            if fit==19:canonical[key]=r
    assert len(keys)==3*64*16*len(H)*len(ARMS) and all(len(v)==1024 for v in by.values())
    # Compare every complete record from interrupted serial evaluation with batched replay.
    p=path/'partial_serial/rows.jsonl'
    if p.exists():
        n=0;mismatches=0;malformed=0;maxdose=0.
        for line in p.open():
            try:r=json.loads(line)
            except json.JSONDecodeError:malformed+=1;continue
            k=tuple(r[k] for k in ('fit','root','case','h','arm'));s=canonical[k];n+=1
            mismatches+=any(r[j]!=s[j] for j in FIELDS+COUNTS+('den',));maxdose=max(maxdose,abs(r['dose']-s['dose']))
        replay=dict(complete_serial_rows=n,malformed_tail=malformed,endpoint_mismatch_rows=mismatches,max_dose_difference=maxdose,
                    reused_fit19_checkpoint_match=all(torch_sha(path/'partial_serial'/f'19_{mode}.pt')==torch_sha(path/'dev19'/f'19_{mode}.pt') for mode in MODES))
    summary={f'{h}/{a}':metric([r for fit in FITS for r in by[fit,h,a]]) for h in H for a in ARMS}
    perfit={str(fit):{f'{h}/{a}':metric(by[fit,h,a]) for h in H for a in ARMS} for fit in FITS}
    shams=('sidecar_wrong','sidecar_random1','sidecar_random2');pilot=[];rc=[];gain=[];gain_best=[]
    for root in range(85000,85064):
        c={a:counts[root,6,a] for a in ARMS};rc.append(dict(root=root,**c));v=[c[a] for a in shams]
        pilot.append(dict(unit_id=str(root),paired_effect=str(Fraction(c['sidecar']-max(v),48)),sham_effects=[str(Fraction(v[i]-v[j],48)) for i,j in ((0,1),(0,2),(1,2))]));gain.append((c['sidecar']-c['projected'])/48);gain_best.append((c['sidecar']-max(c[a] for a in ('projected','orthogonal','posthoc_projection')))/48)
    collat={str(f):{k:perfit[str(f)]['6/sidecar'][k] for k in ('lost','total_lost')} for f in FITS}
    gate=dict(development_only=True,confirmation_authorized=False,sidecar_vs_projected_root_mean=statistics.mean(gain),sidecar_vs_strongest_projection_per_root=statistics.mean(gain_best),gain_target=.05,collateral_ceiling=.02,collateral_by_fit=collat,engineering_pass=statistics.mean(gain)>=.05 and all(v['lost']<=.02 and v['total_lost']<=.02 for v in collat.values()))
    spec=dict(schema_version=1,experiment_id='RFW-06A-sidecar-H6-dev',independent_unit='dictionary root averaged over three fixed fits; 16 cases per fit',alpha='0.05',scientific_min_effect='0.10',target_effect='0.30',measurement_resolution='1/48',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=4,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=pilot)
    result=dict(n_rows=len(keys),roots=64,fit_count=3,summary=summary,per_fit=perfit,gate=gate,serial_replay=replay,meta=meta)
    for name,value in [('summary',result),('root_counts',rc),('development_gate',gate),('pilot',spec)]: (path/(name+'.json')).write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')
    print(f'PASS: {len(keys)} unique rows, exact expected grid, payload/param/dose/endpoint checks; serial replay {replay}');print(json.dumps(gate,indent=2))

def torch_sha(path):
    import torch
    d=torch.load(path,weights_only=True);h=hashlib.sha256()
    for key,value in sorted(d.items()):h.update(key.encode());h.update(value.numpy().tobytes())
    return h.hexdigest()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=Path('.'));report(p.parse_args().run)
