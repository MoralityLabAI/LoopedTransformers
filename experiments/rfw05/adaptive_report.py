"""Audit the separate RFW-05 H3 development lane; optional order-change replay."""
import argparse,json,hashlib
from collections import defaultdict
from pathlib import Path
from adaptive import ARMS


def summarize(path):
    by=defaultdict(list);keys=set();meta=[];replay={}
    for fit in (19,29,39):
        p=path/f'adaptive{fit}';m=json.loads((p/'meta.json').read_text());meta.append(m)
        assert hashlib.sha256((path/f'combined/{fit}_retention.pt').read_bytes()).hexdigest()==m['source_checkpoint_sha256']
        for line in (p/'rows.jsonl').open():
            r=json.loads(line);k=(r['fit'],r['root'],r['case'],r['arm'])
            assert k not in keys and r['fit']==fit and 84000<=r['root']<84064 and 0<=r['case']<16 and r['arm'] in ARMS
            keys.add(k);assert all(r[x] in (0,1) for x in ('localized','flip','initial_flip'))
            assert 0<=r['lost']<=r['den'] and 0<=r['total_lost']<=r['den'];by[r['arm']].append(r)
        old=path/f'adaptive{fit}_superseded/rows.jsonl'
        if old.exists():
            rs=[]
            for line in old.open():
                try:rs.append(json.loads(line))
                except json.JSONDecodeError:break
            ref=[json.loads(line) for line in (p/'rows.jsonl').open()]
            replay[str(fit)]={'superseded_valid_rows':len(rs),'endpoint_mismatches_on_prefix':sum(any(a[k]!=b[k] for k in ('flip','localized','lost','total_lost')) for a,b in zip(rs,ref))}
    assert len(keys)==3*64*16*len(ARMS)
    summary={a:dict(n=len(rr),**{k:sum(r[k] for r in rr)/len(rr) for k in ('localized','flip','initial_flip')},**{k:sum(r[k] for r in rr)/sum(r['den'] for r in rr) for k in ('lost','total_lost','other_correct')}) for a,rr in by.items()}
    s=dict(stage='development_only',confirmation_authorized=False,rows=len(keys),roots=64,meta=meta,summary=summary,superseded_order_audit=replay)
    (path/'combined/adaptive_summary.json').write_text(json.dumps(s,indent=2,sort_keys=True)+'\n');print('PASS: 24576 unique adaptive rows, parent checkpoint hashes, endpoint ranges')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);summarize(p.parse_args().run)
