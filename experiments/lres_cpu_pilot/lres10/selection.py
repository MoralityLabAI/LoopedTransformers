"""Select using completed calibration receipts only; freeze an explicit fresh test plan."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path

SCHEMA='lres11-matched-v1'
DOSES=(.1,.25,.5)
CAL_ARMS=(('plain',0.),('bank_scale',.25),*((mode,d) for mode in ('post_scale','history_rotate','sham_rotate') for d in DOSES))
CAL_SEED=391001
TEST_SEED=392001

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):
    with p.open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')

def load_campaign(directory,stage):
    mp=directory/'manifest.json';rp=directory/'records.jsonl';cp=directory/'complete.json'
    m=json.loads(mp.read_text());c=json.loads(cp.read_text());rows=[json.loads(x) for x in rp.read_text().splitlines() if x.strip()]
    if (m.get('protocol',{}).get('schema')!=SCHEMA or m['protocol'].get('stage')!=stage or m.get('depths')!=[4] or m.get('mode')!='behavior' or m.get('cache') is not False):raise ValueError('incompatible campaign')
    if c.get('n')!=len(rows) or c.get('records_sha256')!=digest(rp):raise ValueError('incomplete or changed records')
    root_ids=[r['root_id'] for r in m['roots']]
    if not 2<=len(root_ids)<=8 or len(set(root_ids))!=len(root_ids):raise ValueError('invalid root set')
    seed=CAL_SEED if stage=='calibration' else TEST_SEED
    if set(root_ids)!={f'pointer-{seed+i}' for i in range(len(root_ids))}:raise ValueError('incorrect root partition')
    arms=[tuple(x) for x in m['arms']];expected={(root,*arm) for root in root_ids for arm in arms}
    indexed={}
    for r in rows:
        key=(r['root'],r['arm'],r['beta'])
        if key in indexed or r['depth']!=4 or any(type(r.get(k)) is not bool for k in ('correct','completed','repetition')):raise ValueError('invalid or duplicate record')
        if r['correct'] and (not r['completed'] or r['repetition']):raise ValueError('inconsistent grade')
        indexed[key]=r
    if set(indexed)!=expected or len(arms)!=len(set(arms)):raise ValueError('campaign cell mismatch')
    parity=json.loads((directory/'parity.json').read_text())
    if len(parity)!=2 or set(p['root'] for p in parity)!=set(root_ids[:2]) or any(p['same_top1'] is not True or not 0<=p['max_logit_delta']<=.05 or not 0<=p['relative_writer_delta']<=.005 for p in parity):raise ValueError('parity missing or failed')
    return m,root_ids,indexed,dict(manifest_sha256=digest(mp),records_sha256=digest(rp),parity_sha256=digest(directory/'parity.json'))

def compare(roots,rows,arm):
    base=[rows[r,'plain',0.] for r in roots];trial=[rows[(r,*arm)] for r in roots]
    rescues=sum(not b['correct'] and t['correct'] for b,t in zip(base,trial));losses=sum(b['correct'] and not t['correct'] for b,t in zip(base,trial))
    return dict(correct=sum(t['correct'] for t in trial),rescues=rescues,losses=losses,net=rescues-losses,completed=sum(t['completed'] for t in trial),repetitions=sum(t['repetition'] for t in trial))

def select(directory):
    m,roots,rows,hashes=load_campaign(directory,'calibration')
    if tuple(map(tuple,m['arms']))!=CAL_ARMS:raise ValueError('calibration arm grid mismatch')
    metrics={arm:compare(roots,rows,arm) for arm in CAL_ARMS}
    base=metrics['plain',0.];eligible=[]
    for arm,metric in metrics.items():
        mode,dose=arm
        if mode not in ('post_scale','history_rotate'):continue
        if metric['rescues']>=1 and not metric['losses'] and metric['completed']>=base['completed'] and metric['repetitions']<=base['repetitions'] and metric['net']>metrics['sham_rotate',dose]['net']:eligible.append(arm)
    chosen=max(eligible,key=lambda a:(metrics[a]['net'],metrics[a]['completed'],-metrics[a]['repetitions'],-a[1],a[0]=='post_scale')) if eligible else ('plain',0.)
    return dict(schema=SCHEMA,stage='selection',checkpoint=m['checkpoint'],weight_sha256=m['weight_sha256'],upstream=m['upstream'],transformers=m['transformers'],device=m['device'],max_new_tokens=m['max_new_tokens'],calibration_roots=roots,test_seed=TEST_SEED,source_hashes=hashes,selected=list(chosen),metrics=[dict(arm=list(a),**v) for a,v in metrics.items()],decision='fresh-test' if eligible else 'stop-noop')

def test_arms(selection):
    mode,dose=selection['selected']
    if selection.get('schema')!=SCHEMA or selection.get('stage')!='selection' or selection.get('decision')!='fresh-test' or mode not in ('post_scale','history_rotate') or dose not in DOSES:raise ValueError('no valid intervention selected')
    return (('plain',0.),(mode,dose),('history_rotate' if mode=='post_scale' else 'post_scale',dose),('sham_rotate',dose),('bank_scale',dose))

def summarize(directory,selection_path):
    s=json.loads(selection_path.read_text());m,roots,rows,hashes=load_campaign(directory,'test')
    if m['protocol'].get('selection_sha256')!=digest(selection_path) or tuple(map(tuple,m['arms']))!=test_arms(s):raise ValueError('test plan mismatch')
    for key in ('checkpoint','weight_sha256','upstream','transformers','device','max_new_tokens'):
        if s.get(key)!=m.get(key):raise ValueError('selection/test configuration mismatch: '+key)
    if set(roots)&set(s['calibration_roots']):raise ValueError('root overlap')
    metrics=[dict(arm=list(a),**compare(roots,rows,a)) for a in test_arms(s)]
    return dict(schema=SCHEMA,stage='test-summary',selection_sha256=digest(selection_path),source_hashes=hashes,roots=roots,metrics=metrics)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('select','summarize'));p.add_argument('--receipts',type=Path,required=True);p.add_argument('--selection',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    result=select(a.receipts) if a.stage=='select' else summarize(a.receipts,a.selection)
    dump(a.out,result);print(json.dumps(result,indent=2))
