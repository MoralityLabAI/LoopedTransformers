"""Check archive integrity and independently reconstruct registered scores."""
import json,hashlib,base64,gzip,itertools
from pathlib import Path
from fractions import Fraction
p=Path(__file__).resolve().parent
raw=gzip.decompress(base64.b64decode((p/'receipt.json.gz.b64').read_bytes()))
assert hashlib.sha256(raw).hexdigest()=='987c92afb2e7b1cf0b08cd1d6c149adfa98403773a9c9aa2d9c5c48dbe6ce5a6'
d=json.loads(raw);rows=d['rows'];R,C=d['roots'],d['continuations'];S=d['summary'];n=R*C
arms=('task','aligned','shuffled');keys=('native','correct','wrong','wrong2','independent','zero')
by={(x['seed'],x['arm'],x['step']):x for x in rows}
assert len(rows)==len(by)==54 and set(by)==set(itertools.product(d['seeds'],arms,d['steps']))
for x in rows:
    for panel in ('cal','dev'):
        assert set(x[panel]['binary'])==set(keys)
        assert all(len(bytes.fromhex(b))==R for b in x[panel]['binary'].values())
        assert all(0<=z<=1 for z in x[panel]['bits'].values())
def count(x,panel,key):return [sum((byte>>i)&1 for i in range(C)) for byte in bytes.fromhex(x[panel]['binary'][key])]
def mean(x,panel,key):return Fraction(sum(count(x,panel,key)),n)
matched=[]
for seed in d['seeds']:
    choices=[]
    for i,j in itertools.product(d['steps'],repeat=2):
        a,b=by[seed,'aligned',i],by[seed,'shuffled',j];u,v=mean(a,'cal','native'),mean(b,'cal','native')
        if min(u,v)>=Fraction(1,4) and abs(u-v)<=Fraction(1,20):choices.append((abs(u-v),abs((u+v)/2-Fraction(35,100)),i+j,i,j))
    if choices:
        *_,i,j=min(choices);matched.append((by[seed,'aligned',i],by[seed,'shuffled',j]))
assert [(a['seed'],[a['step'],b['step']]) for a,b in matched]==[(x['seed'],x['steps']) for x in S['matches']]
for arm,step in itertools.product(arms,d['steps']):
    x=[by[s,arm,step] for s in d['seeds']]
    for key in ('native','correct'):
        assert abs(float(sum(mean(r,'dev',key) for r in x)/len(x))-S['learning'][arm][str(step)][key])<1e-15
for k,l,name in [('correct','wrong','primary'),('wrong','wrong2','sham'),('correct','native','native')]:
    e=[sum(a0-a1-b0+b1 for a0,a1,b0,b1 in z) for z in zip(*(list(zip(count(a,'dev',k),count(a,'dev',l),count(b,'dev',k),count(b,'dev',l))) for a,b in matched))]
    assert e==S[name+'_numerators']
    target={'primary':'primary','sham':'sham_mean','native':'correct_minus_native'}[name]
    assert float(Fraction(sum(e),R*C*len(matched)))==S[target]
assert len(matched)==4 and S['primary']==0.00341796875
print(f'PASS: SHA-256, {len(rows)} unique checkpoints, {len(rows)*2*R*C*len(keys)} exact binary outcomes, all learning means and matched interaction numerators')
