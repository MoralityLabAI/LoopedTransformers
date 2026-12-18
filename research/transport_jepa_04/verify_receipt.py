"""Independent stdlib audit of all exact-set outcomes and registered contrasts."""
import argparse, base64, gzip, hashlib, itertools, json, math
from pathlib import Path

def load():
    p=Path('receipt.json')
    raw=p.read_bytes() if p.exists() else gzip.decompress(base64.b64decode(Path('receipt.json.gz.b64').read_text()))
    return raw,json.loads(raw)

def main():
    raw,r=load(); rows=r['rows']; ss=r['summary']; seeds=ss['complete_seeds']; arms=list('ABCDEFGH'); steps=list(range(50,301,50)); n=r['roots']*r['continuations']; assert r['roots']==64 and r['continuations']==8
    by={};outcomes=0
    for x in rows:
        k=(x['seed'],x['arm'],x['step']); assert k not in by and x['seed'] in r['seeds'] and x['arm'] in arms and x['step'] in steps
        by[k]=x
        for panel in ('cal','dev'):
            b=bytes.fromhex(x[panel]['binary']);assert len(b)==64
            assert sum(v.bit_count() for v in b)/n==x[panel]['accuracy']
            assert 0<=x[panel]['bits']<=1 and x[panel]['accuracy']<=x[panel]['bits']
            assert math.isfinite(x[panel]['rank']) and x[panel]['variance']>=0
            outcomes+=n
        assert len(x['diag'])==steps.index(x['step'])+2
        assert x['fit_seconds']>=x['train_seconds']>0
        assert [d['step'] for d in x['diag']]==[1]+steps[:steps.index(x['step'])+1]
    expected=[s for s in r['seeds'] if all((s,a,k) in by for a in arms for k in steps)];assert expected==seeds
    mean=lambda x:sum(x)/len(x)
    for a in arms:
        if not seeds:break
        z=ss['arms'][a];assert z['native']==[mean([by[s,a,k]['dev']['accuracy'] for s in seeds]) for k in steps]
        assert z['final_by_seed']==[by[s,a,300]['dev']['accuracy'] for s in seeds]
        ts=[];es=[]
        for s in seeds:
            crosses=[k for k in steps if by[s,a,k]['cal']['accuracy']>=.5];ts.append(min(crosses) if crosses else 300);es.append(bool(crosses))
        assert z['threshold_times']==ts and z['threshold_events']==es and z['restricted_mean_steps']==mean(ts)
        for key,inner in [('final_variance','variance'),('final_rank','rank')]:assert z[key]==mean([by[s,a,300]['dev'][inner] for s in seeds])
        assert z['training_seconds']==mean([by[s,a,300]['train_seconds'] for s in seeds])
    if seeds:
        e=[by[s,'B',300]['dev']['accuracy']-by[s,'A',300]['dev']['accuracy'] for s in seeds]
        h=[by[s,'E',300]['dev']['accuracy']-by[s,'A',300]['dev']['accuracy'] for s in seeds]
        assert e==ss['primary_by_seed'] and h==ss['sham_by_seed'] and mean(e)==ss['primary'] and mean(h)==ss['sham_mean']
        # Conditional on paired fit exchangeability; descriptive, not confirmation.
        sign_p=sum(abs(sum(v*z for v,z in zip(e,sign)))>=abs(sum(e)) for sign in itertools.product((-1,1),repeat=len(e)))/2**len(e)
        print('primary fit effects',e,'sham effects',h,'exact conditional sign-flip p',sign_p)
    print('PASS',len(rows),'checkpoint records;',outcomes,'binary exact-set outcomes;',len(seeds),'complete seed blocks; receipt sha256',hashlib.sha256(raw).hexdigest())
if __name__=='__main__':main()
