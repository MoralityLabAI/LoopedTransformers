"""Independent replay of SLT-08 orbit, risk and readout receipt checks."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np
from symmetry import ARMS, BUDGET, K, M, SIZES, summarize


def walk(g,s):
    path=[s]
    for _ in range(12):
        s=g[s];path.append(s)
    return path


def audit(receipt):
    nvariants=predictions=0; duplicates=0; errors=[]; mc=[]; risks=[]; selected=0
    for r in receipt['runs']:
        seen=set()
        for block,atlas in enumerate(r['worlds']):
            for si,group in enumerate(atlas):
                assert len(group)==K
                for x in group:
                    root=x['root'];p=x['perm'];assert sorted(p)==list(range(M));assert len(x['variants'])==M
                    assert len({v['s'] for v in x['variants']})==M
                    for shift,v in enumerate(x['variants']):
                        q=[(z+shift)%M for z in p]
                        assert v['s']==q[root['s']] and v['y']==q[root['y']] and v['yc']==q[root['yc']]
                        for key in ('g','c','h'):
                            for j in range(M):assert v[key][q[j]]==q[root[key][j]]
                            g=tuple(v[key]);duplicates+=int(g in seen);seen.add(g);nvariants+=1
                        path=walk(v['g'],v['s']);assert min(2,len(set(path[:-1]))-5)==si
                        assert path[-1]==v['y']==walk(v['h'],v['s'])[-1]
                        assert walk(v['c'],v['s'])[-1]==v['yc']!=v['y']
            a=np.array(r['atlas'][block]['root_responses']);assert a.shape==(3,K,M,3)
            fpc={str(m):0. for m in SIZES}
            for si,x in enumerate(a):
                mu=x.mean((0,1));B=((x.mean(1)-mu)**2).sum(1).mean();W=((x-x.mean(1,keepdims=True))**2).sum(2).mean()
                rec=r['atlas'][block]['strata'][si]
                assert np.allclose([B,W],[rec['B'],rec['W']],rtol=1e-12,atol=1e-14)
                for m in SIZES:
                    # Direct finite enumeration of every subgroup coset mean.
                    means=np.array([x[:,[(j+k*(M//m))%M for k in range(m)]].mean(1) for j in range(M)])
                    expected=float(((means-mu)**2).sum(-1).mean()*m/BUDGET)
                    risk=rec['risk'][str(m)]
                    assert np.isclose(expected,risk['cyclic'],rtol=1e-12,atol=1e-14)
                    assert np.isclose(risk['iid'],(m*B+W)/BUDGET)
                    assert np.isclose(risk['random_subset'],(m*B+(M-m)*W/(M-1))/BUDGET)
                    mc.append((m,rec['mc'][str(m)],expected))
                    n=BUDGET//m
                    within=float(((means-x.mean(1)[None,:,:])**2).sum(-1).mean())
                    fpc[str(m)]+=(B*(K-n)/(K-1)+within)/n/9
                assert (rec['risk']['10']['cyclic']<rec['risk']['1']['cyclic'])==(W>(M-1)*B)
            for arm in ARMS:
                h=r['arms'][arm]['history'][block];m=h['m'];vals=np.array(h['root_responses']);assert vals.shape==(3,BUDGET,3)
                assert np.allclose(vals.mean((0,1)),h['response'],rtol=1e-12,atol=1e-14)
                for si,ids in enumerate(h['indices']):
                    assert len(ids)==BUDGET and len({tuple(x) for x in ids})==BUDGET
                    count=Counter(j for j,k in ids);assert len(count)==BUDGET//m and set(count.values())=={m}
                    for j,n in count.items():
                        shifts=[k for jj,k in ids if jj==j];assert len({k%(M//m) for k in shifts})==1
                    if arm=='static':
                        ref=np.array([a[si,j,k] for j,k in ids]);errors.append(float(np.max(np.abs(ref-vals[si]))))
                assert min(h['weights'])>=0 and np.isclose(sum(h['weights']),1);selected+=3*BUDGET
            risks.append(dict(seed=r['seed'],block=block,risk=r['atlas'][block]['risk'],finite_pool_without_replacement=fpc))
        y=[];yc=[]
        for group in r['readout']:
            for x in group:
                for k in ('g','c','h'):assert tuple(x[k]) not in seen;seen.add(tuple(x[k]))
                assert walk(x['g'],x['s'])[-1]==x['y']==walk(x['h'],x['s'])[-1]
                assert walk(x['c'],x['s'])[-1]==x['yc']!=x['y'];y.append(x['y']);yc.append(x['yc'])
        labels=np.array([y,yc,y]);nvariants+=labels.size
        for a in [r['baseline'],*r['arms'].values()]:
            p=np.array(a['pred']);hit=p==labels;predictions+=p.size
            assert a['accuracy']==hit[0].mean() and a['paired']==(hit[0]&hit[1]).mean() and a['sham_correct']==(hit[0]&hit[2]).mean()
    assert summarize(receipt['runs'])==receipt['summary'] and max(errors)<1e-6
    def ratio(rows,m):return sum(r['risk'][str(m)]['cyclic'] for r in rows)/sum(r['risk']['1']['cyclic'] for r in rows)
    fp={str(m):float(np.mean([r['finite_pool_without_replacement'][str(m)] for r in risks])) for m in SIZES}
    by_seed={str(s['seed']):sum(r['finite_pool_without_replacement']['10'] for r in risks if r['seed']==s['seed'])/sum(r['finite_pool_without_replacement']['1'] for r in risks if r['seed']==s['seed']) for s in receipt['runs']}
    return dict(finite_pool_without_replacement_risk=fp,finite_pool_without_replacement_ratio={k:v/fp['1'] for k,v in fp.items()},finite_pool_without_replacement_full_orbit_by_seed=by_seed,verified_graph_variants=nvariants,duplicate_graph_tuples_across_blocks=duplicates,verified_predictions=predictions,selected_response_rows=selected,static_atlas_max_error=max(errors),conditional_mc_pooled_ratio={str(m):sum(b for k,b,c in mc if k==m)/sum(c for k,b,c in mc if k==m) for m in SIZES},leave_one_seed_out_full_orbit={str(r['seed']):ratio([x for x in risks if x['seed']!=r['seed']],10) for r in receipt['runs']},evidence='public development consistency and exact conditional finite-pool risk replay; not external generalization')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('receipt',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();raw=a.receipt.read_bytes();r=audit(json.loads(raw));r['receipt_sha256']=hashlib.sha256(raw).hexdigest()
    with a.out.open('x') as f:json.dump(r,f,indent=2,allow_nan=False)
    print(json.dumps(r,indent=2))
