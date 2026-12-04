"""Independent SLT-10 receipt checks and retrospective finite-action ceilings."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from finite_dose import ARMS, BASE, CANDIDATES, CURVE, DOSES, H, Q, ROOTS, SEEDS, SPLITS, decision, flatten, summarize, unit
from amortized import audit


def audit_receipt(receipt):
    runs=receipt['runs']; assert tuple(r['seed'] for r in runs)==SEEDS
    assert summarize(runs)==receipt['summary']
    variants=predictions=decisions=candidates=train_count=0; fd=[]; static=[]
    for r in runs:
        worlds=[r['readout'],*[g for w in r['worlds'] for g in w.values()]]
        n=audit(worlds); assert n==r['verified_graph_variants']; variants+=n
        seen={tuple(x[k]) for groups in worlds for group in groups for x in group for k in ('g','c','h')}
        train={tuple(g) for g in r['training_graphs']}
        assert len(train)==len(r['training_graphs'])==32*(r['age']+r['blocks']*H)
        assert not seen & train; train_count+=len(train)
        def check(row,group):
            nonlocal predictions
            labels=np.array([[x[k] for x in group] for k in ('y','yc','y')]); pred=np.array(row['pred']); hits=pred==labels
            assert pred.shape==labels.shape and np.isfinite(row['root_margin']).all()
            assert len(row['root_margin'])==labels.shape[1]
            assert row['paired']==float((hits[0]&hits[1]).mean()) and row['accuracy']==float(hits[0].mean()) and row['sham_correct']==float((hits[0]&hits[2]).mean())
            assert row['margin']==float(np.mean(row['root_margin'])); predictions+=pred.size
        check(r['baseline'],flatten(r['readout']))
        for arm in ARMS:
            check(r['arms'][arm],flatten(r['readout']))
            for t,h in enumerate(r['arms'][arm]['history']):
                assert t==h['block']; groups={s:flatten(g) for s,g in r['worlds'][t].items()}
                assert set(h['curves'])==set(CANDIDATES)
                for k,rows in h['curves'].items():
                    assert set(rows)==set(SPLITS)
                    for s,row in rows.items():
                        assert len(groups[s])==3*ROOTS; check(row,groups[s])
                    z=.2*unit(np.array(h['c4'])) if k=='fixed4' else .2*np.array(h['sham']) if k=='sham' else float(k.split(':')[1])*unit(np.array(h['c8']))
                    w=np.array(h['weights'][k]); assert np.allclose(w,.25+Q@z,atol=1e-12,rtol=1e-12) and min(w)>=0 and abs(w.sum()-1)<1e-12
                    candidates+=1
                pre={k:{s:v for s,v in rows.items() if s!='audit'} for k,rows in h['curves'].items()}
                choice,kappa,pred=decision(arm,pre,float(np.linalg.norm(h['c8'])))
                assert choice==h['choice'] and kappa==h['curvature'] and pred==h['quadratic_prediction']
                decisions+=1
                if arm=='static':
                    d=h['fd_check']; fd.append(abs(d['fine']-d['coarse'])/max(abs(d['coarse']),1e-12))
                    base=h['curves'][BASE]; curves=h['curves'];
                    maxima={s:max(curves[k][s]['paired']-base[s]['paired'] for k in CANDIDATES) for s in SPLITS}
                    both=[k for k in CURVE if curves[k]['select']['paired']>base['select']['paired'] and curves[k]['guard']['paired']>base['guard']['paired']]
                    select_best=max(CURVE,key=lambda k:(curves[k]['select']['paired'],curves[k]['select']['margin'],-abs(float(k.split(':')[1]))))
                    changes=[]
                    labels=np.array([[x[k] for x in groups['audit']] for k in ('y','yc','y')]); b=np.array(base['audit']['pred'])==labels; bh=b[0]&b[1]
                    for k in CANDIDATES:
                        a=np.array(curves[k]['audit']['pred'])==labels; ah=a[0]&a[1]
                        changes.append(dict(candidate=k,wins=int(sum(ah&~bh)),losses=int(sum(bh&~ah))))
                    static.append(dict(seed=r['seed'],block=t,oracle_max_pair_gain=maxima,select_best=select_best,guard_pass_candidates=both,selected_guard_gain=curves[select_best]['guard']['paired']-base['guard']['paired'],audit_pair_gain=curves[select_best]['audit']['paired']-base['audit']['paired'],slope=d['coarse'],changes=changes))
    assert max(fd)<1e-4
    oracle={s:dict(mean_gain=float(np.mean([r['oracle_max_pair_gain'][s] for r in static])),positive=int(sum(r['oracle_max_pair_gain'][s]>0 for r in static)),at_least_5pp=int(sum(r['oracle_max_pair_gain'][s]>=.05 for r in static))) for s in SPLITS}
    norms=np.array([r['slope'] for r in static]); strongest=int(norms.argmax()); others=[r for i,r in enumerate(static) if i!=strongest]
    return dict(replay_exact=True,verified_graph_variants=variants,verified_training_graphs=train_count,verified_predictions=predictions,decisions=decisions,candidate_rollouts=candidates,max_relative_fd_error=max(fd),median_relative_fd_error=float(np.median(fd)),oracle_pair_gain=oracle,any_strict_select_guard_candidate=int(sum(bool(r['guard_pass_candidates']) for r in static)),selected_guard_pass=int(sum(r['selected_guard_gain']>0 for r in static)),largest_slope_share=float(norms.max()/norms.sum()),largest_slope_seed=static[strongest]['seed'],largest_slope_block=static[strongest]['block'],median_slope=float(np.median(norms)),mean_slope_without_largest=float(np.mean([r['slope'] for r in others])),static=static,evidence='PUBLIC_DEVELOPMENT_ONLY; hindsight finite-action ceiling, not attainable prospective policy')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('receipt',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();raw=a.receipt.read_bytes()
    result=audit_receipt(json.loads(raw));result['receipt_sha256']=hashlib.sha256(raw).hexdigest()
    with a.out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps({k:v for k,v in result.items() if k!='static'},indent=2))
