from research.tf06_task_factory.pilot import *


def test_groups():
    flat=[w for g in groups() for w in g]
    assert len(flat)==len(set(flat))==4*N_BLOCKS
    assert len({transition_key(w) for w in flat})==len(flat)
    assert len({transition_signature(w) for w in flat})==len(flat)
    assert not set(flat)&{w for b in prior.groups(prior.N_BLOCKS) for w in b}


def test_label_budget():
    pool=[(None,None,None,(1,i%5)) for i in range(POOL)]
    for arm in ARMS:
        calls=[]
        def lookup(r):
            calls.append(r);return None,None,r[-1],int(r[-1][-1]>2)
        out=train_arm(pool,[(None,None,(1,3),1)],42,arm,lookup)
        assert len(calls)==QUERIES==out['queries']==len(set(out['chosen']))
        assert out['work']==(3*QUERIES if arm=='uniform' else WORK)
        assert out['updates']==(QUERIES+PROBES//3 if arm.startswith('reallocated') else QUERIES)
        assert len(out['queried_labels'])==QUERIES


def test_candidates_unlabeled():
    worlds=groups(1)[0][:2];pool=candidates(worlds,1)
    assert len(pool)==POOL and len({(w,s) for w,s,_,_ in pool})==POOL
    assert all(len(x)==24 for _,_,_,x in pool)
