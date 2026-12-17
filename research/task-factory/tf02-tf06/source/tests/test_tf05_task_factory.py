from research.tf05_task_factory.pilot import *


def test_groups():
    g=groups(N_BLOCKS);flat=[w for b in g for w in b]
    assert len(set(flat))==7*N_BLOCKS
    assert not set(flat)&set(Random(44004).sample(list(base.WORLDS),96))
    assert all(w[6:]!=(2,5,1,3) for w in flat)


def test_work():
    g=groups(1)[0];d=[draw(w,k,56000+j)[0] for j,(w,k) in enumerate(zip(g,[40]*4+[128]*3))]
    assert all(x is not None for x in d)
    train=[r for rows in d[:4] for r in rows];cal=d[4];test=d[5]+d[6]
    out={a:train_arm(train,cal,test,57000,a) for a in ARMS}
    assert len({v['initial_bits'] for v in out.values()})==1
    assert all(v['work']==WORK for a,v in out.items() if a!='uniform160')
    assert out['uniform160']['work']==2*TRAIN_N
    assert out['reallocated']['updates']==WORK//2 and out['reallocated']['probes']==0
    assert out['rotating']['committed']==WARM_N+ROUNDS*PAIR_N
    assert all(out['rotating']['losses'][i][c]==min(out['rotating']['losses'][i]) for i,c in enumerate(out['rotating']['choices']))


def test_draw():
    w=groups(1)[0][0];r,c=draw(w,40,1)
    assert len(r)==40 and sum(x[-1] for x in r)==20
    assert len({x[0] for x in r})==40 and sum(c)>=40
    assert all(base.frontier(w,s,h)==bool(y) for s,h,_,y in r)
