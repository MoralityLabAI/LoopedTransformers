from research.tf04_task_factory.pilot import *


def test_space():
    assert len(WORLDS)==3456 and len(set(WORLDS))==3456


def test_oracle():
    for w in WORLDS[::701]:
        for s in starts(w)[::607]:
            assert reachable(w,s,5)==frontier(w,s,5)
    reachable.cache_clear()


def test_partitions_and_work():
    for i,w in enumerate(Random(44004).sample(list(WORLDS),8)):
        data,_=draw(w,45000+i)
        if data is None: continue
        warm,pool,cal,test=data
        sets=[{r[0] for r in rs} for rs in data]
        assert len(set.union(*sets))==sum(map(len,sets))
        assert all(sum(r[-1] for r in rs)*2==len(rs) for rs in data)
        out=[run_arm(*data,46000+i,a) for a in ARMS]
        assert len({r['initial_bits'] for r in out})==1
        assert all(len(r['bits'])==TEST_N for r in out)
        assert all(r['update_opportunities']==WARM_N+POOL_N and r['calibration_predictions']==ROUNDS*BLOCKS*CAL_N for r in out)
        assert [r['committed_updates'] for r in out]==[WARM_N+ROUNDS*2]*2+[WARM_N+POOL_N]*2
        assert all(out[0]['trial_losses'][i][c]==min(out[0]['trial_losses'][i]) for i,c in enumerate(out[0]['choices']))
        reachable.cache_clear();return
    raise AssertionError('no eligible test world')


def test_terminal_and_energy():
    w=(4,1,0,1,3,2,2,5,2,3)
    assert step(w,(2,3,0,4,1,0),'rush') is None
    assert step(w,(2,3,0,4,1,0),'wait')[4]==3
    assert target(w,step(w,(2,3,0,4,1,0),'befriend'))
    assert step(w,(2,3,0,5,1,0),'wait') is None
