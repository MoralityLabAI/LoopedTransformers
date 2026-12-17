from research.tf03_task_factory.pilot import *


def test_worlds():
    assert len(set(WORLDS))==96
    assert len(set(STARTS))==720


def test_steps():
    w=(4,1,0,1,3,1)
    s=(2,3,0,4,2,0)
    assert grade(w,s,2,('befriend',))
    assert not grade(w,s,2,('befriend','wait'))
    assert not grade(w,s,2,'NONE')
    assert step(w,(1,1,0,1,0,0),'investigate') is None
    assert step(w,(1,1,0,1,0,0),'wait')[4]==1
    delayed=(2,1,1,1,3,1)
    assert step(delayed,s,'befriend')[-1]==1
    assert not grade(delayed,s,2,('befriend',))


def test_oracles():
    for w in WORLDS[::19]:
        for s in STARTS[::97]:
            for n in (3,5):
                p=oracle(w,s,n)
                assert (p is not None)==frontier_oracle(w,s,n)
                assert grade(w,s,n,p if p is not None else 'NONE')


def test_balancing():
    rows=[((0,0,0,0,0,0),n,n%2) for n in range(16)]
    picked=balanced(rows,4,Random(0))
    assert len(set(picked))==8 and sum(r[2] for r in picked)==4
    assert balanced(rows,9,Random(0)) is None
