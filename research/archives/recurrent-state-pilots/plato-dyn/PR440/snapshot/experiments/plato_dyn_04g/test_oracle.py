import itertools
import torch
import run


def test_transition_exhaustive():
    states=list(itertools.product(range(4),repeat=5));n=len(states)
    s=torch.tensor(states).repeat_interleave(21,0)
    op=torch.arange(21).repeat(n)
    got=run.transition(s,op).tolist()
    ref=[]
    for row in states:
        for a in range(21):
            z=list(row)
            if a<16:z[a//4]=a%4
            elif a<20:z[4]=a-16
            else:z[4]=z[z[4]]
            ref.append(z)
    assert got==ref


def test_split():
    cal,iid,ood=run.make_cases()
    assert len(cal[0])==4608 and len(iid[0])==len(ood[0])==1536
    assert not set(map(tuple,cal[1][:,:4].tolist())) & set(map(tuple,ood[1][:,:4].tolist()))
    assert len(torch.unique(torch.cat([cal[0],iid[0],ood[0]]),dim=0))==7680


def test_contrast():
    _,_,(_,s)=run.make_cases()
    for mut in (0,1):
        ix,rec,suffix=run.cases_for_suffix(s,mut)
        assert (s[ix,4]==s[rec,4]).all()
        assert (run.oracle(suffix,s[ix])[:,mut:mut+2,4]!=run.oracle(suffix,s[rec])[:,mut:mut+2,4]).any(1).all()


if __name__=='__main__':
    torch.set_num_threads(1)
    test_transition_exhaustive();test_split();test_contrast();print('3 tests passed (21,504 exact transitions)')
