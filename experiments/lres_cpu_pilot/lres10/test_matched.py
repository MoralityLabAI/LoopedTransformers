"""Synthetic reader fixture + algebraic properties. Does not load native weights."""
import json
from pathlib import Path
import torch
from matched_hooks import MatchedReader, rotate
from native_hooks import rel
from test_native_hooks import Decoder


def run():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    results=[]
    for root in range(8):
        torch.manual_seed(390000+root)
        for dtype in (torch.float32,torch.bfloat16):
            for depth in (3,4,6):
                d=Decoder(depth,32);x=torch.randn(2,7,32).to(dtype)
                base=d(x,use_cache=False);clean=[v.clone() for v in d.delivered]
                for mode in ('bank_scale','post_scale','history_rotate','sham_rotate'):
                    for dose in (.0,.1,.25,.5):
                        with MatchedReader(d,depth,mode,dose) as h:
                            z=d(x,use_cache=False)
                            assert h.completed==1
                            assert all(torch.equal(a,b) for a,b in zip(clean[:2],d.delivered[:2]))
                            if not dose or depth==3: assert torch.equal(z,base)
                            first=rel(clean[2],d.delivered[2]) if depth>=4 else 0.
                            if depth>=4 and dose and mode=='bank_scale':assert first<(1e-5 if dtype==torch.float32 else .02)
                            if depth>=4 and mode!='bank_scale':assert abs(first-dose)<(.00001 if dtype==torch.float32 else .012)
                            if depth>=4 and dose and mode.endswith('rotate'):
                                for r in h.dose_trace:
                                    assert r['eligible']==r['n_vectors']
                                    assert r['max_norm_error']<(.000002 if dtype==torch.float32 else .012)
                            trace=list(h.dose_trace)
                        assert torch.equal(d(x,use_cache=False),base)
                        results.append(dict(root=root,dtype=str(dtype),depth=depth,mode=mode,dose=dose,first_message_dose=first,endpoint_delta=rel(base,z),trace=trace))
    # Check repeated forwards and storage guard.
    d=Decoder(4);x=torch.randn(2,7,32)
    with MatchedReader(d,4,'history_rotate',.25) as h:
        a=d(x,use_cache=False);b=d(x,use_cache=False)
        assert h.completed==2 and torch.equal(a,b)
    try:
        with MatchedReader(d,4,'history_rotate',.25) as h:
            h.history_limit_bytes=1;d(x,use_cache=False)
    except RuntimeError as exc:assert 'storage exceeds' in str(exc)
    else:raise AssertionError('history cap failed')
    x=torch.tensor([[1.,0.],[0.,0.],[0.,1.]])
    v=torch.tensor([[2.,0.],[1.,1.],[1.,0.]])
    y,ok=rotate(x,v,.25)
    assert ok.tolist()==[False,False,True] and torch.equal(x[:2],y[:2])
    assert abs(float((y[2]-x[2]).norm())-.25)<1e-6
    out=Path(__file__).with_name('matched_receipts.json');out.write_text(json.dumps(dict(evidence='synthetic_reader_fixture',torch=str(torch.__version__),cells=results,degenerate_check=True,reset_check=True,history_guard_check=True),allow_nan=False,indent=2)+'\n')
    print('PASS',len(results),'cells; degenerate fallback passed')
    for dtype in ('torch.float32','torch.bfloat16'):
        for mode in ('bank_scale','post_scale','history_rotate','sham_rotate'):
            r=[x for x in results if x['dtype']==dtype and x['depth']==4 and x['dose']==.25 and x['mode']==mode]
            print(dtype,mode,'mean first dose',sum(x['first_message_dose'] for x in r)/len(r),'mean fixture endpoint delta',sum(x['endpoint_delta'] for x in r)/len(r))

if __name__=='__main__':run()
