"""Installed HF reader contract with randomly initialized queries, no model weights."""
import json
from importlib.metadata import version
from types import SimpleNamespace
import torch
from matched_hooks import MatchedReader
from native_hooks import rel
from test_native_hooks import Decoder

def run():
    assert version("transformers")=="5.24.0"
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageAttentionResidual
    torch.set_num_threads(1)
    torch.manual_seed(141001)
    records=[]
    with torch.inference_mode():
        for dtype in (torch.float32,torch.bfloat16):
            for depth in (3,4,5):
                width=2304
                cfg=SimpleNamespace(loop_layer_index_start=6,loop_layer_index_end=18,hidden_size=width,_attn_implementation="eager")
                d=Decoder(depth,width)
                d.message_input=Inkling2LoopMessageAttentionResidual(cfg)
                d.message_input.query.normal_(0.,.5)
                x=torch.randn(1,3,width).to(dtype)
                base=d(x,use_cache=False)
                clean=[v.clone() for v in d.delivered]
                assert all(v.dtype==torch.float32 and tuple(v.shape)==(12,1,3,4,width) for v in clean)
                for arm,dose in (("plain",0.),("bank_scale",.25),("post_scale",.25),("history_rotate",.25),("sham_rotate",.25)):
                    with MatchedReader(d,depth,arm,dose) as h:
                        z=d(x,use_cache=False)
                        assert h.completed==1 and torch.isfinite(z).all()
                        assert all(torch.equal(a,b) for a,b in zip(clean[:2],d.delivered[:2]))
                        if depth==3 or arm=="plain":assert torch.equal(z,base)
                        first=rel(clean[2],d.delivered[2]) if depth>=4 else 0.
                        if depth>=4 and arm=="bank_scale":assert first<(.00001 if dtype==torch.float32 else .02)
                        if depth>=4 and arm in ("post_scale","history_rotate","sham_rotate"):assert abs(first-dose)<1e-5
                        if depth>=4 and arm.endswith("rotate"):
                            assert all(r["eligible"]==r["n_vectors"] and r["max_norm_error"]<2e-6 for r in h.dose_trace)
                        records.append(dict(bank_dtype=str(dtype),message_dtype=str(clean[0].dtype),depth=depth,arm=arm,dose=dose,first_dose=first))
                    assert torch.equal(d(x,use_cache=False),base)
    print(json.dumps(dict(evidence="installed reader class, synthetic queries and banks",transformers=version("transformers"),cells=records),allow_nan=False))
    print("PASS",len(records),"actual reader contract cells; no checkpoint")

if __name__=="__main__":run()
