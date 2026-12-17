"""Contract fixture, not native weights or the native HF module."""
import json
from pathlib import Path
import torch
from torch import nn
from native_hooks import ReaderIntervention,rel

class Reader(nn.Module):
    def __init__(self,h):
        super().__init__();self.register_buffer('query',torch.randn(12,4,h))
    def forward(self,b2,b3,index):
        b=torch.cat([b2,b3.unsqueeze(-2)],dim=-2).float();b=b*torch.rsqrt(b.square().mean(-1,keepdim=True)+1e-6)
        scores=self.query[index].float()@b.transpose(-2,-1)/b.shape[-1]**.5
        return (scores.softmax(-1)@b).to(b3.dtype)
class Decoder(nn.Module):
    def __init__(self,depth,h=32):
        super().__init__();self.depth=depth;self.layers=nn.ModuleList(nn.Identity() for _ in range(24));self.message_input=Reader(h);self.banks=[];self.delivered=[]
    def forward(self,x,use_cache=False,past_key_values=None):
        self.banks=[];self.delivered=[];b2=x.roll(1,-1).unsqueeze(-2);h=x
        for p in range(1,self.depth+1):
            if p>1:
                old=h;before=old.clone();self.banks.append(before);msgs=[]
                for i in range(12):msgs.append(self.message_input(b2,old,i));assert torch.equal(old,before)
                self.delivered.append(torch.stack(msgs));h=(x.float()+torch.stack(msgs).float().mean((0,3))).to(x.dtype)
            h=self.layers[17](h)
        return h

def run():
    torch.set_num_threads(1);torch.manual_seed(371001);results=[]
    for dtype in (torch.float32,torch.bfloat16):
        for depth in (3,4,5):
            d=Decoder(depth);x=torch.randn(2,7,32).to(dtype);baseline=d(x,use_cache=False);clean=[v.clone() for v in d.delivered]
            for mode,beta in [('plain',1.),('bank_scale',.75),('bank_delta',.75),('message_scale',.75),('message_cap',.75)]:
                with ReaderIntervention(d,depth,mode,beta) as hook:
                    out=d(x,use_cache=False);assert hook.completed==1;trace=list(hook.trace);delta=rel(baseline,out);message_delta=rel(clean[2],d.delivered[2]) if depth>=4 else 0.
                    assert all(torch.equal(a,b) for a,b in zip(clean[:2],d.delivered[:2]))
                    if depth==3 or mode=='plain':assert torch.equal(out,baseline)
                    assert hook.calls==12*(depth-1) and hook.writers==depth
                    if depth>=4 and mode=='bank_scale':assert message_delta<(.00001 if dtype==torch.float32 else .02)
                    if depth>=4 and mode=='message_scale':assert .23<message_delta<.27
                assert torch.equal(d(x,use_cache=False),baseline)
                results.append(dict(dtype=str(dtype),depth=depth,mode=mode,beta=beta,endpoint_relative_delta=delta,first_edited_pass_message_relative_delta=message_delta,trace=trace))
            try:
                with ReaderIntervention(d,depth):d(x,use_cache=True)
            except RuntimeError as exc:assert 'cache-free' in str(exc)
            else:raise AssertionError('cache guard failed')
    out=Path(__file__).with_name('hook_receipts.json');out.write_text(json.dumps(dict(evidence='synthetic normalized-reader contract fixture',torch=str(torch.__version__),cells=results),indent=2,allow_nan=False)+'\n');print('PASS',len(results),'paired cells; six cache guards; hook removal and bank immutability checked')
    for r in results:
        if r['depth']==4:print(r['dtype'],r['mode'],r['first_edited_pass_message_relative_delta'],r['endpoint_relative_delta'])
if __name__=='__main__':run()
