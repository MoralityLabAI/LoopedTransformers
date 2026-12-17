"""Interface fixtures for the RSI-03/04 BF16-base FP32-adapter computation."""
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from native_phase_credit import capture, phase_bank


class LoRAFixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=nn.Linear(5,5,bias=False,dtype=torch.bfloat16).requires_grad_(False)
        self.lora_a=nn.Parameter(torch.randn(3,5)*.2)
        self.lora_b=nn.Parameter(torch.randn(5,3)*.2)
        self.scale=2.

    def forward(self,x):
        return F.linear(x.to(self.base.weight.dtype),self.base.weight)+(F.linear(F.linear(x.float(),self.lora_a),self.lora_b)*self.scale).to(self.base.weight.dtype)


def forward(m,x,r):
    for _ in range(r):x=m(x).float().tanh()
    return x


@pytest.mark.parametrize('seed',range(4))
def test_credit(seed):
    torch.manual_seed(seed);m=LoRAFixture();x=torch.randn(2,3,5);v=torch.randn(5,3);u=torch.randn(3,5)
    c=capture(m,m,v,u,lambda:forward(m,x,4).square().mean(),4)
    # Explicit FP32 per-invocation virtual additive weight, zero at clean point.
    d=torch.zeros(4,5,5,requires_grad=True);h=x
    for r in range(4):
        z=F.linear(F.linear(h.float(),m.lora_a),m.lora_b)*m.scale
        h=(F.linear(h.to(m.base.weight.dtype),m.base.weight)+(z+F.linear(h.float(),d[r])).to(m.base.weight.dtype)).float().tanh()
    g,*p=torch.autograd.grad(h.square().mean(),(d,m.lora_a,m.lora_b))
    vv=v.double()/v.double().norm(dim=0);uu=u.double()/u.double().norm(dim=1)[:,None]
    expect=torch.einsum('roi,ko,ik->rk',g.double(),uu,vv)
    assert torch.allclose(c[2],expect,atol=1e-7,rtol=1e-5)
    assert torch.allclose(c[1],torch.cat([a.flatten() for a in p]),atol=1e-7,rtol=1e-5)
    assert len(m._forward_hooks)==0
    b=phase_bank(m,m,v,u,lambda:forward(m,x,4).square().mean(),lambda r:forward(m,x,r).square().mean(),3,4,1)
    for w in b['weights'].values():assert torch.allclose(w.sort().values,torch.tensor([1/6,2/6,3/6],dtype=torch.double))


def test_bad_roster_and_dictionary():
    m=LoRAFixture();x=torch.randn(2,5);v=torch.randn(5,3);u=torch.randn(3,5)
    with pytest.raises(ValueError,match='roster'):capture(m,m,v,u,lambda:forward(m,x,1).sum(),2)
    assert len(m._forward_hooks)==0
    with pytest.raises(ValueError,match='dependent'):capture(m,m,v[:,[0,0]],u[[0,0]],lambda:forward(m,x,1).sum(),1)
