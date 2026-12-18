import math
import torch
from torch import nn
from torch.nn import functional as F
from research_gym.scripts.rlens02_transport import rules, sketch


def test_affine_ln_and_gelu_rules():
    torch.manual_seed(19)
    m=nn.LayerNorm(4,dtype=torch.float64)
    with torch.no_grad(): m.weight.copy_(torch.tensor([1.,2.,3.,4.],dtype=torch.float64))
    x=torch.tensor([-.8,.1,1.2,-2.],dtype=torch.float64,requires_grad=True)
    v=torch.tensor([1.,3.,-1.,2.],dtype=torch.float64)
    z=x.detach()-x.detach().mean(); s=(z.square().mean()+m.eps).sqrt()
    p=torch.eye(4,dtype=x.dtype)-torch.ones(4,4,dtype=x.dtype)/4
    native=m(x); gelu=F.gelu(x)
    for a in (0.,.25,.5,.75,1.):
        with rules(m,a,a):
            y=m(x); gy=F.gelu(x)
            assert torch.equal(y,native) and torch.equal(gy,gelu)
            g,=torch.autograd.grad(y,x,v); gg,=torch.autograd.grad(gy.sum(),x)
        expected=(p-a*torch.outer(z,z)/(4*s*s))@(m.weight.detach()*v)/s
        phi=.5*(1+torch.erf(x.detach()/math.sqrt(2)))
        assert torch.allclose(g,expected,atol=1e-12,rtol=1e-12)
        assert torch.allclose(gg,phi+a*x.detach()*torch.exp(-x.detach().square()/2)/math.sqrt(2*math.pi),atol=1e-12,rtol=1e-12)
    assert torch.equal(m(x),native)


def test_fixed_point_expansion_and_sketch():
    z=torch.tensor([1.,-1.,0.],dtype=torch.float64); p=torch.eye(3,dtype=z.dtype)-torch.ones(3,3,dtype=z.dtype)/3
    q=torch.outer(z,z)/2; w=2*q+.5*(p-q); b=-z
    m=nn.LayerNorm(3,eps=1/3,elementwise_affine=False,dtype=z.dtype)
    for a in (0.,.5,1.):
        h=z.clone().requires_grad_(True); states=[h]
        with rules(m,a,1.):
            for _ in range(4): states.append(w@m(states[-1])+b)
        assert torch.allclose(states[-1],z,atol=1e-12)
        mat=sketch(states,torch.eye(3,dtype=z.dtype))
        expected=sorted([(2*(1-2*a/3))**4,.5**4,0.],reverse=True)
        assert torch.allclose(torch.tensor(mat["restricted_singular_values"],dtype=z.dtype),torch.tensor(expected,dtype=z.dtype),atol=1e-12)
        assert mat["composition_relative_error"]<1e-12
