from fractions import Fraction as F
import math

import numpy as np
import pytest

from research_gym.isp13.ledger import ONE, Scale, RangeError, dot as scalar_dot
from research_gym.isp13.fixtures import sample_weights
from research_gym.isp13.block import block as scalar_block, matrix, vector
from research_gym.isp14.tensor import (Tensor, Stats, dot, linear, rmsnorm, softmax_weighted,
    silu, multiply, bf16_mantissa, int8_blocks, add, layernorm, gelu_ordinary)
from research_gym.isp14.block import from_scalar, weights_from_scalar, block


def test_cancellation_and_exponent_spread():
    a=Tensor.pack([1.,1.,-1.],[1200,-100,1200])
    s=Stats()
    z=dot(a,Tensor.pack(np.ones(3)),s)
    assert z.scalar().exact()==F(1,2**100)
    assert s.exact==s.spread==1
    b=Tensor.pack([1.,-1.,1.],[0,0,-50])
    z=dot(b,Tensor.pack(np.ones(3)),s)
    assert z.scalar().exact()==F(1,2**50)
    assert s.cancellation==1
    assert dot(Tensor.pack([1.,-1.]),Tensor.pack([1.,1.])).scalar().m==0


def test_bias_participates_in_exact_reduction():
    a=Tensor.pack([[1.,1.]],[1200,-200])
    w=Tensor.pack([[1.,1.]])
    bias=Tensor.pack([-1.],1200)
    assert linear(a,w,bias=bias).scalar((0,0)).exact()==F(1,2**200)


def test_random_guard_against_scalar():
    rng=np.random.default_rng(14)
    for spread in (3,80,1400):
        a=Tensor.pack(rng.normal(size=(40,64)),rng.integers(-spread,spread+1,size=(40,64)))
        b=Tensor.pack(rng.normal(size=(40,64)),rng.integers(-spread,spread+1,size=(40,64)))
        got=dot(a,b)
        for i in range(40):
            true=scalar_dot([a.scalar((i,j)) for j in range(64)],[b.scalar((i,j)) for j in range(64)])
            error=abs(got.scalar(i).exact()-true.exact())
            assert error<=F(1,10**9)*abs(true.exact())


def test_zero_pivot_and_range():
    assert dot(Tensor.pack([0.,0.]),Tensor.pack([0.,1.],1200)).scalar().m==0
    with pytest.raises(RangeError):
        Tensor.pack([1.],20000)
    with pytest.raises(RangeError):
        Tensor.pack([1.],-1200).physical()
    with pytest.raises(RangeError):
        multiply(Tensor.pack(1.,10000),Tensor.pack(1.,10000))
    with pytest.raises(RangeError):
        dot(Tensor.pack(np.ones((1024,1,64))),Tensor.pack(np.ones((1,64,64))))


def test_tail_attention_swiglu_rms():
    s=Stats()
    q=softmax_weighted(Tensor.pack([0.,-1000.]),Tensor.pack([[0.],[1.]],1500),s)
    assert q.physical()[0]==pytest.approx(1.7803754321799846e17,rel=2e-13)
    a=multiply(silu(Tensor.pack(-1000.),s),Tensor.pack(1.,1500))
    assert a.physical()==pytest.approx(-1.7803754321799846e20,rel=2e-13)
    assert s.tail_exponentials>=2
    x=Tensor.pack([[1.,-1.]],-1300)
    y=rmsnorm(x,1e-5)
    assert y.scalar((0,0)).m>0
    assert y.scalar((0,0)).e<-1200


def test_quantization_bound_and_information_loss():
    x=Tensor.pack([[.995,1.,1.,-1.]],[0,0,-100,0])
    b=bf16_mantissa(x)
    assert b.scalar((0,2)).m!=0
    for i in range(4):
        assert abs(b.scalar((0,i)).exact()-x.scalar((0,i)).exact())<=F(1,256)*abs(x.scalar((0,i)).exact())
    q,stats=int8_blocks(x,4)
    assert q.scalar((0,2)).m==0
    assert stats["nonzero_lost"]==1 and stats["groups"]==1


def test_layernorm_and_gelu_native_units():
    x=np.array([[1.,-2.,3.,.5]])
    t=Tensor.pack(x)
    z=layernorm(t,1e-5,Tensor.pack(np.ones(4)),Tensor.pack(np.zeros(4)))
    centered=x-x.mean(-1,keepdims=True)
    assert np.allclose(z.physical(),centered/np.sqrt((centered**2).mean(-1,keepdims=True)+1e-5),rtol=1e-13)
    expected=np.array([.5*a*math.erfc(-a/math.sqrt(2)) for a in x[0]])
    assert np.allclose(gelu_ordinary(t).physical()[0],expected,rtol=1e-14)


def test_vectorized_full_block_matches_scalar():
    w=sample_weights(31)
    x=matrix([[.2,-.1,.7,.3],[.4,.2,-.3,.5],[-.3,.1,.5,-.7]])
    x[0][0]=x[0][0].shift(-1200)
    cos=[vector([math.cos(i*.2)]*2) for i in range(3)]
    sin=[vector([math.sin(i*.2)]*2) for i in range(3)]
    s=Stats()
    for _ in range(3):
        expected=scalar_block(x,w,cos,sin)
        y=block(from_scalar(x),weights_from_scalar(w),from_scalar(cos),from_scalar(sin),w.heads,w.eps,s)
        assert np.max(np.abs(y.physical()-np.array([[v.to_float() for v in r] for r in expected])))<2e-12
        x=expected
    assert s.dots>0 and s.exact>0
