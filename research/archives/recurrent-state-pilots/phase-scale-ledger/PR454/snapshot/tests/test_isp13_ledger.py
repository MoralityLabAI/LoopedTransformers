from fractions import Fraction as F
import math

import pytest

from research_gym.isp13.ledger import (Scale, ZERO, ONE, RangeError, dot, total,
    rmsnorm, exponential, silu, softmax_weighted, attention)
from research_gym.isp13.fixtures import numerical_fixture


def test_normalization_and_roundtrip():
    for x in (0.,1.,-.2,math.nextafter(0.,1.),2.**100):
        a=Scale.pack(x)
        assert a.to_float()==x
        assert a.exact()==F.from_float(x)
    assert Scale.rounded(F(1,3)).to_float()==1/3
    assert Scale.rounded(F(2**53+1,2**53)).to_float()==1.
    assert Scale.rounded(F(2**53+3,2**53)).to_float()==1.+2**-51


def test_dot_is_exact_before_mantissa_rounding():
    a=ONE.shift(1200)
    b=ONE.shift(-1200)
    assert dot([a,b,-a],[ONE]*3)==b
    assert total([a,b,-a])==b
    assert (a+b)-a==ZERO
    assert dot([b],[b]).exact()==F(1,2**2400)
    assert dot([ONE],[ONE],-ONE)==ZERO


def test_rms_epsilon_and_extreme_positive_magnitude():
    eps=Scale.pack(1e-5)
    tiny=ONE.shift(-1300)
    y=rmsnorm([tiny],eps)[0]
    assert y.m>0 and y.e<-1200
    assert rmsnorm([ZERO],eps)==[ZERO]
    giant=ONE.shift(1300)
    assert rmsnorm([giant,-giant],eps)==[ONE,-ONE]


def test_softmax_tail_can_contribute():
    a=exponential(Scale.pack(-1000))
    with pytest.raises(RangeError):
        a.to_float()
    got=softmax_weighted([ZERO,Scale.pack(-1000)],[[ZERO],[ONE.shift(1500)]])[0]
    assert got.to_float()>1e16
    with pytest.raises(RangeError):
        softmax_weighted([ZERO,-ONE.shift(20)],[[ZERO],[ONE]])


def test_silu_preserves_physical_gate():
    x=Scale.pack(.5)
    assert silu(x.shift(1)).exact()!=silu(x).shift(1).exact()
    assert silu(ONE.shift(1500))==ONE.shift(1500)


def test_attention_causal_prefix():
    q=k=[[ONE],[ZERO]]
    v=[[ONE],[ONE.shift(1)]]
    assert attention(q,k,v,causal=True)[0]==[ONE]
    assert attention(q,k,v)[0][0].to_float()>1


def test_fail_closed():
    for x in (float("nan"),float("inf"),-float("inf")):
        with pytest.raises(ValueError):
            Scale.pack(x)
    with pytest.raises(ValueError):
        Scale(.2,0)
    with pytest.raises(RangeError):
        ONE.shift(20000)
    with pytest.raises(RangeError):
        ONE.shift(1200).to_float()
    with pytest.raises(RangeError):
        ONE.shift(-1200).to_float()
    with pytest.raises(ValueError):
        rmsnorm([ONE],ZERO)


def test_independent_oracle():
    result=numerical_fixture()
    assert len(result["block_replays"])==9
    assert max(r["max_one_step_abs_error"] for r in result["block_replays"])<2e-12
