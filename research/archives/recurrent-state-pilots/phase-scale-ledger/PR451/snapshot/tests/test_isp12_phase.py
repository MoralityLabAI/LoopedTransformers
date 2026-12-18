"""Numerical contracts; no pretrained-checkpoint or confirmation claim."""
from fractions import Fraction as F
import numpy as np
import pytest

from research_gym.isp12.phase_pilot import (
    TRAIN_ROOTS, EVAL_ROOTS, factors, dataset, init, forward, loss_gradient,
    fit, replay_frozen,
)


def test_complete_cycle_phase_products_and_common_normalization():
    x,_,_=dataset((12001,),4)
    params=[p.astype(np.float64) for p in init(103)]
    for depth in (3,6,9):
        global_g,global_end,products=factors(39,depth,'global',np.float64)
        ledger_g,ledger_end,_=factors(39,depth,'ledger',np.float64)
        assert products[0]==products[1]==products[2]
        a=forward(x.astype(np.float64),params,global_g,global_end)[0]
        b=forward(x.astype(np.float64),params,ledger_g,ledger_end)[0]
        assert np.allclose(a,b,atol=1e-12,rtol=1e-12)


def test_partial_cycle_unequal_gain():
    _,_,p=factors(39,8,'raw')
    assert p[0]>p[1]==p[2]
    assert p[1]/p[0]==F(1,39**3*(1+90*39**3))


def test_tied_gradient_finite_difference():
    x,y,_=dataset((12001,),3)
    x,y=x.astype(np.float64),y.astype(np.float64)
    for arm in ('raw','global','ledger'):
        pars=[p.astype(np.float64) for p in init(107)]
        g,e,_=factors(1,4,arm,np.float64)
        _,grads=loss_gradient(x,y,pars,g,e)
        for idx,coord in ((0,(0,0)),(1,(0,0)),(2,(0,)),(3,())):
            old=pars[idx][coord].copy()
            pars[idx][coord]=old+1e-5
            plus=loss_gradient(x,y,pars,g,e)[0]
            pars[idx][coord]=old-1e-5
            minus=loss_gradient(x,y,pars,g,e)[0]
            pars[idx][coord]=old
            assert grads[idx][coord]==pytest.approx((plus-minus)/2e-5,abs=1e-8,rel=1e-5)


def test_underflow_and_frozen_replay():
    x,_,_=dataset((12001,),4)
    pars=init(109)
    good,_=replay_frozen(x,pars,39,8)
    lost,_=replay_frozen(x,pars,1_000_000,8)
    assert good['raw64_normalized_max_error']<1e-12
    assert lost['raw64_normalized_max_error']<1e-12
    assert lost['raw_zero_fraction_by_phase']==[1.,1.,1.]


def test_nonhomogeneous_core_breaks_simple_factoring():
    f=lambda x:x+1
    x=F(1)
    physical=F(1,2)*f(F(1,2)*f(x))
    factored=F(1,4)*f(f(x))
    assert physical!=factored


def test_actual_trainable_core_and_split_custody():
    assert set(TRAIN_ROOTS).isdisjoint(EVAL_ROOTS)
    x,y,_=dataset(TRAIN_ROOTS[:2],32)
    p0=init(103)
    p,loss=fit(x,y,103,39,8,'ledger',steps=40)
    assert np.linalg.norm(p[0]-p0[0])>0
    assert np.linalg.norm(p[1]-p0[1])>0
    assert loss[-1]<loss[0]
