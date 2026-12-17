"""Deterministic finite-temperature references for SLT, not a neural LLC estimate."""
import argparse
import json
import math
from pathlib import Path

from scipy.integrate import quad

BETAS = [10., 100., 1e3, 1e4, 1e6, 1e8, 1e12]


def reference(beta, kind):
    # Uniform prior on [-1,1] or [-1,1]^2. If T=|XY|, its density is -log T.
    # Substitute u=sqrt(beta)*T; truncate u at 12 (Gaussian factor at cutoff < 3e-63).
    hi = min(math.sqrt(beta), 12.)
    def density(u):
        return math.exp(-u*u) * (1. if kind != 'product' else .5*math.log(beta)-math.log(u))
    z, ez = quad(density, 0., hi, epsabs=1e-12, epsrel=1e-12)
    e, ee = quad(lambda u:u*u*density(u), 0., hi, epsabs=1e-12, epsrel=1e-12)
    d = 2 if kind == 'regular2' else 1
    return {'beta':beta, 'logZ':d*(math.log(z)-.5*math.log(beta)), 'beta_EK':d*e/z,
            'quad_abs_error_estimates':[ez,ee]}


def run():
    result = {}
    for kind, asymptote, multiplicity in [('regular1',.5,1),('regular2',1.,1),('product',.5,2)]:
        rows = [reference(b,kind) for b in BETAS]
        for a,b in zip(rows,rows[1:]):
            b['secant_logZ_slope'] = (a['logZ']-b['logZ'])/math.log(b['beta']/a['beta'])
        assert abs(rows[-1]['beta_EK']-asymptote) < .05
        result[kind] = {'asymptotic_rlct':asymptote, 'pole_multiplicity':multiplicity, 'rows':rows}
    assert result['product']['rows'][2]['beta_EK'] < result['regular1']['rows'][2]['beta_EK']
    return {'evidence':'analytic toy reference, deterministic quadrature; no DevInterp or neural LLC claim', 'models':result}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    with args.out.open('x') as f:
        json.dump(run(), f, indent=2, allow_nan=False)
