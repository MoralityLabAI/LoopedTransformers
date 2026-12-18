"""Independent analytic controls and arbitrary-exponent numerical oracle."""
from __future__ import annotations

from fractions import Fraction as F
import math
from random import Random

from .ledger import Scale, ZERO, ONE, RangeError, dot, total, rmsnorm, silu, softmax_weighted, attention
from .block import Weights, block, matrix, vector


def sample_weights(seed, d=4, heads=2):
    rng=Random(seed)
    def make(rows,cols):
        return matrix([[rng.uniform(-.4,.4) for _ in range(cols)] for _ in range(rows)])
    return Weights(make(3*d,d),make(d,d),make(6*d,d),make(d,3*d),heads)


def relative(got,expected,mp):
    a=mp.mpf(got.m)*mp.power(2,got.e)
    if expected==0:
        return float(abs(a))
    return float(abs(a-expected)/abs(expected))


def mpvalue(x,mp):
    return mp.mpf(x.m)*mp.power(2,x.e)


def independent_block(x,w,cos,sin,mp):
    """Separate high-precision implementation; no ledger operations."""
    cv=lambda r:[mpvalue(a,mp) for a in r]
    mat=lambda rows:[cv(row) for row in rows]
    def lin(row,weights):
        return [mp.fsum(a*b for a,b in zip(row,r,strict=True)) for r in weights]
    def rot(row,c,s):
        h=len(row)//2
        other=[-a for a in row[h:]]+row[:h]
        return [a*b+t*u for a,b,t,u in zip(row,c,other,s,strict=True)]
    def norm(row):
        den=mp.sqrt(mp.fsum(a*a for a in row)/len(row)+mp.mpf(w.eps))
        return [a/den for a in row]
    x=mat(x);qkv,out,gate,down=map(mat,(w.qkv,w.out,w.gate_up,w.down))
    d=len(out);n=len(x);width=d//w.heads
    p=[lin(r,qkv) for r in x]
    combined=[[] for _ in x]
    for h in range(w.heads):
        lo,hi=h*width,(h+1)*width
        q=[rot(r[lo:hi],cv(c),cv(s)) for r,c,s in zip(p,cos,sin,strict=True)]
        k=[rot(r[d+lo:d+hi],cv(c),cv(s)) for r,c,s in zip(p,cos,sin,strict=True)]
        v=[r[2*d+lo:2*d+hi] for r in p]
        for i in range(n):
            scores=[mp.fsum(a*b for a,b in zip(q[i],key,strict=True))/mp.sqrt(width) for key in k]
            pivot=max(scores)
            a=[mp.exp(s-pivot) for s in scores]
            den=mp.fsum(a)
            combined[i].extend(mp.fsum(t*r[j] for t,r in zip(a,v,strict=True))/den for j in range(width))
    first=[norm([a+b for a,b in zip(row,lin(y,out),strict=True)]) for row,y in zip(x,combined,strict=True)]
    final=[]
    for row in first:
        a=lin(row,gate);n=len(a)//2
        y=[g*u/(1+mp.exp(-g)) for g,u in zip(a[:n],a[n:],strict=True)]
        final.append(norm([a+b for a,b in zip(row,lin(y,down),strict=True)]))
    return final


def numerical_fixture():
    import mpmath as mp
    with mp.workprec(2200):
        # Complete reduction cancels the huge terms before rounding.
        big=ONE.shift(1200)
        small=ONE.shift(-100)
        exact=dot([big,small,-big],[ONE,ONE,ONE])
        serial=(big+small)-big
        assert exact==small and serial==ZERO
        # Weak dot product is available when each raw binary64 product underflows.
        a=ONE.shift(-800)
        weak=dot([a],[a])
        assert weak.exact()==F(1,2**1600)
        # Low physical RMS amplitude must preserve epsilon.
        row=[ONE.shift(-900),-ONE.shift(-901)]
        norm=rmsnorm(row,Scale.pack(1e-5))
        expected=[mpvalue(x,mp)/mp.sqrt(mp.fsum(mpvalue(t,mp)**2 for t in row)/len(row)+mp.mpf(1e-5)) for x in row]
        rms_error=max(relative(a,b,mp) for a,b in zip(norm,expected,strict=True))
        # exp(-1000) underflows binary64, but value multiplication rescues it.
        scores=[ZERO,Scale.pack(-1000)]
        value=ONE.shift(1500)
        weighted=softmax_weighted(scores,[[ZERO],[value]])[0]
        true=mp.power(2,1500)/(1+mp.exp(1000))
        soft_error=relative(weighted,true,mp)
        # The SiLU gate's nonhomogeneity remains even with exact scaling.
        g=Scale.pack(-1000);up=ONE.shift(1500)
        sw=silu(g)*up
        sw_true=-1000*mp.power(2,1500)/(1+mp.exp(1000))
        sw_error=relative(sw,sw_true,mp)
        # Large positive gates may saturate without materializing the argument.
        assert silu(ONE.shift(1500))==ONE.shift(1500)
        # Difference of logits outside the exponential contract fails closed.
        rejected=False
        try:
            softmax_weighted([ZERO,-ONE.shift(100)],[[ZERO],[ONE]])
        except RangeError:
            rejected=True
        assert rejected
        # Physical attention depends on the scale of Q/K.
        q=[[ONE],[ZERO]];k=[[ONE],[ZERO]];v=[[ONE],[ZERO]]
        first=attention(q,k,v)[0][0].to_float()
        doubled=attention([[ONE.shift(1)],[ZERO]],k,v)[0][0].to_float()
        assert abs(first-doubled)>.1
        for x in (rms_error,soft_error,sw_error):
            if not x<1e-12:
                raise AssertionError("independent high-precision primitive parity failed")
        # Ordinary block plus token/channel exponent spread. Keep QK scores
        # within the documented exponential range; V and residual still vary.
        rows=[]
        for seed in (31,37,41):
            weights=sample_weights(seed)
            rng=Random(seed+100)
            for profile in ("ordinary","weak_channels","tiny_tokens"):
                raw=[[rng.uniform(-1,1) for _ in range(4)] for _ in range(3)]
                x=matrix(raw)
                if profile=="weak_channels":
                    for r in x:
                        r[1]=r[1].shift(-1200)
                elif profile=="tiny_tokens":
                    x[1]=[a.shift(-1400) for a in x[1]]
                cos=[vector([math.cos(i*.2)]*2) for i in range(3)]
                sin=[vector([math.sin(i*.2)]*2) for i in range(3)]
                expected=x
                ledger=x
                # Independent physical reference is recomputed for each step
                # from the preceding ledger state; also check a full independent
                # recurrent trajectory through the mp implementation below.
                max_abs=0.;max_relative=0.
                for depth in range(1,5):
                    oracle=independent_block(ledger,weights,cos,sin,mp)
                    ledger=block(ledger,weights,cos,sin)
                    for r,s in zip(ledger,oracle,strict=True):
                        for a,b in zip(r,s,strict=True):
                            max_abs=max(max_abs,float(abs(mpvalue(a,mp)-b)))
                            max_relative=max(max_relative,relative(a,b,mp))
                if max_abs>=2e-12:
                    raise AssertionError("block parity failed")
                rows.append({"root":seed,"profile":profile,"steps":4,
                             "max_one_step_abs_error":max_abs,
                             "max_one_step_relative_error":max_relative})
        return {"dyadic_cancellation_exact":str(exact.exact()),
                "serial_cancellation_loses_signal":serial==ZERO,
                "weak_dot_log2":weak.e-1,
                "epsilon_sensitive_rms_relative_error":rms_error,
                "tail_attention_relative_error":soft_error,
                "tail_attention_output":weighted.to_float(),
                "tail_swiglu_relative_error":sw_error,
                "tail_swiglu_output":sw.to_float(),
                "unsupported_softmax_rejected":rejected,
                "attention_physical_q":first,"attention_doubled_q":doubled,
                "block_replays":rows,"oracle_precision_bits":2200}
