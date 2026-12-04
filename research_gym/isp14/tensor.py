"""Wide-exponent NumPy tensors with selective exact represented-dot fallback.

Per-scalar int32 exponents; common block scale inside each reduction.
The guard bounds local reduction error, not errors in earlier operands.
This is a CPU research kernel, not a low-bit integer GEMM.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from research_gym.isp13.ledger import Scale, RangeError, exponential

MAX_E = 16384
MAX_TERMS = 4096
MAX_WORK = 2**21
EPS = 2.0**-52
DEFAULT_RTOL = 1e-10


@dataclass(frozen=True)
class Tensor:
    m: np.ndarray
    e: np.ndarray

    def __post_init__(self):
        m, e = np.asarray(self.m), np.asarray(self.e)
        if m.shape != e.shape or m.dtype != np.float64 or e.dtype != np.int32 or m.size > MAX_WORK:
            raise ValueError("bounded float64/int32 arrays with matching shapes required")
        if not np.isfinite(m).all() or np.any(np.abs(e.astype(np.int64)) > MAX_E):
            raise RangeError("nonfinite or out-of-range tensor")
        if np.any((m == 0) & (e != 0)) or np.any((m != 0) & ((np.abs(m) < .5) | (np.abs(m) >= 1))):
            raise ValueError("noncanonical scale tensor")

    @classmethod
    def pack(cls, values, exponent=0):
        v, e = np.asarray(values), np.asarray(exponent)
        if v.dtype.kind not in "fiu" or e.dtype.kind not in "iu":
            raise ValueError("real values and integer exponents required")
        if v.size > MAX_WORK or e.size > MAX_WORK or np.any(e > 2*MAX_E) or np.any(e < -2*MAX_E):
            raise RangeError("pack outside resource or exponent cap")
        shape = np.broadcast_shapes(v.shape,e.shape)
        if math.prod(shape) > MAX_WORK:
            raise RangeError("broadcast exceeds allocation cap")
        m, shift = np.frexp(v.astype(np.float64))
        m, shift, e = np.broadcast_arrays(m,shift,e.astype(np.int64))
        out_e = np.where(m == 0,0,e+shift)
        if not np.isfinite(m).all() or np.any(np.abs(out_e)>MAX_E):
            raise RangeError("packed value outside ledger")
        return cls(np.array(m,dtype=np.float64),np.array(out_e,dtype=np.int32))

    @property
    def shape(self):
        return self.m.shape

    def __getitem__(self, index):
        return Tensor(self.m[index],self.e[index])

    def transpose(self,*axes):
        return Tensor(self.m.transpose(*axes),self.e.transpose(*axes))

    def physical(self, *, allow_underflow=False):
        with np.errstate(over="ignore",under="ignore"):
            x=np.ldexp(self.m,self.e)
        if not np.isfinite(x).all() or (not allow_underflow and np.any((x==0)&(self.m!=0))):
            raise RangeError("physical conversion loses range")
        return x

    def scalar(self, index=()):
        return Scale(float(self.m[index]),int(self.e[index]))

    def __neg__(self):
        return Tensor(-self.m,self.e)


@dataclass
class Stats:
    dots: int = 0
    exact: int = 0
    spread: int = 0
    cancellation: int = 0
    aligned_terms: int = 0
    tail_exponentials: int = 0

    def receipt(self):
        return {k:int(v) for k,v in vars(self).items()}


def multiply(a,b):
    if math.prod(np.broadcast_shapes(a.shape,b.shape)) > MAX_WORK:
        raise RangeError("broadcast exceeds allocation cap")
    return Tensor.pack(a.m*b.m,a.e+b.e)


def divide(a,b):
    if np.any(b.m==0):
        raise ZeroDivisionError("ledger division by zero")
    if math.prod(np.broadcast_shapes(a.shape,b.shape)) > MAX_WORK:
        raise RangeError("broadcast exceeds allocation cap")
    return Tensor.pack(a.m/b.m,a.e-b.e)


def sqrt(a):
    if np.any(a.m<0):
        raise ValueError("negative square root")
    q,r=np.divmod(a.e,2)
    return Tensor.pack(np.sqrt(np.ldexp(a.m,r)),q)


def dot(a,b,stats=None,*,rtol=DEFAULT_RTOL,bias=None):
    """Reduce last axis, with an optional bias included in the same exact sum.

    Fast path: no active term shifts by more than 900 bits, and a conservative
    forward-error bound is small compared to the computed result. Fallback
    delegates to the ISP-13 exact rational product accumulator for that output.
    """
    if not math.isfinite(rtol) or not 0 <= rtol <= 1e-4:
        raise ValueError("relative guard outside contract")
    shape=np.broadcast_shapes(a.shape,b.shape)
    if not shape or not 1<=shape[-1]<=MAX_TERMS or math.prod(shape)>MAX_WORK:
        raise RangeError("dot dimensions exceed cap")
    am,bm,ae,be=np.broadcast_arrays(a.m,b.m,a.e,b.e)
    if bias is not None:
        if np.broadcast_shapes(shape[:-1],bias.shape)!=shape[:-1] or math.prod(shape[:-1])*(shape[-1]+1)>MAX_WORK or shape[-1]>=MAX_TERMS:
            raise RangeError("bias shape or work exceeds cap")
        bm=np.concatenate((bm,np.full(shape[:-1]+(1,),.5)),axis=-1)
        be=np.concatenate((be,np.ones(shape[:-1]+(1,),dtype=np.int32)),axis=-1)
        am=np.concatenate((am,np.broadcast_to(bias.m,shape[:-1])[...,None]),axis=-1)
        ae=np.concatenate((ae,np.broadcast_to(bias.e,shape[:-1])[...,None]),axis=-1)
    n=am.shape[-1]
    active=(am!=0)&(bm!=0)
    ex=ae.astype(np.int64)+be
    pivot=np.max(np.where(active,ex,-2*MAX_E-1),axis=-1)
    any_active=active.any(axis=-1)
    pivot=np.where(any_active,pivot,0)
    delta=ex-pivot[...,None]
    too_wide=np.any(active & (delta < -900),axis=-1)
    # All terms in the certified fast path stay normal before the sum.
    aligned=np.where(active & (delta>=-900),np.ldexp(am*bm,np.clip(delta,-900,0)),0.)
    acc=np.sum(aligned,axis=-1,dtype=np.float64)
    abs_sum=np.sum(np.abs(aligned),axis=-1,dtype=np.float64)
    err=8*(n+2)*EPS*abs_sum
    cancellation=any_active & ((acc==0)|(err>rtol*np.abs(acc)/(1+rtol)))
    # A subnormal scaled result is outside the normal-arithmetic error proof.
    cancellation |= any_active & (np.abs(acc)<np.finfo(np.float64).tiny)
    mm,shift=np.frexp(acc)
    ee=np.where(mm==0,0,pivot+shift)
    outside=(np.abs(ee)>MAX_E)
    fallback=too_wide|cancellation|outside
    mm=np.array(mm,dtype=np.float64)
    ee=np.array(ee,dtype=np.int32)
    if np.any(fallback):
        from research_gym.isp13.ledger import dot as exact_dot
        for idx in zip(*np.nonzero(np.atleast_1d(fallback)),strict=True):
            if fallback.ndim==0:
                idx=()
            left=[Scale(float(x),int(e)) for x,e in zip(am[idx],ae[idx],strict=True)]
            right=[Scale(float(x),int(e)) for x,e in zip(bm[idx],be[idx],strict=True)]
            result=exact_dot(left,right)
            mm[idx],ee[idx]=result.m,result.e
    if stats is not None:
        stats.dots+=mm.size
        stats.exact+=int(np.count_nonzero(fallback))
        stats.spread+=int(np.count_nonzero(too_wide))
        stats.cancellation+=int(np.count_nonzero(cancellation & ~too_wide))
        stats.aligned_terms+=am.size
    return Tensor(mm,ee)


def reduce_sum(x,stats=None,*,rtol=DEFAULT_RTOL):
    return dot(x,Tensor.pack(np.ones(x.shape[-1])),stats,rtol=rtol)


def stack(xs,axis=-1):
    return Tensor(np.stack([x.m for x in xs],axis=axis),np.stack([x.e for x in xs],axis=axis))


def add(a,b,stats=None):
    shape=np.broadcast_shapes(a.shape,b.shape)
    if 2*math.prod(shape)>MAX_WORK:
        raise RangeError("addition work exceeds cap")
    a=Tensor(np.broadcast_to(a.m,shape),np.broadcast_to(a.e,shape))
    b=Tensor(np.broadcast_to(b.m,shape),np.broadcast_to(b.e,shape))
    return reduce_sum(stack((a,b)),stats)


def linear(x,w,stats=None,bias=None,*,rtol=DEFAULT_RTOL):
    if len(w.shape)!=2 or x.shape[-1]!=w.shape[1]:
        raise ValueError("linear expects [...,in], [out,in]")
    return dot(x[...,None,:],w,stats,bias=bias,rtol=rtol)


def mean_last(x,stats=None):
    return divide(reduce_sum(x,stats),Tensor.pack(x.shape[-1]))[...,None]


def rmsnorm(x,eps,stats=None,gamma=None):
    if not math.isfinite(eps) or eps<=0:
        raise ValueError("positive epsilon required")
    square_mean=divide(dot(x,x,stats),Tensor.pack(x.shape[-1]))[...,None]
    z=divide(x,sqrt(add(square_mean,Tensor.pack(eps),stats)))
    return z if gamma is None else multiply(z,gamma)


def layernorm(x,eps,gamma,bias,stats=None):
    z=add(x,-mean_last(x,stats),stats)
    return add(rmsnorm(z,eps,stats,gamma),bias,stats)


def exp_tensor(x,stats=None):
    # Ordinary arguments use NumPy. Long tails use the same bounded scalar
    # transcendental reference as ISP-13, retaining their binary exponent.
    with np.errstate(over="ignore",under="ignore"):
        v=np.ldexp(x.m,x.e)
    tiny=(x.e<=-55)|(x.m==0)
    safe=tiny|(np.isfinite(v)&(np.abs(v)<=600))
    out=Tensor.pack(np.exp(np.where(safe,np.where(tiny,0.,v),0.)))
    m,e=out.m.copy(),out.e.copy()
    for idx in zip(*np.nonzero(np.atleast_1d(~safe)),strict=True):
        if safe.ndim==0:
            idx=()
        y=exponential(x.scalar(idx))
        m[idx],e[idx]=y.m,y.e
    if stats is not None:
        stats.tail_exponentials+=int(np.count_nonzero(~safe))
    return Tensor(m,e)


def sigmoid(x,stats=None):
    neg=Tensor(-np.abs(x.m),x.e)
    # Large positive arguments saturate without requiring an exp() tail.
    with np.errstate(over="ignore",under="ignore"):
        physical=np.ldexp(x.m,x.e)
    sat=(x.m>0)&(physical>=40)
    neg=Tensor(np.where(sat,0.,neg.m),np.where(sat,0,neg.e).astype(np.int32))
    q=exp_tensor(neg,stats)
    denominator=add(Tensor.pack(1.),q,stats)
    value=divide(Tensor(np.where(x.m>=0,.5,q.m),np.where(x.m>=0,1,q.e).astype(np.int32)),denominator)
    return Tensor(np.where(sat,.5,value.m),np.where(sat,1,value.e).astype(np.int32))


def silu(x,stats=None):
    return multiply(x,sigmoid(x,stats))


def gelu_ordinary(x):
    """Checkpoint-only ordinary-range GELU; rejects unsupported negative tail."""
    v=x.physical()
    if np.any(v < -35):
        raise RangeError("GELU outside ordinary negative-tail contract")
    # erfc avoids cancellation from 1+erf for negative inputs.
    factor=np.array([.5*math.erfc(-float(t)/math.sqrt(2)) for t in v.flat]).reshape(v.shape)
    return multiply(x,Tensor.pack(factor))


def softmax_weighted(scores,values,stats=None):
    """scores [...,keys], values [keys,width]; return [...,width]."""
    if scores.shape[-1]!=values.shape[0] or len(values.shape)!=2:
        raise ValueError("softmax value shape mismatch")
    sign=np.sign(scores.m)
    signed_e=np.where(scores.m<0,-scores.e,scores.e)
    order=np.lexsort((scores.m,signed_e,sign),axis=-1)
    i=order[...,-1:]
    pivot=Tensor(np.take_along_axis(scores.m,i,axis=-1),np.take_along_axis(scores.e,i,axis=-1))
    weights=exp_tensor(add(scores,-pivot,stats),stats)
    numerator=linear(weights,values.transpose(1,0),stats)
    return divide(numerator,reduce_sum(weights,stats)[...,None])


def attention(q,k,v,stats=None):
    if len(q.shape)!=2 or q.shape!=k.shape or v.shape[0]!=q.shape[0]:
        raise ValueError("attention shape mismatch")
    scores=divide(linear(q,k,stats),sqrt(Tensor.pack(q.shape[-1])))
    return softmax_weighted(scores,v,stats)


def rope(x,c,s,stats=None):
    n=x.shape[-1]
    if n%2 or c.shape!=x.shape or s.shape!=x.shape:
        raise ValueError("rotary shape mismatch")
    rotated=Tensor(np.concatenate((-x.m[...,n//2:],x.m[...,:n//2]),axis=-1),
                   np.concatenate((x.e[...,n//2:],x.e[...,:n//2]),axis=-1))
    return dot(stack((x,rotated)),stack((c,s)),stats)


def bf16_mantissa(x):
    """Eight significant bits, wide exponent. Not native BF16 storage."""
    return Tensor.pack(np.rint(x.m*256)/256,x.e)


def int8_blocks(x,group=16):
    """Signed INT8 grid with one exponent per contiguous last-axis block.

    This emulates storage quantization, immediately decoding into Tensor.
    A block can lose small coordinates. Returns explicit loss statistics.
    """
    if not x.shape or type(group) is not int or not 1<=group<=256:
        raise ValueError("invalid block width")
    m=np.empty_like(x.m);e=np.empty_like(x.e)
    lost=0; clipped=0;groups=0
    for start in range(0,x.shape[-1],group):
        r=x[...,start:start+group]
        active=r.m!=0
        shared=np.max(np.where(active,r.e,-MAX_E-1),axis=-1,keepdims=True)
        shared=np.where(active.any(axis=-1,keepdims=True),shared,0)
        aligned=np.ldexp(r.m,np.clip(r.e-shared,-1074,0))
        quant=np.rint(aligned*128)
        clipped+=int(np.count_nonzero(np.abs(quant)>127))
        q=np.clip(quant,-127,127).astype(np.int8)
        lost+=int(np.count_nonzero(active & (q==0)))
        z=Tensor.pack(q.astype(np.float64)/128,shared)
        m[...,start:start+group]=z.m;e[...,start:start+group]=z.e
        groups+=shared.size
    return Tensor(m,e),{"groups":groups,"nonzero_lost":lost,"clipped":clipped,
                          "payload_bytes":x.m.size+4*groups}
