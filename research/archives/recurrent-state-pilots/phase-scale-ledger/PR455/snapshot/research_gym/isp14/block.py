"""Vectorized ISP-13 postnorm attention block."""
import numpy as np

from .tensor import Tensor, linear, add, rmsnorm, rope, attention, multiply, silu


def from_scalar(rows):
    return Tensor(np.array([[a.m for a in r] for r in rows],dtype=np.float64),
                  np.array([[a.e for a in r] for r in rows],dtype=np.int32))


def weights_from_scalar(w):
    return {k:from_scalar(getattr(w,k)) for k in ("qkv","out","gate_up","down")}


def block(x,w,cos,sin,heads,eps,stats=None):
    d=x.shape[-1]
    if d%heads or d//heads%2 or len(x.shape)!=2:
        raise ValueError("invalid postnorm block dimensions")
    n=d//heads
    p=linear(x,w["qkv"],stats)
    pieces=[]
    for h in range(heads):
        lo,hi=h*n,(h+1)*n
        q=rope(p[:,lo:hi],cos,sin,stats)
        k=rope(p[:,d+lo:d+hi],cos,sin,stats)
        pieces.append(attention(q,k,p[:,2*d+lo:2*d+hi],stats))
    a=Tensor(np.concatenate([p.m for p in pieces],axis=-1),np.concatenate([p.e for p in pieces],axis=-1))
    x=rmsnorm(add(x,linear(a,w["out"],stats),stats),eps,stats)
    g=linear(x,w["gate_up"],stats)
    h=g.shape[-1]//2
    act=multiply(silu(g[:,:h],stats),g[:,h:])
    return rmsnorm(add(x,linear(act,w["down"],stats),stats),eps,stats)
