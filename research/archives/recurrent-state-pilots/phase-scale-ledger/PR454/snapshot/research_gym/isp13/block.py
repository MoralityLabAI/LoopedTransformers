"""Tiny postnorm TRM-shaped block with physical ledger values.

Matches the operator order in mechinterp/loopscope02/scripts/trm_sudoku.py:
QKV -> RoPE -> full attention -> residual RMSNorm -> SwiGLU -> residual RMSNorm.
Inputs and weights are already represented ledger scalars. The reference keeps
the physical values of every intermediate, without a single common token scale.
"""
from dataclasses import dataclass

from .ledger import Scale, attention, linear, rmsnorm, rope, silu


def vector(xs):
    return [Scale.pack(float(x)) for x in xs]


def matrix(xs):
    return [vector(row) for row in xs]


@dataclass
class Weights:
    qkv: list
    out: list
    gate_up: list
    down: list
    heads: int
    eps: float = 1e-5

    def __post_init__(self):
        d=len(self.out)
        if type(self.heads) is not int or self.heads<=0 or not 2<=d<=32 or d%(2*self.heads):
            raise ValueError("even head width and model dimension <=32 required")
        if len(self.qkv)!=3*d or len(self.gate_up)%2 or not 2<=len(self.gate_up)<=256 or len(self.down)!=d:
            raise ValueError("projection shape mismatch")
        if any(len(row)!=d for row in (*self.qkv,*self.out,*self.gate_up)):
            raise ValueError("input projection width mismatch")
        if any(len(row)!=len(self.gate_up)//2 for row in self.down):
            raise ValueError("down projection width mismatch")
        if not 0<self.eps<1:
            raise ValueError("positive epsilon required")


def block(x,weights,cos,sin,*,return_stages=False):
    d=len(weights.out)
    h=weights.heads
    width=d//h
    if not 1<=len(x)<=16 or any(len(row)!=d for row in x) or len(cos)!=len(x) or len(sin)!=len(x):
        raise ValueError("bounded token/model dimensions required")
    projected=[linear(row,weights.qkv) for row in x]
    combined=[[] for _ in x]
    for head in range(h):
        low,high=head*width,(head+1)*width
        q=[rope(row[low:high],c,s) for row,c,s in zip(projected,cos,sin,strict=True)]
        k=[rope(row[d+low:d+high],c,s) for row,c,s in zip(projected,cos,sin,strict=True)]
        v=[row[2*d+low:2*d+high] for row in projected]
        for row,result in zip(combined,attention(q,k,v),strict=True):
            row.extend(result)
    post_attn=[]
    eps=Scale.pack(weights.eps)
    for row,a in zip(x,combined,strict=True):
        post_attn.append(rmsnorm([u+v for u,v in zip(row,linear(a,weights.out),strict=True)],eps))
    post_mlp=[]
    for row in post_attn:
        projected=linear(row,weights.gate_up)
        mid=len(projected)//2
        act=[silu(g)*u for g,u in zip(projected[:mid],projected[mid:],strict=True)]
        post_mlp.append(rmsnorm([u+v for u,v in zip(row,linear(act,weights.down),strict=True)],eps))
    return (post_attn,post_mlp) if return_stages else post_mlp
