"""Bounded deterministic kernel benchmark with exact scalar comparison."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import resource
import time

import numpy as np
from research_gym.isp13.ledger import dot as scalar_dot
from research_gym.isp13.fixtures import sample_weights
from research_gym.isp13.block import block as scalar_block, matrix, vector
from .tensor import Tensor, Stats, dot, linear, int8_blocks, bf16_mantissa
from .block import block, from_scalar, weights_from_scalar


def run():
    rng=np.random.default_rng(14101)
    rows=[]
    for kind in ("ordinary","mixed_exponents","cancellation","wide_spread"):
        n=128
        if kind=="ordinary":
            a=Tensor.pack(rng.normal(size=(n,128)))
            b=Tensor.pack(rng.normal(size=(n,128)))
        elif kind=="mixed_exponents":
            a=Tensor.pack(rng.normal(size=(n,128)),rng.integers(-200,201,size=(n,128)))
            b=Tensor.pack(rng.normal(size=(n,128)),rng.integers(-200,201,size=(n,128)))
        elif kind=="cancellation":
            x=np.concatenate((np.ones((n,1)),-np.ones((n,1)),np.ones((n,1)),np.zeros((n,125))),axis=-1)
            a=Tensor.pack(x,np.array([500,500,450]+[0]*125))
            b=Tensor.pack(np.ones((n,128)))
        else:
            a=Tensor.pack(rng.normal(size=(n,128)),rng.integers(-1500,1501,size=(n,128)))
            b=Tensor.pack(rng.normal(size=(n,128)),rng.integers(-1500,1501,size=(n,128)))
        s=Stats();start=time.perf_counter()
        got=dot(a,b,s)
        fast=time.perf_counter()-start
        start=time.perf_counter()
        gold=[scalar_dot([a.scalar((i,j)) for j in range(128)],
                         [b.scalar((i,j)) for j in range(128)]) for i in range(n)]
        slow=time.perf_counter()-start
        max_rel=0.
        for i,true in enumerate(gold):
            err=abs(got.scalar(i).exact()-true.exact())
            rel=float(err/abs(true.exact())) if true.m else float(err)
            max_rel=max(max_rel,rel)
            if rel>1e-9:
                raise AssertionError("vector reduction exceeds scalar parity")
        rows.append({"profile":kind,"outputs":n,"guarded_seconds":fast,"scalar_seconds":slow,
                     "speed_ratio":slow/max(fast,1e-12),"max_relative_error":max_rel,**s.receipt()})
    # Separate native-size projection timing on ordinary represented inputs.
    a=Tensor.pack(rng.normal(size=(16,128)))
    w=Tensor.pack(rng.normal(size=(128,128)))
    s=Stats();start=time.perf_counter()
    result=linear(a,w,s).physical()
    elapsed=time.perf_counter()-start
    ordinary_error=float(np.max(np.abs(result-a.physical()@w.physical().T)))
    projection_stats=s.receipt()
    if ordinary_error>1e-9:
        raise AssertionError("projection parity failed")
    blocks=[]
    for seed in (31,37,41):
        w=sample_weights(seed)
        x=matrix(rng.normal(size=(3,4)).tolist())
        x[0][0]=x[0][0].shift(-1200)
        c=[vector([math.cos(i*.2)]*2) for i in range(3)]
        sn=[vector([math.sin(i*.2)]*2) for i in range(3)]
        s=Stats();ref=x;fast=from_scalar(x)
        start=time.perf_counter()
        for _ in range(4):
            ref=scalar_block(ref,w,c,sn)
        scalar_time=time.perf_counter()-start
        weights=weights_from_scalar(w);cos=from_scalar(c);sin=from_scalar(sn)
        start=time.perf_counter()
        for _ in range(4):
            fast=block(fast,weights,cos,sin,w.heads,w.eps,s)
        tensor_time=time.perf_counter()-start
        error=float(np.max(np.abs(fast.physical()-np.array([[v.to_float() for v in row] for row in ref]))))
        if error>1e-9:
            raise AssertionError("four-step block parity failed")
        blocks.append({"seed":seed,"loops":4,"max_abs_error":error,"scalar_seconds":scalar_time,
                       "guarded_seconds":tensor_time,"speed_ratio":scalar_time/max(tensor_time,1e-12),
                       **s.receipt()})
    x=Tensor.pack(np.ones((4,16)),np.tile(np.arange(16)*-80,(4,1)))
    b=bf16_mantissa(x)
    q,report=int8_blocks(x,16)
    return {"schema":"isp14.kernel.v1","scope":"public represented arithmetic replay",
            "reduction_profiles":rows,"projection":{"shape":[16,128,128],"seconds":elapsed,
            "max_abs_error_vs_numpy":ordinary_error,**projection_stats},"block_replays":blocks,
            "compression":{"bf16_nonzero_lost":int(np.count_nonzero((x.m!=0)&(b.m==0))),
                           "int8":report,"int8_nonzero_lost_replay":int(np.count_nonzero((x.m!=0)&(q.m==0)))},
            "training_updates":0,"pretrained_checkpoints":0}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    resource.setrlimit(resource.RLIMIT_AS,(1024**3,1024**3))
    resource.setrlimit(resource.RLIMIT_CPU,(20,20))
    start=time.monotonic()
    receipt=run()
    receipt.update(elapsed_seconds=time.monotonic()-start,
                   peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                   source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sorted(Path(__file__).parent.glob("*.py"))})
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("x") as f:
        json.dump(receipt,f,indent=2,allow_nan=False)
    print(json.dumps(receipt,indent=2,allow_nan=False))

if __name__=="__main__":
    main()
