"""Matched fresh-batch curriculum control using the exact one-step SGD response."""
import argparse
import copy
import json
import time
from pathlib import Path

import torch
from torch.nn.utils import parameters_to_vector as pack, vector_to_parameters as unpack

from pointer import DEPTHS, Pointer, losses, make, read


def run(seed, start=45, steps=40, lr=.25, dose=.20):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed+1)
    seen = set()
    initial = Pointer()
    dev = make(rng, 64, 0, seen, 16)
    readout = make(rng, 128, 0, seen, 16)
    optimizer = torch.optim.Adam(initial.parameters(), lr=.012)
    for t in range(start):
        d = make(rng, 32, t % 4, seen, 4)
        optimizer.zero_grad(set_to_none=True)
        losses(initial, d).mean().backward()
        optimizer.step()
    batches = [[make(rng, 8, j, seen, 4) for j in range(4)] for _ in range(steps)]
    arms = ['static', 'response', 'opposite', 'sham']
    models = {k:copy.deepcopy(initial).double() for k in arms}
    records = {k:[] for k in arms}
    srng = torch.Generator().manual_seed(seed+900)
    max_fd_error = 0.
    for t, shards in enumerate(batches):
        sham = torch.randn(4, generator=srng, dtype=torch.double)
        sham -= sham.mean()
        sham *= dose / sham.norm()
        for arm, m in models.items():
            params = list(m.parameters())
            q = pack(params).detach().clone()
            gradients = torch.stack([pack(torch.autograd.grad(losses(m,d).mean(),params)).detach() for d in shards])
            uniform = torch.full((4,), .25, dtype=torch.double)
            q0 = q - lr * (uniform @ gradients)
            unpack(q0.clone(), params)
            obs, _ = read(m,dev)
            target_grad = pack(torch.autograd.grad(obs[3],params)).detach()
            scores = -lr * (gradients @ target_grad)
            tangent = scores - scores.mean()
            direction = dose * tangent / tangent.norm().clamp_min(1e-20)
            if t == 0:
                # Finite differences of the exact one-step response at the uniform mixture.
                eps = 1e-4
                for j in range(3):
                    v = torch.zeros(4,dtype=torch.double)
                    v[j], v[3] = 1., -1.
                    vals = []
                    for sign in [-1,1]:
                        unpack((q-lr*((uniform+sign*eps*v)@gradients)).clone(),params)
                        with torch.no_grad():
                            vals.append(float(read(m,dev)[0][3]))
                    fd = (vals[1]-vals[0])/(2*eps)
                    max_fd_error = max(max_fd_error, abs(fd-float(scores@v)))
            shift = {'static': torch.zeros_like(sham), 'response':direction,'opposite':-direction,'sham':sham}[arm]
            weights = uniform + shift
            assert abs(float(weights.sum())-1.) < 1e-12 and weights.min() >= 0
            unpack((q-lr*(weights@gradients)).clone(),params)
            with torch.no_grad():
                after, acc = read(m,dev)
                records[arm].append({'step':t+1,'weights':weights.tolist(),'dev_R8_accuracy':float(acc[:,3].mean()),
                                     'dev_R8_score':float(after[3]),'predicted_delta_vs_uniform':float(scores@shift)})
    assert max_fd_error < 1e-6
    outputs = {}
    for arm,m in models.items():
        with torch.no_grad():
            obs, acc = read(m,readout)
        outputs[arm] = {'accuracy':acc.mean(0).tolist(),'score':obs.tolist(),'root_correct':acc.int().tolist(), 'trajectory':records[arm]}
    with torch.no_grad():
        obs,acc=read(initial,readout)
    return {'seed':seed,'initial_updates':start,'continuation_updates':steps,'lr':lr,'simplex_dose':dose,
            'depths':DEPTHS,'fresh_graphs_per_step':32,'max_one_step_fd_error':max_fd_error,
            'baseline':{'accuracy':acc.mean(0).tolist(),'root_correct':acc.int().tolist()},'arms':outputs,
            'evidence':'PUBLIC_DEVELOPMENT_ONLY','unit':'independent training seed, nested readout graphs',
            'selection':'one adaptively reused dev set; readout scored after continuation; no sealed confirmation'}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',type=int,nargs='+',default=[71,72,73])
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    t=time.monotonic()
    r=[run(s) for s in a.seeds]
    with a.out.open('x') as f:
        json.dump({'runs':r,'elapsed_seconds':time.monotonic()-t},f,allow_nan=False)
