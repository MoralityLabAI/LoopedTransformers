"""Trained shared homogeneous recurrence under explicit phase scale accounting."""
from __future__ import annotations

import argparse
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path
import resource
import time

import numpy as np

ARMS = ('raw', 'global', 'ledger')
DEPTHS = (8, 9)
SEEDS = (103, 107, 109)
M = 39
STEPS = 200
ETA = 0.1
TRAIN_ROOTS = tuple(range(12001, 12009))
EVAL_ROOTS = tuple(range(12101, 12109))


def factors(m, depth, arm, dtype=np.float32):
    if type(m) is not int or not 1 <= m <= 1_000_000 or type(depth) is not int or not 1 <= depth <= 32:
        raise ValueError('unsupported m/depth')
    if arm not in ARMS:
        raise ValueError('unsupported arm')
    g = F(1, 2*m**3*(1+90*m**3))
    weights = (F(1,2), F(1,2), g)
    exact = [[weights[(p+t)%3] for p in range(3)] for t in range(depth)]
    products = tuple(math.prod(exact[t][p] for t in range(depth)) for p in range(3))
    raw = np.asarray(exact,dtype=np.float64)
    if arm == 'raw':
        return raw.astype(dtype), dtype(1), products
    if arm == 'ledger':
        return np.ones_like(raw,dtype=dtype), dtype(1), products
    lam = float(g/4)**(1/3)
    normalized = raw/lam
    end = 1/max(np.prod(normalized,axis=0))
    return normalized.astype(dtype), dtype(end), products


def dataset(roots, per_root):
    xs, ys, ids = [], [], []
    for root in roots:
        rng = np.random.default_rng(root)
        x = rng.standard_normal((per_root,3,4),dtype=np.float32)
        score = x[:,:,0] + .9*np.abs(x[:,:,1]) - .8*np.abs(x[:,:,2]) + .2*x[:,:,3]
        xs.append(x)
        ys.append((score>0).astype(np.float32))
        ids.extend([root]*per_root)
    return np.concatenate(xs), np.concatenate(ys), np.asarray(ids)


def init(seed):
    rng=np.random.default_rng(seed)
    return [rng.normal(0,.35,(4,8)).astype(np.float32),
            rng.normal(0,.25,(8,4)).astype(np.float32),
            rng.normal(0,.2,(4,)).astype(np.float32), np.zeros((),np.float32)]


def endpoint_head(head,endpoint):
    return head*endpoint


def forward(x, pars, gains, endpoint, *, keep=False):
    w1,w2,head,bias=pars
    z=x
    cache=[]
    for gain in gains:
        hidden=np.maximum(z@w1,0)
        if keep:
            cache.append((z,hidden,gain))
        z=(z+ETA*(hidden@w2))*gain[None,:,None]
    logits=(z@endpoint_head(head,endpoint))+bias
    return logits,z,cache


def loss_gradient(x,y,pars,gains,endpoint):
    logits,z,cache=forward(x,pars,gains,endpoint,keep=True)
    loss=float(np.mean(np.logaddexp(0,logits)-y*logits))
    sigmoid=1/(1+np.exp(-np.clip(logits,-80,80)))
    dlog=(sigmoid-y)/y.size
    w1,w2,head,_=pars
    gw1=np.zeros_like(w1);gw2=np.zeros_like(w2)
    gh=(z.reshape(-1,4).T@dlog.ravel())*endpoint
    gb=np.asarray(dlog.sum(),dtype=pars[3].dtype)
    dz=dlog[:,:,None]*endpoint_head(head,endpoint)
    for old,hidden,gain in reversed(cache):
        up=dz*gain[None,:,None]
        gw2+=ETA*(hidden.reshape(-1,8).T@up.reshape(-1,4))
        dh=(ETA*(up@w2.T))*(hidden>0)
        gw1+=old.reshape(-1,4).T@dh.reshape(-1,8)
        dz=up+dh@w1.T
    return loss,[gw1,gw2,gh,gb]


def fit(x,y,seed,m,depth,arm,steps=STEPS):
    pars=init(seed)
    first=[np.zeros_like(p) for p in pars]; second=[np.zeros_like(p) for p in pars]
    rng=np.random.default_rng(seed+3000)
    gains,end,_=factors(m,depth,arm)
    losses=[]
    for step in range(1,steps+1):
        batch=rng.integers(0,len(x),size=64)
        loss,grad=loss_gradient(x[batch],y[batch],pars,gains,end)
        losses.append(loss)
        norm=math.sqrt(sum(float(np.sum(g.astype(np.float64)**2)) for g in grad))
        if not math.isfinite(norm) or not math.isfinite(loss):
            raise ArithmeticError('nonfinite training')
        for i,g in enumerate(grad):
            g=g*min(1.,5/max(norm,1e-30))
            first[i]=.9*first[i]+.1*g
            second[i]=.999*second[i]+.001*g*g
            pars[i]=pars[i]-.015*(first[i]/(1-.9**step))/(np.sqrt(second[i]/(1-.999**step))+1e-8)
    if not all(np.isfinite(p).all() for p in pars):
        raise ArithmeticError('nonfinite weights')
    return pars,losses


def replay_frozen(x,pars,m,depth):
    pg,pe,products=factors(m,depth,'raw',np.float64)
    lg,le,_=factors(m,depth,'ledger',np.float64)
    p64=[p.astype(np.float64) for p in pars]
    _,raw64,_=forward(x.astype(np.float64),p64,pg,pe)
    _,ledger64,_=forward(x.astype(np.float64),p64,lg,le)
    _,raw32,_=forward(x,pars,*factors(m,depth,'raw')[:2])
    _,ledger32,_=forward(x,pars,*factors(m,depth,'ledger')[:2])
    physical_scale=np.asarray([float(p) for p in products])
    if not np.all(physical_scale>0):
        raise ArithmeticError('physical scale outside FP64 range')
    restored64=raw64/physical_scale[None,:,None]
    restored32=raw32.astype(np.float64)/physical_scale[None,:,None]
    logits=restored32@pars[2].astype(np.float64)+float(pars[3])
    err64=float(np.max(np.abs(restored64-ledger64)))
    if err64>1e-9*max(1.,float(np.max(np.abs(ledger64)))):
        raise AssertionError('homogeneous physical replay failed')
    return {'m':m,'depth':depth,'raw_zero_fraction_by_phase':np.mean(raw32==0,axis=(0,2)).tolist(),
            'raw64_normalized_max_error':err64,
            'raw32_oracle_restoration_mae_by_phase':np.mean(np.abs(restored32-ledger32),axis=(0,2)).tolist(),
            'physical_gain_log2':[math.log2(p.numerator)-math.log2(p.denominator) for p in products],
            'physical_gain_exact':[str(p) for p in products]},logits


def run(output):
    output.mkdir(parents=True,exist_ok=False)
    x,y,_=dataset(TRAIN_ROOTS,48)
    test,truth,roots=dataset(EVAL_ROOTS,64)
    results=[]; details=[]; replays=[]
    for depth in DEPTHS:
        for seed in SEEDS:
            for arm in ARMS:
                pars,losses=fit(x,y,seed,M,depth,arm)
                gains,end,products=factors(M,depth,arm)
                logits,_,_=forward(test,pars,gains,end)
                correct=(logits>0)==(truth>0)
                original=init(seed)
                core_update=math.sqrt(sum(float(np.sum((a-b).astype(np.float64)**2)) for a,b in zip(pars[:2],original[:2],strict=True)))
                results.append({'seed':seed,'depth':depth,'arm':arm,'accuracy':float(correct.mean()),
                                'phase_accuracy':correct.mean(axis=0).tolist(),'loss_first':losses[0],
                                'loss_last':losses[-1],'parameters':sum(p.size for p in pars),
                                'core_update_norm':core_update,'loss_history':losses,
                                'physical_gain_exact':[str(p) for p in products]})
                for index,(root,row,score,label) in enumerate(zip(roots,correct,logits,truth,strict=True)):
                    details.append({'root':int(root),'case_id':f'{root}-{index%64}',
                                    'seed':seed,'depth':depth,'arm':arm,
                                    'correct':row.tolist(),'logits':score.tolist(),'labels':label.tolist()})
                np.savez_compressed(output/f'weights-{depth}-{seed}-{arm}.npz',w1=pars[0],w2=pars[1],head=pars[2],bias=pars[3])
                if arm=='ledger':
                    for m in (M,1_000_000):
                        receipt,oracle_logits=replay_frozen(test,pars,m,depth)
                        receipt.update(seed=seed,oracle_accuracy=float(np.mean((oracle_logits>0)==(truth>0))))
                        replays.append(receipt)
    averages=[]
    for depth in DEPTHS:
        for arm in ARMS:
            subset=[r for r in results if r['depth']==depth and r['arm']==arm]
            averages.append({'depth':depth,'arm':arm,'accuracy':float(np.mean([r['accuracy'] for r in subset])),
                             'phase_accuracy':np.mean([r['phase_accuracy'] for r in subset],axis=0).tolist()})
    summary={'schema':'isp12.phase_pilot.v1','verdict':'development_only','unit':'synthetic root; seeds/depths/phases repeated',
             'n_units':len(EVAL_ROOTS),'n_cases_per_arm_seed_depth':int(truth.size),'train_roots':TRAIN_ROOTS,'eval_roots':EVAL_ROOTS,
             'initialization_seeds':SEEDS,'m':M,'depths':DEPTHS,'arms':ARMS,'training_updates':len(results)*STEPS,
             'parameter_count':results[0]['parameters'],'primary_contrast':'ledger versus common-scale terminal readout, depth 8',
             'physical_dose':'identical physical inputs and fixed weak-edge gains; task readout units differ; no causal intervention',
             'scientific_variation_floor':.05,'matched_sham_floor':None,'planned_comparisons':4,'actual_comparisons':4,
             'estimated_resolution_power':'pilot only; eight reused roots, no sealed confirmation or calibrated sham tail',
             'readout_selection_exposure':'fixed teacher and architecture; public sampled roots; no hidden checkpoint or heldout ARG-03-N',
             'causal_controls':'same parameters/depth/batches; depth divisible by 3; independent frozen physical replay and terminal oracle',
             'model_scope':'trained synthetic shared homogeneous RNN; no pretrained checkpoint or LLM inference',
             'averages':averages,'runs':results,'frozen_replays':replays,
             'numpy_version':np.__version__}
    (output/'cases.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in details))
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    resource.setrlimit(resource.RLIMIT_AS,(1024**3,1024**3))
    resource.setrlimit(resource.RLIMIT_CPU,(20,20))
    start=time.monotonic()
    summary=run(args.output)
    summary['seconds']=time.monotonic()-start
    summary['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    summary['source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.output.iterdir())}
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({k:summary[k] for k in ('averages','training_updates','seconds','peak_rss_mib','frozen_replays')},indent=2))


if __name__=='__main__':
    main()
