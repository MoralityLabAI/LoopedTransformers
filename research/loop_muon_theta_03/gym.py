"""LMT-03 public synthetic development gym; no external model downloads."""
import argparse
import copy
import hashlib
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'loop_muon_theta_02'))
from pilot02 import warm, frame, to_frame, from_frame, grad, normed, eval_arm
from pilot import DT, DIM, DOSE, batch, losses, nuclear, polar, ns

TRAIN_ROOTS = tuple(range(1200, 1212))
DEV_ROOTS = tuple(range(3300, 3324))
SMOKE_ROOTS = (3900,)
RANK = 16
SHORT = 4
BETA = .9
LR = .005
ARMS = ('raw_ns_ema', 'mean_now', 'robust_now', 'mean_ema', 'robust_ema')


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def maximin(gs, spectral, steps=32):
    a = gs.flatten(1)
    gmax = max((nuclear(x) if spectral else x.norm().item()) for x in gs)
    total = torch.zeros_like(gs[0])
    best = total.clone()
    lower, upper = 0., gmax
    if gmax == 0:
        return best, lower, upper
    p = torch.zeros(len(gs), dtype=gs.dtype, device=gs.device)
    eta = math.sqrt(2 * math.log(len(gs)) / steps) / gmax
    for t in range(1, steps + 1):
        g = (p.softmax(0) @ a).reshape_as(total)
        n = nuclear(g) if spectral else g.norm().item()
        upper = min(upper, n)
        d = (polar(g) if spectral else g / n) if n > 0 else torch.zeros_like(g)
        total += d
        avg = total / t
        score = (a @ avg.flatten()).min().item()
        if score > lower:
            best, lower = avg.clone(), score
        p -= eta * (a @ d.flatten())
    return best, lower, upper


def normal(g):
    scales = torch.linalg.svdvals(g).sum(-1).clamp_min(1e-12)
    return g / scales[:, None, None]


def basis(rows, rank=RANK):
    return torch.linalg.svd(rows.reshape(-1, DIM * DIM), full_matrices=False).Vh[:rank].T.contiguous()


def complete(short, candidates):
    """Fixed-rank, rank-preserving Gram-Schmidt; short history precedes prior."""
    cols = []
    for x in torch.cat((short, candidates), 1).T:
        v = x.clone()
        for _ in range(2):
            for q in cols:
                v -= (v @ q) * q
        if v.norm() > 1e-9:
            cols.append(v / v.norm())
        if len(cols) == RANK:
            return torch.stack(cols, 1)
    raise ValueError('insufficient independent columns')


def descriptor(w):
    s = torch.linalg.svdvals(w)
    return s / s.norm().clamp_min(1e-12)


def prior_bank():
    data = []
    for seed in TRAIN_ROOTS:
        model, hist = warm(seed)
        w = model.out.weight.detach()
        u, vh = frame(w)
        data.append((descriptor(w), to_frame(hist, u, vh)))
    return data


def chart_root(seed, bank, examples):
    model, hist = warm(seed)
    w = model.out.weight.detach().clone()
    u, vh = frame(w)
    order = sorted(range(len(bank)), key=lambda i: ((descriptor(w)-bank[i][0]).norm().item(), i))
    def transport(q):
        return from_frame(q.T.reshape(-1, DIM, DIM), u, vh).reshape(-1, DIM * DIM).T.contiguous()
    global_q = transport(basis(torch.cat([x[1] for x in bank])))
    near_q = transport(basis(torch.cat([bank[i][1] for i in order[:3]])))
    short = basis(hist[-SHORT:], SHORT)
    gen = torch.Generator().manual_seed(seed + 710000)
    rand = torch.linalg.qr(torch.randn(DIM*DIM, RANK, dtype=DT, generator=gen)).Q
    charts = {'random16': rand, 'aligned_global16': global_q, 'conditioned16': near_q,
              'short_random16': complete(short, rand), 'short_global16': complete(short, global_q),
              'short_conditioned16': complete(short, near_q), 'local_last16': basis(hist[-16:]),
              'local_all16': basis(hist)}
    train = batch(torch.Generator().manual_seed(seed+720000), examples)
    test = batch(torch.Generator().manual_seed(seed+730000), examples)
    g, _ = normed(grad(model, train))
    ref, scale = normed(grad(model, test))
    with torch.no_grad():
        base = losses(model, test)
    d, lo, hi = maximin(g, False, 256)
    results = {'full': {'lower': lo, 'upper': hi, **eval_arm(model, w, test, base, ref, scale, d, g)}}
    for name, q in charts.items():
        assert (q.T @ q - torch.eye(RANK, dtype=DT)).norm() < 1e-9
        z, lo, hi = maximin(g.flatten(1) @ q, False, 256)
        d = (q @ z).reshape_as(w)
        results[name] = {'lower': lo, 'upper': hi, **eval_arm(model, w, test, base, ref, scale, d, g)}
    return {'seed': seed, 'neighbors': [TRAIN_ROOTS[i] for i in order[:3]],
            'eval_base':base.tolist(),'eval_scale':scale.tolist(),'arms':results}


def to_device(b, device, dtype):
    return b[0].to(device=device, dtype=dtype), [y.to(device) for y in b[1]]


def endpoint(model, b):
    with torch.no_grad():
        logits = model(b[0])
        return {'ce': [torch.nn.functional.cross_entropy(z,y).item() for z,y in zip(logits,b[1])],
                'accuracy': [(z.argmax(-1)==y).float().mean().item() for z,y in zip(logits,b[1])]}


def moving_root(seed, device, steps, examples):
    initial, _ = warm(seed)
    initial = initial.float().to(device)
    test = to_device(batch(torch.Generator().manual_seed(seed+740000),1024),device,torch.float32)
    base = endpoint(initial, test)
    records = {}
    for arm in ARMS:
        model = copy.deepcopy(initial)
        w = model.out.weight
        other = [p for p in model.parameters() if p is not w]
        opt = torch.optim.AdamW(other, lr=.003)
        gen = torch.Generator().manual_seed(seed+750000)
        m = torch.zeros((3, DIM, DIM), device=device)
        gaps, max_norm, train_seconds, oracle_seconds = [], 0., 0., 0.
        sync(device)
        t0 = time.perf_counter()
        for _ in range(steps):
            b = to_device(batch(gen, examples), device, torch.float32)
            opt.zero_grad(set_to_none=True)
            ls = losses(model, b)
            raw = torch.stack([torch.autograd.grad(l,w,retain_graph=True)[0] for l in ls]).detach()
            ls.mean().backward()
            m = BETA * m + (1-BETA) * raw
            sync(device)
            tick = time.perf_counter()
            with torch.no_grad():
                if arm == 'raw_ns_ema':
                    d = ns(m.mean(0))
                    d /= torch.linalg.matrix_norm(d, ord=2).clamp_min(1e-12)
                else:
                    g = normal(m if arm.endswith('ema') else raw)
                    if arm.startswith('robust'):
                        d, lo, hi = maximin(g, True)
                        gaps.append(hi-lo)
                    else:
                        mean = g.mean(0)
                        d = polar(mean) if mean.norm() > 0 else torch.zeros_like(mean)
                max_norm = max(max_norm, torch.linalg.matrix_norm(d,ord=2).item())
                w.sub_(LR*d)
            sync(device)
            oracle_seconds += time.perf_counter()-tick
            opt.step()
            w.grad = None
        sync(device)
        train_seconds = time.perf_counter()-t0
        records[arm] = {**endpoint(model,test), 'max_op':max_norm,
                        'mean_gap':statistics.mean(gaps) if gaps else None,
                        'train_seconds':train_seconds,'oracle_seconds':oracle_seconds,
                        'train_examples':steps*examples,'gradient_calls':4*steps}
    return {'seed':seed,'baseline':base,'arms':records}


def summarize(rows, lane):
    arms = list(rows[0]['arms'])
    if lane == 'charts':
        score = lambda row,a: min(row['arms'][a]['eval_actual'])
        primary = [score(r,'short_conditioned16')-score(r,'short_random16') for r in rows]
        means = {a:statistics.mean(score(r,a) for r in rows) for a in arms}
        floor = .05
    else:
        score = lambda row,a: min(x-y for x,y in zip(row['baseline']['ce'],row['arms'][a]['ce']))
        primary = [min(x-y for x,y in zip(r['arms']['mean_ema']['ce'],r['arms']['robust_ema']['ce'])) for r in rows]
        means = {a:statistics.mean(score(r,a) for r in rows) for a in arms}
        floor = .02
    return {'n_roots':len(rows),'mean_scores':means,'primary_root_effects':primary,
            'primary_mean':statistics.mean(primary),'primary_sd':statistics.stdev(primary) if len(primary)>1 else None,
            'positive_roots':sum(x>0 for x in primary),'scientific_floor':floor,
            'verdict':'DEVELOPMENT_ONLY','confirmation_authorized':False}


def self_test():
    assert set(TRAIN_ROOTS).isdisjoint(DEV_ROOTS+SMOKE_ROOTS)
    assert set(DEV_ROOTS).isdisjoint(SMOKE_ROOTS)
    g = torch.tensor([[[1.,0.],[0.,0.]],[[-.75,0.],[0.,.25]]],dtype=DT)
    d, lo, hi = maximin(g, True, 4096)
    assert lo<=1/7+1e-12 and hi>=1/7-1e-12 and hi-lo<.03
    assert torch.linalg.matrix_norm(d,ord=2)<=1+1e-12
    d, lo, hi = maximin(torch.stack([g[0],-g[0]]), True)
    assert lo==hi==0
    q = torch.eye(DIM*DIM,dtype=DT)
    c = complete(q[:,:4],q[:,4:16])
    assert torch.equal(c,q[:,:16])
    x = torch.stack([g[0],g[1]])
    assert (torch.linalg.svdvals(normal(x)).sum(-1)-1).abs().max()<1e-12
    print('LMT-03 unit checks passed')


def source_hashes():
    root = Path(__file__).resolve().parent.parent
    files = ['loop_muon_theta_03/gym.py','loop_muon_theta_02/pilot02.py','loop_muon_theta_01/pilot.py']
    return {p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in files}


def audit(path):
    def read(name):
        return json.loads((path/name).read_text())
    m = read('manifest.json')
    assert m['study']=='LMT-03' and m['confirmation_authorized'] is False
    assert m['source_sha256']==source_hashes()
    assert tuple(m['roots'])==(SMOKE_ROOTS if m['smoke'] else DEV_ROOTS)
    assert tuple(m['train_roots'])==TRAIN_ROOTS
    assert m['lane'] in ('moving','charts') and m['device'] in ('cpu','cuda')
    assert (m['rank'],m['short'],m['beta'],m['lr'],m['dose'])==(RANK,SHORT,BETA,LR,DOSE)
    assert m['steps']==(2 if m['smoke'] else 128)
    assert m['examples']==(64 if m['smoke'] else (2048 if m['lane']=='charts' else 128))
    assert {p.name for p in path.glob('root-*.json')}=={f'root-{s}.json' for s in m['roots']}
    rows = [read(f'root-{s}.json') for s in m['roots']]
    for seed,r in zip(m['roots'],rows):
        assert r['seed']==seed
        if m['lane']=='charts':
            assert set(r['arms'])=={'full','random16','aligned_global16','conditioned16','short_random16',
                                   'short_global16','short_conditioned16','local_last16','local_all16'}
            assert len(r['neighbors'])==len(set(r['neighbors']))==3 and set(r['neighbors'])<=set(TRAIN_ROOTS)
            assert min(r['eval_scale'])>0
            for a in r['arms'].values():
                assert a['fro']<=1+1e-9 and a['lower']<=a['upper']+1e-9
                for base,after,scale,gain in zip(r['eval_base'],a['eval_loss_after'],r['eval_scale'],a['eval_actual'],strict=True):
                    assert math.isfinite(gain) and abs((base-after)/(DOSE*scale)-gain)<1e-10
        else:
            assert set(r['arms'])==set(ARMS)
            for a in r['arms'].values():
                assert a['max_op']<=1+1e-5
                assert a['train_examples']==m['steps']*m['examples'] and a['gradient_calls']==4*m['steps']
                assert len(a['ce'])==len(a['accuracy'])==3
                assert all(math.isfinite(x) and x>=0 for x in a['ce'])
                assert all(0<=x<=1 for x in a['accuracy'])
                assert 0<=a['oracle_seconds']<=a['train_seconds']
    assert read('summary.json')==summarize(rows,m['lane'])
    return {'status':'RECEIPT_AUDIT_PASSED','lane':m['lane'],'roots':len(rows),'smoke':m['smoke']}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--audit',type=Path,help='validate a completed receipt directory')
    p.add_argument('--lane',choices=['charts','moving'],default='charts')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--test-only',action='store_true')
    p.add_argument('--out',type=Path)
    a = p.parse_args()
    self_test()
    if a.test_only:
        return
    if a.audit:
        print(json.dumps(audit(a.audit),indent=2,allow_nan=False))
        return
    if a.out is None:
        p.error('--out required; existing receipts are never overwritten')
    if a.lane=='charts' and a.device!='cpu':
        p.error('charts lane is FP64 CPU only')
    if a.device=='cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable; no silent CPU fallback')
    torch.use_deterministic_algorithms(True)
    roots = SMOKE_ROOTS if a.smoke else DEV_ROOTS
    examples = 64 if a.smoke else (2048 if a.lane=='charts' else 128)
    steps = 2 if a.smoke else 128
    a.out.mkdir(parents=True,exist_ok=False)
    manifest = {'study':'LMT-03','lane':a.lane,'smoke':a.smoke,'roots':roots,'train_roots':TRAIN_ROOTS,
                'device':a.device,'torch':str(torch.__version__),'examples':examples,'steps':steps,
                'rank':RANK,'short':SHORT,'beta':BETA,'lr':LR,'dose':DOSE,'confirmation_authorized':False,
                'source_sha256':source_hashes(), 'cuda_version':torch.version.cuda,
                'device_name':torch.cuda.get_device_name() if a.device=='cuda' else 'cpu'}
    def write(path,obj):
        with path.open('x') as f:
            json.dump(obj,f,indent=2,allow_nan=False)
            f.write('\n')
    write(a.out/'manifest.json',manifest)
    bank = prior_bank() if a.lane=='charts' else None
    rows = []
    for seed in roots:
        row = chart_root(seed,bank,examples) if bank is not None else moving_root(seed,torch.device(a.device),steps,examples)
        write(a.out/f'root-{seed}.json',row)
        rows.append(row)
        print(seed,flush=True)
    write(a.out/'summary.json',summarize(rows,a.lane))
    print(json.dumps(audit(a.out),allow_nan=False))


if __name__=='__main__':
    main()
