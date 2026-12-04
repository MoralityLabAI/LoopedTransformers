"""WORKSPACE-01B: graph-disjoint, donor-specific recurrent subspace transport."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import random
import statistics

import torch
import torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
from experiments.spectral_state_cost_v0.spc04_trained_dynamics import (
    N_NODES, TRAIN_STEPS, new_model, weight_sha256,
)
from mechinterp.workspace01.run import (
    CALIBRATION, DEVELOPMENT, root_registry, fit_probe, match_tokens, normalize, digest,
)

SEEDS = (542101, 542102)
REGISTRY_SEED = 542201
N_CAL, N_DEV = 128, 64
RANK = N_NODES - 1
DOSE_FRACTION = 0.5
MIN_EFFECT = 0.2
ARMS = ("transport", "shuffled", "random_sham", "direct", "nonlinear", "raw_donor", "full_donor")


def registry(n_cal, n_dev):
    """Fresh permutation identities; fix starts and order before model fitting."""
    a, b = root_registry(CALIBRATION, DEVELOPMENT)
    excluded = {tuple(r["permutation"]) for r in a+b}
    seen = set(excluded)
    rng = random.Random(REGISTRY_SEED)
    roots = []
    while len(roots) < n_cal+n_dev:
        perm = tuple(rng.sample(range(N_NODES), N_NODES))
        if perm in seen:
            continue
        seen.add(perm)
        roots.append({"root_id": hashlib.sha256(bytes(perm)).hexdigest(),
                      "permutation": perm,
                      "order": rng.sample(range(N_NODES), N_NODES),
                      "starts": rng.sample(range(N_NODES), 2),
                      "split": "calibration" if len(roots)<n_cal else "development"})
    return roots[:n_cal], roots[n_cal:], seen


def oracle(perm, start):
    """Independent scalar recurrence from immutable graph and start."""
    hops = []
    for _ in range(3):
        start = perm[start]
        hops.append(start)
    return hops


def tokens_for(root, start):
    return torch.tensor([[v for src in root["order"]
                          for v in (src, root["permutation"][src])] + [start]])


def train_excluding(seed, excluded, steps):
    # Uniform sampling with replacement from exact finite complement.
    universe = torch.tensor([p for p in itertools.permutations(range(N_NODES))
                             if p not in excluded], dtype=torch.long)
    g = torch.Generator().manual_seed(seed+1000000)
    model = new_model(seed).train()
    init_sha = weight_sha256(model)
    optim = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.005)
    seen = set()
    last = None
    for _ in range(steps):
        ix = torch.randint(len(universe), (64,), generator=g)
        seen.update(ix.tolist())
        perm = universe[ix]
        order = torch.rand(64, N_NODES, generator=g).argsort(1)
        start = torch.randint(N_NODES, (64,), generator=g)
        tokens = torch.cat((torch.stack((order, perm.gather(1, order)), -1).reshape(64,-1),
                            start[:,None]), 1)
        targets = []
        cur = start
        for _ in range(3):
            cur = perm.gather(1,cur[:,None])[:,0]
            targets.append(cur)
        logits = model.readout(model(tokens,3))
        loss = F.cross_entropy(logits.reshape(-1,N_NODES), torch.stack(targets).flatten())
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optim.step()
        last = float(loss.detach())
    actual = [tuple(p) for p in universe[sorted(seen)].tolist()] if seen else []
    assert all(p not in excluded for p in actual)
    training = {"seed":seed,"steps":steps,"last_loss":last,"initial_sha256":init_sha,
                "trained_sha256":weight_sha256(model),
                "allowed_graph_count":len(universe),"seen_graph_count":len(actual),
                "seen_permutations":actual,"excluded_graph_count":len(excluded),
                "training_observer_development_intersection":0}
    model.eval().double()
    for p in model.parameters():
        p.requires_grad_(False)
    return model,training


def trace(model, root, start):
    tokens = tokens_for(root,start)
    edges = tokens[:,:2*N_NODES].reshape(1,N_NODES,2)
    e = torch.cat((model.tok(edges[...,0])+model.dst(edges[...,1]),
                   model.tok(tokens[:,2*N_NODES:])),1)
    e = e + model.pos(torch.arange(e.shape[1]))
    def step(h):
        h = model.inject(h)+e
        for block in model.core:
            h = block(h)
        return h
    with torch.no_grad():
        states = [torch.zeros_like(e)]
        for _ in range(3):
            states.append(step(states[-1]))
        gap = float((model(tokens,3)-torch.stack([h[:,-1] for h in states[1:]])).abs().max())
    if gap>1e-10:
        raise AssertionError("native recurrence mismatch")
    return step, states, gap


def basis(x,y):
    _,w,_ = fit_probe(x,y)
    # Only class-difference directions; no intercept or common logit.
    w = w - w.mean(1,keepdim=True)
    u,s,_ = torch.linalg.svd(w,full_matrices=False)
    if int((s>s[0]*1e-9).sum()) < RANK:
        raise ValueError("rank-deficient observer")
    return u[:,:RANK]


def fit_bases(model,cal):
    x1,x2,y1,y2 = [],[],[],[]
    for root in cal:
        for start in root["starts"]:
            _,s,_ = trace(model,root,start)
            y = oracle(root["permutation"],start)
            x1.append(s[1].flatten()); x2.append(s[2].flatten())
            y1.append(y[0]); y2.append(y[1])
    x1,x2,y1,y2 = torch.stack(x1),torch.stack(x2),torch.tensor(y1),torch.tensor(y2)
    shuffled = y1[torch.randperm(len(y1),generator=torch.Generator().manual_seed(REGISTRY_SEED+1))]
    return basis(x1,y1),basis(x2,y2),basis(x1,shuffled)


def project(u,d):
    return (u@(u.T@d.flatten())).reshape_as(d)


def jvp(step,h,v):
    return torch.autograd.functional.jvp(step,h,v,create_graph=False)[1]


def transported_basis(step,h,u):
    mat = torch.stack([jvp(step,h,u[:,i].reshape_as(h)).flatten()
                       for i in range(u.shape[1])],1)
    q,s,_ = torch.linalg.svd(mat,full_matrices=False)
    if int((s>s[0]*1e-9).sum())<RANK:
        raise ValueError("transport rank collapse")
    return q[:,:RANK]


def overlap(u,v):
    return float((u.T@v).square().sum()/RANK)


def evaluate(model,root,bases):
    u1,u2,us = bases
    receiver,donor = root["starts"]
    a,b = oracle(root["permutation"],receiver),oracle(root["permutation"],donor)
    assert all(x!=y for x,y in zip(a,b))
    step,r,gap = trace(model,root,receiver)
    _,d,donor_gap = trace(model,root,donor)
    dv1,dv2 = d[1]-r[1],d[2]-r[2]
    dose = DOSE_FRACTION*float(dv2.norm())
    if dose<=1e-12:
        raise ValueError("degenerate donor displacement")
    v1 = project(u1,dv1)
    transported = jvp(step,r[1],v1)
    candidate = normalize(transported,dose)
    rng = torch.Generator().manual_seed(int(root["root_id"][:12],16))
    random_v = torch.randn(candidate.shape,dtype=candidate.dtype,generator=rng)
    random_u,_ = torch.linalg.qr(torch.randn(u1.shape,dtype=u1.dtype,generator=rng))
    q = transported_basis(step,r[1],u1)
    qr = transported_basis(step,r[1],random_u)
    with torch.no_grad():
        nonlinear = step(r[1]+v1)-r[2]
        eta = .001
        central = (step(r[1]+eta*v1)-step(r[1]-eta*v1))/(2*eta)
        err = float((central-transported).norm()/transported.norm().clamp_min(1e-12))
        if err>1e-4:
            raise AssertionError(f"transport JVP failed {err}")
    dirs = {
        "transport":candidate,
        "shuffled":match_tokens(jvp(step,r[1],project(us,dv1)),candidate),
        "random_sham":match_tokens(random_v,candidate),
        "direct":normalize(project(u2,dv2),dose),
        "nonlinear":normalize(nonlinear,dose),
        "raw_donor":normalize(dv2,dose),
        "full_donor":dv2,
    }
    def outcome(z):
        return {"logits":z.tolist(),"donor_margin":float(z[b[-1]]-z[a[-1]]),
                "prediction":int(z.argmax()),"donor_hit":int(z.argmax())==b[-1],
                "receiver_hit":int(z.argmax())==a[-1]}
    with torch.no_grad():
        baseline = outcome(model.readout(r[3][:,-1])[0])
        donor_clean = outcome(model.readout(d[3][:,-1])[0])
        arms = {}
        for name,v in dirs.items():
            if name!="full_donor" and abs(float(v.norm())-dose)>1e-9*max(1.,dose):
                raise AssertionError("dose mismatch")
            arms[name]={"plus":outcome(model.readout(step(r[2]+v)[:,-1])[0]),
                        "minus":outcome(model.readout(step(r[2]-v)[:,-1])[0]),
                        "norm":float(v.norm()),"per_token_norm":v.norm(dim=-1)[0].tolist()}
    return {**root,"receiver_hops":a,"donor_hops":b,"forward_gap":max(gap,donor_gap),
            "baseline":baseline,"donor_clean":donor_clean,"arms":arms,
            "jvp_relative_error":err,"same_coordinate_overlap":overlap(u1,u2),
            "transported_overlap":overlap(q,u2),"random_transported_overlap":overlap(qr,u2)}


def summarize(rows):
    mean = statistics.mean
    def avg(key):
        return mean(r[key] for r in rows)
    controls = ("shuffled","random_sham")
    effects = {c:mean(r["arms"]["transport"]["plus"]["donor_margin"]-
                      r["arms"][c]["plus"]["donor_margin"] for r in rows) for c in controls}
    floor = max(abs(r["arms"][c]["plus"]["donor_margin"]-r["baseline"]["donor_margin"])
                for r in rows for c in controls)
    return {"receiver_clean_accuracy":mean(r["baseline"]["receiver_hit"] for r in rows),
            "donor_clean_accuracy":mean(r["donor_clean"]["donor_hit"] for r in rows),
            "plus_donor_hit":{a:mean(r["arms"][a]["plus"]["donor_hit"] for r in rows) for a in ARMS},
            "minus_donor_hit":{a:mean(r["arms"][a]["minus"]["donor_hit"] for r in rows) for a in ARMS},
            "plus_receiver_hit":{a:mean(r["arms"][a]["plus"]["receiver_hit"] for r in rows) for a in ARMS},
            "mean_transport_margin_minus_controls":effects,
            "provisional_floor":max(MIN_EFFECT,floor),
            "same_coordinate_overlap":avg("same_coordinate_overlap"),
            "transported_overlap":avg("transported_overlap"),
            "random_transported_overlap":avg("random_transported_overlap"),
            "max_jvp_relative_error":max(r["jvp_relative_error"] for r in rows)}


def run(smoke):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    cal,dev,excluded = registry(N_CAL,N_DEV)
    # Smoke uses small subsets but retains the identical training exclusion set.
    if smoke:
        cal,dev = cal[:32],dev[:3]
    reports = []
    for seed in (SEEDS[:1] if smoke else SEEDS):
        model,training = train_excluding(seed,excluded,0 if smoke else TRAIN_STEPS)
        with sdpa_kernel([SDPBackend.MATH]):
            bases = fit_bases(model,cal)
            rows = [evaluate(model,r,bases) for r in dev]
        reports.append({"training":training,"evaluation_weights_sha256":weight_sha256(model),
                        "summary":summarize(rows),"rows":rows})
    return {"campaign":"WORKSPACE-01B","phase":"untrained_smoke" if smoke else "development",
            "evidence_class":"instrument_smoke" if smoke else "development_pilot_only",
            "confirmation_roots_opened":0,"confirmation_authorized":False,
            "source_commit":os.getenv("GITHUB_SHA"),
            "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "torch_version":torch.__version__,"device":"cpu","external_api_calls":0,
            "registry_sha256":digest({"cal":cal,"dev":dev}),
            "calibration":cal,"development":dev,"excluded_graph_sha256":digest(sorted(excluded)),
            "rank":RANK,"dose_fraction":DOSE_FRACTION,"minimum_effect":MIN_EFFECT,
            "shared_dev_graphs_across_checkpoints":True,"reports":reports}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--out",required=True,type=Path)
    a = p.parse_args()
    result=run(a.smoke)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps([{"seed":v["training"]["seed"],**v["summary"]} for v in result["reports"]],
                     indent=2,allow_nan=False))


if __name__=="__main__":
    main()
