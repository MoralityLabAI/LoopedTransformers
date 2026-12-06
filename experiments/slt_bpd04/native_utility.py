"""Bounded local native gradient-utility interface, independent of model loader.

Caller supplies real full-prefix native logits and free-run verifier callbacks.
This module never downloads weights or calls a provider. It does not assert
that an arbitrary packed kernel implements the correct backward.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import Counter
import hashlib,json,math
import torch
from torch import nn
import torch.nn.functional as F
from .objective import grads,norm,dot,combine,mix_credit,probe_updates

class SharedDenseLoRA(nn.Module):
    """One actual dense projection adapter object, reused across visits."""
    def __init__(self,base,rank=4,seed=111):
        super().__init__()
        if not isinstance(base,nn.Linear) or not 1<=rank<=min(base.in_features,base.out_features):raise ValueError("supported dense linear required")
        self.base=base
        for p in base.parameters():p.requires_grad_(False)
        g=torch.Generator().manual_seed(seed)
        self.A=nn.Parameter((torch.randn(base.in_features,rank,generator=g)*.02).to(base.weight.device))
        self.B=nn.Parameter(torch.zeros(rank,base.out_features,dtype=torch.float32,device=base.weight.device))
        self.enabled=True
    def forward(self,x):
        y=self.base(x)
        if not self.enabled:return y
        return y+((x.float()@self.A)@self.B).to(y.dtype)
    def leaves(self):return (self.A,self.B)

def bind_dense(model,parent,field,*,rank=4,seed=111):
    """Freeze the base model and install one LoRA; caller owns site identity."""
    for p in model.parameters():p.requires_grad_(False)
    model.eval()
    old=getattr(parent,field)
    a=SharedDenseLoRA(old,rank,seed);setattr(parent,field,a)
    if {id(p) for p in model.parameters() if p.requires_grad}!={id(p) for p in a.leaves()}:
        setattr(parent,field,old);raise ValueError("trainable parameter binding failed")
    return a

@dataclass(frozen=True)
class Prefix:
    root_id:str
    token_ids:tuple[int,...]
    target:int
    def __post_init__(self):
        if not self.root_id or not isinstance(self.token_ids,tuple) or not self.token_ids or any(type(i)is not int or i<0 for i in (*self.token_ids,self.target)):raise ValueError("invalid native prefix")
    def digest(self):
        return hashlib.sha256(json.dumps([self.root_id,self.token_ids,self.target],separators=(",",":")).encode()).hexdigest()

@dataclass(frozen=True)
class ReferenceBank:
    rows:tuple[Prefix,...]
    logits:tuple[torch.Tensor,...]
    identity_sha256:str
    digest:str

def _digest(rows,logits,identity):
    h=hashlib.sha256(identity.encode())
    for r,v in zip(rows,logits,strict=True):
        h.update(r.digest().encode());h.update(str(tuple(v.shape)).encode());h.update(v.contiguous().numpy().tobytes())
    return h.hexdigest()

def _logits(forward,row):
    z=forward(row)
    if z.ndim==2 and z.shape[0]==1:z=z[0]
    if z.ndim!=1 or not torch.isfinite(z).all() or row.target>=len(z):raise ValueError("expected actual full-vocab next-token logits")
    return z.float()

def _rows(rows):
    rows=tuple(rows)
    if not rows or any(not isinstance(r,Prefix) for r in rows) or len({r.digest() for r in rows})!=len(rows):raise ValueError("unique native prefixes required")
    return rows

def root_weights(rows):
    counts=Counter(r.root_id for r in rows)
    return [1/(len(counts)*counts[r.root_id]) for r in rows]

def capture_reference(forward,adapter,rows,*,identity_sha256,cap_bytes=64*1024**2):
    """Exact full teacher distributions at a fixed prefix roster, stored on CPU.

    No duplicate base model, no sampled-logprob substitution, no top-k KL.
    Caller attests identity includes native base, head, tokenizer and read sites.
    """
    rows=_rows(rows)
    if len(identity_sha256)!=64 or any(c not in "0123456789abcdef" for c in identity_sha256) or type(cap_bytes)is not int or cap_bytes<1:raise ValueError("identity/bank cap")
    old=adapter.enabled;adapter.enabled=False;logits=[];used=0;vocab=None
    try:
        with torch.no_grad():
            for r in rows:
                z=_logits(forward,r).detach().cpu().contiguous()
                if vocab is None:vocab=len(z)
                if len(z)!=vocab:raise ValueError("native vocabulary changed")
                used+=z.numel()*z.element_size()
                if used>cap_bytes:raise ValueError("reference bank memory cap")
                logits.append(z.clone())
    finally:adapter.enabled=old
    logits=tuple(logits);return ReferenceBank(rows,logits,identity_sha256,_digest(rows,logits,identity_sha256))

def check_bank(bank,identity):
    if bank.identity_sha256!=identity or _digest(bank.rows,bank.logits,identity)!=bank.digest:raise ValueError("reference bank identity or bytes changed")

def _ce(forward,row):
    z=_logits(forward,row);return F.cross_entropy(z[None],torch.tensor([row.target],device=z.device))

def _kl(z,b):
    if z.shape!=b.shape:raise ValueError("teacher/student vocabulary differs")
    p=b.to(z.device).log_softmax(-1);return (p.exp()*(p-z.log_softmax(-1))).sum()

def stream_grad(rows,params,loss_at):
    """One native prefix graph at a time, root-balanced exact gradient sum."""
    rows=_rows(rows);w=root_weights(rows);out=[torch.zeros_like(p) for p in params];val=0.
    for r,weight in zip(rows,w):
        l=loss_at(r)
        if l.ndim!=0 or not torch.isfinite(l) or not l.requires_grad:raise ValueError("detached/nonfinite native loss")
        g=grads(l,params);val+=weight*float(l.detach())
        for x,y in zip(out,g):x.add_(y,alpha=weight)
    return tuple(out),val

def measure(forward,task_rows,bank,*,identity,free_score,stop_ids):
    """Teacher-forced metrics plus an independently verified free-run score."""
    check_bank(bank,identity);rows=_rows(task_rows);loss=sum(w*float(_ce(forward,r)) for r,w in zip(rows,root_weights(rows)))
    by={};early={};stop_ids=tuple(sorted(set(stop_ids)))
    if not stop_ids or any(type(i)is not int or i<0 for i in stop_ids):raise ValueError("actual tokenizer stop token IDs required")
    for r,b in zip(bank.rows,bank.logits):
        z=_logits(forward,r)
        if max(stop_ids)>=len(z):raise ValueError("stop ID outside vocabulary")
        k=max(0.,float(_kl(z,b)));by.setdefault(r.root_id,[]).append(k)
        if r.target not in stop_ids:
            p=z.softmax(-1)[list(stop_ids)].sum();q=b.softmax(-1)[list(stop_ids)].sum().to(p.device)
            early.setdefault(r.root_id,[]).append(max(0.,float(p-q)))
    if not early:raise ValueError("no pre-stop reference prefixes")
    root_kl=[sum(v)/len(v) for v in by.values()];root_early=[sum(v)/len(v) for v in early.values()]
    free=free_score()
    if not isinstance(free,dict) or "accuracy" not in free or not math.isfinite(free["accuracy"]) or not 0<=free["accuracy"]<=1:raise ValueError("actual free-run verifier score required")
    return {"task_nll":loss,"mean_kl":sum(root_kl)/len(root_kl),"worst_root_kl":max(root_kl),
        "mean_early_stop_excess":sum(root_early)/len(root_early),"free":free}

def gradient_path_smoke(forward,adapter,row,*,minimum_visits=2):
    """Check the actual reused module outputs receive terminal cotangents."""
    outputs=[]
    def hook(_m,_args,out):
        if not torch.is_tensor(out) or not out.requires_grad:raise ValueError("detached native invocation")
        outputs.append(out)
    handle=adapter.register_forward_hook(hook)
    try:
        loss=_ce(forward,row)
        if not loss.requires_grad:raise ValueError("detached native terminal loss")
        if len(outputs)<minimum_visits or len({id(v) for v in outputs})!=len(outputs):raise ValueError("native invocation roster")
        p=adapter.leaves();g=torch.autograd.grad(loss,(*p,*outputs),allow_unused=True)
        if any(v is None or not torch.isfinite(v).all() for v in g[len(p):]):raise ValueError("missing native downstream cotangent")
        leaf=tuple(torch.zeros_like(x) if y is None else y for x,y in zip(p,g[:len(p)]))
        sizes=[float(v.detach().float().norm()) for v in g[len(p):]]
        if norm(leaf)<=1e-12 or sizes[0]<=1e-12:raise ValueError("no early/native gradient support")
        return {"visits":len(outputs),"per_visit_output_cotangent_norm":sizes,"adapter_gradient_norm":norm(leaf),"scope":"local autograd path smoke only; independent full-tape/replay and finite difference still required"}
    finally:handle.remove()

def utility_trials(forward,adapter,*,identity,task_rows,retention_train,auxiliaries,
                   calibration_tasks,calibration_bank,free_score,stop_ids,radius,
                   beta=2.,gammas=(.1,.3),limits,coefficient_cap=20.,qualified_backward=False):
    """Frozen-parameter measured finite updates; all candidates roll back.

    auxiliaries maps arm name to (fresh root prefix rows, scalar loss_at).
    A frozen lens must remain differentiable in its actual native inputs.
    All aux arms have the same root/prefix roster. For state-credit sign
    permutation use genuinely paired loss callbacks. For lens controls
    use shuffled labels/visits, not negative CE by default.
    """
    if qualified_backward is not True:raise ValueError("qualified actual native backward required")
    if not adapter.enabled or not math.isfinite(beta) or beta<0:raise ValueError("adapter/beta")
    check_bank(retention_train,identity);check_bank(calibration_bank,identity)
    task_rows=_rows(task_rows);calibration_tasks=_rows(calibration_tasks)
    train_roots={r.root_id for r in (*task_rows,*retention_train.rows)}
    cal_roots={r.root_id for r in (*calibration_tasks,*calibration_bank.rows)}
    if train_roots&cal_roots:raise ValueError("calibration root exposure")
    train_prefix={r.token_ids for r in (*task_rows,*retention_train.rows)};cal_prefix={r.token_ids for r in (*calibration_tasks,*calibration_bank.rows)}
    if train_prefix&cal_prefix:raise ValueError("calibration prefix exposure")
    if set(limits)!={"mean_kl","worst_root_kl","early_stop_excess","retention_drop"} or any(not math.isfinite(v) or v<0 for v in limits.values()):raise ValueError("preregistered retention thresholds required")
    if any(not 0<g<=1 for g in gammas) or len(set(gammas))!=len(gammas):raise ValueError("gradient ratio roster")
    params=adapter.leaves()
    gt,task=stream_grad(task_rows,params,lambda r:_ce(forward,r))
    by={r.digest():b for r,b in zip(retention_train.rows,retention_train.logits)}
    gr,kl=stream_grad(retention_train.rows,params,lambda r:_kl(_logits(forward,r),by[r.digest()]))
    anchor=combine(gt,gr,beta)
    def judge():return measure(forward,calibration_tasks,calibration_bank,identity=identity,free_score=free_score,stop_ids=stop_ids)
    with torch.no_grad():initial=judge()
    if initial["mean_kl"]>limits["mean_kl"] or initial["worst_root_kl"]>limits["worst_root_kl"]:raise ValueError("initial reference mismatch")
    def admit(v):
        return v["mean_kl"]<=limits["mean_kl"] and v["worst_root_kl"]<=limits["worst_root_kl"] and v["mean_early_stop_excess"]<=limits["early_stop_excess"] and v["free"]["accuracy"]>=initial["free"]["accuracy"]-limits["retention_drop"]
    report={"scope":"local finite parameter trials; no committed update","identity":identity,"task_grad_norm":norm(gt),
        "retention_grad_norm":norm(gr),"anchor_norm":norm(anchor),"task_loss":task,"retention_kl":kl,"baseline":initial,
        "radius":radius,"beta":beta,"limits":dict(limits),"arms":{}}
    report["arms"]["task_only"]=probe_updates(params,gt,radius,judge,admit,commit=False)
    report["arms"]["task_retention"]=probe_updates(params,anchor,radius,judge,admit,commit=False)
    roster=None
    for name,(rows,loss_at) in auxiliaries.items():
        rows=_rows(rows);ids=[r.digest() for r in rows]
        if any(r.root_id in cal_roots or r.token_ids in cal_prefix for r in rows):raise ValueError("auxiliary exposure")
        if roster is None:roster=ids
        if ids!=roster:raise ValueError("unmatched auxiliary prefix roster")
        ga,value=stream_grad(rows,params,loss_at)
        for gamma in gammas:
            direction,mix=mix_credit(anchor,ga,gamma=gamma,cap=coefficient_cap)
            k=f"{name}/{gamma}"
            record=probe_updates(params,direction,radius,judge,admit,commit=False) if mix["status"]!="unsupported" else None
            comparisons=[]
            if record is not None:
                control={t["scale"]:t for t in report["arms"]["task_retention"]["trials"]}
                for t in record["trials"]:
                    if t["scale"] in control:
                        c=control[t["scale"]]
                        comparisons.append({"scale":t["scale"],"both_admitted":bool(t["admitted"] and c["admitted"]),
                            "calibration_task_nll_gain":c["metrics"]["task_nll"]-t["metrics"]["task_nll"],
                            "calibration_retention_accuracy_difference":t["metrics"]["free"]["accuracy"]-c["metrics"]["free"]["accuracy"],
                            "delivered_norm_difference":t["delivered_norm"]-c["delivered_norm"]})
            report["arms"][k]={"gradient_budget":mix,"task_dot":dot(gt,ga),"aux_loss":value,"finite_trials":record,
                "matched_radius_comparisons":comparisons,"scope":"calibration direction screen only; no selection or commit"}
    return report
