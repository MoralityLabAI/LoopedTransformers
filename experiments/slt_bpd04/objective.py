"""Local PyTorch retention objective and exact finite-update trials.

All targets are external verified labels or frozen teacher distributions.
No assumptions about Tinker gradient APIs or a native reversible inverse.
"""
from __future__ import annotations
import math
import random
import torch
import torch.nn.functional as F

def token_losses(logits,targets,mask):
    if logits.shape[:-1]!=targets.shape or targets.shape!=mask.shape or mask.dtype!=torch.bool or not mask.any():raise ValueError("invalid aligned token bank")
    if not torch.isfinite(logits).all():raise ValueError("nonfinite logits")
    return F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),targets.masked_fill(~mask,0).reshape(-1),reduction="none").reshape_as(targets)

def weighted_ce(logits,targets,mask,weights=None):
    loss=token_losses(logits,targets,mask)
    w=mask.to(loss.dtype) if weights is None else weights.to(loss.dtype)*mask
    if w.shape!=loss.shape or not torch.isfinite(w).all() or (w<0).any() or float(w.sum())<=0:raise ValueError("invalid supervision weights")
    return (loss*w).sum()/w.sum()

def credit_loss(logits,targets,mask,positions,d):
    """Antisymmetric credit term C-U. S-U is its exact negative.

    The denominator is the SAME uniform supervised token mass. positions
    are target-token indices, not preceding input-token indices.
    """
    L=token_losses(logits,targets,mask)
    if L.ndim!=2 or positions.shape!=(len(L),2) or positions.dtype!=torch.long or d.shape!=(len(L),):raise ValueError("credit geometry")
    if not torch.isfinite(d).all() or (d.abs()>.5).any() or (positions<0).any() or (positions>=L.shape[1]).any() or (positions[:,0]==positions[:,1]).any() or not mask.gather(1,positions).all():raise ValueError("invalid credit support")
    a,b=L.gather(1,positions).unbind(1)
    return (d.detach()*(a-b)).sum()/mask.sum()

def retention_kl(student,teacher,mask,*,root_index=None):
    """Exact categorical KL(base||student) on complete frozen base prefixes.

    Teacher probabilities are detached, and prompt/padding positions excluded.
    With root_index, average tokens within roots then average roots.
    This is a teacher-forced distributional quantity, not free-rollout accuracy.
    """
    if student.shape!=teacher.shape or student.shape[:-1]!=mask.shape or mask.dtype!=torch.bool or student.ndim!=3 or not mask.any():raise ValueError("retention bank geometry")
    if not torch.isfinite(student).all() or not torch.isfinite(teacher).all():raise ValueError("nonfinite retention logits")
    base=teacher.detach().float().log_softmax(-1);new=student.float().log_softmax(-1)
    values=(base.exp()*(base-new)).sum(-1)*mask
    if root_index is None:return values.sum()/mask.sum(),None
    if root_index.shape!=(len(mask),) or root_index.dtype!=torch.long:raise ValueError("invalid root index")
    roots=torch.unique(root_index,sorted=True)
    rows=[]
    for r in roots:
        pick=root_index==r
        if not mask[pick].any():raise ValueError("empty root")
        rows.append(values[pick].sum()/mask[pick].sum())
    v=torch.stack(rows)
    return v.mean(),v

def grads(loss,parameters,*,retain_graph=False):
    p=tuple(parameters)
    if not p or len({id(x) for x in p})!=len(p) or any(not x.is_leaf or not x.requires_grad for x in p):raise ValueError("unique trainable leaves required")
    g=torch.autograd.grad(loss,p,allow_unused=True,retain_graph=retain_graph)
    z=tuple(torch.zeros_like(x) if a is None else a.detach() for x,a in zip(p,g))
    if not all(torch.isfinite(x).all() for x in z):raise ValueError("nonfinite gradient")
    return z

def dot(a,b):
    if not a or len(a)!=len(b) or any(x.shape!=y.shape or x.device!=y.device or not torch.isfinite(x).all() or not torch.isfinite(y).all() for x,y in zip(a,b)):raise ValueError("gradient mismatch")
    return math.fsum(float((x.detach().double()*y.detach().double()).sum()) for x,y in zip(a,b))
def norm(a):return math.sqrt(max(0.,dot(a,a)))
def combine(a,b,scale):
    if not math.isfinite(scale):raise ValueError("invalid gradient scale")
    dot(a,b)
    return tuple(x+scale*y for x,y in zip(a,b))

def mix_credit(anchor,credit,*,sign=1,gamma=.3,cap=20.,support=1e-10):
    """Control actual auxiliary gradient budget in the shared leaf space."""
    if sign not in (-1,0,1) or not 0<=gamma<=1 or not math.isfinite(cap) or cap<=0 or support<=0:raise ValueError("invalid credit budget")
    a,c=norm(anchor),norm(credit);alignment=dot(anchor,credit)
    if a<=support or c<=support:
        k=0.;status="unsupported"
    else:
        request=gamma*a/c;k=min(cap,request);status="capped" if k<request else "matched"
    if sign==0:k=0.;status="uniform"
    out=combine(anchor,credit,sign*k)
    return out,{"anchor_norm":a,"credit_norm":c,"dot":alignment,"cosine":alignment/(a*c) if a*c>0 else None,
                "coefficient":sign*k,"achieved_ratio":k*c/a if a>0 else 0.,"status":status}

def probe_updates(parameters,direction,radius,judge,admit,*,scales=(1.,.5,.25),commit=False,choose_largest=True):
    """Evaluate ALL declared norm-matched SGD directions and restore bytes.

    judge must be deterministic for the supplied RNG/reset context and may
    not mutate parameters, buffers, other model state or optimizer state.
    Caller owns cache resets, frozen-weight identity and actual CUDA parity.
    No optimizer state is used by this routine. If commit, apply the selected
    previously measured trial only after all probes finish. On any exception,
    restore initial parameter bytes and Python/Torch RNG states.
    """
    p=tuple(parameters);q=tuple(direction)
    if len(p)!=len(q) or not p or len({id(x) for x in p})!=len(p) or any(x.shape!=y.shape or x.device!=y.device or x.dtype!=y.dtype or not x.is_leaf or not x.requires_grad for x,y in zip(p,q)):raise ValueError("update geometry")
    if len({(x.device,x.untyped_storage().data_ptr()) for x in p})!=len(p):raise ValueError("parameter storage aliases")
    scales=tuple(float(s) for s in scales)
    if not math.isfinite(radius) or radius<=0 or not scales or len(set(scales))!=len(scales) or any(not math.isfinite(s) or not 0<s<=1 for s in scales):raise ValueError("invalid update ladder")
    n=norm(q);before=[x.detach().clone() for x in p];py=random.getstate();cpu=torch.get_rng_state()
    cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    def rng_reset():
        random.setstate(py);torch.set_rng_state(cpu)
        if cuda is not None:torch.cuda.set_rng_state_all(cuda)
    def restore():
        with torch.no_grad():
            for a,b in zip(p,before):a.copy_(b)
        if not all(torch.equal(x,y) for x,y in zip(p,before)):raise RuntimeError("rollback failed")
        rng_reset()
    def install(s):
        with torch.no_grad():
            for a,b,g in zip(p,before,q):a.copy_(b-g*(s*radius/max(n,1e-30)))
        if not all(torch.isfinite(x).all() for x in p):raise ValueError("nonfinite proposed update")
        return norm(tuple(x.detach()-y for x,y in zip(p,before)))
    trials=[];selected=None;delivered=0.
    try:
        if n<=1e-12:return {"direction_norm":n,"trials":[],"selected_scale":None,"delivered_norm":0.,"status":"zero_direction","rollback_verified":True}
        for s in scales:
            restore();actual=install(s)
            versions=[x._version for x in p]
            with torch.no_grad():value=judge()
            if versions!=[x._version for x in p]:raise ValueError("judge mutated trainable parameters")
            ok=bool(admit(value))
            trials.append({"scale":s,"requested_norm":radius*s,"delivered_norm":actual,"metrics":value,"admitted":ok})
        eligible=[t for t in trials if t["admitted"]]
        selected=max(eligible,key=lambda v:v["scale"]) if eligible and choose_largest else eligible[0] if eligible else None
    finally:restore()
    if commit and selected is not None:
        try:delivered=install(selected["scale"])
        except BaseException:restore();raise
        rng_reset()
        if not math.isclose(delivered,selected["delivered_norm"],rel_tol=1e-6,abs_tol=1e-8):
            restore();raise RuntimeError("committed update differs from measured trial")
    return {"direction_norm":n,"trials":trials,"selected_scale":None if selected is None else selected["scale"],
            "delivered_norm":delivered,"status":"committed" if commit and selected else "rejected" if selected is None else "probed","rollback_verified":True}
