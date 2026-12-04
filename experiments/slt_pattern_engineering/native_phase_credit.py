"""Pass-local physical credit for RSI-04's LoRALinear interface.

Read-only calibration: no model loading, no training, no checkpoint replay.
Caller supplies verified scalar loss callbacks, a qualified dictionary and
checkpoint/tokenizer/lineage custody, under the operator's resource cap.
"""
import torch
from torch import nn


def _dictionary(module, v, u):
    if not isinstance(module.base, nn.Linear):
        raise ValueError('expected frozen Linear base')
    w = module.base.weight
    if w.requires_grad or module.lora_a.shape[1] != w.shape[1] or module.lora_b.shape != (w.shape[0], module.lora_a.shape[0]):
        raise ValueError('invalid LoRA shapes or unfrozen base')
    if v.ndim != 2 or u.ndim != 2 or v.shape != (w.shape[1], u.shape[0]) or u.shape[1] != w.shape[0] or not u.shape[0]:
        raise ValueError('factor shape')
    v = v.detach().to(w.device, torch.float64)
    u = u.detach().to(w.device, torch.float64)
    vn, un = v.norm(dim=0), u.norm(dim=1)
    if not bool(torch.isfinite(v).all() and torch.isfinite(u).all() and (vn > 0).all() and (un > 0).all()):
        raise ValueError('invalid dictionary')
    v, u = v/vn, u/un[:, None]
    gram = (v.T@v)*(u@u.T)
    if int(torch.linalg.matrix_rank(gram, atol=1e-10, rtol=1e-10)) != gram.shape[0]:
        raise ValueError('dependent dictionary')
    return v, u, gram


def capture(model, module, v, u, loss_fn, calls):
    """Return scalar loss, full trainable gradients, and local physical credits.

    loss_fn() must execute the selected module exactly calls times in native
    forward order, with grad enabled and activation checkpointing disabled.
    Gradients refer to the FP32 adapter computation, with autograd's cast
    semantics. They are not finite BF16 intervention measurements.
    """
    if type(calls) is not int or calls < 1 or not any(m is module for m in model.modules()):
        raise ValueError('invalid call roster')
    params = tuple(p for p in model.parameters() if p.requires_grad)
    if not params:
        raise ValueError('no trainable parameters')
    tracked = tuple(model.parameters()) + tuple(model.buffers())
    versions = tuple(t._version for t in tracked)
    v, u, gram = _dictionary(module, v, u)
    rows, outputs = [], []

    def hook(_module, inputs, output):
        if len(outputs) >= calls or len(inputs) != 1 or not isinstance(output, torch.Tensor) or not output.requires_grad:
            raise ValueError('unexpected invocation or checkpoint replay')
        x = inputs[0]
        if x.shape[:-1] != output.shape[:-1] or x.shape[-1] != v.shape[0] or output.shape[-1] != u.shape[1]:
            raise ValueError('unexpected input/output shape')
        with torch.no_grad():
            rows.append(x.detach().float().reshape(-1, v.shape[0]).double()@v)
        outputs.append(output)

    handle = module.register_forward_hook(hook)
    try:
        loss = loss_fn()
        if loss.ndim or not bool(torch.isfinite(loss)) or len(outputs) != calls:
            raise ValueError('invalid loss or incomplete invocation roster')
        grads = torch.autograd.grad(loss, (*params, *outputs), allow_unused=True)
        if len(outputs) != calls or any(x is None for x in grads[len(params):]):
            raise ValueError('incomplete cotangent roster')
        if versions != tuple(t._version for t in tracked):
            raise ValueError('state changed during capture')
        current = tuple(model.parameters()) + tuple(model.buffers())
        if len(current) != len(tracked) or any(a is not b for a,b in zip(current, tracked)):
            raise ValueError('state identity changed during capture')
        flat = torch.cat([(torch.zeros_like(p) if g is None else g).detach().reshape(-1).float() for p,g in zip(params, grads)])
        with torch.no_grad():
            credit = torch.stack([(x*(a.detach().float().reshape(-1, u.shape[1]).double()@u.T)).sum(0) for x,a in zip(rows, grads[len(params):])])
        if not bool(torch.isfinite(flat).all() and torch.isfinite(credit).all()):
            raise ValueError('nonfinite credit')
        return float(loss.detach()), flat, credit, gram
    finally:
        handle.remove()


def phase_bank(model, module, v, u, anchor_fn, train_fn, depth, target_depth, shift):
    """Rank correct-phase, cyclic-shift, pooled and full-gradient scores.

    anchor_fn() returns a capability to maximize at target_depth. train_fn(r)
    returns verified CE at depth r (1-based), with exactly r invocations.
    The same supplied dictionary must be qualified at the current checkpoint.
    Full gradients use trainable adapter coordinates; local credit uses the
    physical effective-write metric. Neither substitutes for finite controls.
    """
    if type(depth) is not int or type(target_depth) is not int or not 2 <= depth <= target_depth or not 1 <= shift < depth:
        raise ValueError('invalid depth or shift')
    _, a, c, gram = capture(model, module, v, u, anchor_fn, target_depth)
    gs, hs, losses = [], [], []
    for r in range(1, depth+1):
        loss, g, h, _ = capture(model, module, v, u, lambda r=r: train_fn(r), r)
        gs.append(g);hs.append(h[-1]);losses.append(loss)
    c = c[:depth]
    h = torch.linalg.solve(gram, torch.stack(hs).T).T
    scores = dict(phase=-(c*h).sum(1), time_shift=-(c.roll(shift,0)*h).sum(1), pooled=-(c.mean(0)*h).sum(1), full=-(torch.stack(gs).double()@a.double()))
    mass = torch.arange(1, depth+1, device=c.device, dtype=c.dtype)
    mass /= mass.sum()
    weights = {}
    for name, score in scores.items():
        w = torch.empty_like(mass);w[score.argsort(stable=True)] = mass;weights[name] = w
    return dict(scores=scores, weights=weights, losses=losses, C=c, H=h)
