"""Cache-free, reversible pass-boundary instrumentation for pinned Inkling wrapper."""
from __future__ import annotations

import ast
from contextlib import contextmanager
import hashlib
import inspect
from pathlib import Path
import textwrap
import types

import numpy as np
import torch

UPSTREAM_BLOB = '3e47229929c3ddbd08d256d1a4fae559f56a3cc5'


class Mode:
    def __init__(self, right, left, eigenvalue, target=.2):
        self.right = np.asarray(right, dtype=np.float32)
        self.left = np.asarray(left, dtype=np.float32)
        if self.right.ndim != 1 or self.right.shape != self.left.shape:
            raise ValueError('invalid mode shape')
        if not np.isfinite(self.right).all() or not np.isfinite(self.left).all():
            raise ValueError('nonfinite mode')
        if not np.isclose(self.left @ self.right, 1., atol=1e-5):
            raise ValueError('left/right pairing must equal one')
        if not np.isfinite(eigenvalue) or eigenvalue >= -1 or not 0 < target < 1:
            raise ValueError('require unstable real negative mode and stable target')
        self.eigenvalue = float(eigenvalue)
        self.alpha = (1-target)/(1-eigenvalue)

    def apply(self, raw, previous):
        if raw.shape != previous.shape or raw.shape[-1] != len(self.right):
            raise RuntimeError('mode/bundle layout mismatch')
        left = torch.as_tensor(self.left, device=raw.device)
        right = torch.as_tensor(self.right, device=raw.device)
        residual = raw.float() - previous.float()
        delta = (self.alpha-1) * (residual @ left).unsqueeze(-1) * right
        return (raw.float() + delta).to(raw.dtype)


class Boundary:
    """Trace and optionally correct the *output* of pass 4 onward, before readers."""
    def __init__(self, mode=None, sample_tokens=16, capture_full=False):
        if sample_tokens < 1:
            raise ValueError('sample_tokens must be positive')
        self.mode = mode
        self.sample_tokens = sample_tokens
        self.capture_full = capture_full
        self.reset()

    def reset(self):
        self.previous = None
        self.prefix = None
        self.traces = []
        self.raw_traces = []
        self.realized_rms = []
        self.raw_prefix = []

    def visit(self, blocks, h, n_pre, r):
        if r != len(self.traces)+1 or h.ndim != 3 or h.shape[0] != 1:
            raise RuntimeError('require ordered passes and one unpadded prompt')
        cut = n_pre+1  # matches upstream message_input reader
        if blocks.ndim != 4 or blocks.shape[:2] != h.shape[:2] or blocks.shape[-1] != h.shape[-1] or blocks.shape[-2] < cut:
            raise RuntimeError('unexpected Inkling block layout')
        prefix = blocks[..., :cut, :]
        if r == 1:
            self.prefix = prefix.detach().clone()
        elif not torch.equal(prefix, self.prefix):
            raise RuntimeError('excluded block prefix changed across passes')
        tail = blocks[..., cut:, :]
        raw = torch.cat((tail.flatten(-2), h), dim=-1)
        if not torch.isfinite(raw).all():
            raise RuntimeError('nonfinite recurrent bundle')
        effective = raw
        if self.mode is not None and r >= 4:
            effective = self.mode.apply(raw, self.previous)
            if not torch.isfinite(effective).all():
                raise RuntimeError('nonfinite corrected bundle')
        if self.capture_full and r <= 3:
            self.raw_prefix.append(raw.detach().cpu().clone())
        self.realized_rms.append(float((effective.float()-raw.float()).square().mean().sqrt()))
        # Deterministic equally spaced token positions, including final token.
        t = effective.shape[1]
        ids = torch.linspace(0, t-1, min(t,self.sample_tokens), device=h.device).long()
        self.raw_traces.append(raw[0,ids].detach().float().cpu().numpy().copy())
        self.traces.append(effective[0,ids].detach().float().cpu().numpy().copy())
        self.previous = effective.detach().clone()
        if effective is raw:
            return blocks, h  # exact no-op, no dtype conversion on prefix
        return torch.cat((prefix, effective[..., :-h.shape[-1]].reshape_as(tail)), dim=-2), effective[..., -h.shape[-1]:].contiguous()


def _visit(pass_expr):
    return ast.parse(f'blocks, h = _lfp_boundary.visit(blocks, h, n_pre, {pass_expr})').body[0]


def patch_forward(original, controller, depth):
    """Instrument two precisely located loops; reject a changed wrapper layout."""
    fn = original.__func__
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    node = tree.body[0]
    if not isinstance(node, ast.FunctionDef) or node.name != 'custom_forward':
        raise RuntimeError('unexpected forward definition')
    def match(stmt, target, iterator):
        return isinstance(stmt, ast.For) and ast.unparse(stmt.target) == target and ast.unparse(stmt.iter) == iterator
    first = [i for i,s in enumerate(node.body) if match(s,'lidx','range(start_l, end_l)')]
    later = [i for i,s in enumerate(node.body) if match(s,'_loop_idx','range(1, cfg.num_passes)')]
    suffix = [i for i,s in enumerate(node.body) if match(s,'lidx','range(end_l, n_layers)')]
    if len(first)!=1 or len(later)!=1 or len(suffix)!=1 or later[0]!=first[0]+1 or suffix[0]!=later[0]+1:
        raise RuntimeError('loop boundary layout mismatch')
    node.body[later[0]].body.append(_visit('_loop_idx + 1'))
    node.body.insert(later[0], _visit('1'))
    scope = dict(fn.__globals__)
    scope.update(inspect.getclosurevars(fn).nonlocals)
    scope['_lfp_boundary'] = controller
    exec(compile(ast.fix_missing_locations(tree), '<lfp-boundary>', 'exec'), scope)
    instrumented = scope['custom_forward']
    signature = inspect.signature(original)
    def guarded(self, *args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        if bound.arguments.get('use_cache') is not False or bound.arguments.get('past_key_values') is not None:
            raise RuntimeError('LFP requires explicitly cache-free forward')
        mask = bound.arguments.get('attention_mask')
        if mask is not None and not bool((mask == 1).all()):
            raise RuntimeError('padded inputs unsupported')
        controller.reset()
        try:
            out = instrumented(self, *args, **kwargs)
            if len(controller.traces) != depth:
                raise RuntimeError('pass count mismatch')
            return out
        finally:
            controller.previous = None
            controller.prefix = None
    return types.MethodType(guarded, original.__self__)


@contextmanager
def install(model, depth, controller):
    """Restore original bound forward and config even on exceptions."""
    from rse_looper import looping
    source = Path(looping.__file__).read_bytes()
    blob = hashlib.sha1(b'blob '+str(len(source)).encode()+b'\0'+source).hexdigest()
    if blob != UPSTREAM_BLOB:
        raise RuntimeError('upstream looping.py differs from pinned blob')
    if not 1 <= depth <= 8:
        raise ValueError('depth outside bounded smoke range')
    decoder = model.model
    original = decoder.forward
    configs = {id(c):c for c in (decoder.config, model.config)}
    old = [(c,c.loop_num_passes) for c in configs.values()]
    try:
        looping.install_midstack_loop_forward(model, looping.LoopConfig(num_passes=depth))
        decoder.forward = patch_forward(decoder.forward, controller, depth)
        yield controller
    finally:
        decoder.forward = original
        for c,v in old:
            c.loop_num_passes = v


def secants(traces):
    """Pass x sampled-token x bundle; token rows are correlated within roots."""
    a, b = [], []
    for t in traces:
        t = np.asarray(t, dtype=np.float64)
        if t.ndim != 3 or t.shape[0] < 4 or not np.isfinite(t).all():
            raise ValueError('need at least four finite passes per root')
        d = np.diff(t, axis=0)
        a.append(d[:-1].reshape(-1,t.shape[-1]))
        b.append(d[1:].reshape(-1,t.shape[-1]))
    return np.concatenate(a), np.concatenate(b)


def fit_mode(train, dev, rank=8, residual_limit=.25, cond_limit=1e4):
    """Fit reduced tokenwise secant map, with disjoint development diagnostic."""
    if not 1 <= rank <= 16 or not train or not dev:
        raise ValueError('bounded rank and separate calibration/diagnostic roots required')
    a,b = secants(train)
    x,y = secants(dev)
    if len(a)>512 or a.shape[1]>65536:
        raise ValueError('calibration matrix exceeds smoke limit')
    _,s,vh = np.linalg.svd(a, full_matrices=False)
    k = min(rank, int((s > s[0]*1e-6).sum()))
    if k<1 or s[0]/s[k-1]>cond_limit:
        raise RuntimeError('poor calibration conditioning')
    basis = vh[:k].T
    w = np.linalg.lstsq(a@basis,b@basis,rcond=1e-6)[0].T
    vals,vecs = np.linalg.eig(w)
    i = int(np.argmin(vals.real))
    if abs(vals[i].imag)>1e-7 or vals[i].real>=-1.05 or np.linalg.cond(vecs)>cond_limit:
        raise RuntimeError('no resolved, well-conditioned negative mode')
    residual = float(np.linalg.norm(y-(x@basis@w.T)@basis.T)/max(np.linalg.norm(y),1e-12))
    if residual>residual_limit:
        raise RuntimeError(f'out-of-sample secant residual {residual:.4g} exceeds limit')
    r = (basis@vecs[:,i]).real
    l = (np.linalg.inv(vecs)[i]@basis.T).real
    mode = Mode(r,l,vals[i].real)
    return mode, {'rank':k,'condition':float(s[0]/s[k-1]),'eigenbasis_condition':float(np.linalg.cond(vecs)), 'lambda':mode.eigenvalue,'alpha':mode.alpha,'diagnostic_relative_residual':residual,'calibration_roots':len(train),'diagnostic_roots':len(dev),'calibration_rows':len(a),'diagnostic_rows':len(x),'scope':'tokenwise secant proxy; not full sequence Jacobian'}
