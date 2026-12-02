"""Paired direct-readout sweeps of tied explicit-attention decoders."""
import copy
import resource
import time

import torch
from torch import nn

from research_gym.nocot_recurrence_01.native_contract import tensor_state_hash

DEPTHS = (1, 2, 3, 4, 6, 8, 16)


class Product(nn.Module):
    def __init__(self, v, u, bias):
        super().__init__()
        self.register_buffer('v', v.contiguous())
        self.register_buffer('u', u.contiguous())
        self.register_buffer('bias', bias)

    def forward(self, x):
        out = (x @ self.v) @ self.u
        return out if self.bias is None else out + self.bias


def interventions(model, v, u, seed):
    linear = model.blocks[0].mlp[2]
    weight = linear.weight.detach()
    bias = None if linear.bias is None else linear.bias.detach()
    rng = torch.Generator().manual_seed(seed)
    rank = min(8, v.shape[1] // 2)
    idx = (v.norm(dim=0) * u.norm(dim=1)).argsort(descending=True, stable=True)
    rand = torch.randperm(v.shape[1], generator=rng)[:rank]
    shuffled = idx.roll(v.shape[1] // 2)[:rank]
    q = torch.linalg.qr(torch.randn(v.shape[1], v.shape[1], generator=rng)).Q
    vr, ur = v @ q, q.T @ u
    rot = (vr.norm(dim=0)*ur.norm(dim=1)).argsort(descending=True)[:rank]
    scale = torch.linspace(.5, 2, v.shape[1])
    left, s, right = torch.linalg.svd(weight, full_matrices=False)
    def dense(w):
        result = copy.deepcopy(linear)
        result.weight = nn.Parameter(w, requires_grad=False)
        return result
    selected = idx[:rank]
    reconstructed = v @ u
    return {
        'dense': linear,
        'identity_sham': dense((reconstructed + (weight.T - reconstructed)).T),
        'bpd_reconstruction': Product(v, u, bias),
        'bpd_keep': Product(v[:, selected], u[selected], bias),
        'bpd_ablate': dense(weight - (v[:, selected] @ u[selected]).T),
        'random_keep': Product(v[:, rand], u[rand], bias),
        'random_ablate': dense(weight - (v[:, rand] @ u[rand]).T),
        'shuffled_keep': Product(v[:, shuffled], u[shuffled], bias),
        'svd_keep': Product(right[:rank].T, s[:rank,None]*left[:,:rank].T, bias),
        'rotated_keep': Product(vr[:,rot], ur[rot], bias),
        'rescaled_keep': Product((v*scale)[:,selected], (u/scale[:,None])[selected], bias),
        'reset': linear,
        'adaptive': linear,
    }, {'selected': selected.tolist(), 'random': rand.tolist(), 'shuffled': shuffled.tolist(),
        'components': v.shape[1], 'rank': rank, 'relative_frobenius_error':
        float((weight.T-reconstructed).norm()/weight.norm())}


@torch.no_grad()
def sweep(model, roots, v, u, seed, *, trace=False):
    from research_gym.neural.schedule_executor import StopSchedule
    original = model.blocks[0].mlp[2]
    before = tensor_state_hash(model)
    arms, factors = interventions(model, v.detach(), u.detach(), seed)
    if trace:
        arms.update(trace=original, filler=original)
    rows = []
    for arm, transform in arms.items():
        model.blocks[0].mlp[2] = transform
        for root, prompt, answer in roots:
            for depth in DEPTHS:
                visits = []
                def count(_block, args, _output):
                    visits.append(args[0].shape[1])
                hook = model.blocks[0].register_forward_hook(count)
                start = time.perf_counter()
                generated = []
                tokens = prompt
                def control(ctx):
                    if arm == 'reset' and ctx.visit < depth - 1:
                        return initial
                    if arm == 'adaptive' and ctx.visit + 1 < depth:
                        confidence = model.lens(ctx.after[:, -1:]).softmax(-1).max()
                        if confidence >= .9:
                            raise StopSchedule()
                try:
                    if arm == 'reset':
                        initial = model.embed(tokens)
                    for step in range(3 if arm in ('trace','filler') else 1):
                        output = model(tokens, depth_visits=depth,
                            visit_hook=control if arm in ('adaptive', 'reset') else None)
                        pred = output.logits[0,-1].argmax().item()
                        token = 72 if arm == 'filler' and step < 2 else pred
                        generated.append(token)
                        tokens = torch.cat([tokens, tokens.new_tensor([[token]])], dim=1)
                finally:
                    hook.remove()
                latency = (time.perf_counter()-start)*1000
                if not (1 <= len(visits) <= depth*len(generated)) or (arm != 'adaptive' and len(visits) != depth*len(generated)):
                    raise AssertionError('physical visit mismatch')
                h = model.hidden_size
                # Core matrix products, ignoring embeddings, readout and pointwise operations.
                flops = sum(24*t*h*h + 4*t*t*h for t in visits)
                retained = None
                if isinstance(transform, Product):
                    k = transform.v.shape[1]
                    retained = k
                    flops += sum(2*t*(5*h*k-4*h*h) for t in visits)
                rows.append(dict(root=root, arm=arm, depth=depth, visits=len(visits),
                    generated=generated, forced_tokens=2 if arm == 'filler' else 0,
                    generated_tokens=len(generated)-(2 if arm == 'filler' else 0),
                    executed_positions=sum(visits), core_matmul_flops=flops, retained_rank=retained,
                    latency_ms=latency, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    target=answer, prediction=pred, correct=pred==answer))
    model.blocks[0].mlp[2] = original
    assert tensor_state_hash(model) == before
    cells = {(r['arm'],r['root'],r['depth']):r['prediction'] for r in rows}
    for root, _, _ in roots:
        for d in DEPTHS:
            assert cells['identity_sham',root,d] == cells['dense',root,d]
            assert cells['rescaled_keep',root,d] == cells['bpd_keep',root,d]
            assert cells['reset',root,d] == cells['dense',root,1]
    return rows, factors
