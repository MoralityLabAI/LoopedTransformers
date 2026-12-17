"""Fail-closed local-only Theta target chart preflight; no checkpoint download."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import torch

from pilot02 import warm, ROOTS

UPSTREAM = 'c9470aa79ac184383f16e84f5997c61d884c8668'
TARGET = 'out.weight'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_directory(root, manifest):
    if not root.is_dir() or not isinstance(manifest, dict) or not manifest:
        raise ValueError('nonempty local checkpoint directory and SHA-256 manifest required')
    files = {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}
    if files != set(manifest):
        raise ValueError('manifest must cover every checkpoint file exactly')
    for name, sha in manifest.items():
        if digest(root / name) != sha:
            raise ValueError(f'checkpoint hash mismatch: {name}')
    if not any(p.endswith('.safetensors') for p in files):
        raise ValueError('safetensors checkpoint required')
    if any(p.endswith(('.bin', '.pt', '.pth', '.pkl', '.pickle')) for p in files):
        raise ValueError('pickle-backed checkpoint files prohibited')


def select_target(state, window, key, full):
    keys = [k for k, v in state.items() if v.is_floating_point() and v.numel()]
    layer = keys.index(key)
    mask = window.mask & (window.pos[:, 0] == layer).unsqueeze(-1)
    rows = mask.any(-1).nonzero().flatten().to(full.device)
    indices = mask.flatten().nonzero().flatten().to(full.device)
    if indices.numel() != state[key].numel() or not len(rows):
        raise ValueError('target token coverage mismatch')
    if not torch.equal(window.pos[rows.cpu(), 1:],
                       window.pos[rows.cpu(), 1:][sorted(range(len(rows)), key=lambda i: tuple(window.pos[rows[i].item(), 1:].tolist()))]):
        raise ValueError('target token order mismatch')
    return rows, indices


def target_chart(full, rows, indices, shape, decode_tokens):
    # Optimize target latents only; other valid and padding latents stay frozen.
    z0 = full.index_select(0, rows).clone()
    def decode(z):
        tokens = decode_tokens(full.index_copy(0, rows, z)).to(z.device)
        return tokens.flatten().index_select(0, indices).reshape(shape)
    return z0, decode


def derivative_checks(decode, z, original, seed=3, tolerance=.1):
    g = torch.Generator(device=z.device).manual_seed(seed)
    v = torch.randn(z.shape, dtype=z.dtype, device=z.device, generator=g)
    v = v / v.norm()
    f0, jv = torch.func.jvp(decode, (z,), (v,))
    value, back = torch.func.vjp(decode, z)
    u = torch.randn(value.shape, dtype=value.dtype, device=value.device, generator=g)
    u = u / u.norm()
    jtu = back(u)[0]
    lhs, rhs = (u * jv).sum(), (jtu * v).sum()
    adjoint = abs((lhs-rhs).item()) / max(1e-7, abs(lhs.item()), abs(rhs.item()))
    eps = .01
    fd = (decode(z + eps*v) - decode(z - eps*v)) / (2*eps)
    relative = (fd-jv).norm().item() / max(1e-7, jv.norm().item())
    f1 = decode(z)
    zero = original + (f1-f0)
    deterministic = torch.equal(f1, f0) and torch.equal(value, f0)
    report = {'jvp_norm': jv.norm().item(), 'vjp_norm': jtu.norm().item(),
              'adjoint_relative_error': adjoint, 'finite_difference_relative_error': relative,
              'deterministic': deterministic, 'anchored_zero_exact': torch.equal(zero, original)}
    if (not all(torch.isfinite(x).all().item() for x in (f0,jv,jtu,fd)) or
            not deterministic or not report['anchored_zero_exact'] or jv.norm().item() <= 1e-7 or
            adjoint > tolerance or relative > tolerance):
        raise RuntimeError(f'derivative or anchored baseline gate failed: {report}')
    return report


def self_test():
    from types import SimpleNamespace
    full = torch.arange(24, dtype=torch.float64).reshape(4,6)/10
    window = SimpleNamespace(mask=torch.tensor([[1,1,1,0,0,0],[1,1,1,0,0,0],
                                                [1,1,0,0,0,0],[0,0,0,0,0,0]], dtype=torch.bool),
                             pos=torch.tensor([[0,0,0],[0,1,0],[1,0,0],[1,1,0]]))
    state = {TARGET:torch.ones(2,3,dtype=torch.float64), 'other':torch.ones(2,dtype=torch.float64)}
    rows, idx = select_target(state, window, TARGET, full)
    z, decode = target_chart(full, rows, idx, state[TARGET].shape, torch.sin)
    assert torch.equal(decode(z), full[:2,:3].sin())
    r = derivative_checks(decode,z,state[TARGET],tolerance=1e-3)
    assert r['anchored_zero_exact']
    print('synthetic token selection, JVP/VJP and anchored baseline passed', file=sys.stderr)


def native(args):
    # Set offline mode before importing external package; no inference service.
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    manifest = json.loads(args.manifest.read_text())
    verify_directory(args.checkpoint, manifest)
    if digest(args.lape) != args.lape_sha256:
        raise ValueError('LAPE hash mismatch')
    from safetensors.torch import load_file
    from theta import WeightSpacePipeline
    from torch.nn.attention import sdpa_kernel, SDPBackend
    model, _ = warm(ROOTS[0])
    model = model.float().eval()
    target_param = dict(model.named_parameters())[TARGET]
    aliases = [n for n,p in model.named_parameters(remove_duplicate=False)
               if p.untyped_storage().data_ptr() == target_param.untyped_storage().data_ptr()]
    if aliases != [TARGET]:
        raise ValueError(f'target parameter aliases require canonicalization: {aliases}')
    lape = load_file(str(args.lape), device='cpu')
    keys = {k for k,v in model.state_dict().items() if v.is_floating_point() and v.numel()}
    if set(lape) != keys or any(v.ndim != 1 or len(v)<512 or not torch.isfinite(v).all() or
                               v[:512].norm() == 0 for v in lape.values()):
        raise ValueError('exact finite LAPE vectors required for every floating state key')
    pipe = WeightSpacePipeline.from_pretrained(str(args.checkpoint), local_files_only=True,
                                              use_safetensors=True, use_amp=False).to(args.device)
    pipe.model.eval().requires_grad_(False)
    if next(pipe.model.parameters()).dtype != torch.float32:
        raise ValueError('preflight requires FP32 native model parameters')
    encoded = pipe.encode(model,lape=lape,batch_size=1)
    windows = pipe.prepare_state(encoded.state_dict,lape)
    if len(windows)!=1 or len(encoded.latents)!=1:
        raise ValueError('preflight is limited to a single padded window')
    window = windows[0]
    # Clone inference tensors outside inference mode before torch.func transforms.
    full = encoded.latents[0].detach().clone().to(args.device)
    if full.ndim != 2 or full.shape[0] != window.tokens.shape[0]:
        raise ValueError('unexpected latent window layout')
    pos = window.pos.detach().clone().unsqueeze(0)
    signals = {k:v.detach().clone().unsqueeze(0) for k,v in window.signals.items()}
    rows, indices = select_target(encoded.state_dict,window,TARGET,full)
    def decode_tokens(x):
        return pipe.model.decode(x.unsqueeze(0),pos,signals=signals,batch_size=1)[0]
    z, decode = target_chart(full,rows,indices,target_param.shape,decode_tokens)
    original = target_param.detach().to(args.device)
    with sdpa_kernel(SDPBackend.MATH):
        public = pipe.decode(encoded,lape=lape,batch_size=1).state_dict[TARGET].to(args.device)
        low = decode(z)
        parity = (public-low).norm().item()/max(1e-7,public.norm().item())
        if parity>1e-5:
            raise RuntimeError(f'public/low-level decode mismatch: {parity}')
        report = derivative_checks(decode,z,original)
    report.update({'upstream_source_inspected':UPSTREAM,'device':args.device,
                   'torch':torch.__version__,'checkpoint_manifest_sha256':digest(args.manifest),
                   'lape_sha256':args.lape_sha256,'target':TARGET,'target_weights':original.numel(),
                   'target_latent_coordinates':z.numel(),'window_latent_coordinates':full.numel(),
                   'public_decode_relative_error':parity,
                   'reconstruction_relative_error':(low-original).norm().item()/original.norm().item(),
                   'status':'NATIVE_PREFLIGHT_PASSED'})
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--test-only',action='store_true')
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--manifest',type=Path)
    p.add_argument('--lape',type=Path)
    p.add_argument('--lape-sha256')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    a=p.parse_args()
    self_test()
    if not a.test_only:
        if not all((a.checkpoint,a.manifest,a.lape,a.lape_sha256)):
            p.error('native preflight requires explicit local checkpoint, full manifest, and hashed LAPE cache')
        native(a)
