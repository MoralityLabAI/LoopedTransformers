"""CED-LOOP-02: isolated packed-expert visit qualification for Inkling-2-Mini."""
import argparse
import hashlib
import json
import math
import time
from contextlib import ExitStack
from pathlib import Path


def patch_route(ids, weights, n_experts, theta, renorm=False):
    import torch

    if ids.ndim != 2 or ids.shape != weights.shape or ids.shape[1] == 0:
        raise ValueError('expected token x expert-slot tensors')
    if ids.dtype != torch.long or not weights.is_floating_point():
        raise ValueError('unexpected routing dtypes')
    if not math.isfinite(theta) or not 0 <= theta < 1:
        raise ValueError('theta must be in [0,1)')
    if ((ids < 0) | (ids >= n_experts)).any() or not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError('expected valid native expert IDs and finite nonnegative weights')
    if (weights.float().sum(-1) <= 0).any():
        raise ValueError('zero routing mass')
    sorted_ids = ids.sort(dim=-1).values
    if (sorted_ids[:, 1:] == sorted_ids[:, :-1]).any():
        raise ValueError('duplicate native expert IDs')
    if theta == 0:
        return ids.clone(), weights.clone()
    ranked, order = weights.float().sort(dim=-1, descending=True, stable=True)
    ratio = ranked / ranked.cumsum(-1).clamp_min(torch.finfo(torch.float32).tiny)
    keep = ratio > theta
    keep[:, 0] = True
    keep = keep.to(torch.int64).cumprod(-1).bool()
    mask = torch.zeros_like(keep).scatter(-1, order, keep)
    new_ids = ids.masked_fill(~mask, n_experts)
    new_weights = weights.masked_fill(~mask, 0)
    if renorm:
        # Restore the original native total routed mass, including any model-specific scale.
        new_weights = (new_weights.float() * (weights.float().sum(-1, keepdim=True) /
                                               new_weights.float().sum(-1, keepdim=True))).to(weights.dtype)
    return new_ids, new_weights


def digest(*tensors):
    h = hashlib.sha256()
    for x in tensors:
        t = x.detach().cpu().contiguous()
        h.update(str((tuple(t.shape), str(t.dtype))).encode())
        h.update(t.reshape(-1).view(__import__('torch').uint8).numpy().tobytes())
    return h.hexdigest()


def packed_header(path):
    with Path(path).open('rb') as f:
        length = int.from_bytes(f.read(8), 'little')
        if not 0 < length <= 100_000_000:
            raise ValueError('invalid safetensors header length')
        return json.loads(f.read(length))


def projection_bytes(header, keys, experts):
    size = 0
    for key in keys:
        if key is None:
            continue
        item = header[key]
        lo, hi = item['data_offsets']
        shape = item['shape']
        if key.endswith('_outer_scale_denominator') and shape == [1]:
            size += hi-lo
        else:
            if not shape or (hi-lo) % shape[0] or any(not 0 <= i < shape[0] for i in experts):
                raise ValueError('unexpected packed projection layout')
            size += (hi-lo)//shape[0]*len(experts)
    return size


class VisitProbe:
    def __init__(self, model, header, arm, visit, theta):
        self.model, self.header, self.arm, self.visit, self.theta = model, header, arm, visit, theta
        self.stack, self.rows = ExitStack(), []
        self.logical_bytes, self.projections = 0, 0

    def __enter__(self):
        try:
            for layer, item in enumerate(self.model.model.layers):
                module = item.mlp.experts
                self.stack.callback(module.register_forward_pre_hook(self.hook(layer), with_kwargs=True).remove)
                original = module.read_projection
                # Restore instance state, including whether a method was shadowed.
                had_override = 'read_projection' in vars(module)
                def restore(m=module, orig=original, had=had_override):
                    if had:
                        m.read_projection = orig
                    else:
                        del m.read_projection
                def read(keys, experts, device, orig=original):
                    result = orig(keys, experts, device)
                    self.logical_bytes += projection_bytes(self.header, keys, experts)
                    self.projections += 1
                    return result
                module.read_projection = read
                self.stack.callback(restore)
        except BaseException:
            self.stack.close()
            raise
        return self

    def __exit__(self, *exc):
        self.stack.close()

    def hook(self, layer):
        def before(module, args, kwargs):
            # Bind exact packed loader contract; reject unrecognized call layouts.
            import inspect
            bound = inspect.signature(module.forward).bind(*args, **kwargs)
            h, ids, w = (bound.arguments[k] for k in ('hidden_states','top_k_index','top_k_weights'))
            v = len(self.rows)
            selected = v == self.visit
            if selected and self.arm in ('identity','native','renorm'):
                theta = 0. if self.arm == 'identity' else self.theta
                new_ids, new_w = patch_route(ids,w,module.num_experts,theta,self.arm=='renorm')
            else:
                new_ids, new_w = ids,w
            row = {'visit':v,'layer':layer,'native_calls':ids.numel(),
                   'executed_calls':int((new_ids < module.num_experts).sum()),
                   'distinct_experts':int(new_ids[new_ids < module.num_experts].unique().numel())}
            if selected:
                row.update({'input_digest':digest(h,ids,w),'mask_digest':digest(new_ids),
                            'native_mass':float(w.float().sum()),'delivered_mass':float(new_w.float().sum()),
                            'native_ids':ids.tolist(),'delivered_ids':new_ids.tolist(),
                            'native_weights':w.float().tolist(),'delivered_weights':new_w.float().tolist()})
            self.rows.append(row)
            if new_ids is not ids:
                bound.arguments['top_k_index'], bound.arguments['top_k_weights'] = new_ids,new_w
                return bound.args,bound.kwargs
            return None
        return before


def self_test():
    import torch
    from types import SimpleNamespace
    torch.manual_seed(91)
    class Expert(torch.nn.Module):
        num_experts = 8
        def read_projection(self, keys, experts, device):
            return None
        def forward(self, hidden_states, top_k_index, top_k_weights):
            active = top_k_index < self.num_experts
            self.read_projection(['packed'], top_k_index[active].unique().tolist(), 'cpu')
            return ((top_k_index+1)*top_k_weights*active).sum(-1)
    m = Expert()
    model = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(mlp=SimpleNamespace(experts=m))]))
    ids = torch.rand(32,8).argsort(dim=-1)
    w = torch.rand(32,8)*2
    h = torch.rand(32,16)
    saved = digest(ids,w)
    expected = m(h,ids,w)
    header = {'packed':{'shape':[8,16],'data_offsets':[0,128]}}
    results = {}
    for arm in ('full','identity','native','renorm'):
        with VisitProbe(model,header,arm,0,.2) as probe:
            y = m(hidden_states=h,top_k_index=ids,top_k_weights=w)
        assert 'read_projection' not in vars(m) and digest(ids,w)==saved
        results[arm] = probe.rows[0],probe.logical_bytes
        if arm in ('full','identity'):
            assert torch.equal(y,expected)
    assert results['native'][0]['mask_digest']==results['renorm'][0]['mask_digest']
    assert results['native'][0]['input_digest']==results['full'][0]['input_digest']
    count = 0
    for dtype in (torch.float32,torch.bfloat16):
        ww = w.to(dtype)
        for theta in (0.,.01,.1,.2,.3,.49,.9):
            a,b = patch_route(ids,ww,8,theta)
            c,d = patch_route(ids,ww,8,theta,True)
            active = a!=8
            assert torch.equal(a,c) and torch.equal(b[active],ww[active])
            assert torch.equal(b[~active],torch.zeros_like(b[~active]))
            assert torch.allclose(d.float().sum(-1),ww.float().sum(-1),rtol=.006,atol=1e-6)
            if theta == 0:
                assert torch.equal(a,ids) and torch.equal(b,ww)
            count += ids.shape[0]
    print(json.dumps({'status':'SYNTHETIC_CONTRACT_PASS','route_rows_checked':count,'hook_arms':4,'torch':torch.__version__},indent=2))


def live(args):
    import torch
    import transformers
    from safetensors import safe_open
    from research_gym.inkling_routing_01.checkpoint import (FILE_HASHES, WEIGHTS, TRANSFORMERS_VERSION,
        file_sha256, verify_metadata, load_model)
    if transformers.__version__ != TRANSFORMERS_VERSION:
        raise RuntimeError('transformers version mismatch')
    torch.set_num_threads(args.threads)
    metadata = verify_metadata(args.snapshot)
    path = args.snapshot/WEIGHTS
    if file_sha256(path)!=FILE_HASHES[WEIGHTS]:
        raise RuntimeError('weight SHA-256 mismatch')
    header = packed_header(path)
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.snapshot,local_files_only=True,trust_remote_code=False)
    inputs = tokenizer(args.prompt,return_tensors='pt',add_special_tokens=False)
    expected = list(range(6))+list(range(6,18))*3+list(range(18,24))
    receipts, logits = {},{}
    with safe_open(str(path),framework='pt',device='cpu') as wf:
        model,_ = load_model(args.snapshot,wf,'cpu')
        for arm in ('full','identity','native','renorm','full_replay'):
            start, cpu = time.perf_counter(),time.process_time()
            with torch.inference_mode(), VisitProbe(model,header,arm,args.visit,args.theta) as trace:
                out = model(**inputs,use_cache=False,logits_to_keep=1).logits[:, -1].float().cpu()
            if [r['layer'] for r in trace.rows]!=expected:
                raise RuntimeError('unexpected expert visit schedule')
            logits[arm] = out
            receipts[arm] = {'rows':trace.rows,'logical_packed_slice_bytes':trace.logical_bytes,
                'projection_calls':trace.projections,'expert_calls':sum(r['executed_calls'] for r in trace.rows),
                'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu}
    base = logits['full']
    if not torch.equal(base,logits['identity']) or not torch.equal(base,logits['full_replay']):
        raise RuntimeError('full-budget identity/restoration parity failed')
    rows = [receipts[a]['rows'][args.visit] for a in ('full','identity','native','renorm','full_replay')]
    if len({r['input_digest'] for r in rows})!=1 or rows[2]['mask_digest']!=rows[3]['mask_digest']:
        raise RuntimeError('isolated visit input/mask mismatch')
    reference = int(base.argmax(-1))
    for a, y in logits.items():
        receipts[a].update({'top1':int(y.argmax(-1)), 'reference_logprob':float(y.log_softmax(-1)[0,reference]),
            'max_logit_delta':float((y-base).abs().max())})
    result = {'status':'CHECKPOINT_DEVELOPMENT_ONLY','checkpoint':metadata,'theta':args.theta,
        'visit':args.visit,'prompt':args.prompt,'reference':reference,'receipts':receipts,
        'io_scope':'logical packed payload of completed projection slices; not disk traffic',
        'sealed_readout':False,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({a:{k:v for k,v in r.items() if k!='rows'} for a,r in receipts.items()},indent=2))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--snapshot',type=Path)
    ap.add_argument('--visit',type=int,default=6,choices=range(48))
    ap.add_argument('--theta',type=float,default=.15)
    ap.add_argument('--threads',type=int,default=2)
    ap.add_argument('--prompt',default='Seven plus six equals')
    ap.add_argument('--out',type=Path,default=Path('ced_checkpoint.json'))
    args = ap.parse_args()
    if not math.isfinite(args.theta) or not 0 <= args.theta < 1 or args.threads<1:
        ap.error('invalid threshold or thread count')
    if args.snapshot is None:
        self_test()
    else:
        live(args)


if __name__ == '__main__':
    main()
