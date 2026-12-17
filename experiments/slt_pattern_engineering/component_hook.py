"""Read-only pass-local component credit for an ordinary shared nn.Linear.

The hook contracts projected input and output cotangent; it never constructs
an [R,out,in] gradient bank. Caller owns source/checkpoint/optimizer custody.
Uncheckpointed differentiable calibration only; no sampling or model edits.
"""
import torch
from torch import nn


class ComponentCredit:
    def __init__(self, module, v, u, expected_calls):
        if not isinstance(module, nn.Linear) or type(expected_calls) is not int or expected_calls < 1:
            raise ValueError('require a linear module and positive invocation count')
        if v.ndim != 2 or u.ndim != 2 or v.shape != (module.in_features, u.shape[0]) or u.shape[1] != module.out_features or not u.shape[0]:
            raise ValueError('factor shapes')
        self.module = module
        self.expected = expected_calls
        self.v = v.detach().to(device=module.weight.device, dtype=torch.double)
        self.u = u.detach().to(device=module.weight.device, dtype=torch.double)
        vn, un = self.v.norm(dim=0), self.u.norm(dim=1)
        if not bool(torch.isfinite(self.v).all() and torch.isfinite(self.u).all() and (vn > 0).all() and (un > 0).all()):
            raise ValueError('invalid factors')
        self.v = self.v / vn
        self.u = self.u / un[:, None]
        self.gram = (self.v.T @ self.v) * (self.u @ self.u.T)
        if int(torch.linalg.matrix_rank(self.gram, atol=1e-10, rtol=1e-10)) != self.gram.shape[0]:
            raise ValueError('dependent factor directions')
        self.rows = []
        self.handles = []
        self.version = module.weight._version
        self.weight = module.weight
        self.closed = False

    def _forward(self, module, inputs, output):
        if self.closed or len(self.rows) >= self.expected or len(inputs) != 1 or not isinstance(output, torch.Tensor) or not output.requires_grad:
            raise ValueError('unexpected invocation; no checkpoint replay or no-grad capture')
        x = inputs[0]
        if x.shape[:-1] != output.shape[:-1] or x.shape[-1] != module.in_features or output.shape[-1] != module.out_features:
            raise ValueError('unexpected linear input/output shape')
        index = len(self.rows)
        self.rows.append(None)
        with torch.no_grad():
            projected = x.detach().reshape(-1, module.in_features).double() @ self.v

        def collect(cotangent):
            if self.closed or self.rows[index] is not None:
                raise ValueError('duplicate or closed backward capture')
            with torch.no_grad():
                a = cotangent.detach().reshape(-1, module.out_features).double() @ self.u.T
                row = (projected * a).sum(0)
                if not bool(torch.isfinite(row).all()):
                    raise ValueError('nonfinite response')
                self.rows[index] = row
            return None

        self.handles.append(output.register_hook(collect))

    def __enter__(self):
        if self.handles or self.closed:
            raise ValueError('capture is single use')
        self.handles.append(self.module.register_forward_hook(self._forward))
        return self

    def finish(self, deltas):
        if self.closed or self.module.weight is not self.weight or self.module.weight._version != self.version:
            raise ValueError('stale capture')
        if len(self.rows) != self.expected or any(x is None for x in self.rows):
            raise ValueError('incomplete forward/backward roster')
        if deltas.ndim != 3 or deltas.shape[1:] != self.weight.shape or not bool(torch.isfinite(deltas).all()):
            raise ValueError('invalid displacements')
        c = torch.stack(self.rows)
        b = torch.einsum('aoi,ko,ik->ak', deltas.detach().to(self.v), self.u, self.v)
        beta = torch.linalg.solve(self.gram, b.T).T
        return c, beta, beta @ c.sum(0)

    def __exit__(self, *exc):
        self.closed = True
        for h in self.handles:
            h.remove()
        self.handles.clear()
