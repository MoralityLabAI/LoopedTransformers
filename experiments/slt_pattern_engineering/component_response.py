"""Checkpoint-local physical component response, shared-weight recurrence.

For W=(V U)^T, each physical direction is an outer product U[k] V[:,k]^T.
Pass-indexed gradients are virtual untied-copy derivatives of the same
evaluation at a fixed shared checkpoint. No native factor fit is performed.
"""
import torch


def factor_response(pass_grad, deltas, v, u):
    """Return C, B and C.sum(0) contracted with B in the physical Gram metric.

    pass_grad [R,out,in], deltas [actions,out,in], V [in,k], U [k,out].
    Reject dependent or nonfinite dictionaries. Residual response and other
    parameter paths must be scored separately. Uses no dense projector.
    """
    if v.ndim != 2 or u.ndim != 2 or v.shape[1] != u.shape[0] or not v.shape[1]:
        raise ValueError("factor shapes")
    v, u = v.double(), u.double()
    vn, un = v.norm(dim=0), u.norm(dim=1)
    if not bool(torch.isfinite(v).all() and torch.isfinite(u).all() and (vn > 0).all() and (un > 0).all()):
        raise ValueError("nonfinite or zero factor")
    v, u = v / vn, u / un[:, None]
    gram = (v.T @ v) * (u @ u.T)
    if int(torch.linalg.matrix_rank(gram, atol=1e-10, rtol=1e-10)) != gram.shape[0]:
        raise ValueError("rank deficient physical component span")
    if (pass_grad.ndim != 3 or deltas.ndim != 3
            or pass_grad.shape[1:] != deltas.shape[1:]
            or pass_grad.shape[1:] != (u.shape[1], v.shape[0])):
        raise ValueError("response shapes")
    if not bool(torch.isfinite(pass_grad).all() and torch.isfinite(deltas).all()):
        raise ValueError("nonfinite response")
    c = torch.einsum("roi,ko,ik->rk", pass_grad.double(), u, v)
    b = torch.einsum("aoi,ko,ik->ak", deltas.double(), u, v)
    beta = torch.linalg.solve(gram, b.T).T
    return c, beta, beta @ c.sum(0)
