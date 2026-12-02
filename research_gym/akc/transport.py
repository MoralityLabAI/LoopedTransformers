"""Anchor-only transports and exchangeability-calibrated retrieval measurements."""
from __future__ import annotations

import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def fit(source, target, method, spec, rng=None):
    x, y = np.asarray(source, dtype=float), np.asarray(target, dtype=float)
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or len(x) < 2:
        raise ValueError("expected paired matrices with at least two anchors")
    mx, my = x.mean(0), y.mean(0)
    x, y = x-mx, y-my
    params = dict(method=method, mx=mx, my=my)
    if method == "local":
        return dict(params, keys=x, values=y, k=spec["neighbors"])
    if method == "pca":
        # Keep both factors: the wire representation is a rank-r vector.
        _, _, vx = np.linalg.svd(x, full_matrices=False)
        _, _, vy = np.linalg.svd(y, full_matrices=False)
        px, py = vx[:spec["rank"]].T, vy[:spec["rank"]]
        u, s, vt = np.linalg.svd((x @ px).T @ (y @ py.T), full_matrices=False)
        scale = s.sum() / max(np.square(x @ px).sum(), 1e-12)
        return dict(params, encoder=px, decoder=scale * (u @ vt @ py))
    if method == "ridge":
        matrix = np.linalg.solve(x.T @ x + spec["ridge"] * np.eye(x.shape[1]), x.T @ y)
    elif method in ("centered", "scaled"):
        u, s, vt = np.linalg.svd(x.T @ y, full_matrices=False)
        matrix = u @ vt
        if method == "scaled":
            matrix *= s.sum() / max(np.square(x).sum(), 1e-12)
    elif method == "rotation":
        q, r = np.linalg.qr(rng.normal(size=(x.shape[1], y.shape[1])))
        matrix = q * np.sign(np.diag(r)) * (np.linalg.norm(y) / max(np.linalg.norm(x), 1e-12))
    else:
        raise ValueError(method)
    return dict(params, matrix=matrix)


def encode(codec, x):
    return ((x - codec["mx"]) @ codec["encoder"]).astype("<f2")


def decode(codec, wire):
    return wire.astype(float) @ codec["decoder"] + codec["my"]


def apply(codec, x):
    centered = x-codec["mx"]
    if codec["method"] == "pca":
        return decode(codec, encode(codec, x))
    if codec["method"] == "local":
        distances = np.linalg.norm(centered[:, None] - codec["keys"], axis=2)
        neighbors = np.argsort(distances, kind="stable")[:, :codec["k"]]
        weights = 1 / np.maximum(np.take_along_axis(distances, neighbors, axis=1), 1e-9)
        weights /= weights.sum(1, keepdims=True)
        return (weights[:, :, None] * codec["values"][neighbors]).sum(1) + codec["my"]
    return centered @ codec["matrix"] + codec["my"]


def retrieval(mapped, target):
    if len(mapped) != len(target) or len(target) <= 10:
        raise ValueError("need at least eleven paired retrieval rows")
    a, b = unit(mapped), unit(target)
    ordered = np.argsort(-(a @ b.T), kind="stable", axis=1)
    ranks = (ordered == np.arange(len(b))[:, None]).argmax(1) + 1

    def neighbors(z):
        sim = z @ z.T
        np.fill_diagonal(sim, -np.inf)
        return np.argsort(-sim, axis=1, kind="stable")[:, :10]

    overlap = [len(set(i) & set(j))/10 for i, j in zip(neighbors(a), neighbors(b))]
    return dict(recall10=float(np.mean(ranks <= 10)), mrr=float(np.mean(1/ranks)),
                ndcg=float(np.mean(1/np.log2(1+ranks))), overlap=float(np.mean(overlap)))


def gram(x):
    z = x-x.mean(0)
    g = z @ z.T
    return g / max(np.linalg.norm(g), 1e-12)


def calibrate(pairs, permutations, rng):
    """Max statistic over all candidate pairs, preserving dependence in each draw."""
    a = np.stack([gram(x) for x, _ in pairs])
    b = np.stack([gram(y) for _, y in pairs])
    score = np.einsum("ijk,ijk->i", a, b)
    null = []
    for _ in range(permutations):
        order = rng.permutation(b.shape[1])
        null.append(np.einsum("ijk,ijk->i", a, b[:, order][:, :, order]))
    null = np.stack(null)
    maxima = null.max(1)
    return [dict(cka=float(s), null_mean=float(null[:, i].mean()),
                 calibrated_cka=float(s-null[:, i].mean()),
                 p_max=float((1+np.sum(maxima >= s))/(permutations+1)))
            for i, s in enumerate(score)]
