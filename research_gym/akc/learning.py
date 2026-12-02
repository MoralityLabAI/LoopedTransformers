"""Compact tied-depth classifier, matched-budget training and intervention endpoints."""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .fixtures import features, oracle

CLASSES = {"boolean_repair": 64, "pointer_chase": 11, "storyworld": 2, "boundary_factor": 16}


@dataclass
class Batch:
    x: torch.Tensor
    y: torch.Tensor
    twin: torch.Tensor
    twin_y: torch.Tensor
    worlds: list


def batch(worlds):
    family = worlds[0].family

    def tensors(problems):
        return (torch.tensor([features(family, p) for p in problems], dtype=torch.float32),
                torch.tensor([oracle(family, p) for p in problems]))

    x, y = tensors([w.problem for w in worlds])
    xt, yt = tensors([w.twin for w in worlds])
    return Batch(x, y, xt, yt, worlds)


class Reasoner(nn.Module):
    def __init__(self, inputs, outputs, spec):
        super().__init__()
        width = spec["width"]
        self.loops = spec["loops"]
        self.input = nn.Linear(inputs, width)
        self.update = nn.Linear(width, width)
        self.read = nn.Linear(width, outputs)

    def step(self, h):
        return torch.tanh(self.update(h) + h)

    def states(self, x):
        states = [torch.tanh(self.input(x))]
        for _ in range(self.loops):
            states.append(self.step(states[-1]))
        return states

    def resume(self, h, depth):
        if not 0 <= depth <= self.loops:
            raise ValueError("invalid recurrent depth")
        for _ in range(depth, self.loops):
            h = self.step(h)
        return self.read(h)

    def forward(self, x):
        return self.read(self.states(x)[-1])


def normalized(h):
    return F.normalize((h-h.mean(0)) / (h.var(0, unbiased=False)+1e-5).sqrt(), dim=1)


def anna(states, y, separation):
    attraction, repulsion = [], []
    for h, k in zip(states, (4, 2, 1)):
        z = normalized(h)
        sim = z @ z.T
        sim = sim.masked_fill(torch.eye(len(y), dtype=torch.bool), -float("inf"))
        attraction.append(2*(1-sim.topk(k, dim=1).values).mean())
        if separation:
            # A cosine margin of 0.5 on each row's closest behaviorally distinct neighbor.
            sim = sim.masked_fill(y[:, None] == y[None, :], -float("inf"))
            repulsion.append(F.relu(sim.max(1).values-0.5).mean())
    return torch.stack(attraction).mean(), torch.stack(repulsion).mean() if repulsion else 0.


def train(seed, family, arm, train_set, validation, spec):
    torch.manual_seed(seed)
    net = Reasoner(train_set.x.shape[1], CLASSES[family], spec)
    predictor = nn.Linear(spec["width"], spec["width"]) if arm == "anna_consistency" else None
    params = list(net.parameters()) + (list(predictor.parameters()) if predictor else [])
    optimizer = torch.optim.Adam(params, lr=spec["lr"])
    rng = torch.Generator().manual_seed(seed)
    x = torch.cat([train_set.x, train_set.twin])
    y = torch.cat([train_set.y, train_set.twin_y])
    curve = []
    for step in range(1, spec["steps"]+1):
        ix = torch.randint(len(y), (spec["batch"],), generator=rng)
        states = net.states(x[ix])[1:]
        loss = F.cross_entropy(net.read(states[-1]), y[ix])
        if arm != "ordinary" and step > spec["warmup_steps"]:
            ramp = min(1., (step-spec["warmup_steps"])/spec["warmup_steps"])
            attraction, separation = anna(states, y[ix], arm == "anna_separation")
            loss = loss + ramp * (spec["anna_weight"]*attraction + spec["aux_weight"]*separation)
            if predictor:
                consistency = torch.stack([F.mse_loss(predictor(h), nxt.detach())
                                           for h, nxt in zip(states, states[1:])]).mean()
                loss = loss + ramp*spec["aux_weight"]*consistency
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step == spec["checkpoint_step"]:
            halfway = copy.deepcopy(net).eval()
        if step % spec["eval_every"] == 0:
            with torch.no_grad():
                exact = (net(validation.x).argmax(1) == validation.y).float().mean().item()
                curve.append([step, exact])
    return net.eval(), halfway, curve


def rate(values, mask):
    return float(values[mask].double().mean()) if mask.any() else None


@torch.no_grad()
def learning_scores(net, evaluation, comp, curve, spec):
    state = net.states(evaluation.x)
    twin = net.states(evaluation.twin)
    pred = net.read(state[-1]).argmax(1)
    twin_pred = net.read(twin[-1]).argmax(1)
    changed = evaluation.y != evaluation.twin_y
    rare = torch.tensor([w.rare for w in evaluation.worlds]) & changed
    ix = (state[1]-twin[1]).abs().topk(spec["rank"], dim=1).indices
    patched = state[1].scatter(1, ix, twin[1].gather(1, ix))
    after = net.resume(patched, 1).argmax(1)
    spectrum = torch.linalg.svdvals(state[-1]-state[-1].mean(0)).double().square()
    probs = spectrum/spectrum.sum().clamp_min(1e-20)
    rank = float(torch.exp(-torch.special.xlogy(probs, probs).sum())) if spectrum.sum() else 0.
    variance = state[-1].var(0, unbiased=False).mean().item()
    cp = net(comp.x).argmax(1)
    failures = (pred != evaluation.y) | (twin_pred != evaluation.twin_y)
    metrics = dict(composition_accuracy=(cp == comp.y).double().mean().item(),
                   steps_to_generalization=next((s for s, a in curve if a >= spec["generalization_target"]), None),
                   effective_rank=rank, variance=variance,
                   collapsed=rank < spec["collapse_rank"] or variance < spec["collapse_variance"],
                   rare_n=int(rare.sum()), rare_failures=int(failures[rare].sum()),
                   rare_failure_rate=rate(failures, rare), invariant_n=int((~changed).sum()),
                   locality_keep=rate(after == pred, ~changed), changed_n=int(changed.sum()),
                   locality_twin_success=rate(after == evaluation.twin_y, changed))
    raw = dict(curve=curve, retrieval=pred.tolist(), twin=twin_pred.tolist(), patched=after.tolist(),
               composition=cp.tolist(), rare_changed=rare.tolist())
    return metrics, raw


@torch.no_grad()
def states(net, data):
    return [h.numpy() for h in net.states(data.x)]


@torch.no_grad()
def resume(net, array, depth):
    return net.resume(torch.as_tensor(np.asarray(array), dtype=torch.float32), depth).argmax(1).numpy()
