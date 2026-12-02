"""Centered linear CKA, target controls, and finite policy signatures."""

from collections import defaultdict
from dataclasses import dataclass
import random

import torch

from .tasks import BITS, CLASSES, bit_vector, circle, one_hot


def centered_cka(x, y):
    """Biased centered linear CKA with paper-style target standardization."""
    x = x.float() - x.float().mean(0)
    y = y.detach().float() - y.detach().float().mean(0)
    scale = y.square().mean(0).sqrt()
    y = y / torch.where(scale > 1e-9, scale, torch.ones_like(scale))
    y = y * (scale > 1e-9)
    # Use the smaller formulation. Both compute the same Frobenius products.
    n, dx = x.shape
    dy = y.shape[1]
    if n <= max(dx, dy):
        xx, yy = x @ x.T, y @ y.T
        numerator = (xx * yy).sum()
    else:
        xx, yy = x.T @ x, y.T @ y
        numerator = (x.T @ y).square().sum()
    denom = xx.norm() * yy.norm()
    return numerator / (denom + 1e-8)


@dataclass
class Schedule:
    steps: int
    weight: float = 2.0
    adaptive: bool = False
    ema: float = 0.0
    stopped: bool = False

    @property
    def deadline(self):
        return max(2, self.steps * 3 // 5)

    def coefficient(self, step):
        return self.weight if max(1, self.steps // 20) <= step < self.deadline and not self.stopped else 0.0

    def update(self, accuracy):
        self.ema = 0.95 * self.ema + 0.05 * accuracy
        if self.adaptive and self.ema >= 0.5:
            self.stopped = True


def policy_class(trace, step):
    """Minimal future observation signature for the fixed run-to-stop policy."""
    return max(0, len(trace.states) - step), trace.answer


def certify_policy(traces):
    """Check preservation of emissions and successor class on the sampled finite domain."""
    transitions = {}
    states = 0
    for trace in traces:
        n = len(trace.states)
        for step in range(n + 1):
            cls = policy_class(trace, step)
            observation = trace.observations[step - 1] if step else None
            step_out = (observation, policy_class(trace, min(step + 1, n)))
            if transitions.setdefault(cls, step_out) != step_out:
                raise ValueError("policy quotient failed observation or transition preservation")
            states += 1
    return {"states": states, "classes": len(transitions), "transitions": len(transitions)}


def privileged(task, trace, step, quotient=False):
    if quotient:
        remaining, answer = policy_class(trace, step)
        return one_hot(remaining, 6) + one_hot(answer, CLASSES[task])
    value = trace.states[min(step, len(trace.states)) - 1]
    if task == "modular":
        return circle(value)
    if task == "pointer":
        return one_hot(value, CLASSES[task])
    return bit_vector(value, BITS)


def controls(public, operations, mode):
    if mode not in {"shuffled", "random"}:
        return public
    values = public.clone()
    rng = random.Random(839174)
    for op in operations.unique().tolist():
        indices = (operations == op).nonzero().flatten().tolist()
        for position in range(public.shape[1]):
            if mode == "shuffled":
                permutation = indices[:]
                rng.shuffle(permutation)
                values[indices, position] = public[permutation, position]
            else:
                # Preserve repeated concepts at each site and the coordinate count.
                code = {}
                for i in indices:
                    key = tuple(public[i, position].tolist())
                    if key not in code:
                        code[key] = torch.tensor([rng.gauss(0, 1) for _ in key])
                    values[i, position] = code[key]
    return values


def masked_scores(states, target, operations, active):
    """Equal weight per operation, pooling only annotated token positions."""
    scores = []
    for op in operations.unique():
        mask = (operations[:, None] == op) & active
        y = target[mask]
        if len(y) >= 3 and (y.max(dim=0).values != y.min(dim=0).values).any():
            scores.append(centered_cka(states[mask], y))
    return scores


def auxiliary(capture, public, static_mask, operations, extra=None, extra_mask=None):
    by_site = defaultdict(list)
    for loop, hidden in enumerate(capture):
        by_site["concept"].extend(masked_scores(hidden, public, operations, static_mask))
        if extra is not None:
            by_site["policy"].extend(masked_scores(
                hidden[:, :1], extra[:, loop:loop + 1], operations, extra_mask[:, loop:loop + 1]
            ))
    means = [torch.stack(scores).mean() for scores in by_site.values() if scores]
    return 1 - torch.stack(means).mean() if means else capture[0].sum() * 0


def effective_rank(hidden):
    x = hidden.float() - hidden.float().mean(0)
    singular_energy = torch.linalg.svdvals(x).square()
    mass = singular_energy / singular_energy.sum().clamp_min(1e-12)
    entropy = -torch.special.xlogy(mass, mass).sum()
    return entropy.exp().item() if singular_energy.sum() else 0.0
