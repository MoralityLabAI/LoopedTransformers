"""Exact decisions on the integer anchor grid. A label is a possible top scorer only."""

from fractions import Fraction

from research_gym.core import (
    CandidateState,
    HybridProposal,
    SoundnessType,
    certify_and_apply,
)

from lcgrt_v3.lean_hybrid.pack import POLICY

CAP = 16
ZERO = (0,) * 9


def inputs(rows):
    if not rows or any(len(row) != 9 or any(type(x) != int for x in row) for row in rows):
        raise ValueError("Expected nonempty rows of nine integer anchors")
    return [tuple(row) for row in rows]


def step(row, p, scale):
    """State p is scaled by 256**t in anchor units. Return state at t+1."""
    y = p[8]
    second = []
    for i in range(8):
        a4 = 4 * row[i] * scale
        first = max(0, a4 + p[i] + y)
        second.append(max(0, 4 * a4 + first + 4 * y))
    value = 256 * scale * row[8] + 3 * (sum(second[:4]) - sum(second[4:])) + 32 * y
    return tuple(16 * v for v in second) + (value,)


def interval(p, q):
    # Endpoints share denominator 5*256**(t+1), in anchor units.
    r = 11 * max(abs(b - 256 * a) for a, b in zip(p, q, strict=True))
    return 5 * q[8] - r, 5 * q[8] + r


def refine(current, bounds, proposal=None):
    """Independently check a strict dominator for each removal. Ties must survive."""
    live = current.domains["top"]
    if set(bounds) != live or not live or any(lo > hi for lo, hi in bounds.values()):
        raise ValueError("Invalid bounds")
    peak = max(lo for lo, hi in bounds.values())
    if proposal is None:
        proposal = CandidateState({"top": frozenset(k for k, (_, hi) in bounds.items() if hi >= peak)})

    def verify(p):
        new = p.proposed_state.domains
        if set(new) != {"top"} or not new["top"] or not new["top"] <= live:
            return False
        witness = max(new["top"], key=lambda k: bounds[k][0])
        return all(bounds[k][1] < bounds[witness][0] for k in live - new["top"])

    move = HybridProposal(proposal, SoundnessType.UNKNOWN)
    if not verify(move):
        raise ValueError("No strict dominator")
    if current == proposal:
        return current
    result = certify_and_apply(current, move, policy=POLICY, verifier_context=verify)
    if not result.accepted or result.verified_soundness != SoundnessType.ENV_SOUND_DEAD:
        raise ValueError("Unverified elimination")
    return result.after


def adaptive(rows, cap=CAP):
    if type(cap) != int or not 1 <= cap <= 64:
        raise ValueError("Invalid cycle budget")
    rows = inputs(rows)
    prev = [ZERO] * len(rows)
    live = CandidateState({"top": frozenset(str(k) for k in range(len(rows)))})
    scale = 1
    counts = []
    trace = []
    for _ in range(cap):
        if len(live.domains["top"]) == 1:
            break
        bounds = {}
        counts.append(len(live.domains["top"]))
        for k in live.domains["top"]:
            j = int(k)
            q = step(rows[j], prev[j], scale)
            bounds[k] = interval(prev[j], q)
            prev[j] = q
        live = refine(live, bounds)
        winners = sorted(map(int, live.domains["top"]))
        trace.append(winners)
        scale *= 256
    left = sorted(map(int, live.domains["top"]))
    return {
        "winner": left[0] if len(left) == 1 else None,
        "remaining": left,
        "history": trace,
        "updates": sum(counts),
        "rounds": len(counts),
    }


def dense(rows, depth=CAP):
    rows = inputs(rows)
    scores = []
    for r in rows:
        p = ZERO
        scale = 1
        for _ in range(depth):
            p = step(r, p, scale)
            scale *= 256
        scores.append(p[8])
    return max(range(len(scores)), key=scores.__getitem__)


def direct(row):
    """Solve 14 y = 16 b + sum_i d_i max(4 a_i + y,0) by sweeping active sets."""
    numer, denom = 16 * row[8], 14
    for i in sorted(range(8), key=row.__getitem__, reverse=True):
        a4 = 4 * row[i]
        if numer <= -a4 * denom:
            break
        sign = 1 if i < 4 else -1
        numer += sign * a4
        denom -= sign
    return Fraction(numer, denom)


def exact_top(rows):
    values = [direct(r) for r in inputs(rows)]
    peak = max(values)
    return [j for j, v in enumerate(values) if v == peak]


def check_equation(row, y):
    # Independent cross-multiplication of the scalar equation for this candidate.
    n, d = y.numerator, y.denominator
    mid = [max(0, 4 * x * d + n) for x in row[:8]]
    if 14 * n != 16 * row[8] * d + sum(mid[:4]) - sum(mid[4:]):
        raise ValueError("Wrong fixed point")
    return y


def audit(rows, trace):
    if adaptive(rows) != trace:
        raise ValueError("Wrong trace")
    scores = [check_equation(r, direct(r)) for r in rows]
    peak = max(scores)
    top = [j for j, v in enumerate(scores) if v == peak]
    live = set(range(len(rows)))
    prev = [ZERO] * len(rows)
    scale = 1
    for remaining in trace["history"]:
        if not set(top) <= set(remaining) <= live:
            raise ValueError("Lost a maximizer")
        for k in live:
            q = step(rows[k], prev[k], scale)
            lo, hi = interval(prev[k], q)
            v = scores[k] * (5 * scale * 256)
            if not lo <= v <= hi:
                raise ValueError("Invalid score enclosure")
            prev[k] = q
        live = set(remaining)
        scale *= 256
    if trace["winner"] is not None and top != [trace["winner"]]:
        raise ValueError("Wrong certificate")
    return top
