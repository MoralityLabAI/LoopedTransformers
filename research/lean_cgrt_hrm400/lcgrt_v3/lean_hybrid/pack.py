"""Exact public byte constraints over a fixed ranking. The learned ranking stays soft."""

from research_gym.core import (
    CandidateState,
    HybridProposal,
    MembranePolicy,
    SoundnessType,
    certify_and_apply,
    exact_mechanics_verifier,
)

from lcgrt_v3.lean_mesh.policy import size

PLAIN = "name"
TYPED = "signature"
POLICY = MembranePolicy(provenance_verifier=exact_mechanics_verifier)


def rank_value(i):
    return 1000 // (i + 2)


def project(current, costs, spare):
    """A type cannot fit if its increment alone exceeds all unallocated bytes."""
    if set(current.domains) != set(costs) or spare < 0 or any(cost < 0 for cost in costs.values()):
        raise ValueError("Invalid public byte state")
    exact = CandidateState({k: v if costs[k] <= spare else v - {TYPED} for k, v in current.domains.items()})

    def check(proposal):
        return proposal.proposed_state == exact

    refinement = HybridProposal(exact, SoundnessType.UNKNOWN)
    decision = certify_and_apply(current, refinement, policy=POLICY, verifier_context=check)
    if not decision.accepted or decision.verified_soundness != SoundnessType.ENV_SOUND_DEAD:
        raise ValueError("Unverified projection")
    return decision.after


def best(costs, spare):
    """0/1 knapsack over feasible upgrades. Ties prefer fewer bytes, then earlier ranks."""
    states = {0: (0, ())}
    for i, cost in enumerate(costs):
        if cost is None or cost > spare:
            continue
        for cost0, (value, chosen) in list(states.items()):
            total = cost0 + cost
            if total > spare:
                continue
            offer = (value + rank_value(i), chosen + (i,))
            prev = states.get(total)
            if prev is None or prev[0] < offer[0] or (prev[0] == offer[0] and prev[1] > offer[1]):
                states[total] = offer
    return min(states.items(), key=lambda kv: (-kv[1][0], kv[0], kv[1][1]))[1]


def pack(entries, budget, limit, style="lattice"):
    if not 2 <= budget <= 8192 or not 1 <= limit <= 32 or style not in ("lattice", "greedy", "names"):
        raise ValueError("Invalid packet constraints")
    seen = set()
    packet = []
    full = []
    for row in entries:
        if len(packet) >= limit:
            break
        name = row["name"]
        if name in seen:
            continue
        seen.add(name)
        basic = {"name": name, "source": row["source"]}
        if size([*packet, basic]) > budget:
            continue
        richer = {**basic, "signature": row["signature"]} if row.get("signature") else basic
        packet.append(basic)
        full.append(richer)
    spare = budget - size(packet)
    inc = [size([a]) - size([b]) for a, b in zip(full, packet)]
    initial = CandidateState(
        {str(i): frozenset((PLAIN, TYPED) if diff > 0 else (PLAIN,)) for i, diff in enumerate(inc)}
    )
    prices = {str(i): c for i, c in enumerate(inc)}
    after = project(initial, prices, spare)
    available = [c if TYPED in after.domains[str(i)] else None for i, c in enumerate(inc)]
    if style == "lattice":
        score, chosen = best(available, spare)
    else:
        score, chosen = 0, ()
        if style == "greedy":
            for i, c in enumerate(available):
                if c is not None and c <= spare:
                    spare -= c
                    score += rank_value(i)
                    chosen += (i,)
    out = [full[i] if i in chosen else row for i, row in enumerate(packet)]
    used = size(out)
    if used > budget or used != size(packet) + sum(inc[i] for i in chosen):
        raise ValueError("Invalid budget receipt")
    return {
        "packet": out,
        "evidence_bytes": used,
        "projection": {
            "budget": budget,
            "style": style,
            "base_bytes": size(packet),
            "type_costs": inc,
            "feasible": after.to_jsonable(),
            "upgraded": list(chosen),
            "value": score,
        },
    }
