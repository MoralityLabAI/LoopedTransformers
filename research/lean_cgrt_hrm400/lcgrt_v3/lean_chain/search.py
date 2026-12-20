"""Lattice-checked forward search. The final acceptance boundary is Lean."""

from research_gym.core import (
    CandidateState,
    HybridProposal,
    MembranePolicy,
    SoundnessType,
    certify_and_apply,
    exact_mechanics_verifier,
)

from .logic import plan, render, trim

POLICY = MembranePolicy(provenance_verifier=exact_mechanics_verifier)
YES = frozenset({"yes"})
OPEN = frozenset({"yes", "no"})


def key(a):
    return " ".join(a)


def initial(g):
    atoms = {g.goal, *g.facts}
    for e in g.edges:
        atoms.add(e.head)
        atoms.update(e.needs)
    return CandidateState({key(a): YES if a in g.facts else OPEN for a in atoms})


def commit(g, state, i, proposed=None):
    if type(i) is not int or not 0 <= i < len(g.edges):
        raise ValueError("Invalid edge")
    e = g.edges[i]
    slot = key(e.head)
    if proposed is None:
        proposed = state.eliminate(slot, {"no"})

    def check(p):
        if state.domains[slot] != OPEN or any(state.domains[key(a)] != YES for a in e.needs):
            return False
        return p.proposed_state.domains == {**state.domains, slot: YES}

    result = certify_and_apply(
        state, HybridProposal(proposed, SoundnessType.UNKNOWN), policy=POLICY, verifier_context=check
    )
    if not result.accepted or result.verified_soundness != SoundnessType.ENV_SOUND_DEAD:
        raise ValueError("Unauthorized lattice change")
    return result.after


def enabled(g, known):
    # Keep one witness per new atom. Never limit the reachable atoms by model score.
    choices = {}
    for i, e in enumerate(g.edges):
        if e.head not in known and e.head not in choices and all(x in known for x in e.needs):
            choices[e.head] = i
    return list(choices.values())


def overlap(a, goal):
    return 2 * (a[0] == goal[0]) + sum(x == y for x, y in zip(a[1:], goal[1:]))


def replay(g, steps, budget):
    if type(steps) is not list or len(steps) > budget:
        raise ValueError("Invalid trace")
    state = initial(g)
    parent = {}
    for i in steps:
        if state.domains[key(g.goal)] == YES:
            raise ValueError("Extra steps")
        state = commit(g, state, i)
        parent[g.edges[i].head] = i
    if state.domains[key(g.goal)] != YES:
        return [], []
    spine = trim(g, parent)
    return spine, render(g, spine)


def solve(g, mode="plan", budget=8, model=None):
    if type(budget) is not int or not 0 <= budget <= 128:
        raise ValueError("Budget must be 0..128")
    if mode not in {"plan", "fifo", "overlap", "linear", "mlp", "loop"}:
        raise ValueError("Unknown worker")
    schedule = plan(g) if mode == "plan" else []
    state = initial(g)
    known = set(g.facts)
    steps = []
    comparisons = 0
    if model is not None:
        from .rank import Features, choose

        encode = Features(g)
    while g.goal not in known and len(steps) < budget:
        if mode == "plan":
            if not schedule:
                break
            i = schedule[len(steps)]
        else:
            opts = enabled(g, known)
            if not opts:
                break
            comparisons += len(opts)
            if g.goal in (g.edges[i].head for i in opts):
                i = next(i for i in opts if g.edges[i].head == g.goal)
            elif mode == "fifo":
                i = opts[0]
            elif mode == "overlap":
                i = max(opts, key=lambda i: overlap(g.edges[i].head, g.goal))
            elif model is not None:
                i = opts[choose(model, encode.matrix(known, opts))]
            else:
                raise ValueError("Missing model")
        state = commit(g, state, i)
        known.add(g.edges[i].head)
        steps.append(i)
    spine, proof = replay(g, steps, budget)
    return {"steps": steps, "spine": spine, "proof": proof, "compared": comparisons}
