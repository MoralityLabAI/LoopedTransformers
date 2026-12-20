"""Bounded best-first application search. Each path has its own set of untried actions."""

from dataclasses import dataclass
from time import perf_counter

from research_gym.core import (
    CandidateState,
    HybridProposal,
    SoundnessType,
    certify_and_apply,
)

from lcgrt_v3.lean_hybrid.pack import POLICY

from .kernel import digest, outcome, source
from .retrieval import check_reply, validate

BUDGET = 16
DEPTH = 5
MODES = ("live", "fixed", "donor", "shape", "loop")
COMPARISONS = (("live", "fixed"), ("live", "donor"), ("live", "shape"), ("live", "loop"))


def method(mode):
    if mode not in MODES:
        raise ValueError("Invalid solver mode")
    return mode if mode in ("shape", "loop") else "hybrid"


def view(mode, path, actual, root, donor):
    if path and mode == "fixed":
        return root
    if path and mode == "donor":
        return donor
    return actual


def check_record(task, trace, path):
    if (
        trace["path"] != list(path)
        or trace["source"] != digest(source(task, path, True))
        or trace["status"] != outcome(task, trace["result"])
        or not trace["seconds"] >= 0
    ):
        raise ValueError("Changed compiler receipt")
    if trace["status"] == "open":
        for g in trace["result"]["targets"]:
            validate(g)


@dataclass
class Branch:
    path: tuple
    score: int
    choices: list
    remaining: CandidateState
    penalty: int

    @classmethod
    def create(cls, path, score, names, targets):
        if len(set(names)) != len(names):
            raise ValueError("Duplicate step")
        domains = {name: frozenset({"new", "used"}) for name in names}
        # Defer branches with unconstrained metavariables, preserving alternatives.
        penalty = 3 * any("?" in g["target"] for g in targets) + min(len(targets) - 1, 3)
        return cls(path, score, list(names), CandidateState(domains), penalty)

    def best(self):
        for i, n in enumerate(self.choices):
            if "new" in self.remaining.domains[n]:
                cost = self.score + 2 * i + 1
                return cost + self.penalty, cost, n
        return None

    def consume(self, step, receipt):
        name = step[-1]
        if (
            tuple(step[:-1]) != self.path
            or receipt["path"] != list(step)
            or name not in self.remaining.domains
        ):
            raise ValueError("Foreign action")
        expected = {**self.remaining.domains, name: frozenset({"used"})}

        def exact(p):
            return (
                "new" in self.remaining.domains[name]
                and receipt["status"] in ("open", "solved", "failed")
                and p.proposed_state.domains == expected
            )

        decision = certify_and_apply(
            self.remaining,
            HybridProposal(CandidateState(expected), SoundnessType.UNKNOWN),
            policy=POLICY,
            verifier_context=exact,
        )
        if not decision.accepted or decision.verified_soundness != SoundnessType.ENV_SOUND_DEAD:
            raise ValueError("Invalid application history")
        self.remaining = decision.after


def pick(branches):
    candidates = []
    for i, branch in enumerate(branches):
        top = branch.best()
        if top:
            priority, cost, name = top
            candidates.append((priority, -len(branch.path), i, cost, name))
    if not candidates:
        return None
    _, _, i, cost, n = min(candidates)
    branch = branches[i]
    return branch, (*branch.path, n), cost


async def run(task, mode, donor, attempt, fetch, allowed):
    """Replayable search. The verifier runs this same loop with checked receipts."""
    began = perf_counter()
    traces = []
    queries = []
    branches = []
    cached = {}
    algorithm = method(mode)

    def act(path):
        rec = attempt(task, path)
        check_record(task, rec, path)
        traces.append(rec)
        return rec

    async def expand(rec, cost):
        path = tuple(rec["path"])
        if rec["status"] != "open" or len(path) >= DEPTH or len(traces) > BUDGET:
            return
        targets = rec["result"]["targets"]
        goal = view(mode, path, targets[0], initial, donor)
        key = digest(goal)
        if key not in cached:
            t = perf_counter()
            reply = await fetch(goal, algorithm)
            spent = perf_counter() - t
            cached[key] = check_reply(goal, algorithm, reply, allowed)
            queries.append({"at": list(path), "goal": goal, "reply": reply, "seconds": spent})
        names = cached[key]
        if names:
            branches.append(Branch.create(path, cost, names, targets))

    last = act(())
    if last["status"] == "open":
        initial = last["result"]["targets"][0]
        await expand(last, 0)
        for _ in range(BUDGET):
            decision = pick(branches)
            if decision is None:
                break
            parent, path, cost = decision
            last = act(path)
            parent.consume(path, last)
            if last["status"] == "solved":
                break
            await expand(last, cost)
    witness = digest(source(task, last["path"])) if last["status"] == "solved" else None
    return {
        "key": task["key"],
        "mode": mode,
        "traces": traces,
        "queries": queries,
        "witness": witness,
        "seconds": perf_counter() - began,
    }
