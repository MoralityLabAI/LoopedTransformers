"""Meet at any compatible pair of residual bounds. Credits count expanded search states."""

from research_gym.core import (
    CandidateState,
    HybridMode,
    HybridProposal,
    MembranePolicy,
    SoundnessType,
    certify_and_apply,
    exact_mechanics_verifier,
)

from .graph import branches, covers, fits, join, minimal, replay, source, weakness

POLICY = MembranePolicy(provenance_verifier=exact_mechanics_verifier)


def project(nodes, seen):
    """Every removal needs a retained or previously visited bound at least as strong."""
    if not nodes:
        return []
    left = minimal(nodes, seen)
    before = CandidateState({"next": frozenset(map(str, range(len(nodes))))})
    after = CandidateState({"next": frozenset(map(str, left))})

    def verify(proposal):
        keep = proposal.proposed_state.domains["next"]
        if not keep <= before.domains["next"]:
            return False
        available = [nodes[int(j)] for j in keep] + list(seen)
        return all(any(covers(y, nodes[int(j)]) for y in available) for j in before.domains["next"] - keep)

    result = certify_and_apply(
        before,
        HybridProposal(after, SoundnessType.UNKNOWN, mode=HybridMode.DEDUCE if left else HybridMode.ABSTAIN),
        policy=POLICY,
        verifier_context=verify,
    )
    if not result.accepted or result.verified_soundness != SoundnessType.ENV_SOUND_DEAD:
        raise ValueError("Dominance was not independently verified")
    return sorted(int(s) for s in result.after.domains["next"])


class Search:
    def __init__(self, t, models, kind="double", prune=True):
        self.tasks = [t, t.dual()]
        self.models = models
        self.kind = kind
        self.prune = prune
        self.seen = [[source(u)] for u in self.tasks]
        self.todo = [a.copy() for a in self.seen]
        self.path = () if fits(self.seen[0][0], self.seen[1][0]) else None
        self.log = []

    def expand(self, d):
        t = self.tasks[d]
        node = self.todo[d].pop()
        raw = list(branches(t, node))
        ids = project(raw, self.seen[d]) if self.prune else list(range(len(raw)))
        if raw and self.kind == "weak":
            scores = [-weakness(a.word, t.n) for a in raw]
        elif self.kind == "first" or not raw:
            scores = [0.0] * len(raw)
        else:
            scores = self.models.rank(t, raw, d, self.kind)
        ids.sort(key=lambda i: -scores[i])
        keep = [raw[i] for i in ids]
        self.log.append(
            {"dir": d, "expanded": node, "raw": len(raw), "kept": [(raw[i].path[-1], scores[i]) for i in ids]}
        )
        self.seen[d].extend(keep)
        self.todo[d].extend(reversed(keep))
        for child in keep:
            for peer in self.seen[1 - d]:
                a, b = (peer, child) if d else (child, peer)
                if fits(a, b):
                    self.path = join(a, b)
                    replay(self.tasks[0], self.path)
                    return

    def step(self, mode):
        if self.path is not None or not any(self.todo):
            return False
        if mode == "alternate":
            d = len(self.log) % 2
        elif mode == "narrow":
            d = int(len(self.todo[1]) < len(self.todo[0]))
        elif mode in ("forward", "backward"):
            d = int(mode == "backward")
        else:
            raise ValueError("Unknown schedule")
        self.expand(d if self.todo[d] else 1 - d)
        return True

    def initial(self):
        for _ in range(2):
            if not self.step("alternate"):
                break
        return self

    def finish(self, mode, budget):
        while len(self.log) < budget and self.step(mode):
            pass
        return {"solved": self.path is not None, "path": self.path, "steps": self.log}

    def context(self):
        answer = []
        for d in (0, 1):
            options = []
            for entry in reversed(self.todo[d][-3:]):
                j, c = entry.path[-1]
                options.append(
                    {
                        "premise": j,
                        "prefix": c,
                        "residual": entry.word,
                        "strength": round(weakness(entry.word, self.tasks[d].n), 3),
                    }
                )
            answer.append({"remaining": len(self.todo[d]), "top": options})
        return {"forward": answer[0], "backward": answer[1]}
