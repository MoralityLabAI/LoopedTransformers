"""Prioritize whole Lean programs. A rejected action can only remove itself."""

import argparse
from pathlib import Path

import torch
from research_gym.core import (
    CandidateState,
    HybridProposal,
    MembranePolicy,
    SoundnessType,
    certify_and_apply,
    exact_mechanics_verifier,
)

from lcgrt_v3.lean_guidance.split import save
from lcgrt_v3.lean_mesh.train import sha

from .actions import MODES
from .model import ARCH, REPLICAS, features, restore
from .split import read

BUDGET = 3
BASE = ("fixed", "prior", "linear", "single", "loop", "marginal", "economy")
POLICIES = (
    *BASE,
    "mesh",
    "single_mesh",
    *(f"{arch}_{seed}" for seed in REPLICAS for arch in ("single", "loop")),
)
MEMBRANE = MembranePolicy(provenance_verifier=exact_mechanics_verifier)


def advance(state, tried):
    if tried not in state.domains["remaining"] or tried == "stop":
        raise ValueError("Unknown or duplicate action")

    def verify(p):
        return p.proposed_state.domains == {"remaining": state.domains["remaining"] - {tried}}

    proposed = state.eliminate("remaining", {tried})
    verdict = certify_and_apply(
        state, HybridProposal(proposed, SoundnessType.UNKNOWN), policy=MEMBRANE, verifier_context=verify
    )
    if not verdict.accepted or verdict.verified_soundness != SoundnessType.ENV_SOUND_DEAD:
        raise ValueError("Invalid action history")
    return verdict.after


def schedule(mode, mask, observed, scores, cost, budget=BUDGET):
    if mode not in BASE or type(budget) is not int or not 1 <= budget <= len(MODES):
        raise ValueError("Invalid routing request")
    state = CandidateState(
        {"remaining": frozenset({"stop", *(w for w, on in zip(MODES, mask, strict=True) if on)})}
    )
    hit = observed.bool()
    totals = hit.sum(0)
    covered = torch.zeros(len(hit), dtype=torch.bool)
    chosen = []
    for _ in range(budget):
        allowed = [j for j, w in enumerate(MODES) if w in state.domains["remaining"]]
        if not allowed:
            break
        remaining = (hit & ~covered[:, None]).sum(0)
        if mode == "fixed":
            rank = -torch.arange(len(MODES))
        elif mode == "prior":
            rank = remaining
        else:
            source = "loop" if mode in ("economy", "marginal") else mode
            rank = scores[source].sigmoid()
            if mode != "marginal":
                # Estimate redundant coverage only on training tasks. Smoothing keeps a nonzero score.
                rank = rank * (remaining + 1) / (totals + 1)
            if mode == "economy":
                rank = rank / cost.clamp(min=0.01).sqrt()
        j = max(allowed, key=lambda j: float(rank[j]))
        chosen.append(MODES[j])
        covered |= hit[:, j]
        # Predict a contingent plan assuming previous branches fail. Stop execution on first proof.
        state = advance(state, MODES[j])
    return chosen


class Controller:
    def __init__(self, weights):
        meta = read(weights / "models.json")
        path = weights / "observed.json"
        if sha(path) != meta["observed"]:
            raise ValueError("Wrong training votes")
        self.votes = torch.tensor(read(path))
        self.nets = {name: restore(weights, name) for name in ARCH}
        self.replicas = {}
        for seed in REPLICAS:
            extra = weights / str(seed)
            copy = read(extra / "models.json")
            if (
                copy["inputs"] != meta["inputs"]
                or copy["observed"] != meta["observed"]
                or copy["seed"] != seed
            ):
                raise ValueError("Mismatched replicas")
            self.replicas[seed] = {name: restore(extra, name) for name in ("single", "loop")}
        self.cost = torch.tensor(meta["median_seconds"])
        if (
            self.votes.shape != (meta["train"], len(MODES))
            or not torch.logical_or(self.votes == 1, self.votes == 0).all()
            or self.cost.shape != (len(MODES),)
            or not torch.isfinite(self.cost).all()
            or (self.cost <= 0).any()
        ):
            raise ValueError("Malformed training summary")

    @torch.inference_mode()
    def predict(self, x, mask, budget=BUDGET):
        scores = {name: net(x[None])[0] for name, net in self.nets.items()}
        choices = {mode: schedule(mode, mask, self.votes, scores, self.cost, budget) for mode in BASE}
        for arch, label in (("single", "single_mesh"), ("loop", "mesh")):
            values = [scores[arch]]
            for seed, nets in self.replicas.items():
                s = nets[arch](x[None])[0]
                values.append(s)
                choices[f"{arch}_{seed}"] = schedule(arch, mask, self.votes, {arch: s}, self.cost, budget)
            # Pool probabilities before discounting repeat coverage.
            joint = torch.stack(values).sigmoid().mean(0).logit(eps=1e-6)
            choices[label] = schedule(arch, mask, self.votes, {arch: joint}, self.cost, budget)
        return choices


def generate(folder, weights):
    controller = Controller(weights)
    keys, x, masks = features(folder, "dev")
    return {
        "budget": BUDGET,
        "primary": ["loop", "single"],
        "models": sha(weights / "models.json"),
        "replicas": {str(seed): sha(weights / str(seed) / "models.json") for seed in REPLICAS},
        "sources": {f: sha(folder / f) for f in ("dev.json", "dev.mcp.jsonl")},
        "orders": {key: controller.predict(v, m) for key, v, m in zip(keys, x, masks, strict=True)},
    }


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("folder", type=Path)
    a.add_argument("weights", type=Path)
    opt = a.parse_args()
    torch.set_num_threads(2)
    save(opt.folder / "predictions.json", generate(opt.folder, opt.weights))
