"""Offline integrity, oracle replay and consumer-contract checks for an exported run."""
import argparse
import json
from pathlib import Path

from .fixtures import canonical, digest, manifest, registration, split_worlds


def verify(path):
    from .run import cap_memory
    spec = registration()
    cap_memory(spec["cap_bytes"])
    from .capsules import Store, cairn_request, replay, training_records
    import torch
    torch.set_num_threads(1)
    worlds = split_worlds(spec)

    def load(name):
        return json.loads((path / name).read_bytes())

    def lines(name):
        return [json.loads(line) for line in (path / name).read_bytes().splitlines()]

    run = load("run.json")
    if (run["registration_sha256"] != digest(spec) or run["splits_sha256"] != digest(manifest(worlds))
            or not 0 < run["peak_bytes"] <= spec["cap_bytes"] or run["device"] != "cpu"):
        raise ValueError("registration, domain or resource receipt mismatch")
    store = Store(path / "objects")
    capsules = load("capsules.json")
    keys = [(c["seed"], c["family"], c["route"]) for c in capsules]
    expected = {(s, f, r) for s in spec["seeds"] for f in spec["families"]
                for r in ("iteration", "checkpoint", "independent")}
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError("incomplete capsule collection")
    planned = []
    for c in capsules:
        capsule = json.loads(store.get(c["id"]))
        scope = capsule["validity_domain"]
        if any(capsule["provenance"].get(k) != run[k] for k in
               ("implementation", "splits_sha256", "registration_sha256", "device", "fit_split")):
            raise ValueError("capsule provenance mismatch")
        if any(scope[k] != c[k] for k in ("family", "route", "seed")):
            raise ValueError("capsule index mismatch")
        replay(store, c["id"], worlds[c["family"]]["retrieval"], spec)
        planned.append(cairn_request(c["id"], scope))
    if planned != lines("cairn.jsonl"):
        raise ValueError("Cairn request mismatch")
    records = [r for parts in worlds.values() for r in training_records(parts["train"])]
    if records != lines("datagoblin_train.jsonl"):
        raise ValueError("training export mismatch")
    return dict(capsules_replayed=len(keys), oracle_predictions_replayed=sum(
        len(worlds[f]["retrieval"]) for _, f, _ in keys), cairn_requests_checked=len(planned),
                training_records_reverified=len(records))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    print(canonical(verify(p.parse_args().path)).decode())
