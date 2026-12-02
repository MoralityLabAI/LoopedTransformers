"""Portable, content-addressed numeric objects, capsule manifests and consumer exports."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .fixtures import REG_DIR, canonical, digest, oracle
from .transport import decode


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)

    def put(self, data, extension):
        name = sha(data) + "." + extension
        path = self.path / name
        if path.exists():
            self.get(name)
        else:
            temporary = NamedTemporaryFile(dir=self.path, delete=False)
            tmp = Path(temporary.name)
            try:
                with temporary:
                    temporary.write(data)
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
        return name

    def get(self, name):
        if Path(name).name != name or len(name.split(".")[0]) != 64:
            raise ValueError("invalid object name")
        data = (self.path / name).read_bytes()
        if sha(data) != name.split(".")[0]:
            raise ValueError(f"capsule object failed checksum: {name}")
        return data

    def arrays(self, values):
        buf = io.BytesIO()
        np.savez_compressed(buf, **values)
        return self.put(buf.getvalue(), "npz")

    def load_arrays(self, name):
        with np.load(io.BytesIO(self.get(name)), allow_pickle=False) as f:
            return dict(f)

    def json(self, value):
        return self.put(canonical(value), "json")


def checkpoint(store, net):
    return store.arrays({k: v.detach().numpy() for k, v in net.state_dict().items()})


def make_capsule(store, *, codec, wire, domain, provenance, receipt, source, target):
    transport = store.arrays({k: v for k, v in codec.items() if isinstance(v, np.ndarray)})
    return store.json(dict(schema="akc.capsule.v1", provenance=provenance, validity_domain=domain,
                           transport=dict(method="pca", format="little-endian-float16",
                                          params=transport, coordinates=store.arrays({"wire": wire}),
                                          source=source, target=target, source_loop=1, target_loop=2,
                                          count=len(wire), rank=wire.shape[1]),
                           oracle_receipt=store.json(receipt)))


def replay(store, capsule_id, worlds, spec):
    from .learning import CLASSES, Reasoner, resume
    import torch
    from .fixtures import digest, features
    from .transport import encode

    c = json.loads(store.get(capsule_id))
    t, domain = c["transport"], c["validity_domain"]
    family = domain["family"]
    if (c["schema"] != "akc.capsule.v1" or any(w.family != family for w in worlds)
            or domain["ordered_roots"] != [w.root for w in worlds]):
        raise ValueError("capsule scope mismatch")
    if (t["method"], t["format"], t["source_loop"], t["target_loop"], t["rank"], t["count"]) != (
            "pca", "little-endian-float16", 1, 2, spec["rank"], len(worlds)):
        raise ValueError("unsupported transport metadata")
    if domain["ordered_problems_sha256"] != digest([w.problem for w in worlds]):
        raise ValueError("capsule input mismatch")
    x = torch.tensor([features(family, w.problem) for w in worlds], dtype=torch.float32)

    def model(ref):
        net = Reasoner(x.shape[1], CLASSES[family], spec)
        net.load_state_dict({k: torch.from_numpy(v) for k, v in store.load_arrays(ref).items()})
        return net.eval()

    receipt = json.loads(store.get(c["oracle_receipt"]))
    codec = store.load_arrays(t["params"])
    wire = store.load_arrays(t["coordinates"])["wire"]
    if wire.dtype != np.dtype("<f2") or wire.shape != (len(worlds), spec["rank"]):
        raise ValueError("invalid state payload")
    with torch.no_grad():
        h = model(t["source"]).states(x)[t["source_loop"]].numpy()
        # Numerical libraries can round coordinates on opposite sides of an fp16 boundary.
        if not np.allclose(encode(codec, h), wire, rtol=0.002, atol=0.00001):
            raise ValueError("source state mismatch")
    pred = resume(model(t["target"]), decode(codec, wire), t["target_loop"]).tolist()
    gold = [oracle(family, w.problem) for w in worlds]
    if receipt != dict(prediction=pred, oracle=gold, correct=[a == b for a, b in zip(pred, gold)]):
        raise ValueError("oracle receipt mismatch")
    return receipt


INSTRUCTIONS = {
    "boolean_repair": "Return the six-bit mask with the fewest flips from start, breaking ties by integer value. Its popcount parity must equal parity, it must overlap clause, and bits forbidden and forbidden+1 cannot both be set.",
    "pointer_chase": "Return the final node after following table from start for hops steps.",
    "storyworld": "Return 1 if the secret ending is reachable within horizon under the specified rival, else 0. State is [trust,evidence,heat,scene].",
    "boundary_factor": "Return the bitmask of supported readout values given node=value. Each domain and each row of a binary edge relation is a four-bit allowed-value mask. Require a full joint witness.",
}


def prompt(family, problem):
    rules = INSTRUCTIONS[family]
    if family == "storyworld":
        from research_gym.ink_fp_audit_02.gyms import STORY_RULES
        rules += " " + STORY_RULES + " Under frozen the rival always waits."
    return rules + "\n" + canonical(problem).decode()


def training_records(worlds):
    committed = json.loads((REG_DIR / "splits.json").read_bytes())
    train = {f: {v["root"]: v["pair"] for v in p["train"]} for f, p in committed.items()}
    for w in worlds:
        if train[w.family].get(w.root) != digest([w.problem, w.twin]):
            raise ValueError("SFT export requires a registered training world")
        yield dict(id=f"akc-v1/{w.family}/{w.root}", root=w.root, family_id="akc/"+w.family,
                   source="LoopedTransformers.research_gym.akc", split="train", training_ready=False,
                   evidence_class="synthetic_exact_oracle",
                   messages=[dict(role="user", content=prompt(w.family, w.problem)),
                             dict(role="assistant", content=str(oracle(w.family, w.problem)))])


def cairn_request(capsule_id, domain):
    content = dict(schema="akc.cairn.reference.v1", capsule=capsule_id, family=domain["family"],
                   route=domain["route"], seed=domain["seed"], scope="finite synthetic retrieval worlds")
    return {"name": "remember_memory", "arguments": {"kind": "fact", "content": canonical(content).decode()}}


def teacher_rollout(world):
    from research_gym.ink_fp_audit_01 import tinker_remote as inky
    payload = inky.request_payload(prompt(world.family, world.problem), "low", 256)
    return inky.sample(os.environ["TINKER_API_KEY"], payload)
