"""Rebuild both proof layers and check all recorded choices without trusting model text."""

import json
import sys
from hashlib import sha256
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from lcgrt_v3.lean_orbit.batch import collect
from lcgrt_v3.lean_orbit.batch import validate as check_order
from lcgrt_v3.lean_orbit.emit import HERE as ORBIT
from lcgrt_v3.lean_orbit.emit import certificate
from lcgrt_v3.lean_orbit.rank import Ranker
from lcgrt_v3.lean_orbit.sharp import append

from .emit import Compiler
from .expert import SEED, STRATEGIES, examples, load, pool
from .explain import relate, witness_graph
from .planner import TRIALS, parse, prompt
from .regions import basis
from .service import SCHEDULES, describe, run, validate

HERE = Path(__file__).parent
NAMES = (
    "transformation_bound",
    "orbit_bound",
    "Example.sharp",
    "exact_test",
    "Minimum.lower",
    "Minimum.attained",
)


def check_axioms(text, final=False):
    expected = [
        f"'TwoClosures.{name}' depends on axioms: [propext, Classical.choice, Quot.sound]"
        for name in (NAMES + (("Minimum.least_size",) if final else ()))
    ]
    if text.splitlines() != expected:
        raise ValueError("Unexpected kernel report")


def verify_order(root, packet, tmp):
    model = Ranker(root).models["loop"]
    if collect(model, "dual") != packet:
        raise ValueError("Upper worker mismatch")
    routes = check_order(packet, "dual")
    certificate(tmp, routes)
    append(tmp)
    if (tmp / "LeanOrbit.lean").read_bytes() != (ORBIT / "LeanOrbit.lean").read_bytes():
        raise ValueError("Different normalization proof")


def audit(root, training):
    data = json.loads((root / "record.json").read_text())
    with TemporaryDirectory() as d:
        tmp = Path(d)
        verify_order(root, data["identities"], tmp)
        if training:
            pool(tmp)
            src = (tmp / "Pool.lean").read_bytes()
            fit = json.loads((root / "fit.json").read_text())
            if src != (root / "Pool.lean").read_bytes() or fit != {
                "seed": SEED,
                "epochs": 8,
                "pool": sha256(src).hexdigest(),
                "rows": examples()[3],
            }:
                raise ValueError("Training pool or labels changed")
    fitted = load(root)
    context = describe(fitted)
    if data["context"] != context:
        raise ValueError("Context changed")
    seen = set()
    outcomes = {}
    for row in data["runs"]:
        key = (row["schedule"], row["policy"])
        if key in seen or row["end_to_end"] < row["rpc_seconds"] or row["rpc_seconds"] < 0:
            raise ValueError("Duplicate or untimed run")
        seen.add(key)
        validate(*key, row)
        if run(fitted, *key)["selected"] != row["selected"]:
            raise ValueError("Control mismatch")
        outcomes[key] = row
    if seen != set(product(SCHEDULES, STRATEGIES)):
        raise ValueError("Missing control")
    votes = []
    for (mode, key), v, row in zip(TRIALS, data["votes"], data["controlled"], strict=True):
        plan = parse(v["content"], key)
        if (
            mode != v["mode"]
            or key != v["key"]
            or prompt(mode, key, context) != v["messages"]
            or plan != v["schedule"]
            or v["seconds"] < 0
            or v["usage"]["prompt_tokens"] + v["usage"]["completion_tokens"] != v["usage"]["total_tokens"]
        ):
            raise ValueError("Misbound controller response")
        if plan is not None:
            validate(plan, "loop", row)
            if row["selected"] != outcomes[plan, "loop"]["selected"]:
                raise ValueError("Different proof plan")
        elif row is not None:
            raise ValueError("Unrequested computation")
        votes.append(
            {
                "mode": mode,
                "aliases": key,
                "schedule": plan,
                "count": len(row["selected"]) if row else 0,
                "tokens": v["usage"]["total_tokens"],
                "seconds": v["seconds"] + (row["end_to_end"] if row else 0),
            }
        )
    return data, votes


def build(root, verify=False):
    data, votes = audit(root, verify)
    first = data["controlled"][0]
    if first is None or len(first["selected"]) != 18 or first["schedule"] != "AA":
        raise ValueError("First controlled certificate unavailable")
    selected, proof = validate("AA", "loop", first)
    c = Compiler(proof)
    source = c.render(selected).rstrip() + "\n\n" + (HERE / "Least.lean.in").read_text(encoding="utf8")
    trace = []
    for t in selected:
        steps = []
        while t is not None:
            prev, rule = proof[t]
            steps.append({"region": basis(t), "rule": rule})
            t = prev
        trace.append(steps[::-1])
    records = {
        "controlled": votes,
        "matrix": {
            s: {r["policy"]: len(r["selected"]) for r in data["runs"] if r["schedule"] == s}
            for s in SCHEDULES
        },
        "code_sha256": sha256(source.encode()).hexdigest(),
        "order_lemmas": len(c.edges),
        "point_lemmas": len(c.points),
        "short_argument": relate(first["selected"]),
        "orbit": witness_graph(),
        "proofs": trace,
    }
    for name, content in (
        ("LeanMinimum.lean", source),
        ("summary.json", json.dumps(records, indent=2) + "\n"),
    ):
        if verify:
            if (root / name).read_bytes() != content.encode():
                raise ValueError("Changed file " + name)
        else:
            (root / name).write_bytes(content.encode())
    if verify:
        if source.encode() != (HERE / "LeanMinimum.lean").read_bytes():
            raise ValueError("Theorem changed")
        for name in ("pool.txt", "axioms.txt"):
            check_axioms((root / name).read_text(), name == "axioms.txt")
    print(records["matrix"])
    print(records["code_sha256"])


if __name__ == "__main__":
    build(Path(sys.argv[1]), "--verify" in sys.argv[2:])
