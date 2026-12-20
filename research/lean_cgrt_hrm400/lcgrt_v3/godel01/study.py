"""Development-only I/O, reference isolation and EvalMath controls."""
import hashlib
import json
import os
import subprocess
import sys
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
V3 = HERE.parent
OUT = HERE / "results"
ARM = V3 / "arm3c_twingold_v4"
EV = Path(os.environ.get("EVALMATH", HERE.parents[4] / "ev")).resolve()
BASE = "bed6fb7e5d39e30052ce3a1078a8bbb55111c6b0"


def read(p):
    return json.loads(Path(p).read_text(encoding="utf8"))


def write(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                 encoding="utf8", newline="\n")


def digest(x):
    return hashlib.sha256(x if isinstance(x, bytes) else x.encode()).hexdigest()


def corpora():
    for name, f in [("twingold", "twingold_fqt"), ("resolutions", "resolutions_leaf")]:
        d = read(V3 / "leandojo_gym" / (f + "_slice.json"))
        assert all(t["split"] in ("dev_train", "dev_val") for t in d["tasks"])
        yield name, d


def archive():
    return read(ARM / "npu_hybrid_receipts.json")["receipts"]


def key(t):
    return t["module"], t["full_name"]


def pilot(tag, effects):
    # One difference and the largest matched sham per module.
    spec = dict(schema_version=1, experiment_id=tag, alpha="0.05",
                independent_unit="source module, shared ancestors possible",
                scientific_min_effect="0.10", target_effect="0.20",
                measurement_resolution=str(Fraction(1, len(effects))),
                planned_comparisons=64, confirm_units_planned=20,
                sham_quantile="0.95", sham_confidence="0.95",
                heldout_sealed=False, units_independent=False,
                pilot_from_development_only=True, pilot=[])
    for module, rows in sorted(effects.items()):
        means = [str(Fraction(sum(col), len(rows))) for col in zip(*rows)]
        spec["pilot"].append(dict(unit_id=module, paired_effect=means[0], sham_effects=means[1:]))
    src = OUT / (tag + ".pilot.json")
    dst = OUT / (tag + ".preflight.json")
    write(src, spec)
    exe = EV / "skills/evalmath-mechinterp-power/scripts/preflight.py"
    r = subprocess.run([sys.executable, str(exe), "--pilot", str(src), "--out", str(dst),
                        "--strict", "--report"])
    if r.returncode != 2 or read(dst)["confirmation_authorized"]:
        raise RuntimeError("Expected a non-confirmatory development gate")
    write(dst, read(dst))  # stable LF encoding across hosts
    print(tag, r.returncode, read(dst)["verdict"], read(dst)["reasons"])


def gate(tag, rows):
    from research_gym.scripts.evalmath_fsi_gate import score
    reg = OUT / "registration.json"
    raw = OUT / (tag + ".jsonl")
    raw.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows),
                   encoding="utf8", newline="\n")
    result = score(raw, reg)
    assert result["verdict"] not in ("confirmed", "exact_finite_result")
    write(OUT / (tag + ".fsi.json"), result)
    print(tag, result["verdict"])


if __name__ == "__main__":
    write(OUT / "registration.json", dict(schema_version=1, experiment_id="LCGRT-GODEL-01",
          target_population="reused Arm3C development modules only", evaluation_mode="sampled",
          alpha="0.05", minimum_effect="0.10", planned_comparisons=64,
          hypothesis_preregistered=False, sealed_readout=False, clusters_independent=False,
          exchangeable_pair_labels=False))
    ar = archive()
    groups = defaultdict(list)
    cases = []
    core, full, blind = [{key(r): r for r in ar[x] if r["loaded"]} for x in
                         ["LCGRT-v4-Core+NPU", "LCGRT-v4-Full+NPU", "NPU-Only-Blind"]]
    assert core.keys() == full.keys() == blind.keys() and len(core) == 20
    for k in core:
        c, f, b = [int(a[k]["certified"]) for a in [core, full, blind]]
        # Archive sensitivity only. Full vs Core is NOT a randomized shuffle.
        groups[k[0]].append((c-b, f-c))
        cases.append(dict(case_id=k[1], root_id=k[0], candidate_correct=c, control_correct=b))
    pilot("archive", groups)
    gate("archive", cases)
