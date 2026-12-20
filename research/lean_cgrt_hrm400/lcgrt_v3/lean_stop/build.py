"""Export a standalone Lean file, including a trained MCP candidate pool."""

import argparse
from pathlib import Path

from lcgrt_v3.lean_router.split import read

from .exact import check_equation, direct, exact_top
from .train import SCALE
from .witness import FIELDS, allowed, apply, assemble

DIR = Path(__file__).resolve().parent


def witness(data):
    proof = data["proof"]
    # Reassemble only from safe identifiers. Do not paste raw MCP text into Lean.
    for item in data["requests"][0]["reply"]["items"]:
        for head in item["heads"]:
            if not allowed(head):
                raise ValueError("Invalid witness")
            term = "_root_." + head + " f hf"
            found = []
            for j, req in enumerate(data["requests"][-4:]):
                tactics = [line.strip() for line in proof.splitlines() if line.startswith("  · ")]
                if len(tactics) != 4:
                    break
                matches = [
                    p["name"]
                    for p in req["reply"]["items"]
                    if "· " + apply(p["name"], FIELDS[j]) == tactics[j]
                ]
                if len(matches) != 1:
                    break
                found.extend(matches)
            if len(found) == 4 and assemble(term, found) == proof:
                return proof
    raise ValueError("Invalid proof selection")


def sample(reply):
    rows = reply["anchors"]
    top = exact_top(rows)
    if top != [reply["decision"]["winner"]] or len(rows) < 2:
        raise ValueError("Expected a unique winner")
    out = [
        "noncomputable section",
        "namespace LeanStop.Sample",
        "",
        "/- Quantized inputs to the first MCP query, in original slot order. -/",
    ]
    for i, r in enumerate(rows):
        v = check_equation(r, direct(r)) / SCALE
        z = ", ".join(f"({n} : ℝ) / {SCALE}" for n in r[:8])
        out.extend(
            [
                f"def value{i} : ℝ := (equilibrium ![{z}] (({r[8]} : ℝ) / {SCALE})).2",
                f"theorem score{i} : value{i} = ({v.numerator} : ℝ) / {v.denominator} := by",
                f"  unfold value{i}",
                "  apply direct_score",
                "  norm_num [Fin.sum_univ_succ, direction, max_def]",
                "",
            ]
        )
    k = top[0]
    claims = " ∧\n    ".join(f"value{j} < value{k}" for j in range(len(rows)) if j != k)
    use = ", ".join(f"score{j}" for j in range(len(rows)))
    out.extend(
        [
            f"theorem uniqueBest :\n    {claims} := by",
            f"  norm_num [{use}]",
            "",
            "#print axioms uniqueBest",
            "",
            "end LeanStop.Sample",
            "end",
            "",
        ]
    )
    return "\n".join(out)


def render(root):
    data = read(root / "stop" / "witness.json")
    prefix = (DIR / "Contraction.lean").read_text(encoding="utf8")
    suffix = (DIR / "Certificate.in").read_text(encoding="utf8")
    return (
        "\n\n".join(t.rstrip() for t in (prefix, witness(data), suffix, sample(data["requests"][0]["reply"])))
        + "\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    expected = render(args.root).encode()
    dest = args.root / "stop" / "LeanStop.lean"
    if not args.verify:
        with dest.open("xb") as stream:
            stream.write(expected)
    if dest.read_bytes() != expected:
        raise ValueError("Changed Lean export")
