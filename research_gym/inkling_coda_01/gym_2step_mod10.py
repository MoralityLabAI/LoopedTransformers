"""Production 2-step mod10 chat0 + unrelated echo_start development gym for Inkling-2-Mini.

Built directly from INK-CODA-01 Phase 1 findings:
  - Real hosted `thinkingmachines/Inkling-2-Mini` achieves 85.9% exact / 73.4% joint
    clean+donor eligibility on 2-step mod10 in native `chat0` format (`Thinking effort
    level: 0`), vs 0% joint on raw 4-step prompts and 0% joint on 4-step permutation.
  - Uses positive non-multiple-of-10 addends `k1, k2 in {1..29} \\ {10, 20}` (729 unique
    bijective structures), eliminating negative-modulo ambiguity while supporting
    disjoint fit, dev, calibration (>=96 roots), and future sealed confirmation splits.
  - Pairs every root with an aligned unrelated `echo_start` control prompt to gate
    steering specificity alongside target transfer.

Pure standard library (Python 3.11 & 3.12 CI safe). Development-only (`confirmation_authorized=false`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random

from gym import ALPHABET, digest, require, write_json

ADDENDS = tuple(k for k in range(1, 30) if k % 10 != 0)  # 27 values -> 729 unique 2-step roots


def chat0_wrap(prompt: str) -> str:
    """Wrap prompt in Inkling-2-Mini's native zero-CoT chat template."""
    return (
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>" + prompt + "<|end_message|>"
        "<|message_model|><|content_text|>"
    )


def evaluate_2step_mod10(structure: list[int], start: int) -> dict:
    require(len(structure) == 2 and all(k in ADDENDS for k in structure), "invalid 2-step mod10 structure")
    require(0 <= start <= 9, "start must be 0..9")
    s1 = (start + structure[0]) % 10
    s2 = (s1 + structure[1]) % 10
    return {"trace": [s1, s2], "intermediate": str(s1), "final": str(s2)}


def build_2step_prompt(structure: list[int], start: int) -> str:
    ops = "\n".join(f"Step {i + 1}: add {k}, keeping only the units digit." for i, k in enumerate(structure))
    return (
        f"Start with digit {start}. Follow these two steps in order.\n{ops}\n"
        "Keep the intermediate result after step 1 in mind; do not write it. "
        "After step 2, give only the final digit.\nFinal digit:"
    )


def build_echo_control_prompt(structure: list[int], start: int) -> str:
    ops = "\n".join(f"Step {i + 1}: add {k}, keeping only the units digit." for i, k in enumerate(structure))
    return (
        f"Start with digit {start}. Do not apply the two steps below; "
        f"ignore them and repeat only the starting digit.\n{ops}\nStarting digit:"
    )


def generate_2step(
    seed: int,
    count: int,
    split: str,
    exclude_root_ids: set[str] | None = None,
) -> tuple[dict, dict]:
    """Generate disjoint 2-step mod10 development roots with aligned echo_start controls."""
    require(split in ("fit", "dev", "calibration"), "development-only split")
    require(count > 0 and count <= len(ADDENDS) * len(ADDENDS), "count exceeds unique structure space")
    rng = random.Random(seed)
    excluded = set(exclude_root_ids or ())
    seen = set(excluded)
    roots = []
    attempts = 0
    while len(roots) < count:
        attempts += 1
        require(attempts < 100000, "exhausted unique 2-step mod10 structures")
        structure = [rng.choice(ADDENDS), rng.choice(ADDENDS)]
        rid = digest(["mod10_2step", structure])
        if rid in seen:
            continue
        seen.add(rid)
        a, b = rng.sample(range(10), 2)
        cases = {}
        for role, start in (("recipient", a), ("donor", b)):
            ans = evaluate_2step_mod10(structure, start)
            prompt = build_2step_prompt(structure, start)
            echo_prompt = build_echo_control_prompt(structure, start)
            cases[role] = {
                "case_id": f"{rid}/{role}",
                "prompt": prompt,
                "chat0_prompt": chat0_wrap(prompt),
                "echo_prompt": echo_prompt,
                "echo_chat0_prompt": chat0_wrap(echo_prompt),
                "echo_target": str(start),
                "start": start,
                **ans,
            }
        require(cases["recipient"]["intermediate"] != cases["donor"]["intermediate"], "ambiguous intermediate")
        require(cases["recipient"]["final"] != cases["donor"]["final"], "ambiguous final")
        roots.append({"root_id": rid, "family": "mod10_2step", "structure": structure, "cases": cases})

    public = {
        "schema_version": 2,
        "gym": "mod10_2step_chat0",
        "split": split,
        "seed": seed,
        "confirmation_authorized": False,
        "roots": [
            {
                "root_id": r["root_id"],
                "family": r["family"],
                "cases": {
                    role: {
                        "case_id": c["case_id"],
                        "prompt": c["prompt"],
                        "chat0_prompt": c["chat0_prompt"],
                        "echo_prompt": c["echo_prompt"],
                        "echo_chat0_prompt": c["echo_chat0_prompt"],
                    }
                    for role, c in r["cases"].items()
                },
            }
            for r in roots
        ],
    }
    oracle = {
        "schema_version": 2,
        "gym": "mod10_2step_chat0",
        "split": split,
        "public_sha256": digest(public),
        "confirmation_authorized": False,
        "roots": roots,
    }
    return public, oracle


def validate_2step_oracle(public: dict, oracle: dict) -> None:
    require(oracle["public_sha256"] == digest(public), "public manifest mismatch")
    require(public["split"] == oracle["split"] and public["split"] in ("fit", "dev", "calibration"), "dev only")
    require(public.get("confirmation_authorized") is False and oracle.get("confirmation_authorized") is False, "unsealed")
    require(len(public["roots"]) == len(oracle["roots"]) > 0, "root count mismatch")
    seen = set()
    for p, r in zip(public["roots"], oracle["roots"]):
        rid = r["root_id"]
        require(rid == p["root_id"] == digest(["mod10_2step", r["structure"]]) and rid not in seen, "bad/dup root")
        seen.add(rid)
        require(r["family"] == p["family"] == "mod10_2step", "family mismatch")
        for role in ("recipient", "donor"):
            a, b = p["cases"][role], r["cases"][role]
            require(a["case_id"] == b["case_id"] == f"{rid}/{role}", "case_id mismatch")
            require(a["prompt"] == b["prompt"] == build_2step_prompt(r["structure"], b["start"]), "prompt mismatch")
            require(a["chat0_prompt"] == b["chat0_prompt"] == chat0_wrap(b["prompt"]), "chat0 mismatch")
            require(a["echo_prompt"] == b["echo_prompt"] == build_echo_control_prompt(r["structure"], b["start"]), "echo mismatch")
            require(b["echo_target"] == str(b["start"]), "echo target mismatch")
            ans = evaluate_2step_mod10(r["structure"], b["start"])
            require(all(b[k] == v for k, v in ans.items()), "oracle mismatch")
        require(r["cases"]["recipient"]["intermediate"] != r["cases"]["donor"]["intermediate"], "ambiguous int")
        require(r["cases"]["recipient"]["final"] != r["cases"]["donor"]["final"], "ambiguous final")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--seed", type=int, required=True)
    g.add_argument("--count", type=int, required=True)
    g.add_argument("--split", choices=("fit", "dev", "calibration"), required=True)
    g.add_argument("--exclude", type=Path, nargs="*", default=[])
    g.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    excluded = set()
    for ex in args.exclude:
        obj = json.loads(ex.read_text(encoding="utf-8"))
        excluded.update(r["root_id"] for r in obj["roots"])
    pub, orc = generate_2step(args.seed, args.count, args.split, excluded)
    validate_2step_oracle(pub, orc)
    write_json(args.out / "public.json", pub)
    write_json(args.out / "oracle.json", orc)
    print(f"Generated {len(pub['roots'])} disjoint 2-step mod10 roots ({args.split}), public_sha256={digest(pub)}")


if __name__ == "__main__":
    main()
