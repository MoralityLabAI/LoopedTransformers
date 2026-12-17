"""Train-only exact-oracle export in the DataGoblin GDK curation/SFT envelope."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from .tasks import TASKS, digest, is_deeper, observable, rollout, split_cases, verified


DESCRIPTIONS = {
    "modular": "Tokens are [operation, a, b] modulo 13. Operation 0 adds and 1 subtracts.",
    "boolean": "Tokens are [corrupted bitmask, anchor bit, adjacent XOR checks]. Repair from low bit to high bit.",
    "pointer": "Tokens are [start, hops, successors in node order]. Follow one edge per hop.",
    "lbf": "Tokens are [variable-0 value, four domain masks, four relation masks for each lexicographic pair]. "
           "16 marks a missing relation. Return the support mask of variable 3 under the condition.",
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def public_message(case):
    """Render text and exact character spans for the discrete public input tokens."""
    text = '{"tokens": ['
    spans = []
    for i, value in enumerate(case.tokens):
        if i:
            text += ", "
        start = len(text)
        text += str(value)
        spans.append((start, len(text)))
    return text + "]}", spans


def records(case):
    trace = rollout(case)
    if not verified(case, trace):
        raise ValueError(f"refusing unverified trajectory {case.id}")
    prompt, spans = public_message(case)
    messages = [
        {"role": "system", "content": DESCRIPTIONS[case.task]},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": canonical({
            "answer": trace.answer, "initial": trace.initial,
            "states": trace.states, "observations": trace.observations,
        })},
    ]
    identifier = f"{case.id}/exact"
    row = {
        "id": identifier, "root": case.root, "family_id": f"mpe01/{case.task}", "split": "train",
        "source": "loopedtransformers.mpe01", "evidence_class": "synthetic_exact_oracle",
        "training_ready": False, "messages": messages,
        "verification": {"passed": True, "verifier": "mpe01.exact.v1", "sha256": digest(messages)},
    }
    sparse = {
        "id": identifier, "root": case.root, "family_id": row["family_id"], "split": "train",
        "operation": case.operation, "authority": "observable", "message_index": 1,
        "prompt_sha256": sha256(prompt.encode()).hexdigest(),
        "sites": [{"span": spans[index - 1], "coordinates": [round(v, 7) for v in values]}
                  for index, values in observable(case)],
    }
    return row, sparse


def export(out: Path):
    out.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    corpus = out / "sft.jsonl"
    annotations = out / "concept-annotations.jsonl"
    custody = {}
    with corpus.open("x", encoding="utf-8", newline="\n") as data, annotations.open(
        "x", encoding="utf-8", newline="\n"
    ) as sidecar:
        for task in TASKS:
            partitions = split_cases(task)
            roots = [{c.root for c in cases} for cases in partitions.values()]
            if sum(map(len, roots)) != len(set.union(*roots)):
                raise ValueError("cross-split root collision")
            custody[task] = {split: digest(sorted({c.root for c in cases}))
                             for split, cases in partitions.items()}
            for case in partitions["train"]:
                if not is_deeper(case):
                    row, sparse = records(case)
                    data.write(canonical(row) + "\n")
                    sidecar.write(canonical(sparse) + "\n")
                    counts[row["family_id"]] += 1
    manifest = {
        "schema": "mpe01.gdk_sft_export.v1", "row_contract": "datagoblin.hillclimb.driver_sft.v1",
        "annotation_schema": "mpe01.observable_character_spans.v1",
        "rows": sum(counts.values()), "by_family": dict(counts), "root_split_sha256": custody,
        "training_ready": False, "artifacts": {
            p.name: sha256(p.read_bytes()).hexdigest() for p in (corpus, annotations)
        },
    }
    (out / "manifest.json").write_text(canonical(manifest) + "\n", encoding="utf-8")
    return manifest
