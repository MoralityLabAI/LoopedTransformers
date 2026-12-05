"""Audit the archived first-initialization SLT-BPD-03 readout on CPU."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import median

SEED = 41031
ARMS = ("base", "uniform", "causal", "shuffled", "difficulty", "final_only")
EFFORTS = (0.2, 0.7)
FAMILIES = ("affine", "boolean", "lean", "pointer")
SPLITS = {"dev": FAMILIES, "long": FAMILIES, "retention": ("bpd_nullspace", "recurrent_stopping")}
ANSWER_FORMS = {
    "affine": r"[0-9]{1,6}",
    "boolean": r"[A-H]",
    "lean": r"(?:0|[1-9][0-9]{0,5})\s*\|\s*(?:rfl|by rfl|by decide)",
    "pointer": r"[0-9]{1,6}",
    "bpd_nullspace": r"(?i:NONE|[A-E](?:\s*,\s*[A-E])*)",
    "recurrent_stopping": r"[+-]?\d+",
}


def answer_class(row):
    """Classify visible output, using the archived verifier bit for correctness."""
    text = row["text"].strip()
    lines = text.splitlines()
    answers = [line.removeprefix("ANSWER: ").strip() for line in lines if line.startswith("ANSWER: ")]
    if not answers and not re.search(r"(?im)^\s*answer\s*:", text):
        verdict = "missing_answer"
    elif (len(answers) != 1 or not lines[-1].startswith("ANSWER: ")
          or not re.fullmatch(ANSWER_FORMS[row["family"]], answers[0])):
        verdict = "malformed_answer"
    else:
        verdict = "correct" if row["correct"] else "wrong_parsed_answer"
        if row["family"] in SPLITS["retention"]:
            words = text.split()
            # Match the pinned LCD verifier's separate repetition guard.
            windows = Counter(tuple(words[i:i + 8]) for i in range(len(words) - 7))
            if any(n >= 5 for n in windows.values()):
                verdict = "repetition_rejected"
    if row["correct"] and verdict != "correct":
        raise ValueError("recorded correct answer conflicts with the archived output contract")
    return verdict


def finish_class(row, cap):
    if row["stop_reason"] == "length" and row["completion_tokens"] == cap:
        return "cap"
    if row["stop_reason"] == "stop" and row["completion_tokens"] < cap:
        return "stop_below_cap"
    return "other_or_inconsistent_stop"


def token_summary(tokens):
    return {"sum": sum(tokens), "median": median(tokens), "min": min(tokens), "max": max(tokens)}


def summarize(group):
    joint = defaultdict(Counter)
    for row in group:
        joint[row["finish"]][row["answer"]] += 1
    return {"rows": len(group), "correct": sum(row["correct"] for row in group),
            "completion_tokens": token_summary([row["completion_tokens"] for row in group]),
            "prompt_tokens_sum": sum(row["prompt_tokens"] for row in group),
            "finish_by_answer": {k: dict(v) for k, v in joint.items()},
            "empty_saved_text": sum(row["empty_saved_text"] for row in group),
            "state_state_answer_template": sum(row["state_template"] for row in group)}


def compare(pairs):
    outcomes, by_family = Counter(), defaultdict(Counter)
    lengths, both_stop = defaultdict(list), []
    for causal, control in pairs:
        effect = {(True, True): "both_correct", (False, False): "both_wrong",
                  (True, False): "gain", (False, True): "loss"}[causal["correct"], control["correct"]]
        outcomes[effect] += 1
        by_family[causal["family"]][effect] += 1
        pair = (causal["completion_tokens"], control["completion_tokens"])
        lengths[effect].append(pair)
        if causal["finish"] == control["finish"] == "stop_below_cap":
            both_stop.append(pair)
    outcomes = {key: outcomes[key] for key in ("gain", "loss", "both_correct", "both_wrong")}
    deltas = [a - b for group in lengths.values() for a, b in group]
    return {"roots": len(pairs), "correctness": outcomes,
            "same_correct_roots": outcomes["gain"] == outcomes["loss"] == 0,
            "by_family": {f: {k: counts[k] for k in outcomes} for f, counts in sorted(by_family.items())},
            "completion_token_delta_causal_minus_control": token_summary(deltas),
            "causal_shorter_equal_longer": [sum(d < 0 for d in deltas), deltas.count(0), sum(d > 0 for d in deltas)],
            "token_sums_by_outcome_causal_then_control": {
                key: [sum(a for a, _ in group), sum(b for _, b in group)] for key, group in lengths.items()},
            "both_stop_below_cap": {"roots": len(both_stop), "causal_tokens": sum(a for a, _ in both_stop),
                                    "control_tokens": sum(b for _, b in both_stop)}}


def inputs(directory):
    names = (f"evaluation-{SEED}.jsonl", "events.jsonl", f"training-{SEED}.json",
             f"summary-{SEED}.json", f"fsi-{SEED}-input.json", f"fsi-{SEED}.json")
    missing = [str(directory / name) for name in names if not (directory / name).is_file()]
    if missing:
        raise ValueError("missing archived inputs: " + ", ".join(missing))
    data, hashes = [], {}
    for name in names:
        raw = (directory / name).read_bytes()
        hashes[name] = sha256(raw).hexdigest()
        data.append([json.loads(line) for line in raw.splitlines()] if name.endswith(".jsonl") else json.loads(raw))
    return data, hashes


def row_key(row):
    return row["split"], row["effort"], row["root"], row["arm"]


def observation(row, cap):
    text = row["text"].strip()
    return {**{key: row[key] for key in ("correct", "family", "completion_tokens", "prompt_tokens")},
            "finish": finish_class(row, cap), "answer": answer_class(row), "empty_saved_text": not text,
            "state_template": bool(re.fullmatch(r"STATE 1: [0-9]+\nSTATE 2: [0-9]+\nANSWER: [^\n]+", text))}


def audit(directory):
    (evaluations, events, training, summary, fsi_input, fsi), hashes = inputs(directory)
    (registration,) = [event for event in events if event["event"] == "registration"]
    config = registration["config"]
    if (tuple(config["arms"]), tuple(config["efforts"]), config["primary_effort"], config["eval_cap"],
        config["confirmation"], tuple(config["primary_contrast"])) != (ARMS[1:], EFFORTS, 0.2, 2048, False,
                                                                       ("causal", "shuffled")):
        raise ValueError("unexpected archived protocol registration")
    for name, expected in registration["source_files"].items():
        if Path(name).name != name or sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"source differs from the registered runner: {name}")
    ledger = [{k: v for k, v in row.items() if k not in {"event", "utc"}} for row in events
              if row["event"] == "evaluation" and row["initialization_seed"] == SEED and row["revision"] == "revision1"]
    if sorted(evaluations, key=row_key) != sorted(ledger, key=row_key):
        raise ValueError("evaluation export differs from the journal rows")
    checkpoints = {"base": None, **{arm: info["sampler"] for arm, info in training.items()}}
    loaded = {e["model_path"] for e in events if e["event"] == "sampler" and e["base_model"] == registration["model"]}
    if (set(checkpoints) != set(ARMS) or len(set(checkpoints.values())) != len(ARMS)
            or not set(checkpoints.values()) <= loaded or any(info["seed"] != SEED or info["updates"] != config["updates"]
                                                             for info in training.values())):
        raise ValueError("wrong, incomplete, or unattested first-seed checkpoint")
    blocks = defaultdict(lambda: defaultdict(dict))
    metadata = {}
    for row in evaluations:
        split, effort, root, arm = row_key(row)
        if (split not in SPLITS or effort not in EFFORTS or arm not in ARMS or row["family"] not in SPLITS[split]
                or row["checkpoint"] != checkpoints[arm] or row["initialization_seed"] != SEED
                or row["revision"] != "revision1" or type(row["correct"]) is not bool):
            raise ValueError("unexpected evaluation scope or identity")
        identity = (split, row["family"], row["depth"])
        if metadata.setdefault(root, identity) != identity or arm in blocks[split, effort][root]:
            raise ValueError("duplicate pair key or inconsistent root metadata")
        blocks[split, effort][root][arm] = observation(row, config["eval_cap"])
    archived = {(r["slice"], r["effort"], r["arm"]): r for r in summary["metrics"]}
    by_arm_all_rows = defaultdict(list)
    output = {}
    for split, families in SPLITS.items():
        output[split] = {}
        for effort in EFFORTS:
            roots = blocks[split, effort]
            if (roots.keys() != blocks[split, EFFORTS[0]].keys() or any(set(a) != set(ARMS) for a in roots.values())
                    or Counter(metadata[root][1] for root in roots) != Counter({f: 6 for f in families})):
                raise ValueError(f"incomplete paired cohort in {split} at {effort}")
            by_arm = {}
            for arm in ARMS:
                group = [a[arm] for a in roots.values()]
                result = summarize(group)
                by_arm_all_rows[arm].extend(group)
                ref = archived[split, effort, arm]
                if (result["rows"], result["correct"], result["completion_tokens"]["sum"], result["prompt_tokens_sum"]) != (
                    ref["n_roots"], ref["correct"], ref["generated_tokens"], ref["prompt_tokens"]
                ):
                    raise ValueError("readout totals disagree with the archived summary")
                paired = Counter((a[arm]["correct"], a["base"]["correct"]) for a in roots.values())
                if (paired[True, False], paired[False, True]) != (ref["repairs"], ref["regressions"]):
                    raise ValueError("paired correctness disagrees with the archived summary")
                result["by_family"] = {f: summarize([r for r in group if r["family"] == f]) for f in families}
                by_arm[arm] = result
            output[split][str(effort)] = {"roots": len(roots), "arms": by_arm,
                "causal_vs": {arm: compare([(a["causal"], a[arm]) for a in roots.values()])
                              for arm in ("shuffled", "uniform", "base")}, "root_rows": dict(sorted(roots.items()))}
    cases = [{"case_id": root, "cluster_id": root, "candidate": int(a["causal"]["correct"]),
              "baseline": int(a["shuffled"]["correct"])} for root, a in sorted(blocks["dev", 0.2].items())]
    if (cases != sorted(fsi_input["cases"], key=lambda r: r["case_id"])
            or fsi["manifest_sha256"] != hashes[f"fsi-{SEED}-input.json"]):
        raise ValueError("FSI-01 evidence disagrees with paired primary outcomes")
    return {"seed": SEED, "model": registration["model"], "input_sha256": hashes,
            "registered_source_sha256": registration["source_files"], "registered_root_bundle_sha256": registration["roots_sha256"],
            "cap": config["eval_cap"], "primary_effort": config["primary_effort"], "evaluation_rows": len(evaluations),
            "fsi": {k: fsi[k] for k in ("verdict", "discordant", "p_bonferroni", "minimum_effect", "sealed_readout")},
            "all_rows_by_arm": {arm: summarize(group) for arm, group in by_arm_all_rows.items()}, "splits": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = audit(args.receipts)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    os.umask(0o077)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
