"""Cross-fit fixed-ridge digit readouts on BC01's saved answer states.

No language-model weights are loaded or changed. The only fitted model maps a
saved 2,048-dimensional answer-position state to ten digit scores. Exact prompt
sharing joins matched pairs into connected components before four folds are
assigned without labels. Standardization, label centering, and the intercept
use each training fold alone. Ridge strength is fixed at 1 before execution.

This exposed-data diagnostic measures supervised linear recoverability in two
small finite task suites. A fitted probe can learn associations between operand
features and answers. Its performance cannot establish where Basil computed an
answer or whether a small decoder can replace the full vocabulary coda.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import load_file


RIDGE = 1.0
FOLDS = 4
CLASSES = 10
SEED = 18261210


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def group_folds(fixtures: list[dict], rows: list[dict]) -> tuple[dict[str, int], dict]:
    """Join pairs that share a prompt and allocate whole components by size."""
    parent = {fixture["root_id"]: fixture["root_id"] for fixture in fixtures}

    def find(root: str) -> str:
        while parent[root] != root:
            parent[root] = parent[parent[root]]
            root = parent[root]
        return root

    def union(a: str, b: str) -> None:
        aa, bb = sorted((find(a), find(b)))
        parent[bb] = aa

    owners: dict[str, tuple[str, int]] = {}
    for fixture in fixtures:
        for side in ("clean", "corrupt"):
            prompt = fixture[f"{side}_prompt"]
            label = int(fixture[f"{side}_answer"])
            if prompt in owners:
                old_root, old_label = owners[prompt]
                if label != old_label:
                    raise ValueError("An identical prompt has inconsistent gold labels")
                union(fixture["root_id"], old_root)
            else:
                owners[prompt] = (fixture["root_id"], label)
    groups: dict[str, list[str]] = defaultdict(list)
    for root in parent:
        groups[find(root)].append(root)
    root_group: dict[str, str] = {}
    components: dict[str, dict] = {}
    for index, (_, roots) in enumerate(sorted(groups.items())):
        group = f"component-{index:02d}"
        for root in roots:
            root_group[root] = group
        components[group] = {"roots": sorted(roots), "n_cases": 2 * len(roots)}
    if len(components) < FOLDS:
        raise ValueError("Too few prompt-sharing components for the fixed four-fold design")

    def order_key(item):
        group, component = item
        tie = hashlib.sha256(f"{SEED}/{group}".encode()).hexdigest()
        return (-component["n_cases"], tie)

    fold_sizes = [0] * FOLDS
    for group, component in sorted(components.items(), key=order_key):
        fold = min(range(FOLDS), key=lambda f: (fold_sizes[f], f))
        components[group]["fold"] = fold
        fold_sizes[fold] += component["n_cases"]
    assignments = {
        row["case_id"]: components[root_group[row["root_id"]]]["fold"]
        for row in rows
    }
    for row in rows:
        row["group_id"] = root_group[row["root_id"]]
        row["fold"] = assignments[row["case_id"]]
    audits = []
    for fold in range(FOLDS):
        train = [row for row in rows if row["fold"] != fold]
        test = [row for row in rows if row["fold"] == fold]
        prompt_overlap = {r["prompt"] for r in train} & {r["prompt"] for r in test}
        pair_overlap = {r["root_id"] for r in train} & {r["root_id"] for r in test}
        group_overlap = {r["group_id"] for r in train} & {r["group_id"] for r in test}
        assert not prompt_overlap and not pair_overlap and not group_overlap
        audits.append({
            "fold": fold,
            "n_train": len(train),
            "n_test": len(test),
            "test_case_ids": [r["case_id"] for r in test],
            "test_group_ids": sorted({r["group_id"] for r in test}),
            "train_class_counts": [sum(r["label"] == c for r in train) for c in range(CLASSES)],
            "test_class_counts": [sum(r["label"] == c for r in test) for c in range(CLASSES)],
            "train_operations": dict(Counter(r["operation"] for r in train)),
            "test_operations": dict(Counter(r["operation"] for r in test)),
            "exact_prompt_overlap": 0,
            "matched_pair_overlap": 0,
            "component_overlap": 0,
        })
    return assignments, {
        "n_prompt_cases": len(rows),
        "n_pair_ids": len(parent),
        "n_unique_prompts": len(owners),
        "n_components": len(components),
        "components": components,
        "folds": audits,
        "assignment_uses_labels": False,
        "independence_attested": False,
    }


def ridge_scores(train: torch.Tensor, test: torch.Tensor, labels: torch.Tensor):
    """Train-only centering/standardization with an unpenalized intercept."""
    # Saved BF16 values enter as FP32. The tiny dual solve uses FP64 so the
    # n_train-by-n_train system remains stable without changing ridge strength.
    train, test = train.double(), test.double()
    mean = train.mean(0)
    scale = train.std(0, correction=0)
    zero_variance = scale <= 1e-8
    scale = torch.where(zero_variance, torch.ones_like(scale), scale)
    xtrain = (train - mean) / scale
    xtest = (test - mean) / scale
    targets = F.one_hot(labels, num_classes=CLASSES).double()
    intercept = targets.mean(0)
    kernel = xtrain @ xtrain.T
    kernel.diagonal().add_(RIDGE)
    dual = torch.linalg.solve(kernel, targets - intercept)
    scores = xtest @ xtrain.T @ dual + intercept
    if scores.shape != (test.shape[0], CLASSES) or not torch.isfinite(scores).all():
        raise RuntimeError("Invalid ridge score matrix")
    return scores, {
        "zero_variance_features": int(zero_variance.sum()),
        "feature_dimension": train.shape[1],
        "ridge": RIDGE,
        "training_rows": train.shape[0],
        "all_ten_target_dimensions_retained": True,
    }


def summarize(predictions: list[dict]) -> dict:
    methods = ("full_head", "digit_head", "ridge", "shuffled_ridge", "majority")
    result = {}
    for stage in range(8):
        selected = [row for row in predictions if row["stage"] == stage]
        stages = {}
        for method in methods:
            key = f"{method}_correct"
            by_fold = []
            for fold in range(FOLDS):
                rr = [row for row in selected if row["fold"] == fold]
                by_fold.append(sum(row[key] for row in rr) / len(rr))
            by_group: dict[str, list[int]] = defaultdict(list)
            by_operation: dict[str, list[int]] = defaultdict(list)
            for row in selected:
                by_group[row["group_id"]].append(row[key])
                by_operation[row["operation"]].append(row[key])
            correct = sum(row[key] for row in selected)
            stages[method] = {
                "correct": correct,
                "n_cases": len(selected),
                "accuracy": correct / len(selected),
                "component_macro_accuracy": sum(sum(v) / len(v) for v in by_group.values()) / len(by_group),
                "fold_accuracies": by_fold,
                "fold_accuracy_min": min(by_fold),
                "fold_accuracy_max": max(by_fold),
                "by_operation": {op: {"correct": sum(v), "n_cases": len(v)}
                                 for op, v in sorted(by_operation.items())},
            }
        stages["train_frequency_guess_expected_accuracy"] = sum(
            row["train_frequency_of_gold"] for row in selected
        ) / len(selected)
        result[str(stage)] = stages
    return result


def evaluate(folder: Path, output: Path) -> dict:
    fixtures = json.loads((folder / "fixtures.json").read_text())
    rows = []
    for fixture in fixtures:
        for side in ("clean", "corrupt"):
            rows.append({
                "case_id": fixture["root_id"] + "/" + side,
                "root_id": fixture["root_id"],
                "side": side,
                "family": fixture["family"],
                "operation": fixture["operation"],
                "prompt": fixture[f"{side}_prompt"],
                "label": int(fixture[f"{side}_answer"]),
            })
    assignments, folds = group_folds(fixtures, rows)
    labels = torch.tensor([r["label"] for r in rows], dtype=torch.long)
    fold_ids = torch.tensor([assignments[r["case_id"]] for r in rows], dtype=torch.long)
    states = load_file(str(folder / "answer_states.safetensors"), device="cpu")
    teacher = {}
    for line in (folder / "raw.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["arm"] == "prefix":
            key = (row["case_id"], row["stage"])
            if key in teacher:
                raise ValueError(f"Repeated teacher readout {key}")
            teacher[key] = row
    predictions = []
    fits = []
    shuffle_offset = int(hashlib.sha256(folder.name.encode()).hexdigest()[:8], 16)
    for stage in range(8):
        features = torch.stack([
            states[row["case_id"].replace("/", "__") + f"__k{stage}"].reshape(-1).float()
            for row in rows
        ])
        for fold in range(FOLDS):
            train_idx = torch.where(fold_ids != fold)[0]
            test_idx = torch.where(fold_ids == fold)[0]
            train_y = labels[train_idx]
            generator = torch.Generator().manual_seed(SEED + shuffle_offset + fold)
            permutation = torch.randperm(len(train_idx), generator=generator)
            shuffled_y = train_y[permutation]
            scores, receipt = ridge_scores(features[train_idx], features[test_idx], train_y)
            shuffled_scores, shuffled_receipt = ridge_scores(
                features[train_idx], features[test_idx], shuffled_y
            )
            counts = torch.bincount(train_y, minlength=CLASSES)
            majority = int(counts.argmax())
            fits.append({
                "stage": stage,
                "fold": fold,
                "train_case_ids": [rows[int(i)]["case_id"] for i in train_idx],
                "test_case_ids": [rows[int(i)]["case_id"] for i in test_idx],
                "shuffled_training_labels": shuffled_y.tolist(),
                "training_labels": train_y.tolist(),
                "shuffle_seed": SEED + shuffle_offset + fold,
                "shuffle_unchanged_labels": int((train_y == shuffled_y).sum()),
                "majority_label": majority,
                "train_class_counts": counts.tolist(),
                "ridge_fit": receipt,
                "shuffled_ridge_fit": shuffled_receipt,
            })
            for local, index in enumerate(test_idx.tolist()):
                row = rows[index]
                fixed = teacher[(row["case_id"], stage)]
                if int(fixed["answer"]) != row["label"]:
                    raise ValueError("Teacher labels disagree with fixture metadata")
                ridge_pred = int(scores[local].argmax())
                shuffled_pred = int(shuffled_scores[local].argmax())
                predictions.append({
                    **row,
                    "stage": stage,
                    "full_head_correct": fixed["correct"],
                    "full_head_predicted_token_id": fixed["predicted_token_id"],
                    "full_head_predicted_text": fixed["predicted_text"],
                    "digit_head_correct": fixed["digit_correct"],
                    "digit_head_predicted_digit": fixed["predicted_digit"],
                    "ridge_correct": int(ridge_pred == row["label"]),
                    "ridge_predicted_digit": ridge_pred,
                    "ridge_scores": scores[local].tolist(),
                    "shuffled_ridge_correct": int(shuffled_pred == row["label"]),
                    "shuffled_ridge_predicted_digit": shuffled_pred,
                    "shuffled_ridge_scores": shuffled_scores[local].tolist(),
                    "majority_correct": int(majority == row["label"]),
                    "majority_predicted_digit": majority,
                    "train_frequency_of_gold": float(counts[row["label"]] / len(train_idx)),
                })
    predictions.sort(key=lambda r: (r["stage"], r["case_id"]))
    assert len(predictions) == len(rows) * 8
    assert len({(r["case_id"], r["stage"]) for r in predictions}) == len(predictions)
    output.mkdir(parents=True, exist_ok=False)
    dump(output / "folds.json", folds)
    dump(output / "fit_receipts.json", fits)
    with (output / "predictions.jsonl").open("w") as handle:
        for row in predictions:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    summary = summarize(predictions)
    dump(output / "summary.json", summary)
    return {"folds": folds, "summary": summary}


def report(datasets: dict[str, dict]) -> str:
    lines = [
        "# BC01 supervised digit readout diagnostic", "",
        "Four fixed folds group all exact shared prompts and keep each counterfactual pair together. "
        "Ridge strength is 1. Feature scaling and the intercept use the training fold. "
        "The learned readout chooses among ten digits, so the restricted fixed-head column supplies the matched answer-alphabet comparison.",
        "", "Every row below scores the same 64 prompt cases. All outcomes remain exposed development data.", "",
    ]
    for name, data in datasets.items():
        folds = data["folds"]
        lines.extend([
            f"## {name}", "",
            f"{folds['n_pair_ids']} pair IDs contain {folds['n_unique_prompts']} unique prompts and "
            f"{folds['n_components']} connected components. Exact prompt, pair and component overlap across every train/test boundary is zero.",
            "",
            "| Coda blocks | Fixed head, full vocabulary | Fixed head, ten digits | Cross-fitted ridge | Shuffled training labels | Training-majority baseline |",
            "|---:|---:|---:|---:|---:|---:|",
        ])
        for stage in range(8):
            s = data["summary"][str(stage)]
            values = [f"{s[m]['correct']}/{s[m]['n_cases']}" for m in (
                "full_head", "digit_head", "ridge", "shuffled_ridge", "majority"
            )]
            lines.append(f"| {stage} | " + " | ".join(values) + " |")
        lines.extend(["", "Ridge accuracy across the four held-out folds:", ""])
        for stage in (0, 3, 7):
            values = data["summary"][str(stage)]["ridge"]["fold_accuracies"]
            lines.append(f"- Coda {stage}: " + ", ".join(f"{v:.1%}" for v in values) + ".")
        lines.append("")
    lines.extend([
        "## Scope and uncertainty", "",
        "The folds describe variation within these finite suites. Their training sets overlap, and the "
        "prompt-sharing components do not certify independent draws from a task population. No confidence "
        "interval or confirmation claim is attached to these counts. A single fixed shuffle supplies a "
        "diagnostic control; it does not estimate a null tail.", "",
        "In the elementary suite, all copy pairs belong to one prompt-sharing component. That component "
        "must be held out together, leaving its training fold without copy examples. Per-operation counts "
        "and complete fold membership remain in the receipts.", "",
        "Supervised accuracy shows that the frozen states support this fitted ten-class mapping. The "
        "readout can learn associations between operand features and the target digit, so these results "
        "do not identify a completed reasoning step. Poor probe accuracy also depends on the fixed "
        "regularization, training size and feature scaling. Those settings were left unchanged after "
        "the results were observed.", "",
        "The probe leaves Basil's weights unchanged. Replacing its general vocabulary decoder, preserving "
        "free generation, and teaching the core to work with a smaller coda remain separate experiments.", "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    manifest = {
        "experiment_id": "BASIL-CODA-BC01-LINEAR-READOUT",
        "evidence": "adaptive_development_diagnostic",
        "independence_attested": False,
        "sealed_readout": False,
        "checkpoint_weights_loaded_or_changed": False,
        "features": "saved answer-position BF16 hidden states converted to FP32",
        "class_count": CLASSES,
        "ridge": RIDGE,
        "ridge_objective": "sum squared residuals + lambda times squared coefficient norm; intercept unpenalized",
        "fold_count": FOLDS,
        "fold_assignment": "prompt-sharing connected components, largest first, seeded-hash tie order, least-loaded fold",
        "preprocessing": "train-only feature mean and population standard deviation; std <= 1e-8 replaced by 1",
        "solve_dtype": "float64 dual solve after FP32 feature conversion",
        "shuffle": "one fold-local training-label permutation per fold, shared across stages, counts preserved",
        "hyperparameter_selection_after_outcomes": False,
        "seed": SEED,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "script_sha256": sha256(Path(__file__)),
        "source_files": {
            folder.name: {name: sha256(folder / name) for name in (
                "fixtures.json", "answer_states.safetensors", "raw.jsonl", "manifest.json"
            )} for folder in args.datasets
        },
    }
    dump(args.output / "manifest.json", manifest)
    all_results = {}
    for folder in args.datasets:
        result = evaluate(folder, args.output / folder.name)
        all_results[folder.name] = result
        print(json.dumps({"dataset": folder.name, "n_components": result["folds"]["n_components"],
              "ridge_correct_by_stage": [result["summary"][str(k)]["ridge"]["correct"] for k in range(8)],
              "digit_head_correct_by_stage": [result["summary"][str(k)]["digit_head"]["correct"] for k in range(8)],
              "shuffled_correct_by_stage": [result["summary"][str(k)]["shuffled_ridge"]["correct"] for k in range(8)]}), flush=True)
    (args.output / "REPORT.md").write_text(report(all_results))
    dump(args.output / "runtime.json", {"finished": True, "elapsed_seconds": time.time() - started})


if __name__ == "__main__":
    with torch.inference_mode():
        main()
