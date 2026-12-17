"""BC01: frozen-checkpoint coda readouts and causal interventions on CPU.

Every answer block starts from independent uniform token noise. A root is a
matched pair of prompts. Seeds, coda stages, and patch arms remain observations
of that root. This script performs development exploration only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import resource
import shutil
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import save_file

from basil_cpu import BasilCPU
from fixtures import make_fixtures
from stress_fixtures import make_stress_fixtures


HF_REVISION = "4a6f256d268118832c62fa6e27aa2df9c3d3bd75"
UPSTREAM_REVISION = "e3a743a21e294576e3daacb8799cbf51a4f2185c"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def metrics(logits, answer: str, other: str, digit_ids: list[int], tokenizer) -> dict:
    z = logits.reshape(-1, logits.shape[-1])[0].float()
    target = digit_ids[int(answer)]
    alternate = digit_ids[int(other)]
    probs = z.softmax(-1)
    digit_z = z[digit_ids]
    top_id = int(z.argmax())
    top_digit = int(digit_z.argmax())
    top_values, top_indices = torch.topk(z, 5)
    return {
        "correct": int(top_id == target),
        "digit_correct": int(top_digit == int(answer)),
        "predicted_token_id": top_id,
        "predicted_text": tokenizer.decode([top_id]),
        "predicted_digit": top_digit,
        "gold_probability": float(probs[target]),
        "digit_gold_probability": float(digit_z.softmax(-1)[int(answer)]),
        "gold_counterfactual_margin": float(z[target] - z[alternate]),
        "digit_logits": digit_z.tolist(),
        "top5": [{"id": int(i), "text": tokenizer.decode([int(i)]), "logit": float(v)}
                 for i, v in zip(top_indices, top_values)],
    }


def summarize(rows: list[dict]) -> dict:
    buckets = defaultdict(list)
    for r in rows:
        buckets[(r["arm"], r.get("stage", -1), "all")].append(r)
        buckets[(r["arm"], r.get("stage", -1), r["family"])].append(r)
    return {f"{arm}/k{stage}/{family}": {
        "n_cases": len(rr),
        "n_roots": len({r["root_id"] for r in rr}),
        "correct": sum(r["correct"] for r in rr),
        "digit_correct": sum(r["digit_correct"] for r in rr),
        "mean_gold_probability": sum(r["gold_probability"] for r in rr) / len(rr),
        "mean_margin": sum(r["gold_counterfactual_margin"] for r in rr) / len(rr),
    } for (arm, stage, family), rr in sorted(buckets.items())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--n", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=0.001)
    parser.add_argument("--answer-prefix", default="")
    parser.add_argument("--patch-stages", type=int, nargs="*", default=[0, 3, 5])
    parser.add_argument("--single-drop", action="store_true")
    parser.add_argument("--calibration", action="store_true")
    parser.add_argument("--suite", choices=["elementary", "stress"], default="elementary")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    print("loading checkpoint", flush=True)
    m = BasilCPU(args.checkpoint, args.upstream, threads=args.threads)
    tok = m.tokenizer
    digit_tokens = [tok.encode_text(str(i)) for i in range(10)]
    assert all(len(ids) == 1 for ids in digit_tokens), digit_tokens
    digits = [ids[0] for ids in digit_tokens]
    fixtures = (make_stress_fixtures if args.suite == "stress" else make_fixtures)(n=args.n, seed=args.seed)
    dump(args.output / "fixtures.json", fixtures)
    manifest = {
        "experiment_id": "BASIL-CODA-BC01",
        "evidence": "development_exploration",
        "calibration_only": args.calibration,
        "suite": args.suite,
        "independent_unit": "procedural root with two counterfactual prompts",
        "n_roots": len(fixtures), "n_prompt_cases": 2 * len(fixtures),
        "hf_repo": "Rhine-AI/basil-1b", "hf_revision": HF_REVISION,
        "upstream_revision": UPSTREAM_REVISION,
        "upstream_actual_revision": subprocess.check_output(
            ["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True).strip(),
        "checkpoint_sha256": sha256(args.checkpoint / "model.safetensors"),
        "checkpoint_bytes": (args.checkpoint / "model.safetensors").stat().st_size,
        "config_sha256": sha256(args.checkpoint / "config.json"),
        "tokenizer_sha256": sha256(args.checkpoint / "tokenizer/tokenizer.json"),
        "fixtures_sha256": sha256(args.output / "fixtures.json"),
        "source_sha256": {p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")},
        "torch": torch.__version__, "python": platform.python_version(),
        "platform": platform.platform(), "device": "cpu", "weight_dtype": "bfloat16",
        "threads": args.threads, "alpha": args.alpha, "loops": 4,
        "answer_prefix": args.answer_prefix,
        "noise_seed": args.seed, "patch_stages": args.patch_stages,
        "single_block_omissions": args.single_drop,
        "coda_prefix_comparisons": 7,
        "planned_comparisons": 7 + len(args.patch_stages) + (7 if args.single_drop else 0),
        "gold_answer_block_tokens_supplied": 0,
        "intervention_scope": "current denoising call; recipient prompt KV and other answer positions retained",
        "readout": "time-conditioned final normalization and unchanged full vocabulary head at answer position 0",
        "sham": "recipient plus donor-recipient delta with permuted coordinates; dose recorded after BF16 rounding",
    }
    assert manifest["upstream_actual_revision"] == UPSTREAM_REVISION
    (args.output / "sources").mkdir()
    for name in manifest["source_sha256"]:
        shutil.copyfile(Path(__file__).parent / name, args.output / "sources" / name)
    dump(args.output / "manifest.json", manifest)
    records, rows, tensors = [], [], {}
    stream = (args.output / "raw.jsonl").open("w")

    def write(row):
        rows.append(row)
        stream.write(json.dumps(row, sort_keys=True) + "\n")
        stream.flush()

    parity = []
    for i, fixture in enumerate(fixtures):
        root = fixture["root_id"]
        g = torch.Generator().manual_seed(args.seed + 100 * i)
        xt = torch.randint(0, 65536, (1, 32), generator=g)
        prompt_ids = [m.prompt_ids(fixture[f"{side}_prompt"], think=False,
                                  answer_prefix=args.answer_prefix)
                      for side in ("clean", "corrupt")]
        assert len(prompt_ids[0]) == len(prompt_ids[1]), (root, list(map(len, prompt_ids)))
        assert sum(a != b for a, b in zip(*prompt_ids)) == 1, root
        pair = []
        for side, ids in zip(("clean", "corrupt"), prompt_ids):
            t = time.time()
            answer = str(fixture[f"{side}_answer"])
            other = str(fixture["corrupt_answer" if side == "clean" else "clean_answer"])
            case = root + "/" + side
            cache = m.prefill(ids, seed=args.seed + 100 * i + 1)
            trace = m.trace(xt, cache, alpha=args.alpha, seed=args.seed + 100 * i + 2)
            base = {"root_id": root, "case_id": case, "family": fixture["family"],
                    "side": side, "answer": answer, "counterfactual_answer": other,
                    "noise_id": args.seed + 100 * i, "alpha": args.alpha}
            for k in range(8):
                write({**base, "arm": "prefix", "stage": k,
                       **metrics(m.readout(trace, stage=k), answer, other, digits, tok)})
                tensors[case.replace("/", "__") + f"__k{k}"] = trace.states[k][:, 0, :].contiguous()
            record = {"base": base, "trace": trace, "ids": ids, "xt": xt,
                      "cache": cache, "seed": args.seed + 100 * i + 2}
            pair.append(record)
            if i == 0:
                receipt = m.upstream_trace_parity(xt, cache, alpha=args.alpha,
                                                 seed=record["seed"])
                parity.append({"case_id": case, **receipt})
                dump(args.output / "parity.json", parity)
                if any(value is False for value in receipt.values()):
                    raise RuntimeError(f"Upstream parity failed: {receipt}")
                if any(value != 0 for key, value in receipt.items() if "max_abs" in key):
                    raise RuntimeError(f"Upstream numeric parity failed: {receipt}")
            print(json.dumps({"phase": "trace", "case_id": case,
                  "seconds": round(time.time() - t, 3), "final": rows[-1]["predicted_text"],
                  "answer": answer, "correct": rows[-1]["correct"]}), flush=True)
        records.append(pair)
    dump(args.output / "inputs.json", [{"case_id": r["base"]["case_id"],
         "prompt_ids": r["ids"], "xt": r["xt"].tolist(), "core_seed": r["seed"],
         "prefill_seed": r["seed"] - 1} for pair in records for r in pair])
    save_file(tensors, str(args.output / "answer_states.safetensors"))
    dump(args.output / "summary.json", summarize(rows))
    for i, pair in enumerate(records):
        t = time.time()
        for j, recipient in enumerate(pair):
            donor = pair[1-j]
            base, trace = recipient["base"], recipient["trace"]
            answer, other = base["answer"], base["counterfactual_answer"]
            for k in args.patch_stages:
                own = trace.states[k]
                donated = donor["trace"].states[k]
                delta = donated[:, 0, :].float() - own[:, 0, :].float()
                g = torch.Generator().manual_seed(args.seed + 10000 + 100 * i + k)
                perm = torch.randperm(delta.shape[-1], generator=g)
                sham = own.clone()
                sham[:, 0, :] = (own[:, 0, :].float() + delta[:, perm]).to(own.dtype)
                for arm, source in (("self_patch", own), ("donor_patch", donated),
                                    ("shuffled_delta", sham)):
                    patched = m.resume(trace, stage=k, donor=source, patch_positions=(0,))
                    z = m.logits(patched, trace.cond, positions=(0,))
                    delivered = source[:, 0, :].float() - own[:, 0, :].float()
                    row = {**base, "arm": arm, "stage": k,
                           "dose_l2": float(delivered.norm()),
                           "donor_dose_l2": float(delta.norm()),
                           **metrics(z, answer, other, digits, tok)}
                    row["donor_answer_full_correct"] = int(row["predicted_token_id"] == digits[int(other)])
                    row["donor_answer_digit_correct"] = int(row["predicted_digit"] == int(other))
                    if arm == "self_patch":
                        row["replay_hidden_max_abs"] = float((patched.float() - trace.states[7].float()).abs().max())
                        if row["replay_hidden_max_abs"] != 0:
                            raise RuntimeError(f"Identity patch changed hidden state: {row}")
                    write(row)
            if args.single_drop:
                for block in range(7, 14):
                    retained = [b for b in range(7, 14) if b != block]
                    h = m.resume(trace, stage=0, coda_layers=retained)
                    write({**base, "arm": "single_drop", "stage": block - 7,
                           "omitted_physical_layer": block,
                           **metrics(m.logits(h, trace.cond), answer, other, digits, tok)})
        print(json.dumps({"phase": "patch", "root_id": pair[0]["base"]["root_id"],
                          "seconds": round(time.time() - t, 3)}), flush=True)
        dump(args.output / "summary.json", summarize(rows))
    stream.close()
    elapsed = time.time() - started
    dump(args.output / "runtime.json", {"elapsed_seconds": elapsed,
         "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         "n_scored_rows": len(rows), "n_root_units": len(records),
         "finished": True})
    print(json.dumps({"finished": True, "elapsed_seconds": elapsed,
                      "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}), flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
