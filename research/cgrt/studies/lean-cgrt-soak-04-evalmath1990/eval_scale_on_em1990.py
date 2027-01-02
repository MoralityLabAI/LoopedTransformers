"""Evaluate existing PR #518 `lean-math-scale-200m` checkpoints zero-shot on SOAK-04's
sealed `em1990_sealed_suite.json` WITHOUT rebuilding the 166M-token corpus or retraining.

Strictly CPU-only, reuses `eval_lean_scale.py` directly.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale-study-dir", default=os.environ.get("SCALE_STUDY_DIR", ""))
    ap.add_argument("--corpus-dir", default=os.environ.get("SCALE_CORPUS_DIR", ""))
    ap.add_argument("--soak03-manifest", default=os.environ.get("SOAK03_TLM_MANIFEST", ""))
    ap.add_argument("--em1990-suite", required=True)
    ap.add_argument("--ckpt", action="append", required=True, help="label=path")
    ap.add_argument("--budget", type=int, default=64)
    ap.add_argument("--max-depth", type=int, default=6)
    ap.add_argument("--beam", type=int, default=8)
    ap.add_argument("--auto-k", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(a.threads)
    sys.path.insert(0, a.scale_study_dir)
    import eval_lean_scale as els  # noqa: E402

    suite_files = json.loads(Path(a.em1990_suite).read_text(encoding="utf-8"))
    auto_pool = els.load_auto_pool(Path(a.soak03_manifest))
    tok = Tokenizer.from_file(str(Path(a.corpus_dir) / "tokenizer.json"))
    device = torch.device("cpu")

    out: dict = {
        "schema": "lean_cgrt_soak_04.pr518_zeroshot_em1990.v1",
        "budget": a.budget,
        "max_depth": a.max_depth,
        "beam": a.beam,
        "auto_k": a.auto_k,
        "n_files": len(suite_files),
        "n_thms": sum(len(f["decl_lines"]) for f in suite_files),
        "results": {},
    }
    for spec in a.ckpt:
        lab, ckp = spec.split("=", 1)
        print(f"[PR518 ZERO-SHOT] {lab} -> {ckp}", flush=True)
        model, ckpt = els.load_model(Path(ckp), device)
        r_mod = els.eval_prove_suite(suite_files, "model", auto_pool, model=model, tok=tok, budget=a.budget, max_depth=a.max_depth, beam_k=a.beam, auto_k=a.auto_k)
        r_hyb = els.eval_prove_suite(suite_files, "model+auto", auto_pool, model=model, tok=tok, budget=a.budget, max_depth=a.max_depth, beam_k=a.beam, auto_k=a.auto_k)
        out["results"][lab] = {
            "n_params": ckpt.get("n_params"),
            "preset": ckpt.get("preset"),
            "seen_tokens": ckpt.get("seen_tokens"),
            "model": r_mod,
            "model_plus_auto": r_hyb,
        }
        print(
            f"  {lab}: model={r_mod['n_verified_solved']}/{r_mod['n_total']} | +auto={r_hyb['n_verified_solved']}/{r_hyb['n_total']} | mismatches={r_mod['internal_vs_standalone_mismatches']}/{r_hyb['internal_vs_standalone_mismatches']}",
            flush=True,
        )
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
