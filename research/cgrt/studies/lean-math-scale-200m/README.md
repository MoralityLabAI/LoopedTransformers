# lean-math-scale-200m

Track B scaling ladder (`1.23M → 10.24M → 50.97M → 201.10M`, flat vs RLT weight-tied looped decoders) trained purely on public decontaminated Lean 4 math corpora (`166.15M` distinct ByteLevel BPE tokens, `vocab=8192`) and evaluated zero-shot with standalone `lean.exe` + `#print axioms` on `soak03` (`105` thms), `MathCan`/`gln-wt-mathcan`/`gln-wt-mathcan-shtukas` `v4.35.0` (`112` thms), and `TwinGoldFqt` (`80` files `val bpb`).

- Report: [`RESULTS.md`](RESULTS.md)
- Metrics & CIs: [`results_summary.json`](results_summary.json)
- Scaling Plot: [`scaling_ladder.png`](scaling_ladder.png)
- Checkpoints (Hugging Face): [`hf_checkpoints_manifest.json`](hf_checkpoints_manifest.json)
- Corpus Manifest: [`corpus_manifest.json`](corpus_manifest.json)
- Holdout Eval Suite (`v4.35.0`, `112` thms): [`mathcan_v435_eval_120.json`](mathcan_v435_eval_120.json)

## Scripts

- `build_holdout_v435.py` — probes Init/Std-only `MathCan`/`GLN`/`Shtukas` files via `prove_4.35.0/prove.exe` and writes the decontamination index.
- `build_mathcan_eval_subset.py` — selects the deterministic 112-theorem stratified `v4.35.0` suite.
- `build_corpus_and_tokenizer.py` — constructs `corpus_v1` and trains ByteLevel BPE (`vocab=8192`).
- `model_lean_lm.py` — RMSNorm + RoPE + SwiGLU + SDPA decoder with optional weight-tied looping (`n_loops`).
- `train_lean_lm.py` — `bf16` + fused AdamW + `grad_ckpt` trainer with exact UTF-8 `bpb` accounting and automatic resume.
- `eval_lean_scale.py` — conditional `bpb` + live `prove.exe` search + standalone `lean.exe` + `#print axioms` verification.
- `run_ladder.py` — resumable ladder orchestrator.
- `analyze_and_plot.py` — paired theorem-level bootstrap 95% CIs, path scrubbing, and scaling plot.
- `upload_hf_checkpoints.py` — uploads checkpoints & tokenizer to Hugging Face and writes `hf_checkpoints_manifest.json`.
