# LEAN-CGRT-SOAK-05: Diversified InfoTree Nutrition (10M vs 30M) & Matched Total Search Wall-Time Benchmarks

Follow-up study to [LEAN-CGRT-SOAK-04 (PR #520)](https://github.com/MoralityLabAI/LoopedTransformers/pull/520) (`2e8cda675e022b78dfd290fcb829ebed45608ac2`).

## Research Question
Retaining the `100K T=2` tied-loop architecture (`soak04-tlm-loop-100k-flop`, `101,495` params, `60.75 MFLOPs/fwd`), we test:
1. Does training on **diversified genuine InfoTree trajectories** (zero `by decide` wrapper bloat; zero overlap with `mathcan_v435` 36 eval + 66 non-eval files, `soak03_43x` 18 fresh files, `em1990_sealed` 13 families, or the excluded `4.19.0` lane) at matched **`10M` and `30M`** token exposure beat the `SOAK-04` base corpus and unbalanced raw Mathlib?
2. Does head-balanced Init-transferable curation (`soak05-diverse-init`) retain the `T=2` vs `flat` advantage at `30M` tokens?
3. At **matched total search wall time** (`3.0 s` and `10.0 s` per theorem, measuring **both** CPU neural `beam_s` and Lean kernel `lean_s` time), do compact `100K` models buy **unique additional standalone `lean.exe --trust=0` proofs** over a fair expanded `strong_auto` baseline (`STRONG_AUTO_WIDE[:24]`)?

## Contents
- `RESULTS.md` — full findings, tables, paired bootstrap 95% CIs, unique-win audits, wall-time decomposition, failure/mismatch audit, and honest verdict.
- `build_soak05_datasets.py` — reproducible builder for `soak05-diverse-init` (`24,622` train / `1,289` val, `6.79M` distinct tok) and `soak05-diverse-raw` (`39,433` train / `1,590` val, `11.77M` distinct tok), enforcing `checker="certified"`, `packed_npz == jsonl`, and holdout exclusion.
- `eval_soak05_walltime.py` — matched total-search-wall-time evaluator (`strong_auto`, `model`, `model+auto`, `auto_then_model`, and non-truncating `model_rerank_auto`) with standalone `lean.exe --trust=0` + `#print axioms` certification.
- `analyze_soak05.py` — aggregates wall-time evals, unique wins over `strong_auto`, 3-seed groups (excluding hybrid/rerank arms), and theorem-root paired bootstrap 95% CIs (`n_boot=4000`, `seed=2027`).
- `soak05_dataset_audit.json` — SHA-256 hashes, split/goal/decl/head counts, repo breakdowns, and curation metadata.
- `all_train_summaries_soak05.json` — merged training summaries for all `12/12` `rc=0` CPU-only runs.
- `results_summary_soak05.json` — complete aggregated `3.0 s` and `10.0 s` benchmarks and paired bootstrap CIs.
- `checkpoints/<run>/best.pt` — all `12` trained checkpoints (`4.83 MiB` total).

## Reproducing
All runs executed strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `--threads 1`, `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` to avoid the 19× Windows OpenMP cliff, `below_normal` priority, `5 GiB` `lcgrt.ramcap.Job` cap; peak commit `<=1.05 GiB` per run). `research/lean_cgrt_hrm400` was left untouched.

```powershell
# 1. Build datasets (configure SOAK05_WORK_ROOT, SOAK04_WORK_ROOT, SCALE_WORK_ROOT, SOAK03_WORK_ROOT)
python build_soak05_datasets.py

# 2. Train via canonical SOAK-04 runner (shared lcgrt.tactic_lm trainer)
python ../lean-cgrt-soak-04-evalmath1990/run_soak04_matrix.py --work-root $env:SOAK05_WORK_ROOT --matrix-json shard_1.json --threads 1 --ram-cap 5G --out-summary summary_shard_1.json

# 3. Evaluate at matched total search wall time (3.0 s and 10.0 s)
python eval_soak05_walltime.py --suite-json em1990_sealed=... --suite-json soak03_43x=... --suite-json mathcan_v435=... --arm strong_auto=strong_auto --arm s05_divinit_loop_30m_s17_rerank=model_rerank_auto:checkpoints/s05_divinit_loop_30m_s17/best.pt --time-budget-s 10.0 --max-calls 256 --max-depth 6 --k 8 --strong-k 24 --threads 1 --out wt10s.json
```
