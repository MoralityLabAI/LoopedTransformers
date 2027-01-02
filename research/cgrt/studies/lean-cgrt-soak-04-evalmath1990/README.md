# `LEAN-CGRT-SOAK-04` — Ingesting the Audited EvalMath 1,990 Lean 4.35.0 Corpus

Ingests the recovered, independently kernel-rechecked (`Lean 4.35.0 --trust=0`), and scrubbed 1,990-file EvalMath sweep corpus into the existing `#516` (`SOAK-03`) + `#518` (`lean-math-scale-200m`) pipeline **without rebuilding the 166M-token corpus or retraining `1M–200M`**.

## Pipeline Pins (Immutable, Not Duplicated)
- **EvalMath 1,990 audited corpus (Draft PR #161):** `MoralityLabAI/EvalMath@8c69a502a65576708f0a2479ddfb07ba8a42c6ec` (source report `0c2d976f05562368c7a7e11204d91dbe9711d0b6`)
- **SOAK-02 (#515):** `MoralityLabAI/LoopedTransformers@4ae41fdca531cf54483dea8d97f31a11efe2c77e` (base of this branch)
- **SOAK-03 (#516):** `MoralityLabAI/LoopedTransformers@2ba92acde894d7c65bbb19d916144c2dac43c7ab` (`soak03-real-tlm` non-`4.19.0` lane reused; checkpoints evaluated zero-shot on `em1990_sealed`)
- **Scale 1M–200M (#518):** `MoralityLabAI/LoopedTransformers@863403c1e9280b5ff96aa2a2c9e27e8455ed17ab` (`1m_flat`, `1m_loop2`, `10m_flat`, `10m_loop2` evaluated zero-shot on `em1990_sealed`)
- **Canonical trainer (zero diff, zero fork):** `research/lean_cgrt_hrm400/lcgrt/tactic_lm.py` @ `47c7b70d253388e5331cae42bef77bf92ffc7e34`

## Contents
- `PHASE_A_AUDIT.md` & `CORPUS_MANIFEST.json`: Full forensic audit, SHA-256 inventory, AST/skeleton dedup, tier table, availability audit, visibility exclusion (`moralitylab_pairwise_judge_prefclean.lean` `PRIVATE`), `4.19.0` separation, and `8`-file `mathcan_v435_eval_120` overlap fix.
- `RESULTS.md` & `results_summary_soak04.json`: Complete Phase B learning curves, live `Lean --trust=0` proof completion (`232` zero-overlap `4.3x` theorems), paired bootstrap 95% CIs, failure taxonomy, Pareto cost table, PR `#516`/`#518` zero-shot results, and promotion verdict.
- `soak04_presets.py`, `build_soak04_datasets.py`, `run_soak04_matrix.py`, `eval_soak04.py`, `eval_scale_on_em1990.py`, `analyze_soak04.py`: Reproducible CPU-only (`threads=1`, `OMP=MKL=OPENBLAS=1`, `below_normal`, `5 GiB` Job cap) scripts.
- `checkpoints/`: All 17 banked `SOAK-04` `best.pt` checkpoints (`29.39 MiB` total).

## Reproducing
```powershell
python build_soak04_datasets.py --soak03-root <SOAK03_DIR> --scale-root <SCALE_DIR> --work-root <WORK_DIR> --mathlib-cap 20000
python run_soak04_matrix.py --work-root <WORK_DIR> --matrix-json <SHARD_JSON> --threads 1 --ram-cap 5G --out-summary <OUT_JSON>
python eval_soak04.py --suite-json em1990_sealed=<SEALED_JSON>:<PROVE_ROOT> --budget 64 --max-depth 6 --k 8 --threads 1 --out <EVAL_JSON>
```
