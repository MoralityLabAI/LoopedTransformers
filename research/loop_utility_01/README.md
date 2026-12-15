# LOOP-UTILITY-01: Resolving the Training-Free Recurrence Lottery

**Status:** Phases A–H completed on development data; **confirmation gate BLOCKED / UNOPENED** (`EvalMath preflight.py --strict`: `statistical_gate = BLOCKED` on all unverified contrasts; sealed ARG-03 cohorts untouched).  
**Primary Report:** [`REPORT.md`](REPORT.md) | **Research Log:** [`JOURNAL.md`](JOURNAL.md) | **Math Audit:** [`math_audit.md`](math_audit.md) | **TraceFixer Contract:** [`TRACEFIXER_INTERFACE.md`](TRACEFIXER_INTERFACE.md)

---

## Summary of Deliverables

| Phase | Artifact | Evidence Class | Verification Status |
| --- | --- | --- | --- |
| **A (Math & Lean 4)** | [`lean/LoopUtility01.lean`](lean/LoopUtility01.lean), [`lean/lean_compile_receipt.txt`](lean/lean_compile_receipt.txt), [`math_audit.md`](math_audit.md), [`exact_witness_extended.py`](exact_witness_extended.py) | Class I (Lean 4) & Class II (Exact Witness) | **PASS** — 24 theorems, Lean 4.36.0, `0` `sorry`, `0` custom axioms; exact `Fraction` replay matches `finite_receipt.json` + extended checks |
| **B (LSA Controller)** | [`docs/lsa_inference_controller_v1.md`](../../docs/lsa_inference_controller_v1.md), [`lsa/retrofit.py`](../../lsa/retrofit.py) | Class I/IV (Algebra & Tests) | **PASS** — canonical `A` & hashes untouched; `6/6` controller & Bellman tests pass |
| **C (Native Wrapper)** | [`wrapper.py`](wrapper.py), [`benchmarks.py`](benchmarks.py), [`features.py`](features.py), [`cpu_qualify_qwen3_0p6b.py`](cpu_qualify_qwen3_0p6b.py) | Class IV (Native Qual) | **PASS** — `K=1` CPU parity `<= 1.05e-5`, replay `0.0`, anchor reuse `0.0`, KV generation exact match; `17/17` pytest pass |
| **D (GPU Sweeps)** | [`run_frozen_gpu_study.py`](run_frozen_gpu_study.py), [`run_qwen3_4b_study.py`](run_qwen3_4b_study.py), `receipts/summary_qwen3_*.json` | Class V (Dev Empirical) | **DONE** — `Qwen3-0.6B` native BF16 (`n=288`, RTX 3050); `Qwen3-4B` parity-audited `int8_wo_cpu` (`n=192`, RTX 3050; `--quant none` ready for RTX 5080) |
| **E (Prediction)** | [`run_prediction_tournament.py`](run_prediction_tournament.py), `receipts/tournament_cases_qwen3_*.json`, `receipts/dev_fsi_report_*.json` | Class V (Dev Observational CV) | **DONE (NEGATIVE)** — `0/64` configs beat static on `Qwen3-4B`; `0.6B` CV8 gains collapse under LOFO; EvalMath `BLOCKED` |
| **F (Spectral / VoI)** | [`transcendgram_spectral_theory.py`](transcendgram_spectral_theory.py), [`receipts/phase_f_spectral_theory_witness.json`](receipts/phase_f_spectral_theory_witness.json), [`receipts/consolidated_diagnostics.json`](receipts/consolidated_diagnostics.json) | Class II & Class V | **DONE (STOP SCALING)** — spectral probes fail to justify compute cost over `(confidence + residual_geometry)` |
| **G (Trained Loop)** | [`run_basil_study.py`](run_basil_study.py), [`run_basil_tournament.py`](run_basil_tournament.py), `receipts/summary_basil_1b*.json`, `lsa/retrofit.py` | Class V (Dev Empirical) | **DONE** — `Basil-1B` (`+8.33%`, `p=0.0025`) & `Basil-1B-TSD` (`+7.29%` at `K=2`, `p=0.0005`) native BF16 (`n=192`); 6 source-verified LSA rows |
| **H (TraceFixer)** | [`tracefixer_demo.py`](tracefixer_demo.py), [`TRACEFIXER_INTERFACE.md`](TRACEFIXER_INTERFACE.md), `receipts/tracefixer_demo_*.json` | Class VI (Verifier-Scoped) | **DONE** — zero-regression gains (`+7.81%`/`+8.85%` on `0.6B`; `+1.56%`/`+5.47%` on `4B`) strictly under sound deterministic verifiers |

---

## Reproducibility Commands

Run from repository root (`PYTHONPATH=.`):

```bash
# 1. Lean 4 kernel verification (24 theorems, zero sorry, axiom audit)
lean research/loop_utility_01/lean/LoopUtility01.lean

# 2. Exact rational finite witness (replays finite_witness.mjs + extended checks)
python research/loop_utility_01/exact_witness_extended.py
# (or original JS witness if Node is installed: node research/loop_utility_01/finite_witness.mjs)

# 3. Phase F synthetic spectral / non-normal / dark-fiber witnesses
python research/loop_utility_01/transcendgram_spectral_theory.py

# 4. Unit regression tests (17 tests: LSA controller, wrapper parity, KV transactions, features, TraceFixer)
pytest -q research/loop_utility_01/tests/

# 5. Native CPU K=1 & KV-transaction qualification on Qwen3-0.6B
python research/loop_utility_01/cpu_qualify_qwen3_0p6b.py

# 6. Phase D GPU studies
python research/loop_utility_01/run_frozen_gpu_study.py --model qwen3_0p6b --n-per-family 96 --sweep-n-per-family 32
# Qwen3-4B on 4 GB RTX 3050 (parity-audited int8_wo_cpu):
python research/loop_utility_01/run_qwen3_4b_study.py --quant int8_wo_cpu --n-per-family 64 --sweep-n-per-family 16
# Qwen3-4B on 16 GB RTX 5080 (native BF16):
python research/loop_utility_01/run_qwen3_4b_study.py --quant none --n-per-family 64 --sweep-n-per-family 16

# 7. Phase E/F prediction tournament + EvalMath preflight/FSI gate + Phase H TraceFixer demo
python research/loop_utility_01/run_prediction_tournament.py --cases-jsonl research/loop_utility_01/receipts/cases_qwen3_4b.jsonl --arm euler_win_k2 --n-layers 36
python research/loop_utility_01/tracefixer_demo.py --cases-jsonl research/loop_utility_01/receipts/cases_qwen3_4b.jsonl
python research/loop_utility_01/summarize_diagnostics.py

# 8. Phase G native trained recurrence comparison (Basil-1B & Basil-1B-TSD)
python research/loop_utility_01/run_basil_study.py --variant basil_1b --n-per-family 64
python research/loop_utility_01/run_basil_study.py --variant basil_1b_tsd --n-per-family 64
python research/loop_utility_01/run_basil_tournament.py --cases-jsonl research/loop_utility_01/receipts/cases_basil_1b.jsonl --target-arm native_k4 --baseline-arm native_k1
```

---

## Current Neural Evidence Gate

- **Development roots evaluated:** `n = 288` (`Qwen3-0.6B`, 96/family), `n = 192` (`Qwen3-4B`, `Basil-1B`, `Basil-1B-TSD`, 64/family).
- **Sealed confirmation cohorts:** **UNOPENED** (ARG-03 untouched).
- **EvalMath `preflight.py --strict`:** `statistical_gate = BLOCKED` on all unverified pre-incremental contrasts; `evalmath_fsi_gate.py = inconclusive` on all `7/7` contrasts vs baseline.
- **Recommendation:** Do **not** open sealed confirmation cohorts or spend confirmation compute on unverified frozen-checkpoint selectors. Focus any future compute strictly on verifier-gated cascades (Phase H) or lightweight halting heads on natively trained recurrent architectures (Phase G).
