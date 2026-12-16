# LOOP-UTILITY-02: Certified Proposal Search

**Status:** **COMPLETE (Rigorous Negative Result on Economic Competitiveness + Actionable Mechanistic Discovery).**  
**Branch:** `research/loop-utility-02` | **Draft PR:** https://github.com/MoralityLabAI/LoopedTransformers/pull/503  
**Summary Verdict:** Across 13 Lean 4.36.0 kernel theorems, a 6-family CPU search-verification asymmetry audit, and 934 live end-to-end executions across `Qwen3-0.6B`, `Basil-1B`, `Basil-1B-TSD`, and 5 conventional symbolic baselines on 56 fresh independent roots, **conventional symbolic baselines (`88.0%` solved, `0.3 ms` median TTFV, `0 MiB` VRAM) decisively dominate all tested frozen and general-SFT small-model recurrent proposal arms (`0–2%` pure neural, `72%` neural-first hybrid at `4.1×` cost).** All 6 primary contrasts return `NO_POSITIVE_PILOT_SIGNAL` / `REDESIGN_INTERVENTION` under EvalMath `preflight.py --report --strict`, closing the experimental branch with zero confirmation spend.

## Deliverable Index

| Deliverable | Path | Purpose |
|---|---|---|
| **Final Report** | [REPORT.md](REPORT.md) | Complete results, Pareto curves, paired contingency tables, monitorability, EvalMath/FSI verdicts, and TraceFixer / DataGoblin recommendations |
| **Research Journal** | [JOURNAL.md](JOURNAL.md) | Chronological engineering & experimental log |
| **TraceFixer Contract** | [TRACEFIXER_CONTRACT.md](TRACEFIXER_CONTRACT.md) | Phase F commercial wire contract, authority invariants, specification-coverage separation, and symbolic-first routing policy |
| **Canonical Algebra (`LSA-02CSP`)** | [../../lsa/certificate_search.py](../../lsa/certificate_search.py) & [../../docs/lsa_certificate_search_v0.md](../../docs/lsa_certificate_search_v0.md) | Additive certified search contract, monitorability coefficient, and Bellman search MDP |
| **Lean 4.36.0 Proofs** | [lean/LoopUtility02.lean](lean/LoopUtility02.lean) & [lean/lean_compile_receipt.txt](lean/lean_compile_receipt.txt) | 13 kernel-verified theorems (`0` `sorry`, `0` custom axioms, `1.67s`) |
| **Exact Preflight Replay** | [exact_preflight_py.py](exact_preflight_py.py) & [exact_preflight_py_receipt.json](exact_preflight_py_receipt.json) | Dependency-free Python `Fraction` replay matching [finite_receipt.json](finite_receipt.json) + Smith's rule & Bellman DP witness |
| **6-Family Gym & Phase C Audit** | [gym/](gym/), [run_asymmetry_audit.py](run_asymmetry_audit.py), [receipts/phase_c_asymmetry_audit.json](receipts/phase_c_asymmetry_audit.json) | Auditable generators, inert checkers (w/ Lean sanitizer), strong symbolic solvers, and empirical $\Gamma(x)$ measurements |
| **Phase E Bounded Controller** | [controller.py](controller.py), [parsers.py](parsers.py), [tests/test_lu02_all.py](tests/test_lu02_all.py) | Three-clock no-refund controller, definitive-`REJECT` dedup vs retryable `UNKNOWN`, and soundness regression suite |
| **Phase D Live GPU Tournament** | [neural_proposers.py](neural_proposers.py), [run_live_gpu_tournament.py](run_live_gpu_tournament.py), [analyze_lu02_tournament.py](analyze_lu02_tournament.py) | Live BF16 `Qwen3-0.6B`, `Basil-1B`, `Basil-1B-TSD` tournament harness, EvalMath `preflight`/FSI-01 bridge, and raw JSONL receipts under `receipts/` |

## Exact Verification & Replay Commands

```powershell
# 1. Verify Lean 4.36.0 proofs (0 sorry, 0 custom axioms)
E:\elan\toolchains\leanprover--lean4---v4.36.0\bin\lean.exe research/loop_utility_02/lean/LoopUtility02.lean

# 2. Replay exact finite witness & Bellman DP checks
$env:PYTHONPATH='.'
python research/loop_utility_02/exact_preflight_py.py

# 3. Run canonical LSA + LU02 soundness/controller test suite
pytest -q research/loop_utility_02/tests/ tests/test_lsa_canonical.py

# 4. Re-aggregate live Phase D/E receipts & EvalMath/FSI-01 analysis
python research/loop_utility_02/analyze_lu02_tournament.py
```

*Legacy preflight (`finite_preflight.mjs` and `finite_receipt.json`) and sealed `ARG-03` datasets remain completely untouched.*
