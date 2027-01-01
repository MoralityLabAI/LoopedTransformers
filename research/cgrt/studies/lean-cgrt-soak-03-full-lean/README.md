# LEAN-CGRT-SOAK-03: Banked Checkpoints & Full Multi-Step Lean 4 Proofs on Fresh Theorem Families

Follow-on study to [PR #515 (`LEAN-CGRT-SOAK-02`)](https://github.com/MoralityLabAI/LoopedTransformers/pull/515) (kept untouched at `4ae41fdca531cf54483dea8d97f31a11efe2c77e`). Zero edits to canonical `research/lean_cgrt_hrm400/`.

## What is here
- [`RESULTS.md`](RESULTS.md): Full results, paired theorem-level bootstrap 95% CIs, tactic histograms, multi-step proofs, honest negatives, and protocol audit.
- [`results_summary_soak03.json`](results_summary_soak03.json): Complete machine-readable summary across all 8 training runs and 26 evaluation arms (`105` theorems each, `0` internal-vs-standalone mismatches, `0` non-standard axioms).
- [`banked/`](banked/BANKED_MANIFEST.json): 5 reload-verified checkpoints banked from PR #515 (`8.74 MB` total):
  - `soak-pn-flat-100k_10x_s{17,29,43}/latest.pt` (`105,762` params, `flat + DFS` champions)
  - `soak-tlm-flat-100k_100x_s17/best.pt` (`102,065` params, `soak02` Pareto `TacticLM`)
  - `soak-tlm-flat-1m_p5m_s17/best.pt` (`1,016,375` params, `soak02` best sealed BPB `TacticLM`)
- [`banked_soak03/`](banked_soak03/BANKED_SOAK03_MANIFEST.json): 4 reload-verified `soak03-real-tlm` checkpoints (`5.39 MB` total):
  - `soak03-tlm-flat-100k_100x_s{17,29,43}/best.pt` (`102,065` params, 3-seed confirmation)
  - `soak03-tlm-flat-1m_p10m_s17/best.pt` (`1,016,375` params, token-matched `10.21M` tok, `val bpb = 2.6677`, `bpd_nc09 17/17 @ 1.06` calls, unique `PgBonsai07.causal_restoration_exact` win with `+strong_auto`)
- [`build_real_tlm.py`](build_real_tlm.py), [`real_tlm_manifest.json`](real_tlm_manifest.json): Real Lean 4 InfoTree `goals_before -> tactic` dataset recipe (`10,203` train / `763` val unique steps; `2,771,000` / `195,575` distinct packed tokens).
- [`prove_fresh_families.py`](prove_fresh_families.py), [`fresh_suite_manifest.json`](fresh_suite_manifest.json), [`lean_servers/`](lean_servers/): Native interactive Lean 4 (`4.19.0`, `4.34.1`, `4.36.0`) proof servers and standalone `lean.exe` `#print axioms` verification harness.
- [`analyze_soak03.py`](analyze_soak03.py): Aggregation, integrity assertions, and paired bootstrap CI script.

## Reproduction
All training and evaluation ran strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`), `5 GiB` Windows Job Object commit cap, `below_normal` priority, `2` threads per process, reusing canonical `lcgrt.tactic_lm` and `lean-cgrt-soak-02/run_soak02.py`.
