# LEAN-CGRT-SOAK-02: Compact Proof Specialists

Native CGRT/PPT proof-specialist study reusing the canonical trainer at
`MoralityLabAI/LoopedTransformers @ 47c7b70d253388e5331cae42bef77bf92ffc7e34`
(`research/lean_cgrt_hrm400/`) with zero forked trainer code.

## Contents
- `PLAN.md`: preregistered hypotheses, matched 100K/1M/5M scale ladder, exposure
  design, evaluation & promotion gates, 5 GiB CPU-gym resource caps.
- `TheySingEvalProofs.lean`: standalone Lean 4.19.0 formalization of the purely
  arithmetic/combinatorial core of `TheySing @ 5a2007fe` P1–P8 (35/35 theorems
  verified, zero `sorry`/`admit`, standard axioms only; empirical and withdrawn
  boundaries explicitly excluded).
- `ExtractSteps.lean`: minimal pure-Lean-4 InfoTree tactic-state extractor run
  directly via `lean --run` under each source file's exact pinned toolchain.
- `lean_extract_real.py`: static zero-sorry/axiom policy gate, standalone Lean
  verifier, declaration dependency-closure lifter (`lcgrt.fragment.Theorem`), and
  `lgym.exe` + `lcgrt.certify` batch certifier.
- `build_soak_corpus.py`: builds the three aligned views (`soak02-tlm`,
  `soak02-graph`, `soak02-ppt`) with strict family/dependency-closure splits and
  sealed-cohort guards.
- `presets.py`: exact parameter-matched `100K / 1M / 5M` configs registered
  in-memory onto canonical `lcgrt.model.PRESETS` and `lcgrt.tactic_lm.PRESETS`.
- `symbolic_solver.py`: exact least-fixpoint AND/OR solver control.
- `run_soak02.py`: thin CPU-gym orchestrator enforcing `lcgrt.ramcap.Job("5G",
  priority="idle")`, atomic SHA-256-verified checkpoints, and separate tracking
  of distinct corpus tokens vs repeated training exposures.
- `eval_soak02.py`: native `lcgrt.search` (`best`, `cgrt`, `cgrt_shuf`, `dfs`,
  `bfs`, `random_dfs`) + `exact_symbolic` evaluation with independent Lean 4.19
  standalone certification and paired theorem-level bootstrap CIs.
- `RESULTS.md`: populated only after runs complete (plans kept separate from
  results).
