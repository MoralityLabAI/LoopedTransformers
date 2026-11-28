# OLR-09 review: Lean formalizations and computational checks

Companion files to the OLR-09 mathematical review of OLR-08B (PR 318 at `a8f88501` / `673f71f2`,
PR 399 at `3905b8b2`). Nothing here starts a Lean search, opens SInt, or reads an evaluation outcome.
The archive-reading checks touch only the `cal_*` and `mms_sweep_*` directories of the campaign 1
audit archive, a cohort that is now spent.

## Lean (`lean/`)

Checked with Lean 4.19.0, commit `6caaee842e94`, the toolchain pinned by
`research/lean_cgrt_hrm400/olr08/lean/lean-toolchain`. Core Lean only; no Mathlib, no lake project.

    lean lean/TransitionSystem.lean      # exit 0, no output
    lean lean/CacheInvariance.lean       # exit 0, no output
    lean lean/FactorRescaling.lean       # exit 0, no output

| File | Theorems | Axioms |
| --- | --- | --- |
| `TransitionSystem.lean` | `reach_mono`, `solvable_mono`, `exhaust_sound`, `discovery_not_monotone`, `topk_not_monotone`, `goals_le_steps` | none, or `propext`, `Quot.sound` |
| `CacheInvariance.lean` | `cache_invariant`, `budget_irrelevant`, `phys_accounting_breaks`, `canon_accounting_agrees`, `unsound_key_breaks` | none, or `propext` |
| `FactorRescaling.lean` | `contrib_rescale`, `output_rescale`, `contribution_functional_invariant` | none, or `Quot.sound` |
| `FactorRescalingMathlib.lean` | `recon_invariant`, `activation_homogeneous`, `penalty_inf_zero`, `penalised_within_eps` | NOT COMPILED: needs Mathlib, which could not be fetched in the review environment |

`outputs/lean_axioms.log` holds the `#print axioms` output for the compiled files.

## Checks (`checks/`)

Python 3 with numpy and scipy. Run with `-I` and pass repository paths as arguments. `<R>` is
`research/lean_cgrt_hrm400` in a checkout of PR 318; `<Z>` is `<R>/results/olr08b/olr08b-full_AUDIT.zip`
(SHA-256 `e7f90453…a1aebd9`).

| Script | Arguments | Reads | Runtime | What it establishes |
| --- | --- | --- | --- | --- |
| `e_static_audit.py` | `<R>` | Source only, parsed, not executed | 1 s | 26 audit facts with file and line, after verifying the nine audited blob ids |
| `a_audit_archive.py` | `<Z>` | `cal_*` | 40 s | Exhaustion-certificate validity, dead states by goal count, duplicate transitions, reachability bounds |
| `a_transition_checks.py` | none | nothing | 5 s | Theorem A.1 and its three failure modes, Theorem A.2, Proposition A.3 |
| `b_c_checks.py` | none | nothing | 20 s | B.1, B.3, B.5, B.6, C.1, C.2 |
| `d_bpd_checks.py` | `<R>/olr08b/bpd_frontier.py` | Two pure-numpy functions extracted from the pinned file | 4 min | D.1 to D.6 |
| `e_history_information.py` | `<Z>` | `cal_s2`, `cal_s3` | 15 s | Conditional information of verifier history about step acceptance |
| `f_cache_checks.py` | `<R>/olr08b/mms_cache.py` `<Z>` | The pinned cache module; `cal_explicit_memory_64m`, `mms_sweep_*` | 60 s | Ledger mutability, eviction order, byte bound, F.2 in simulation |

`outputs/*.out` are the outputs of the runs reported in the review.

The checks are in Python, not TypeScript, because three of them parse or execute the repository's
own Python at the pinned blobs and the others share numpy linear algebra with them.

## Suggested location in the repository

    research/lean_cgrt_hrm400/olr09/review/{lean,checks,outputs}/
