# OLR-09 review: independent verification

2026-11-29. Independent rerun of the OLR-09 review package against PR 318 at `673f71f2`
(campaign 1) and this branch, PR 399 at `3905b8b2` (campaign 2). No Lean search was started, no
evaluation root or SInt file was opened, and nothing was trained.

**Result: the review package reproduces.** The three core Lean files compile with the recorded
axioms. Six of the seven checks reproduce their recorded output byte for byte. The seventh passes
every assertion, with fourth-digit numeric drift. Campaign 2's own records give the same
reachability bounds as the review.

## Layout

| Path | Contents |
| --- | --- |
| [review/](review/) | The review package as received: `olr09_review.zip` (SHA-256 9ddab7f278f2225ca01457c547db5ed1127d31f6eaacc8fbf06d98440bd338a3) and its 20 files, byte-identical |
| [verification/run_verification.sh](verification/run_verification.sh) | Reruns everything below from repository inputs and writes `verification/outputs/` |
| [verification/check_campaign2.py](verification/check_campaign2.py) | Campaign 2 reachability bounds and duplicate-step counts, from the committed run archive with every seal verified |
| [verification/check_unspent_pool.py](verification/check_unspent_pool.py) | Lean source files no cohort has touched, by pool, with theorem counts |
| [verification/lean/](verification/lean/) | The three core files with `#print axioms` lines appended |
| [verification/outputs/](verification/outputs/) | The rerun's ledger, compile logs, axiom log, check outputs and the BPD diff |

## Inputs

| Input | SHA-256 or commit |
| --- | --- |
| Campaign 1 code and archive | PR 318 commit 673f71f28dcc4b8726acfb3e7c7b645a77fa0c5e; `results/olr08b/olr08b-full_AUDIT.zip` e7f9045366ac39faaabf02d28efac2086783f65823ceb4f69e7061dbda1aebd9 |
| Campaign 1 registry (source pool) | PR 318 `results/olr08b/preoutcome/registry.json` 818de04c7ec847d4f07ef156c0a9b35fdf0a7414e66411659b735f09c4100217 |
| Campaign 2 archive | [results/olr08b_pr399/cal/olr08b-cal_AUDIT.zip](../results/olr08b_pr399/cal/olr08b-cal_AUDIT.zip) 2492bbc4f4dff8376cbdf3893b58c612ee45a9ef88c344b92eb33a09ef3b83dd |
| Lean | 4.19.0, commit 6caaee842e94; pinned source checkout at 6caaee84 |
| Python | see `verification/outputs/ledger.txt` |

PR 318 must be exported with LF endings. A Windows export with autocrlf rewrites `olr08b/*.py`, and
the review's blob-identity check then fails for that reason alone.

## Results

| Item | Review claim | Rerun |
| --- | --- | --- |
| `TransitionSystem.lean`, `CacheInvariance.lean`, `FactorRescaling.lean` | Compile under Lean 4.19.0 with no output | Exit 0, no output; `#print axioms` identical to `review/outputs/lean_axioms.log` |
| `e_static_audit.py` | 26 source facts, after nine blob ids | Identical output; 35 PASS (9 blob ids, 26 facts), 0 FAIL |
| `a_transition_checks.py` | Theorems A.1 and A.2, Proposition A.3 | Identical output |
| `b_c_checks.py` | B.1, B.3, B.5, B.6, C.1, C.2 | Identical output |
| `a_audit_archive.py` | Exhaustion certificates, dead states, duplicate steps, reachability bounds | Identical output |
| `e_history_information.py` | History adds 0.08 to 0.21 nats per step on campaign 1 | Identical output |
| `f_cache_checks.py` | Ledger aliasing, eviction order, per-episode byte bound, F.2 simulation | Identical output |
| `d_bpd_checks.py` | D.1 to D.6 | All assertions pass. Fourth-digit drift in the 600- and 3,000-step Adam rows and in three random defect values; see `outputs/checks/d_bpd_checks.diff` |

The source-level claim that the recurrent frontier cell is never trained was also checked by hand.
`update_frontier_state` is called only in `allocator.py:401`, the inference queue. `frontier_cell`
appears only in `models.py:318` and `:331`. `fit_utility_model` never passes a frontier state.

## Campaign 2 counterparts

From `verification/outputs/campaign2.out`, computed from the committed run archive with every
checkpoint seal verified:

| Quantity | Value |
| --- | --- |
| Certified lower bound L, union of all 15 specs | 108/248 = 43.55% |
| Roots that exhausted their action space | 0, so U = 248/248 |
| G1b = L/n − F(S2, 300) | +7.66 pp, as the review states |
| Roots solved by one spec only | S2 at 300 steps 7, S3 at 1,200 steps 12 |
| Duplicate (state, tactic) steps, RR at 300 | 34,545 of 59,877 = 57.7% |
| Duplicate (state, tactic) steps, UCB at 300 | 32,290 of 59,601 = 54.2% |
| Duplicate steps, single-arm specs | 0% |

The review computed duplicate steps for campaign 1 only (21% to 57%). In campaign 2 the
shared-budget portfolios spend over half their steps re-running transitions another queue already
paid for. That is consistent with both losing to S2 (71 and 62 against 89 of 248).

`verification/outputs/unspent_pool.out` counts source files at the pinned commit that no cohort has
touched (190 files touched). Untouched `src/Init` files with at least 10 theorems: 10.
Untouched `src/Std` files: 250, of which 59 have at least 10 theorems (9,413 theorems in all),
mostly `Std/Data` HashMap and TreeMap lemma files. The OLR-08A selector builds paths as
`src/Init/Data/<family>/<file>.lean`, so drawing from `src/Std` needs a registered selector change.

## Not verified here

- `review/lean/FactorRescalingMathlib.lean` needs Mathlib, which is not installed on this machine either.
- The review's literature citations and the Manuscript tab of the review document were not checked.
