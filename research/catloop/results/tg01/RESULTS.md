# CATLOOP-TG-01 run results

The development-selected **Mechanism + checks** configuration verified **96/384** test roots. Direct solving verified 85/384. One verifier-guided repair recovered 1 additional test root across 265 attempts.

Only the free Tinker Inkling-2-Mini model ID was used. Published model charges were $0. The run executed no checkpoint training. [Campaign protocol](../../TAIL_CAMPAIGN.md) · [Tinker pricing](https://thinkingmachines.ai/tinker/pricing/)

## Exact test accuracy

| Family | Roots | Direct | Direct + repair | Mechanism + checks | Structural |
|---|---:|---:|---:|---:|---:|
| All | 384 | 85 (22.1%) | 86 (22.4%) | 96 (25.0%) | 384 (100%) |
| `goal_budget` | 64 | 0 (0.0%) | 0 (0.0%) | 15 (23.4%) | 64 (100%) |
| `alias_witness` | 64 | 20 (31.2%) | 21 (32.8%) | 17 (26.6%) | 64 (100%) |
| `observable_quotient` | 64 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 64 (100%) |
| `rounded_invariant` | 64 | 1 (1.6%) | 1 (1.6%) | 0 (0.0%) | 64 (100%) |
| `depth_boundary` | 64 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 64 (100%) |
| `horizon_budget` | 64 | 64 (100.0%) | 64 (100.0%) | 64 (100.0%) | 64 (100%) |

The checklist solved 16 roots the direct arm missed. Direct solved 5 roots the checklist missed. The paired checklist difference was +2.86 percentage points.

Among 339 roots where both initial requests returned HTTP 200, the checklist alone verified 14 and the direct arm alone verified 4.

## Test inference cost

| Configuration | Calls | Calls with usage | Prompt tokens | Completion tokens | Reported tokens per verified solution | Request seconds, summed |
|---|---:|---:|---:|---:|---:|---:|
| Direct | 384 | 350 | 340,830 | 1,175,976 | 17,845 | 11,522.9 |
| Direct + repair | 649 | 597 | 603,298 | 2,183,420 | 32,404 | 21,051.5 |
| Mechanism + checks | 384 | 367 | 399,751 | 1,215,665 | 16,827 | 11,241.6 |

Reported token totals include rejected and truncated responses. Usage coverage is shown because ratios for calls without usage count known tokens only. Requests overlapped. Test capture took 29.0 minutes. The structural panel used 27.9 ms of solver CPU time and 633.5 ms of verifier CPU time.

## Compositional depth

| Family and stratum | Roots | Direct | Direct + repair | Mechanism + checks |
|---|---:|---:|---:|---:|
| `alias_witness/equivalent` | 14 | 3 | 3 | 2 |
| `alias_witness/shortest_word_0` | 18 | 16 | 17 | 15 |
| `alias_witness/shortest_word_1` | 18 | 1 | 1 | 0 |
| `alias_witness/shortest_word_2` | 8 | 0 | 0 | 0 |
| `alias_witness/shortest_word_3` | 4 | 0 | 0 | 0 |
| `alias_witness/shortest_word_4` | 2 | 0 | 0 | 0 |
| `depth_boundary/censored_at_12` | 6 | 0 | 0 | 0 |
| `depth_boundary/censored_at_13` | 8 | 0 | 0 | 0 |
| `depth_boundary/censored_at_14` | 6 | 0 | 0 | 0 |
| `depth_boundary/censored_at_15` | 4 | 0 | 0 | 0 |
| `depth_boundary/censored_at_16` | 4 | 0 | 0 | 0 |
| `depth_boundary/first_failure_1` | 2 | 0 | 0 | 0 |
| `depth_boundary/first_failure_10` | 1 | 0 | 0 | 0 |
| `depth_boundary/first_failure_11` | 1 | 0 | 0 | 0 |
| `depth_boundary/first_failure_2` | 14 | 0 | 0 | 0 |
| `depth_boundary/first_failure_3` | 9 | 0 | 0 | 0 |
| `depth_boundary/first_failure_4` | 8 | 0 | 0 | 0 |
| `depth_boundary/first_failure_6` | 1 | 0 | 0 | 0 |

Depth-boundary strata use the exact first failing word length. Censored roots were universally correct through the given cap. Alias strata use exact shortest distinguishing word length or equivalence.

## Bounded alias heuristics

| Transition-table read cap | FIFO verified / 64 | Fixed local flow verified / 64 |
|---|---:|---:|
| 128 | 41 | 45 |
| 512 | 48 | 51 |
| 2,048 | 63 | 63 |

## Smoke, development, and training capture

| Split | Roots | Direct | Direct + repair | Mechanism | Mechanism + checks | Retained attempts |
|---|---:|---:|---:|---:|---:|---:|
| smoke | 12 | 4 | 4 | — | — | 19 |
| dev | 36 | 11 | 11 | 9 | 12 | 133 |
| train | 384 | 122 | 125 | 102 | — | 1005 |

The split logs retain 1,730 unsuccessful model attempts. The training counts include the smoke attempts. The initial HTTP 403 is recorded in a separate smoke receipt.
A Cloud interruption may have cut off up to 20 procedure-only initial requests before any response was saved. The resume reused every durable receipt, reissued that initial wave and preserved the uncertain request identities in the archive. No repairs were repeated.

DataGoblin independently verified and admitted 131 distinct training roots with provenance and `training_ready=false`. The intake excluded development and test rows. [DataGoblin PR #287](https://github.com/MoralityLabAI/DataGoblin/pull/287)

CPU regressions passed for 49 LoopedTransformers tests and 822 DataGoblin tests. The fixture verifier accepted all 1,152 gold controls and rejected all 2,304 negative controls. BPD independently agreed on 785 live rounded-invariant and depth decisions. [BPD PR #229](https://github.com/MoralityLabAI/BPD/pull/229)

Per-family usage, split digests, failure counts and baseline timings are in the [receipt](receipt.json).
