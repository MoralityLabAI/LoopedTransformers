# CATLOOP CPU development results

Executed December 4, 2026. These results bind the source hashes in [the benchmark receipt](results/cpu_20261204/benchmark/benchmark.json), the [fixture receipt](results/cpu_20261204/gym/summary.json), and the [Lean receipt](lean/verification.json).

## Derivative and replay checks

The dedicated test suite passed 41 tests and 139 parameter subtests. The numerical benchmark passed all 14 recurrent cases and all four attention cases, using float32 and float64. Its largest absolute gradient discrepancies against CPU PyTorch were 8.88e-16 for float64 loops, 7.15e-07 for float32 loops, 5.83e-16 for float64 attention, and 2.98e-07 for float32 attention.

Independent tests also cover nonsquare attention, directional finite differences, shared input accumulation, seeded noise replay, malformed proposals, and forged capture metadata.

## Retained loop-state storage

The following float64 rows use batch 4, width 32, and a 1,024-byte state. The planner selects the least replay work among uniform segment intervals and prefix replay under its declared snapshot budget.

| Visits | Full snapshots | Budgeted snapshots | Reduction | Segment interval | Primal calls: full / budgeted |
|---:|---:|---:|---:|---:|---:|
| 16 | 16 KiB | 7 KiB | 56.25% | 3 | 32 / 42 |
| 64 | 64 KiB | 16 KiB | 75.00% | 5 | 128 / 179 |
| 128 | 128 KiB | 23 KiB | 82.03% | 8 | 256 / 368 |

Primal calls include the initial forward pass, segment replay, and the local primal work performed by each reverse invocation. The full-snapshot baseline also rebuilds each local primitive tape. This avoids attributing that common work to checkpointing alone.

The snapshot count excludes the live forward/replay working state, primitive temporaries, parameters, gradients and allocator overhead. Both arms execute the same finite recurrence and realized dropout masks. The byte savings describe this accounting boundary; a model-scale VRAM result requires its own execution.

## Attention tape and score tiles

The fixture has 257 queries, 513 keys, key width 32, and value width 24.

| Path, float64 | Persistent tensor tape including inputs/output | Saved probability elements | Largest score block |
|---|---:|---:|---:|
| dense | 1,403,800 bytes | 131,841 | 131,841 elements |
| tiled_recompute | 349,072 bytes | 0 | 2,048 elements |

The tiled path reduces the persistent tensor tape by 75.13% in this fixture. Its 32-by-64 score tiles contain at most 2,048 elements. Several temporary tiles may coexist, so the largest-block count is separate from peak workspace.

The numerical runner's peak RSS was 232,060 KiB. It ran under a 6 GiB address-space cap and 180 CPU-second cap. Timing records are diagnostic; the experiment makes no speedup or GPU claim.

## Exact proofs

Lean 4.34.1 checked all 20 declarations. Nine have empty axiom closures; the remaining dependencies use only `propext` and `Quot.sound`. The source introduces no custom axioms or admitted proofs. The [proof inventory](lean/README.md) states the integer, indexing, lens and deterministic-state domains. Analytic derivatives and Python execution remain covered by their separate numerical and implementation checks.

## Fixture generation and DataGoblin intake

The gym emitted 180 records from 90 deterministic public roots: 90 accepted structural-oracle actions and 90 rejected controls. The importer reran the source-pinned verifier and admitted 30 train roots through existing curation. It excluded 60 successful dev/test rows and preserved 90 failed attempts.

Each accepted family contributes six train roots. All records retain task custody, origin, verifier identity, and content hashes. The partitions differ in wrapper depth while sharing the same five core task families. `independent_sampling_units` is null, and candidates retain `training_ready=false` until a separate training gate accepts them.

## Evaluation-guided learning pilot

A 50-parameter NumPy policy learns the rewrite family. A fixed exact executor constructs the action after that choice. Five paired initializations compare fixed family cycling with acquisition driven by development loss. Each arm receives 30 updates and 300 sampled training examples. The final readout contains 100 public fixtures.

| Seed | Fixed curriculum | Development-guided curriculum | Difference |
|---:|---:|---:|---:|
| 7 | 100% | 100% | 0 pp |
| 19 | 100% | 100% | 0 pp |
| 43 | 100% | 100% | 0 pp |
| 67 | 100% | 100% | 0 pp |
| 97 | 100% | 100% | 0 pp |

Both arms reach the fixture ceiling. The measured acquisition uplift is zero; the data support a working pipeline and identify the need for a harder acquisition comparison. Test scores never choose the training family. Because the fixture corpus is public and shares its generating rules across partitions, these are development diagnostics.

The child process stayed within a 2 GiB address-space limit and 60 CPU seconds, with peak RSS 31,900 KiB. Its full acquisition traces and per-root outcomes are retained in [pilot.json](results/cpu_20261204/pilot/pilot.json).

## Execution blocks

Live Inkling capture reports `blocked_missing_inkling_route` with 0 model calls. The code supports the documented free model and configured local Inkling endpoints; this session supplied neither usable route nor credential. The capture adapter passed mocked transport, authentication and custody checks.

The actual Baby Goblin checkpoint fit remains pending. The available student execution is the bounded router pilot, and the intake is connected to DataGoblin curation. A real fit needs the existing checkpoint and its operator resource wrapper. `baby_goblin_checkpoint_trained` and `baby_goblin_fit_executed` remain false in the corresponding receipts.

## Continuous-learning analysis

The [mathematical contract](MATHEMATICS.md) derives a conditional goal-risk decrease bound from the alignment of the executed update with the goal gradient and its conditional second moment. It also states regression constraints and resource limits. The bound depends on explicit smoothness and sampling assumptions; the categorical composition laws carry the state and update structure. The current pilot measures one finite implementation of that feedback loop.
