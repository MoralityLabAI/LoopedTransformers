# GÖDEL-NANO-01: compact recurrent prover distillation

Status: intake implementation and testable engineering pilot. No Goedel-V3
model run, native Lean proof replay, real corpus acquisition, or student fit
has occurred in this work. The 27B release and dataset endpoints were not
accessible through the source lookup. Do not treat the earlier quoted V3
counts, model identity, license or benchmark results as verified.
Goedel-Prover-V2 8B/32B is independently documented, but it must not be
silently substituted for the requested teacher. The intake is teacher-agnostic.

## Why use the existing student models

Pinned base: LoopedTransformers 68eb6f1c2cca99809e83142f6802c429decb6d3a.
Reuse lcgrt/tactic_lm.py and the native Mathlib checker. Existing XS
presets (source-reported parameters, not freshly measured here):
flat 1.484M, loop 1.488M, HRM 1.473M, TRM 1.491M. They generate tactic
bytes using a common decoder family. The recurrence, gradient horizon,
ACT carry, actual example exposures and compute differ by architecture.
Do not infer compute equivalence from a matched parameter count.

Existing Lean-CGRT extraction, Trace.lean, and native offpath protocol
LSA-02H are the reference for verified data generation. DataGoblin
PR #294 (https://github.com/MoralityLabAI/DataGoblin/pull/294) supplies
the synthetic development history. Its nine pilots support testing
verified actions and off-reference coverage independently; learned
rankings and depth extrapolation did not consistently improve.
Keep the existing 400M campaign no-go in force until a new gate passes.

## Stage 0: source and replay custody (blocking)

Obtain exact teacher repository/model revision, weight and tokenizer
hashes, upstream dataset revision, terms, and provenance. Record them
in an external source ledger; the teacher_revision field below is the
immutable 40-hex model revision, not an alias. If source custody fails,
stop the teacher arm. No paid calls without operator authorization.

Choose fresh TRAIN roots, a separate development family, and a sealed
confirmation family with a preregistered lineage audit. Exclude prior
Lean-CGRT/Mathlib evaluation lineages, benchmark families and known
derivatives; compare theorem statements and dependency provenance,
not only literal text. Unknown ancestry remains quarantined. Do not
open confirmation examples for training or development selection.

For each selected public Lean proof state, obtain a human/native verified
reference continuation and a teacher continuation from the very same
environment, full root statement, local context and state. Freeze source
hashes, position, imports, all goals, and teacher generation metadata.
Each arm must produce a complete verified proof from the root, including
the common prefix and the proposed action. Use independently replayed
Lean 4.19.0 and matching pinned Mathlib for this first pilot; if V3 uses
another version, reverify on the native toolchain or quarantine. Preserve
the actual before and after state and replay receipt. The verifier
must check the original proposition and reject sorry, forbidden axioms,
self-reference and unauthorized environment mutation. Execute untrusted
teacher/model tactic text only in a disposable resource-limited sandbox
with no credentials, no network, and an immutable trusted environment.
Do not execute raw agent shell transcripts. Retain unsuccessful attempts
and all acquisition costs separately, even though they are not positive
tactic labels. Rights review and independent proof/lineage audits happen
outside the importer; keep raw artifacts outside Git.

## Normalized operator contract

The importer is deliberately independent of the unknown V3 raw schema.
It accepts these three operator-created, UTF-8 files:

- rows.jsonl: each row contains id (unique), root (lineage ID), family,
  theorem_sha256, goals_before (full list of exact rendered goals),
  reference and, for TRAIN, teacher. Each continuation contains
  status="independently_replayed", receipt_sha256 (SHA-256 of independently
  replayed complete proof receipt), axioms (list), goals_after (list;
  empty means closure), tactic (exact executed text). DEV needs only
  reference. No held-out confirmation rows are admitted.
- cohort.json: train and dev mappings {root:family}, reserved_roots
  and reserved_families arrays. An externally reviewed lineage audit
  must establish these identities and semantic exclusions.
- audit.json: schema="gn01.independent-audit.v1", status="passed",
  replay="independent_whole_proof", rights_review="approved",
  rows_sha256, cohort_sha256, teacher_model, teacher_revision,
  lean_version="4.19.0", mathlib_commit, verifier_sha256,
  rights_receipt_sha256, lineage_audit_sha256. The independently trusted
  operator must supply the audit's own SHA-256 out of band.

A digest proves byte identity, not that the named verifier executed.
The adapter does not authenticate an auditor or validate the underlying
proof receipt bytes, dependency lock, actual binary, theorem semantics,
or rights. The operator's independently reviewed audit must establish
these. Fixture attestations deliberately contain fake digests and have
no authority for training.

The current native trainer reads only the first goal (384 bytes) and
normalizes tactics shorter than 96 bytes. To avoid changing replayed
text or silently discarding goals, GN-01 excludes multi-goal states,
overlength goals, possible truncated pretty prints, and tactics that
would change under normalization. It keeps one exact visible input per
split by deterministic hash order, caps TRAIN at 10,000, rejects exact
cross-split theorem/input collisions and reports exclusions. These
checks do not establish semantic lineage independence or resolve
ambiguous pretty-print collisions. Pilot therefore selects short
single-goal states with both continuations available; record selection
bias, unique roots, tactic disagreement, length and coverage. This is
a conservative subset of the full teacher capability.

## Runbook (from research/lean_cgrt_hrm400)

    python -m unittest discover -s tests -p test_gn01.py -v
    python -m unittest discover -s tests -p test_gn01_native.py -v

The first command was run locally: 14/14 pass. The two local source files
match the committed Git blobs. Second command is an engineering-only
native pack/optimizer smoke on artificial input; the added scoped CPU
CI runs it when dependencies are available. It has not yet been executed
in this chat environment, which lacks the checkout and Lean.

Set LCGRT_WORK_ROOT to an absolute private data/run directory and supply
the authentic audit digest (not an automatically computed digest of an
untrusted file). Example shell:

    python -m lcgrt.gn01 prepare --rows /private/rows.jsonl --cohort /private/cohort.json --audit /private/audit.json --audit-sha256 "$TRUSTED_AUDIT_SHA" --out "$LCGRT_WORK_ROOT/data/gn01"
    python -m lcgrt.gn01 plan --work-root "$LCGRT_WORK_ROOT" --name gn01 > gn01_jobs.json

Outputs two new native trainer dataset directories, each with
train.jsonl.gz, val.jsonl.gz and manifest.json. Both have identical input
ordering and validation bytes. Keep the snapshot immutable; do not
overwrite existing packed caches or trust an altered manifest.
The planner checks shard hashes and emits 24 argument vectors; it does
not execute jobs. Run sequentially only after operator source admission
and native smoke, using the same absolute LCGRT_WORK_ROOT and cwd.
Save the plan before training creates caches. The default pilot is
500 optimizer steps, batch 4, seeds 131/149/173, two CPU threads.
That is 2,000 nominal sample draws per fit; TRM ACT reuses examples,
so actual fresh exposures may differ. It is a wiring/learning pilot,
not a full sweep of 10,000 states. Use the unchanged native trainer's
checkpoint and hardware guards. Stop on any source discrepancy, smoke
failure, resource limit or nonfinite loss. Preserve all arm receipts.

## Scientific endpoints and promotion

Initial primary contrast: teacher versus reference within loop-XS, on
fresh independently certified DEV source positions, with the original
proof state and context restored. Secondary architecture interactions
across all four presets; report all seeds. Use the existing
lcgrt.mathlib_eval only with a separately qualified native source dataset
that supplies actual Mathlib file/line/column and candidate fields, NOT
the imported GN-01 training snapshot. Freeze its states-file before
model training. Verify the exact Mathlib revision and evaluate each
checkpoint with equal beam and Lean-check/heartbeat budgets. Its
close@k certifies main-goal closure, not whole-theorem success; call
that endpoint accurately. Whole-proof promotion requires a separate
native multi-step controller with independent standalone compilation
and replay on fresh root-level cohorts; integration of that controller
with free-text tactic generation is not part of this PR.
Record valid@1, close@1/4/8, root-level paired outcomes, actual
assistant target bytes including EOS, fresh samples, forward/backward
block calls, tokens, elapsed time, RAM/VRAM, Lean calls and generation
costs. Nominal updates/parameters are matched; profile and establish
actual compute-matched comparisons before attributing effects to
recurrent architecture. TRM's default 16 outer steps and internal
6/3 cycles are not equal to 8 simple loop visits.

Follow EvalMath mechanistic-power skill and FSI-01 before any
confirmatory claim; calibrate sham effects and power on DEV. Proposed
minimum practical effect: +5 percentage points certified root closure
at matched check budget or >=15% measured compute reduction with a
prespecified -5 pp noninferiority margin. Freeze final effect and sample
size after DEV variance planning, use sealed independent theorem
families, cluster states by original root and treat seeds as repeated
measures. No mechanism claims from predictive readouts alone.
Before promotion, test strong automation, flat baseline and
symbolic-planning ceiling where applicable.

## Follow-up capability transfer

GN-02: preserve all pending goals, typed premises and compiler errors;
train matched greedy teacher trajectories, exploratory states with
verified corrections, and reference-only controls. Test coverage at
equal generated/verified data costs. Retain exact teacher text only
where reproducible. Reuse native LoopScope hooks for depth-dependent
state/value probes and matched-sham activation patches, separately
from tactic-loss metrics. Advance to 4M TRM / 5M loop or HRM only on
verified benefit. For a 100–400M language prover, add natural-language
problem and tool-action decoding, full proof completion evaluation and
compute-budgeted teacher trajectory SFT. Do not claim that the
1.5M tactic selector replaces an autonomous 27B research agent.
