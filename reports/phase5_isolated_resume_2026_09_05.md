# Frozen phase-five comparison resumed in isolation

Observed live on 2026-09-05 UTC. This record is a launch observation, not a claim
that the remaining runs have completed.

The unchanged v0.3.1 queue resumed at ordinal 5 (`single_visit`, seed 263,
40 epochs) from:

    C:/projects/LoopedTransformers/tmp/phase5-frozen-closeout

Branch: `codex/phase5-frozen-closeout`.
Relocation receipt commit: `0ac673e`.
Base commit containing the first four completed runs:
`6d0c39a3e5f23fa7139d9874db15e861c9b5ce19`.

## Verified before launch

- 378 frozen source/config/input entries were byte-identical to the original
  main worktree. Snapshot SHA-256:
  `ca172646109da93720453f12833140eaf8d9db774ca4e80d5224f6ab6f81b695`.
- All four existing completed runs passed the unchanged receipt/artifact checks.
- The unchanged supervisor's read-only preflight reported pending ordinals
  [5,6,7,8,9].
- Seven supervisor tests passed.
- The actual corpus loader validated 8,282 pairs, including 7,828 fit pairs.
- No phase-five trainer was live before launch.
- The new worktree was Git-clean after byte matching and index refresh.
- The original main-tree semantic-repair files were not moved, edited or staged.

The sparse checkout contains the registered code, configs, tests, phase-five
experiment directory, counterfactual dataset and the required manifests.
Unrelated datasets and untracked work were not copied.

Windows line endings initially produced modified-status entries despite an empty
normalized content diff. The new index was refreshed/renormalized; staged content
remained unchanged. The clean-tree guard was not disabled or bypassed.

## Actual launch observation

The live process tree was inspected after launch:

- Supervisor wrapper PID: 27748.
- Actual supervisor PID: 26192.
- Trainer wrapper PID: 24656.
- Actual trainer PID: 25508.

The actual trainer command identifies `single_visit`, seed 263, 40 epochs, and
the original registered config/dataset/manifest and artifact filenames.
The supervisor log reports:

    {"pending_ordinals": [5, 6, 7, 8, 9], "execute": true}
    START ordinal=5 policy=single_visit seed=263

At observation the actual trainer had consumed 21.27 CPU seconds and its process
RSS was 312,229,888 bytes; these are startup/progress observations, not final run
resource measurements. The supervisor stderr log was empty.

Log directory:

    C:/projects/LoopedTransformers/tmp/phase5-frozen-closeout/tmp/phase5-resume-a938b158238d4f14ab51c8e824ffb18e

The files are `stdout.log` and `stderr.log`. The current run also retains its
registered stdout/stderr artifacts under the isolated phase-five experiment
directory.

## Continuation rules

Use the live process handles and logs to revalidate progress; do not infer
liveness from this document or the relocation receipt. If the processes finish,
inspect committed artifacts, receipts and logs before deciding any restart is
needed. Never restart because a polling observation times out.

The unchanged supervisor validates and atomically commits each remaining run,
then aggregates only after all nine are present. No tuning, skipped seeds or
early stopping is authorized. Do not edit code/configs in the active isolated
worktree or put unrelated uncommitted files there.

The relocation receipt is:

    C:/projects/LoopedTransformers/tmp/phase5-frozen-closeout/experiments/intellect3_reasoning_shaper_v0_3_1/phase5_isolated_relocation_receipt.json

Keep this branch separate until the queue finishes and main-tree ownership issues
are resolved. Do not overwrite unrelated work while integrating results. The
diagnostic/module-development work remains in the separate
`candidate-c-v06-rollout` worktree.

This resumes an unfinished comparison; it does not establish a performance gain
or Intellect-3 mastery. Official/protected evaluation remains sealed.
