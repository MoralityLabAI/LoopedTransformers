# Mechanistic interpretation

## Completed: frozen-cell activation patching v0.1

[Results and limits](activation_patching_v0_1/RESULTS.md) · [registration](activation_patching_v0_1/registration.json) · [implementation](activation_patching_v0_1/README.md)

Applied VPD's controlled intervention/restoration method to the existing shared primitive cell. A 16.89-second local run completed 1,440 internal activation interventions across three frozen checkpoints. The primary left-slot transfer was 16/48 versus 2/48 for equal-norm random changes, with substantial seed dependence. Full-state, sham and causal-order controls passed; saved-tensor and literal-trace audit passed.

This is a bounded causal sensitivity result, not a unique semantic circuit, native internal recurrence or a capability gain. No training, SAE or cloud resources were used. Checkpoint hashes, controls and source code were frozen before execution. Any new experiment needs a separate registration; no further campaign is running.
