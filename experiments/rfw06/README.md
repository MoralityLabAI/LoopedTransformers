# RFW-06: Equal-payload two-plane recurrent memory

**Status:** CPU development complete; exact structural edit isolation demonstrated in two-slot architecture. Overall cross-architecture collateral ceiling FAIL; prospective confirmation BLOCKED. Parent RFW-05 8e1e086bfec92c2bcef1c930fa18e165c8f56fa1. No GPU/NPU, Theta, production Muon or sealed ARG data.

## A. Known-address sidecar with learned XOR consumer

Four architectures, each 6,689 slow parameters: ridge, projection-aware ridge, projected with key-coherence penalty, one-slot sidecar. Learned 12x12 key map (column truncation for sidecar), 16D embeddings and capped ridge writes. Learned MLP consumer reads target binding and operand, produces a softmax-weighted code for the designated output register. Each suffix packet includes one dependent write and three unrelated writes. Target excluded from suffix overwrite. Target and output addresses externally designated; no autonomous selection. Label oracle is bitwise XOR over eight classes, repeated with independent operands; this is not chained arithmetic or general program induction.

Equal logical FP32 persistent payload: 16x12 matrix + one int64 designated address = 776 bytes; one-slot 16x11 matrix + 16-float slot + same tag = 776. Shared dictionary/program input, weights and scratch state excluded equally. Output address is an external program input; if persisted, add 8 bytes to all architectures. Slot is captured from actual prefix Wt, not supplied the symbolic label. Per-fit fixed edit doses 4.36947/4.55572/4.67704 calibrated on separate ordinary-writer natural-donor roots. All edit directions normalized to this common norm; target read displacement can differ between matrix and slot. Decoder-margin desired edit without donor execution at evaluation; matrix edit uses rho=10 protected geometry.

Three fixed fits (19,29,39), 256 AdamW updates, batch 32, trained on suffix H1/3/6. 64 exposed dictionary roots 85000..85063, 16 cases per fit/root, five horizons, 10 lanes = 153,600 rows. Dictionary root is the independent unit conditional on the three fixed fits. Fits reuse evaluation roots.

| Arm | H1 flip | H3 | H6 | H12 | H24 | H6 edit loss | H6 total loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary ridge |68.75|24.93|10.09|4.04|1.76|2.72|2.72|
| Posthoc hard projection |68.07|69.40|67.61|69.11|68.49|4.45|7.91|
| Projection-aware training |53.03|51.33|51.63|52.41|51.66|4.45|8.87|
| Projected + key penalty |53.12|51.37|51.60|52.44|51.99|4.39|8.86|
| One-slot sidecar |93.00|92.45|92.55|92.38|91.18|5.61|9.59|
| Same sidecar, matrix bypass |49.54|14.94|6.25|1.92|0.55|2.97|8.35|

Percentages. Strict program flip requires both original and edited output-register predictions correct for their respective XOR targets, which always differ, with all cases in denominator. Sidecar H6 storage pair 100%, consumer pair 93.46%, stored output pair 92.55%. Bypass also changes edit geometry. H6 one-slot improves +40.92 pp over trained projection and +24.93 pp over strongest projection per root. Wrong-value 0.98%, random 5.86/6.28%. Primary mean +84.67 pp over strongest own equal-dose sham per root (64/64 positive), SD 5.20 pp; 95/95 upper sham bound 12.5 pp. Scientific floor 10 pp, target 30 pp, resolution 1/48, four planning comparisons, 128 hypothetical prospective roots. Approximate resolution 14.04 pp and 7-root 80% planning only. Strict EvalMath exit 2 (heldout_unsealed, SEAL_FRESH_CONFIRMATION, BLOCKED). Engineering gain floor passes; within-policy losses 6.10/5.37/5.37%, total losses 10.13/9.37/9.26% fail 2% ceiling.

Gross loss means formerly correct unrelated written bindings now incorrect divided by all unrelated written bindings, excluding target and dependent output register. Edit loss uses same-policy unedited baseline; total loss uses ordinary ridge unedited, including model/training differences. Other-key H6 accuracy: sidecar 60.82%, ridge unedited 65.77%. Gross and net loss differ.

## B. Two slots, separate mutable write path

Secondary redesign after exposed A failure, evaluated on fresh development roots 86000..86063. Same 6,689 slow params and 776-byte logical payload: 16x10 mutable matrix plus two 16-float slots plus common tag. Same fits, training stream, 256 steps, 16 cases/root, dose and sham family; reuse A ridge and one-slot checkpoints. Six lanes x five horizons x 3,072 cases = 92,160 unique rows. Target slot captured from prefix Wt; learned consumer writes output slot; only unrelated writes reach mutable matrix. No symbolic value supplied to slot during evaluation.

**Exact structural noninterference.** Let S be target slot, O output slot, W mutable matrix. For fixed unrelated inputs (a_j,v_j), W_{j+1}=F(W_j,a_j,v_j); O_{j+1}=C(S,operand_j). A target-slot-only edit leaves W_j equal by induction, and unrelated readouts equal. The guarantee is conditional on identical model/dictionary/program, correct routing and the specified independence of mutable writes from target/output. It is not a claim about arbitrary programs or shared mutable parameters. Audit asserts bitwise final W equality and per-horizon unrelated argmax equality for all target/sham paths. No Lean formalization.

| Arm | H1 flip | H3 | H6 | H12 | H24 | H6 edit loss | H6 total loss | H6 other accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ridge |69.04|26.11|10.55|3.68|0.85|2.54|2.54|65.36|
| One slot |93.10|92.12|92.35|91.83|92.25|5.68|9.76|60.37|
| Two slots |92.94|93.13|92.94|92.77|93.16|0.00|9.39|62.75|

Two-slot H6 consumer pair 93.07%, target storage pair 99.80%. Zero within-policy edit loss across all 61,440 two-slot target/sham/horizon records. H6 wrong-value 1.20%, random 4.98/5.66%; +85.55 pp root-macro over strongest sham, 64/64 positive, SD 5.43 pp; 95/95 sham bound 14.58 pp, hypothetical 128-root resolution 16.19 pp, preflight exit 2 (unsealed). H6 total loss per fit 9.52/9.20/9.46%, fails 2% ceiling. Two-slot other-key accuracy +2.38 pp versus one slot, still 2.43 pp below ridge unedited (65.18%) on B roots. H6 flip +0.59 pp over one slot. Secondary redesign remains development evidence; no confirmation. B report's engineering_pass=false records the retained failed overall gate rather than a new preregistered B threshold.

## Replay and scope

CPU Python 3.13.5 / Torch 2.10.0+cpu, one torch thread/process. Test-only, CPU serial and batched smokes, full A and B audit PASS. Initial serial execution stopped partway through fit19 audit with 32,948 complete rows; reused fit19 checkpoint tensors and batched eight independent roots per audit. All 32,948 categorical endpoints and doses match final records exactly; parameter tensors identical. Other fits trained independently. No full repo CI or cross-host bitwise guarantee. Full raw archive includes initial partial, checkpoint files, logs, protocol, all receipts and full report. See ARCHIVE.md.

From experiments/rfw06:

    python gym.py --test-only
    python gym.py --smoke --out smoke_check
    python gym.py --fit 19 --out dev19
    python gym.py --fit 29 --out dev29
    python gym.py --fit 39 --out dev39
    python report.py --run .
    python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot pilot.json --strict --report --out evalmath_gate.json
    python dual.py --fit 19 --out dual19
    python dual.py --fit 29 --out dual29
    python dual.py --fit 39 --out dual39
    python dual_report.py --run .
    python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot dual_pilot.json --strict --report --out dual_evalmath_gate.json

EvalMath source blob bc45006d675378ab963aae42dd3270939e25e150. Strict exit 2 expected for both. For canonical local fit19 reused partial_serial, optional report comparison when available. No prospective FSI-01 scoring or confirmation authorized.

## RFW-07

Capacity repair through compressed learned slot codes and sparse dynamically tagged storage, charging all metadata; compare same-byte matrix controls. Add chained operations, data-dependent addresses, wrong-route controls and explicit release/reassignment. Maintain exact two-slot isolation as analytical ceiling. Measure net accuracy and total gross loss; keep 2% total-loss engineering gate and prospective readout closed. CPU first.
