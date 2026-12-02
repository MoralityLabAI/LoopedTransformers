# MPE-01 CPU qualification report

**The accelerator gate is closed.** Centered CKA shaped recurrent representations,
but the CPU qualification did not establish a recurrent advantage over ordinary
training and geometry controls. A separate algebra-matched arithmetic assay showed
large fixed-rate mean gains with mixed seed-level results. Both screens fell short
of their stated criteria. [Protocol](../../research/mpe01/PROTOCOL.md)

## Main experiment

The method adapts Hong, Ma and Zhao’s target-standardized centered linear CKA
auxiliary loss and shuffled geometry control. The study uses synthetic task
cross-entropy and a single shared recurrent block with width 24 and four training
loops. There are 240 fits across four tasks, six arms, two learning rates and
five paired seeds. Within each task, fit seeds share initialization, training
indices, and processed-token budgets. Rates were selected on development curve
area before confirmation labels were scored. Every arm selected the same rate
within each task. [Paper](https://arxiv.org/html/2611.38504) · [Reference implementation](https://github.com/yihuaihong/manifolds/blob/main/tools/pretrain_helix.py)

![Development learning curves. Each panel shows mean and observed seed range.](learning-curves.png)

The dotted line marks prior withdrawal and the horizontal dashed line shows
uniform-guess accuracy. Means below are percentages from the selected LR.
Retention is the change in development accuracy from withdrawal to the final
checkpoint, in percentage points.

| Task | Arm | Dev area | Confirm 4 loops | Confirm 8 loops | Corrupt 4 loops | Retention |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Modular | Ordinary | 2.34 | 1.39 | 1.67 | 1.67 | −0.91 |
| Modular | Correct | 3.43 | 4.17 | 3.33 | 3.89 | −0.61 |
| Modular | Shuffled | 2.64 | 1.67 | 3.33 | 2.78 | −1.21 |
| Modular | Random | 2.20 | 1.67 | 3.06 | 2.50 | −1.82 |
| Modular | Loop | 4.00 | 6.11 | 6.39 | 6.67 | −0.91 |
| Modular | Quotient | 2.47 | 3.06 | 3.89 | 4.44 | −0.30 |
| Boolean | Ordinary | 62.69 | 98.12 | 68.12 | 87.19 | +16.25 |
| Boolean | Correct | 66.69 | 98.12 | 83.12 | 90.62 | +9.38 |
| Boolean | Shuffled | 65.02 | 99.69 | 87.50 | 87.50 | +18.75 |
| Boolean | Random | 65.01 | 100.00 | 73.75 | 90.00 | +13.75 |
| Boolean | Loop | 69.63 | 100.00 | 82.81 | 93.12 | +6.25 |
| Boolean | Quotient | 67.22 | 100.00 | 83.75 | 92.81 | +5.31 |
| Pointer | Ordinary | 18.13 | 16.36 | 18.18 | 18.00 | −0.33 |
| Pointer | Correct | 18.37 | 19.09 | 17.64 | 19.09 | +2.46 |
| Pointer | Shuffled | 18.40 | 17.64 | 20.91 | 18.18 | +0.98 |
| Pointer | Random | 18.62 | 18.91 | 18.91 | 18.18 | +2.95 |
| Pointer | Loop | 17.44 | 17.64 | 18.73 | 17.82 | −0.33 |
| Pointer | Quotient | 17.49 | 16.55 | 17.82 | 17.09 | +0.82 |
| LBF | Ordinary | 41.67 | 37.92 | 37.53 | 38.05 | +1.82 |
| LBF | Correct | 41.64 | 37.53 | 35.97 | 36.82 | −0.52 |
| LBF | Shuffled | 41.48 | 38.05 | 36.17 | 37.66 | +1.62 |
| LBF | Random | 41.47 | 37.73 | 37.14 | 37.73 | +1.49 |
| LBF | Loop | 41.47 | 37.79 | 35.97 | 37.79 | +0.71 |
| LBF | Quotient | 41.25 | 38.12 | 34.81 | 37.08 | +0.84 |

- **Modular arithmetic.** At the lower LR, correct geometry improved paired
  dev area by 0.50 points over ordinary, 0.44 over shuffled and 0.69 over
  random. Four of five differences were positive in each comparison, but all
  means missed the five-point floor. At the selected LR, clean confirmation
  improved by 2.78 points and remained below the 7.69% uniform-guess level.
  Mean final concept CKA rose from 0.134 to 0.678 while readout effective rank
  dropped from 6.04 to 4.80. Those changes did not yield competent arithmetic.
- **Boolean repair.** Observable geometry gained 4.00 points of dev area over
  ordinary. The loop arm gained 6.94 points and used intermediate oracle states.
  Final clean accuracy was near ceiling for all arms. Shuffled geometry gave the
  strongest eight-loop mean at 87.50%. Among cases initially broken by the
  perturbation and clean-correct at loop four, correct geometry recovered
  27/28 and ordinary recovered 21/23. The two arms have different denominators,
  and the corruption gap increased across loops for both. The ordinary, random
  and shuffled arms also improved from their withdrawal-time development scores.
- **Pointer chasing.** The normal-horizon confirm values were near chance.
  On held-out four/five-hop queries, ordinary reached 24.36% at four loops and
  24.00% at eight. Correct reached 23.09% and 21.82%. The loop arm’s confirm
  concept CKA of 0.926 accompanied 17.64% accuracy at the trained depth.
- **LBF-20M.** The ordinary classifier was near the 38.64% accuracy of predicting
  the most frequent training answer. Neither public nor solver-derived geometry
  showed consistent gains in sample efficiency, extra depth or corruption
  recovery. This experiment models one four-variable query-conditioned
  support-mask readout from the existing boundary-factor solver.

For learning outcomes the paired unit is the trained seed conditional on the
frozen roster. Rows sharing a graph/CSP root, repeated loop depths and corruption
conditions are dependent. The minimum two-sided sign-flip p-value with five
seeds is 0.0625 before multiplicity adjustment. The four screen comparisons,
all seed deltas, both LR grids, case order, per-loop representation diagnostics
and paired correctness are archived. The data support pilot directions and
negative findings under this harness. Equivalence and mechanism mediation would
require separate tests. [Gate](gate.json) · [All 48 arm/rate cells](summary.csv)

An exploratory FSI-01 readout compared correct geometry with ordinary training
at the selected rates and four loops. The bridge groups all variants and all
five seed readouts for a source under its root. Across 19 modular, 32 Boolean,
23 pointer and 77 LBF roots, the verdict was inconclusive for all four tasks.
The root-level analysis was specified after the readout. It makes no independence
or exchangeability claim and leaves the original paired-seed gate intact.
[Bridge output](fsi-root-readout.json) · [EvalMath FSI-01](https://github.com/MoralityLabAI/EvalMath/blob/main/paper/finite_sample_inference.md)

## Supplemental arithmetic control

The separate Z/31Z assay used a learned phase for each residue, fixed phase
addition and a shared circular decoder. This explicitly supplies group composition
to every arm. On 42 training pairs at the lower LR, correct geometry improved
dev area by 27.02 points and confirm accuracy by 30.96 points over ordinary.
Only three of five seed differences were positive on each endpoint. Shuffled
comparisons were positive in three of five seeds as well. At the higher,
dev-selected LR, correct geometry had 51% dev area and 83% final confirm
accuracy, compared with 49% and 91% for ordinary. This is evidence that CKA
can help some sparse modular fits, with no qualified positive control in this
run. The complete result retains every seed and rate. [Supplemental protocol](arithmetic-control-protocol.json) · [Paired results and curves](arithmetic-control-results.json)

## Target custody, cost and exact checks

The task scorer reconstructs each answer independently. Observable coordinates
are computed from public token values without calling the policy or reading labels.
That distinction still permits answer information. The modular operand pair and
operation determine the answer directly. The Boolean syndrome plus the original
corrupted assignment determines the unique repair. Pointer graph annotations omit
the start and budget, though the original prompt includes both. LBF incident masks
may make some queries trivial. Empirical in-training signature lookup is only a
target-information audit. High-cardinality signatures can inflate lookup accuracy.
Shuffling preserves the target marginal at each operation/site, and random stable
codes can preserve concept identity. The privileged quotient explicitly encodes
the answer and must be interpreted as oracle supervision.

| Task | Observable lookup | Loop lookup | Quotient lookup | Observable µs/case | Reference policy µs/case | Loop encoding µs/case | Quotient encoding µs/case |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Modular | 100.0% | 77.5% | 100% | 29.1 | 2.5 | 4.5 | 21.7 |
| Boolean | 12.5% | 78.1% | 100% | 17.3 | 4.5 | 8.8 | 25.1 |
| Pointer | 29.5% | 37.6% | 100% | 82.2 | 1.6 | 11.3 | 16.4 |
| LBF | 83.0% | 66.6% | 100% | 20.6 | 146.2 | 6.6 | 26.7 |

The privileged preparation cost includes the reference-policy column plus
encoding. The one-time shuffled and random costs and dense target-buffer sizes
are in the prior audit. Lean 4.34.1 accepted the abstract transition and
observation-preservation proof and the converse result that different quotient
classes are distinguishable by future emissions. Python finite replay found
65, 80, 24 and 64 quotient classes over 1,000, 640, 1,351 and 3,680 training
trace states respectively. These exact results concern the symbolic policy.
[Prior audit](priors.json) · [Lean certificate](../../research/mpe01/Quotient.lean)

## Resources and reproduction

The paired CPU run used one thread, 840.2 seconds wall time and 826.8 seconds CPU
time under the 6 GiB Windows Job Object cap. Peak process working set was 310.4
MiB and peak job commit was 287.7 MiB. The supplemental assay used 16.5 seconds
wall time. Every transformer fit used 23,040 modular, 34,560 Boolean,
51,840 pointer or 172,800 LBF processed tokens, including the prediction
site. The six arms had identical budgets per task. No accelerator jobs were
launched. The LBF source was checked against LoopedTransformers base revision
`68eb6f1c2cca99809e83142f6802c429decb6d3a`.
[Execution protocol and split hashes](protocol.json) · [Resources](resources.json)

The DataGoblin export contains train-only exact oracle trajectories and a separate
observable concept sidecar. The existing DataGoblin curator admitted 1,498 of
1,634 rows with zero cross-split collisions and applied its default root cap to
the other 136. The archive contains the original GDK rows for reproducible
curation, with a train-only, observable concept sidecar. The manifest marks these
candidate rows as `training_ready: false`.
[GDK export](gdk-export-manifest.json) · [Curation check](gdk-curation-manifest.json) · [Reproduction commands](../../research/mpe01/README.md)

The JSONL archives contain the original per-seed measurements and per-case
correctness bit strings. Match the latter to the case IDs in `case-order.json`.
The GDK hashes apply to the decompressed JSONL. [Development fits](development.jsonl.gz) ·
[Confirmation readout](confirmation.jsonl.gz) · [Case order](case-order.json) ·
[GDK trajectories](gdk-sft.jsonl.gz) · [Sparse annotation sidecar](gdk-concept-annotations.jsonl.gz)
