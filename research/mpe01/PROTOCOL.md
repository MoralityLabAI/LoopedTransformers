# MPE-01 CPU qualification protocol

The arithmetic positive-control candidate uses a circle on operand tokens for addition
and subtraction in Z/13Z. The diagnostic question is whether this structure improves
learning on held-out unordered operand pairs. Each of four tasks independently compares
ordinary, correct, shuffled, random, loop-conditioned and policy-quotient supervision
at both fixed rates (0.003 and 0.009). Use seeds 7, 19, 41, 73 and 101 across every cell,
240 AdamW steps, one CPU thread, batch size 24 and a hard 6 GiB process limit. Freeze
the exact train/dev/confirm memberships with content and root hashes. Choose the rate
per arm by mean dev accuracy area across seeds. Resolve ties in favor of the lower rate.
Retain both rates on confirmation for the matched-rate comparisons.

The primary sample-efficiency endpoint is trapezoidal dev accuracy area over processed
tokens, with 80% crossings reported separately. The primary confirmation endpoint
is clean exact accuracy at four loops. Report extra depth at six and eight loops on all
tasks and unseen four/five-hop pointer queries on held graphs. The corruption adds a
common, seeded direction of size equal to the readout state norm after loop one. Report
paired clean/corrupt accuracies, the reduction in the corruption gap across loops, and
recovery counts among initially broken cases that remain correct in the clean branch.
Report retention from the first update boundary with no scheduled auxiliary gradient
to the end, including the task-only comparator at that same exposure. Inspect per-loop
CKA and effective rank as observational diagnostics.

The CPU screen requires correct arithmetic to beat ordinary, shuffled and random
by at least five percentage points of paired mean dev area at the common lower LR,
with positive differences in at least four of five seeds for each contrast. The
dev-selected correct arm must also beat the dev-selected ordinary arm by at least
five points on final confirmation accuracy with four positive seeds. Publish every
contrast even if the screen fails. Passing this screen would still leave the
accelerator gate closed until a fresh, adequately powered CPU replication.

The registered floor is five points. The independently initialized training seed is
the unit for learning contrasts conditional on the frozen case roster. Graphs and
LBF problems are the split units, and variants, loop depths and corruption reads share
their source. The three common-rate and one tuned ordinary contrast form the gate family.
At n=5 the smallest two-sided exact sign-flip p is 0.0625 before adjustment. No matched
sham variation envelope is estimated from five fits. The screen supports pilot
findings and qualification, with no population-level or mediation claim.

## Supplemental arithmetic control

After the transformer screen missed its arithmetic threshold, freeze a separate
Z/31Z addition control with a new roster. Its 2D phase bottleneck composes angles
by addition and uses a fixed circular decoder in all arms. This gives the architecture
the relevant algebra. Only the CKA target differs. Train on 42 unordered operand
pairs covering all residues, choose rates 0.03 or 0.08 by dev area on a disjoint
100-pair set and read the remaining 354 pairs once. Use 220 full-batch updates and
the same five paired seeds. The positive-control criterion is a five-point mean dev
area and final confirm advantage over ordinary, shuffled and random at 0.03 with
at least four positive seeds in each contrast. A pass here qualifies the objective in an
algebra-matched architecture. The recurrent transformer accelerator gate is unchanged.
