# WORKSPACE-01B: counterfactual subspace transport (development only)

A's first CPU run is preserved in RESULT_A.md. The 100% probe did not
meet the causal effect floor, and accuracy was saturated. B fixes a
specific donor counterfactual rather than pushing an already correct
answer farther into its decision region.

## Registered design

Use native eight-node LoopedChase with the SPC-04 training recipe, two
fresh initialization seeds, 1200 steps each. A fresh 128-graph observer
calibration partition and 64-graph development partition exclude all A
observer/eval permutations. For each graph choose two distinct starts
and one common edge ordering before training. A permutation is a
bijection, so the receiver and donor oracle labels differ at each hop.
Training samples uniformly from the exact complement of A and B
reserved permutations; the receipt records the actual training graph
identities and disjointness. This is exact identity exclusion, not
structural graph-family OOD. B development graphs are shared across
checkpoints; do not count 128 independent graphs or two independent
population estimates.

Fit centered class-contrast ridge bases U1 and U2 (rank seven) on both
starts in the calibration partition, using first and second hop labels.
For a receiver state h1, donor state d1 and receiver-fixed prompt map F,
define the transported direction J_F(h1) P_U1(d1-h1). Compare its
subspace geometry with U2 using squared principal-angle cosines averaged
over rank. Report same-coordinate overlap and transported Gaussian
rank-seven control overlap. Geometry is observational.

At loop 2, intervene using the transported direction with global norm
0.5 times the natural full donor displacement at loop 2. All later
computation retains the receiver's original input injection. The two
primary descriptive contrasts are donor-minus-receiver final logit
margin against tokenwise equal-norm shuffled-label transported control
and tokenwise equal-norm Gaussian control. For all arms also record
donor and receiver top-1 hits, signed doses, logits, and clean donor
competence. Direct loop-2 projection, nonlinear transport of the loop-1
projected donor displacement, raw donor difference (all global-dose
matched), and full donor transplant (natural dose, engineering headroom
reference) are secondary comparisons. Full donor transplantation can
still fail because the receiver prompt is reinjected. Do not select
roots by clean competence or transplant success.

Derivatives are checked by central differences in the complete native
state; native forward equality is checked on both prompts. No model
modifications beyond the specified state interventions. All arms and
roots retained; report per checkpoint. The 0.20 margin minimum and
maximum absolute positive sham change yield a provisional development
floor, as in A. This is a descriptive heuristic, not a valid calibrated
population tolerance bound. Rank collapse or failed numerical checks
terminate the run, with no favorable-case selection. No p-values.
No claim of sufficient or necessary semantic mediation, population
generalization or frontier safety. Oracle labels and donor trajectories
make this an intervention assay rather than a deployable monitor.

Before confirmation require resolved headroom and effect floor,
development-only power preflight following EvalMath AGENTS.md, fresh
root families, frozen checkpoint and arm roster, and FSI-01 when
scoring paired correctness. Confirmation data are not generated here.

## Reproduce

    python -m mechinterp.workspace01.transport --smoke --out /tmp/ws01b/smoke.json
    python -m mechinterp.workspace01.transport --out /tmp/ws01b/development.json

CPU, no network inference, no API keys. Smoke is untrained and uses
subsets of the B development registry; it is an engineering test.
The B workflow is separate from the A workflow to preserve A's first
run and avoid rerunning A.
