# Frozen design for a fresh TG-01 replication

This protocol is frozen after the exposed 384-root audit and before any fresh
root generation or model calls. Execution is deferred to a separately
authorized run.

- **Cohort.** Draw 128 independent width-six roots per family, 768 total, from
  the same six task distributions in a new generator namespace. A custodian
  supplies a new private seed after the protocol commit and seals the
  root-manifest and seed-commitment digests before capture. Reject problem-content
  duplicates against the published train, development and test panels and
  within the new panel. Reuse the pinned verifier's exact scoring algorithms
  behind a registered fresh-task custody adapter. Hash that adapter and check
  solver/verifier agreement on fresh-format fixtures from a separate
  development namespace before sealing the evaluation manifest. Existing
  protected cohorts and the competition entry stay under their current custody.
- **Policies.** Use the frozen direct and mechanism-checklist prompts and
  logged sampling settings from `a1509cde`, including the 4,096-token cap.
  Recover the direct-plus-repair policy from the paired direct attempt followed
  by one eligible verifier-guided repair. Randomize which initial arm is
  submitted first within each root and balance order across batches. Match
  concurrency, timeout and scheduling windows. Keep requests, provider status,
  final-action availability, finish reasons and exact verifier receipts.
- **Primary endpoint.** Measure the paired checklist-minus-direct exact solve
  rate on all 128 fresh `goal_budget` roots, treating missing provider
  responses as failures. Report paired discordance counts, the two-sided
  exact McNemar test, and a conservative 95% paired risk-difference interval.
  For the interval, form two-sided 97.5% Clopper–Pearson bounds for each
  discordant proportion using 128 roots as the denominator. Subtract the
  loss upper bound from the gain lower bound and the loss lower bound from
  the gain upper bound. A replicated positive result requires a lower bound
  above zero and an observed gain of at least five percentage points.
- **Secondary endpoints.** Report the same comparison versus direct plus
  repair, both comparisons on the 640 other roots pooled, and the individual
  families. Repeat on pairs with usable receipts and show missingness by arm.
  In `goal_budget` report capped output with no final action, malformed final
  action, parsed verifier rejection and exact solve as separate outcomes.
  Report exact budgets and the fixed bands 2–4, 5–8 and 9–12, plus exact optimum
  subset size. The conditional-final-action and stratum analyses are descriptive.

Record the execution manifest before sampling and score once after the entire
panel closes. The exposed 384 roots enter the duplicate-exclusion manifest.
[Original development freeze](freeze.json) · [Archived paired audit](PAIRED_AUDIT.md)
