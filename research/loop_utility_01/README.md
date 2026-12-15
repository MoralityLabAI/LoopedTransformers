# LOOP-UTILITY-01: paired frozen-recurrence utility gauntlet

Status: exact finite CPU preflight passed; neural phase unrun; confirmation blocked. See [LSA-02U](../../docs/lsa_training_free_utility_v0.md) and [finite receipt](finite_receipt.json). Run the exact finite witness with:

    node research/loop_utility_01/finite_witness.mjs

All tasks are benign knowledge MC, arithmetic or symbolic reasoning. Keep existing sealed ARG-03 cohorts untouched. The external 30/25 anecdote has no raw data or denominator available to us.

## Development

Independent unit: original question or generator root, grouping all variants, loop counts and repeated trials. Hold out source IDs and whole families. Hash prompts, labels, splits, reuse history, model revisions and all tried arms. CPU K=1 parity first: match baseline labels and logits within a declared tolerance, and replay twice.

Use a bounded RTX 3050 Qwen3-0.6B-Base engineering smoke with short sequences, batch 1, cache-disabled MC scoring. The paper's small-model evidence is weak. Prioritize Qwen3-4B-Instruct on RTX 5080 for development. Pin weights and disclose precision. Stop on memory pressure or parity failure. Native Basil-1B and another trained recurrent model follow separate competence and interface gates; compare each with its own baseline. No cloud allocation.

Arms: K=1 baseline; naive whole-window K=2; Euler whole-window K=2,3; Euler layer-mode K=2,3; anchored whole-window K=2 beta=1/2. Predeclare windows before development; check paper's 4B [15,18] window against pinned revision and scoring. Record all tried arms, including failures. Capture full LSA-02U wrapper, actual visits, versions, costs and precision. Prefill is distinct from generation; qualify cache/routing separately.

Predict signed utility from pre-incremental residual magnitude, position and baseline confidence (charge baseline coda). Compare constant-rate, confidence-only and cost-matched static policies. Mid/post-loop norm, cosine, local derivative and Fourier summaries are separately costed observations. Charge rejected proposals, coda calls and fallback. Report post-hoc selection as such. Any mechanism claim needs a separately registered matched intervention and sham on benign tasks; prediction alone is observational.

## Evidence gate

Preserve all paired cases including 00 and 11, exact predictions, root/family IDs, cost, scores or hashes, wrapper settings and failures. Report repair, regression, churn, net, conditional rates, oracle headroom, coverage, correctness-tie output changes, equal-root and case-weighted effects.

Proposed primary contrast: pre-incremental selector versus a development-selected compute-matched static policy; co-primary versus baseline, with actual total costs. Provisional meaningful floor +0.02 absolute accuracy, m=2 comparisons, alpha=.05. Final registration awaits development. Freeze cost tolerance, tie rules and full comparison family.

Obtain at least 64 independent development roots per family. Follow the EvalMath power skill and actual preflight.py --pilot pilot.json --report --strict. Preserve nonpositive/below-floor pilots. For causal claims calibrate matched shams (at least 59 independent units even for a 95/95 sample-maximum bound). Record scientific, sham and instrument floors. The FSI-01 positive-floor bound subtracts sqrt(2 log(m/alpha)/n_roots), about .120 at n=512, m=2. A measured .05 gain requires at least 8198 independent roots to clear .02 using that bound alone. Plan costs before expanding.

After development, hash and freeze registration, code, model, arms and split; seal fresh roots. Per registered contrast:

    python -m research_gym.scripts.evalmath_fsi_gate --cases outcomes.jsonl --registration registration.json --report fsi_report.json --require-confirmed

The JSONL must include case_id, root_id, candidate_correct, control_correct. Use FSI-01 manifest assertions truthfully. Preserve all outcomes and negative receipts. No equivalence or impossibility claim from a weak pilot.

Current neural gate: n_units=0, n_cases=0, comparisons run=0, dose specified by window/integrator/K, meaningful floor provisional, sham and measurement floors unmeasured, power pending, readout unopened, no empirical causal claim. Next: native parity then bounded development-only smoke. Commit results before requesting larger runs.
