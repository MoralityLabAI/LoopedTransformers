# Specialist-value pilot — draft v0.1

Status: DRAFT; not an experiment registration and not authorized to run.
User direction: INTELLECT-3 Logic as the research laboratory; ARC-AGI-2 as a later external test.
New training, checkpoint scoring and evaluation remain paused pending an explicit resource cap and a completed preregistration.

## Decision to make

Does an LLM-directed process produce tiny trained specialists that offer a measurable correctness or resource advantage over the same LLM alone and the same LLM with exact coded specialists?

The LLM is the researcher/orchestrator. Tiny models do not need to design architectures, invent training methods, or train other models. Their obligation is to learn a specified useful capability and generalize under a reproducible training recipe.

This pilot tests the value of that recipe. It is not a renamed claim of full Intellect-3 mastery, nor a test of whether we can hand-code additional benchmark cases.

## Work paused and preserved

- Verified v0.9 hybrid: ten of the fixed90 fit REFUSE ARC tasks; preserved unchanged.
- Multi-panel experiment registration and tested compiler: preserved, but no experiment execution continues under this draft.
- Unfinished file research_gym/scripts/arc_panel_fold_data_v0_1.py: left intact and untracked. It is not a frozen or validated corpus-generation step.
- No new experiments, paid API calls, official evaluation or protected-data access are authorized by this document.
- The separately launched frozen v0.3.1 queue is not modified by drafting this pilot. Its running job must be handled separately if the user wants it stopped.

## Candidate task families

Selected from existing public task specifications and registration metadata, not from inspecting held-out examples or choosing on held-out scores:

1. boolean_expressions: nested expression evaluation; useful as a calibration of structured input and recursion.
2. web_of_lies: graph-based truth/parity reasoning; tests propagation across longer dependency chains and unfamiliar graph structures.
3. mathador: arithmetic expression construction under number/operator constraints; tests search rather than only deterministic local execution.

Candidate sources include configs/intellect3_logic_solver_tranche_v0_1.json and configs/intellect3_logic_solver_tranche_v0_2.json. The pinned official manifest lists443,457 and361 rows respectively. These counts are inventory facts, not usable training allocations or new performance evidence.

These families are PROVISIONAL pending source-level audit. Their presence in an earlier successful solver tranche does not certify a new training/evaluation protocol. If any fails the audit, stop and propose a replacement before registration; do not silently substitute an easier family after results.

## Mandatory preflight before registration

- Verify recovered generator/verifier source hashes against the existing registrations.
- Establish the public-question semantics, parser contract and answer format independently of hidden answers.
- Check malformed, ambiguous, inconsistent and boundary cases. Preserve discrepancies and resolve them before dataset freeze.
- Determine which source-supported difficulty and structural parameters can vary. Do not claim extrapolation outside the generator's semantics without labeling a separate constructed diagnostic.
- Use only permitted development/training material. Do not reopen historical held-out answers or the sealed ARC evaluation.
- Freeze generator provenance, structural split rules, instance counts, exact references, answer-isolated evaluator, architecture, seeds, prompts, tool APIs, resource meters and all stop/go thresholds.
- Audit overlap with prior development exposure. Existing corpus success is not fresh evidence; public LLM pretraining exposure cannot be ruled out solely by project bookkeeping.

No expensive data build or training begins merely because a source audit succeeds. The resource cap must also be approved.

## Three matched system arms

A. LLM-only: the frozen orchestration model answers using the allowed public problem information, without a specialist backend.

B. LLM plus learned specialists: the same orchestration model can call the trained specialist service.

C. LLM plus exact coded specialists: the same orchestration model can call a service with the same external input/output contract, implemented with exact algorithms.

Freeze the LLM version, prompts, tool schema, context available to each arm, retry limits and per-case token ceilings. The only intended system-level difference is the specialist backend. Count implementation/curriculum-generation and training costs separately from inference costs, and also report total cost.

The training-design LLM may use development examples, public specifications and training labels. It must not see test answers or use test outcomes to revise the curriculum, architecture, parser, program library or selection policy.

The learned arm must actually use newly trained specialist behavior. Reusing a perfect truth table inside a newly hand-written answer program does not establish specialist acquisition. Exact parsing, safety checks and answer verification may be supplied, but their role and computational cost must be explicit.

For Mathador, if a learned proposal/ranking model is selected, the coded arm must receive the same search/action interface and comparable search limits. Report exact search versus learned search guidance, rather than attributing the whole exact executor's capability to the neural component.

## Data and generalization

Design a fixed structural split, not only a random row split:

- development/training instances and an internal validation set;
- unseen in-range structural instances;
- a separate longer/deeper/larger-size stratum supported by the audited semantics;
- unfamiliar within-family structural combinations, with exact definitions fixed before generation.

Retain failures, refusals, timeouts and invalid answers in denominators. Report each family and stratum separately. Do not choose “representative successes” after the run.

Fresh generated instances, when used, are an explicitly labeled development/generalization study grounded in audited task semantics. They are not the official Intellect-3 held-out score. Any later official evaluation needs its own frozen protocol and authorization. ARC-AGI-2 remains a later external test, not an additional tuning set for this pilot.

## Proposed resource envelope — NOT APPROVED

- One pilot, not an open-ended optimization loop.
- CPU-only specialist training; reuse the existing training framework.
- A small parameter cap and a per-run RAM cap, numerically fixed before launch.
- Two preregistered seeds per specialist: six training runs total, if the approved cap can support them.
- No architecture sweep, seed selection, model shopping or automatic follow-up experiments.
- Separate hard caps for LLM tokens/spend, CPU training time, total elapsed work and evaluation inference.
- No paid API usage until explicitly included in the approved allocation.
- If the allocation cannot support the designed experiment, return for a scope/budget decision instead of quietly reducing controls, seeds or evaluation strata.

Unresolved approval fields:

- LLM model/provider and hard usage or spending cap: UNSET.
- CPU training time and RAM allowance: UNSET.
- Total work/evaluation allowance: UNSET.
- Exact sample counts and quantitative success margins: UNSET pending audit and allocation.

These unset fields block launch. They must not be interpreted as unlimited permission.

## Measurements and go/no-go rule

Record end-task correctness, refusals, wrong non-refusals, unparseable outputs, task-level latency, LLM usage, training resources and inference resources. Account for setup costs and show the number of uses required to amortize specialist training, if any.

GO requires a preregistered practical advantage on unseen cases, reproduced across the planned seeds, with no unacceptable safety/correctness regression. Quantitative margins and uncertainty estimates must be chosen before the final test is scored.

Separate conclusions:

- Improvement over LLM-only supports the usefulness of specialist assistance.
- Matching or improving on exact coded specialists at a meaningful resource tradeoff supports the case for TRAINING specialists.
- Success only on familiar structures is not generalization.
- Exact code clearly dominating learned specialists is a valid no-go result for these families, not a reason to add more bespoke tasks until the aggregate looks favorable.

STOP if the budget cap is reached, the source/data audit fails, contamination is discovered, or the learned arm fails the frozen benefit criterion. An inconclusive result does not automatically authorize another week of runs.

This pilot does not isolate a looped-versus-unlooped architectural effect unless an additional matched architecture control is separately budgeted and preregistered. Do not claim recurrence superiority from the three system arms alone.

## Deliverable

One compact evidence report with all three arms, all task strata, resource accounting, preserved failures, checkpoint/source hashes and a go/no-go conclusion. Each completed implementation or experiment step receives its own atomic commit.

No pilot execution has occurred. The broader goal remains unproved; new execution awaits the user's budget decision.
