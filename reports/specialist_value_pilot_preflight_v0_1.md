# Specialist-value pilot: preflight decision

Date: 2026-09-09
Decision: STOP the unchanged protocol before training; repair and preregister the task contracts first.
This is not a no-go result for learned specialists: no specialist was trained or evaluated.

## Budget and execution

The user authorized a four-hour CPU-training ceiling and requested efficient use of the remaining weekly allowance. Recorded in configs/specialist_value_pilot_preflight_v0_1.json, commit bfe8c32. The ceiling is not a target.

- New training CPU time: zero.
- New LLM calls and paid API spend: zero.
- Dataset rows, official held-out answers and existing model checkpoints inspected: zero.
- Successful recorded source audit: 0.046 wall seconds and 0.0625 CPU seconds, excluding interpreter startup, tool latency and assistant work.
- One prior identical audit reached receipt writing but encountered sandbox permission denial. Its timing was not recorded; the audit was rerun unchanged with scoped write permission.
- Assistant work consumes weekly allowance; the audit timing is not an estimate of that consumption.

The implementation was committed before execution (421fb2b). All six source hashes match their historical registrations. Nineteen fixed source-contract checks reproduced their expected observations, including four discrepancy checks. This does NOT mean the semantic launch gate passed.

## Findings and their limits

### Boolean expressions

The inspected code supports arithmetic truthiness, Python short-circuit semantics, nested Boolean expressions and a fixed bilingual fact vocabulary. The verifier compares the set of letters in the final balanced boxed answer, ignoring order, case and duplicates.

Seven constructed checks confirmed these limited behaviors, including division-by-zero returning an undefined result when not short-circuited. No discrepancy was demonstrated in those checks. This is not exhaustive certification: generator retries are not globally bounded, generated lengths are not strictly capped, and factual leaves are hardcoded benchmark labels rather than independently adjudicated world knowledge.

Before generating a pilot corpus, explicitly freeze depth/length bounds, fact-vocabulary treatment, option count, grammar, and invalid-instance handling.

### Web of Lies

All four simple-statement truth assignments obey the expected truth conditions.

The OPTIONAL AtLeastOneStatement branch fails two of eight speaker/target truth assignments: when a liar addresses one truthful and one lying target, it renders "at least one ... tells the lies." That proposition is true, so it contradicts the speaker's assigned liar status. The source complements "at least one truthful target" as though it meant "at least one lying target"; those are not complements.

This finding concerns the quantified branch, not a demonstrated failure in the earlier simple-only tranche or official dataset rows. The earlier registration records only simple statements in its training inventory.

Proposed disposition, NOT applied: restrict the pilot to simple parity statements, explicitly excluding the quantified branch before corpus generation. Independently verify anchored-component consistency and uniqueness of queried values from the rendered question. Longer graph structures are not automatically evidence about quantified logic.

### Mathador

The pinned verifier accepts 8/(3-8/3) for [3,3,8,8] with target 24. The generator's left-fold enumeration finds zero solutions for that number multiset. Consequently its sampled solvable pool does not cover all parenthesized solutions accepted by the verifier. This is a generator-coverage limitation, not proof that its emitted puzzles have incorrect answers.

The verifier checks operator CHARACTERS rather than parsed operators:

- With numbers [2,3], allowed operator "*", and target 8, it accepts 2**3.
- With numbers [5,2], allowed operator "/", and target 2, it accepts 5//2.

Those use exponentiation and floor division, not the intended binary multiplication and division operations. These are hand-constructed contract counterexamples, not inspected official cases or performance measurements. Missing-number, undeclared ordinary operator and division-zero checks behaved as expected.

Proposed disposition, NOT applied: define an explicit safe expression AST grammar with exact rational semantics and exact number-multiset use; generate or certify solutions with complete parenthesized search under a fixed bound. Record disagreements with the pinned verifier rather than exploiting its character filter. Such a corpus must be labeled a constructed diagnostic, not the official benchmark distribution.

## Matched LLM arm availability

Repository search found existing API-based LLM runners and API credential variable names. Credential values were neither printed nor sent anywhere. Their presence does not authorize spending.

No running llama/ollama process, matching executable on PATH, or GGUF/server binary in the checked C:/projects/llama, C:/projects/_tools and project virtual-environment locations was found. This is a bounded check, not a claim that no local model exists anywhere on the machine.

The three matched arms still require a permitted, frozen LLM endpoint and inference allocation. A separate small paid API cap was requested from the user; none has yet been supplied. Do not substitute the current research conversation for independent answer-isolated LLM trials or silently delete the LLM-only arm.

## Next decision

Resume only after choosing a permitted LLM endpoint/allocation and resolving the proposed task restrictions. Then freeze all remaining architecture, seed, split, sample, prompt/tool and numerical go/no-go settings before generation or training. Preserve the four-hour training ceiling and do not launch sweeps.

The original draft and pinned upstream sources remain unchanged. The unfinished untracked ARC panel generator and separate frozen queue were not modified.
