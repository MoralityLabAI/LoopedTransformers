# INKY-METTA: adapter-training Inky on MeTTa (2026-11-29)

Model: `thinkingmachines/Inkling-2-Mini:peft:65536:free` (native Tinker, WSL venv, 4 GiB cgroup). Paid spend 0.
Tasks and verifier: [metta-storyworld `research/inky-metta-01`](https://github.com/MoralityLabAI/metta-storyworld/tree/research/inky-metta-01/metta-storyworld/research/inky_metta_gym).
Every reference comes from Hyperon 0.2.10 on Windows. Model-written MeTTa runs only in a sandbox process (blocklist
for Python-bridge and module forms, 512 MiB Job Object, timeout), which the WSL trainer calls through interop.
All decoding is greedy at render-time effort 0.2 with a 4,096-token cap.

## v1: saturated, retired

48 held-out tasks (eval, query, define). **Vanilla Inky: 46/48** (eval 16/16, query 16/16, define 14/16; 27,390
completion tokens; `receipts/heldout_base.jsonl`). Both misses were clamp tasks whose shown examples did not identify
the bounds, so they were ambiguous rather than wrong. With at most 2 tasks of headroom, training was stopped during
its first generation (`receipts/train/`, partial) and v1 is not used for the comparison.

## v2 gym

* **sw_sim:** the prompt contains this repository's full world, rule and engine MeTTa (about 12k characters).
  Predict the owns / at / norm-violation / trust-delta facts after random `step-world` actions; the reference is
  the real engine.
* **eval2:** Cons/Nil list recursion, multi-equation nondeterminism, three-way conjunctive match, nested let/if.
* **define2:** list functions (sum-list, count-above, last) and clamp with boundary examples that fix both bounds.
* **repair:** fix one seeded bug so that shown and hidden calls match.

Splits: 48 held-out, 24 dev, 96 train, semantic-id disjoint. The held-out set was generated first, and each
comparison was registered before its held-out sampling (`receipts/registration_v2.json`,
`receipts/registration_v2_sft.json`).

## Results on the 48 held-out v2 tasks

| Checkpoint | Correct | sw_sim | define2 | eval2 | repair | Completion tokens | Paired vs vanilla (wins / losses) | One-sided exact p |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| Vanilla | 32/48 | 6/12 | 2/12 | 12/12 | 12/12 | 80,063 | — | — |
| Cost-sensitive GSPO head (gen 0 of 4) | 33/48 | 7/12 | 2/12 | 12/12 | 12/12 | 69,829 | 2 / 1 | 0.50 |
| Verified-SFT head (gen 1 of 4) | **34/48** | **8/12** | 2/12 | 12/12 | 12/12 | 74,526 | **2 / 0** | 0.25 (0.50 Bonferroni, 2 arms) |

Training receipts:
* **GSPO** (`receipts/v2/train/`, 152 requests): 8 train problems × 4 unseeded on-policy samples per generation,
  reward = verified − 0.5 × tokens/4096 − penalties, one GSPO step at 5e-5, LoRA rank 8. Generation 0 was
  accepted on dev (+1). Generations 1-3 were rejected (no gain; completion, repetition and family-regression
  checks).
* **Verified SFT** (`receipts/v2_sft/train/`, 120 requests): cross-entropy on 32 Hyperon-verified train reference
  answers per generation, one step at 1e-4. Generation 0 was rejected (−1, completion); generation 1 accepted
  (+1); generations 2-3 rejected (no gain, repetition).

Both ledgers replay with 0 mismatches.

## What this shows

* **Both trained adapters improved only on sw_sim** (simulating the storyworld engine): +1 for GSPO, +2 for SFT.
  Neither improvement is statistically resolved on 48 held-out tasks; the SFT head's 2 wins with no losses gives
  p = 0.25 one-sided. GSPO also cut completion tokens by 12.8%.
* **Inky's real MeTTa gap did not move: define2 stayed at 2/12 for all three checkpoints.** The vanilla failures
  show the cause. Inky does not use equation-head pattern matching on `(Cons $h $t)`. It tries Lisp-style
  `car`/`cdr`, or `(match &self ...)` on a list, and often spends its whole 4,096-token budget deliberating. The
  GSPO groups almost never contain a correct define2 sample, so there is little to reinforce. One SFT step every
  generation on 32 mixed demonstrations, about 8 of them define2, did not teach the idiom either.
* eval2 and repair are at ceiling for every checkpoint, so they carry no signal.

## v3 targeted SFT on MeTTa function writing

The [registered round](receipts/registration_v3_define.json) used 160 Hyperon-verified function-writing
demonstrations. Each optimizer step used 24 targeted demonstrations with a fixed head-pattern-matching
explanation and 8 rehearsal demonstrations from the other MeTTa families. The four generations used four
optimizer steps each. The original evaluation prompt, decoding settings and held-out tasks stayed fixed.
Generation 3 was the only accepted checkpoint. Its training ledger replay reported zero mismatches.
[Training and held-out receipts](receipts/v3_define/)

| Checkpoint | Overall | define2 (primary) | sw_sim | eval2 | repair | Completion tokens |
|---|---:|---:|---:|---:|---:|---:|
| Vanilla | 32/48 | 2/12 | 6/12 | 12/12 | 12/12 | 80,063 |
| Targeted SFT (gen 3) | 32/48 | 3/12 | 6/12 | 11/12 | 12/12 | 93,613 |

On define2, the checkpoint solved two items that vanilla missed and missed one that vanilla solved.
The preregistered one-sided exact McNemar test gives p = 0.50 (Bonferroni-adjusted p = 1.00 over
three arms). Across all 48 tasks, three wins and three losses canceled out. Completion tokens rose
16.9%. This round provides no statistically resolved gain in function writing.

## Finding in metta-storyworld

`rules/social.metta` defines `(steal $thief $victim $object)`, but the README and the starter episode call
`(steal Bob Bread Alice)`. Under Hyperon the starter episode therefore records `(owns Bob Alice)` and
`(trust-delta Bread Bob -0.35 victim-only)`. The v2 sw_sim tasks use the rule order. The repository's own
episode script was not changed.

## Not done

* A primer that teaches head pattern matching. A prompt change requires a new matched vanilla run.
* Effort settings other than 0.2, and any sealed confirmation set beyond these 48 held-out tasks.
