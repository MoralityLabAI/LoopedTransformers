# CATLOOP-TG-01 paired held-out audit

The checklist verified 96/384 roots, direct verified 85/384, and direct with one eligible repair verified 86/384. The checklist led by 11 roots against direct and by 10 against direct plus repair. Outside `goal_budget`, it trailed the two comparators by four and five roots, respectively. This is a retrospective audit of the exposed panel at `a1509cde4e1343df4e17a0f7f39a3d1f8c9dbd13`.

## Paired solves

Each cell gives checklist-only / comparator-only solves, followed by the paired denominator. The audit replayed all 1,033 saved attempts against the pinned exact verifier. The all-roots analysis treats missing provider responses as unsuccessful attempts. A usable receipt has a saved, integrity-checked HTTP 200 response. A known token-limit failure counts as a usable failure. Direct plus repair requires a usable direct receipt and a usable repair receipt whenever the original runner called for repair.

| Family | Direct, all | Direct, both usable | Direct + repair, all | Direct + repair, both usable |
|---|---:|---:|---:|---:|
| All | 16 / 5 (384) | 14 / 4 (339) | 15 / 5 (384) | 13 / 4 (323) |
| Non-goal-budget pooled | 1 / 5 (320) | 1 / 4 (289) | 0 / 5 (320) | 0 / 4 (278) |
| `goal_budget` | 15 / 0 (64) | 13 / 0 (50) | 15 / 0 (64) | 13 / 0 (45) |
| `alias_witness` | 1 / 4 (64) | 1 / 3 (59) | 0 / 4 (64) | 0 / 3 (58) |
| `observable_quotient` | 0 / 0 (64) | 0 / 0 (57) | 0 / 0 (64) | 0 / 0 (56) |
| `rounded_invariant` | 0 / 1 (64) | 0 / 1 (55) | 0 / 1 (64) | 0 / 1 (51) |
| `depth_boundary` | 0 / 0 (64) | 0 / 0 (54) | 0 / 0 (64) | 0 / 0 (49) |
| `horizon_budget` | 0 / 0 (64) | 0 / 0 (64) | 0 / 0 (64) | 0 / 0 (64) |

The stricter final-action-only comparison selects on model output. It leaves 80 pairs versus direct and 81 versus direct plus repair, all joint solves. This stricter gate leaves zero `goal_budget` pairs. The program reports these denominators by family.

## Missing provider responses

All planned initial attempts and all 265 eligible repairs have trajectory records. The 69 read timeouts have request metadata and a transport error. Their provider response bodies and token logs are unavailable. An ineligible repair contributes no missing receipt. Direct plus repair is missing on the 34 direct timeouts and a further 18 repair timeouts.

| Family | Roots | Checklist missing | Direct missing | Repair missing / sent | Direct + repair missing |
|---|---:|---:|---:|---:|---:|
| All | 384 | 17 | 34 | 18 / 265 | 52 |
| Non-goal-budget pooled | 320 | 11 | 24 | 12 / 211 | 36 |
| `goal_budget` | 64 | 6 | 10 | 6 / 54 | 16 |
| `alias_witness` | 64 | 2 | 4 | 1 / 40 | 5 |
| `observable_quotient` | 64 | 3 | 5 | 2 / 59 | 7 |
| `rounded_invariant` | 64 | 3 | 8 | 4 / 55 | 12 |
| `depth_boundary` | 64 | 3 | 7 | 5 / 57 | 12 |
| `horizon_budget` | 64 | 0 | 0 | 0 / 0 | 0 |

## What changed on goal-budget roots

All 15 successful checklist replies ended normally and earned `exact_finite_replay`. For 13 of those roots, both the direct reply and its repair hit the 4,096-token cap with null final content. The two other direct requests timed out before any provider response was saved, so no repair was eligible. The saved verifier's generic `exact verifier rejected` label covers those capture failures and also covers the checklist's lone submitted wrong answer at budget 11. That answer disagreed with the exact optimum on `selected`, `cost` and `weighted_correct`. The observed shift on the 13 complete pairs is therefore **from no submitted action at the cap to an exact final action**. The logs supply zero submitted comparator actions for this family, so they provide no paired evidence about which mathematical error changed.

All 64 problems had width six and five candidate signals. The family has no depth variable. Optimal subset size is shown as a complexity proxy. Each usable cell shows checklist-only solves / paired roots. Every comparator verified zero roots in every stratum.

| Stratum | Checklist solves / all roots | Both usable vs direct | Both usable vs direct + repair |
|---|---:|---:|---:|
| Budget 2–4 | 8 / 18 | 7 / 15 | 7 / 14 |
| Budget 5–8 | 7 / 22 | 6 / 15 | 6 / 14 |
| Budget 9–12 | 0 / 24 | 0 / 20 | 0 / 17 |
| Optimum selects 0 signals | 4 / 5 | 4 / 4 | 4 / 4 |
| Optimum selects 1 signal | 9 / 12 | 8 / 11 | 8 / 11 |
| Optimum selects 2 signals | 1 / 17 | 1 / 15 | 1 / 12 |
| Optimum selects 3 signals | 1 / 30 | 0 / 20 | 0 / 18 |

Exact budgets 2–7 each had at least one complete-pair gain. Exact budgets 8–12 had zero. The program emits all 11 exact-budget denominators, which range from 2 to 9 before the usability filter. The sole three-signal solve paired with a direct timeout. Budget and optimum size are related, and the sparse cells support descriptive counts only.

## Reproduction

Run from the checkout with NumPy installed. The command reads only the named archive members and the committed receipt and freeze. It verifies the hashes, regenerates the expected test task manifest, replays the response parser and exact verifier, and prints the paired counts and the 15 case-level goal-budget comparisons. It uses CPU only and makes zero API or model calls.

```bash
python -m research.catloop.audit_tg01 /workspace/scratch/catloop-tg-01/catloop-tg-01-receipts.tar.gz
```

| Input | SHA-256 |
|---|---|
| Receipt archive | `674e9bfaac3b4deade73f610468a4871fcc9dcbc99d13e2cb1ee32e1fba70c5b` |
| Test trajectory JSONL | `a6d087fe16c8ee65f3db6884e19bf7828e3abbbab68cbeca3416ba56b9dc1e24` |
| Published run receipt | `6452001539f08aeb44e80931ff043b6c0a4611284129aeaccc8fa06afb6ac943` |
| Development freeze | `0c201c466ba54ce224e3f0f4be8fd45dcce3fd816fd93955744b92b405433473` |
| Test plan | `296f510b3b41878292d7468850defdd292f3fc52dc626ca0e15653f5032022c1` |
| Verifier source | `5e184bb96ee112af169cbefb04a20e1da881cd95d2be7a52dbf044cf344f2aca` |
| Test root manifest | `84b8c6d4315fbe33afefa180af33b365fb4fbb9f4672c5d73e356e922570d2a2` |

[Original run results](RESULTS.md) · [Frozen design for a fresh replication](FRESH_REPLICATION.md)
