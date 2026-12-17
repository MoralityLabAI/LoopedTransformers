# LCD-15: Persistent LDT Certificate Memory and Incremental Repair

- **Repository / PR / Branch:** `MoralityLabAI/LoopedTransformers` · PR #439 · `research/lcd-01-signed-spectral-loopcd`
- **Base commit:** `d7b6ecde2f7f499d53086d231eeaf5e79843c880` (LCD-12, LCD-13, LCD-14 preserved untouched as frozen evidence)
- **Model & frozen adapter (zero new adapter training):** `thinkingmachines/Inkling-2-Mini:peft:65536:free` via Tinker Native SDK (`tinker==0.41.0`, `effort="low"`, `temperature=0`, `budget_cap=640`) with frozen LCD-14 sampler `tinker://7d28f130-71c8-5044-b9ca-25134fc1ceea:train:0/sampler_weights/lcd14-cert-r8-s28-sampler`
- **Paid spend:** `$0.00` (free-tier inference only; `1,436` total live requests across dev + confirmation)
- **Harness & receipts:** `experiments/lcd_campaign/lcd15.py`, `experiments/lcd_campaign/lcd15_20261202/`

---

## 1. Executive Summary

1. **Confirmed world-clustered improvement on 54 fresh independent worlds (`270` tasks, `G = 54` clusters, 100% unseen Lean 4.34.1 proposition structures `8..25`):**
   - **`dep_dag_memory_repair` (`C = 16`) vs `cold_lcd14`:** **`234/270` (`86.7%`)** vs **`200/270` (`74.1%`)** → **`+12.59 pp`** (95% world-clustered bootstrap CI `[+7.41, +18.52] pp`), EvalMath FSI-01 cluster sign-flip `p_unadjusted = 5.00e-5`, **`p_bonferroni = 1.00e-4` (`K = 2`)**, **`verdict = "confirmed"`**.
   - **`dep_dag_memory_repair` (`C = 16`) vs `transcript_memory` (`C = 16`):** **`234/270` (`86.7%`)** vs **`143/270` (`53.0%`)** → **`+33.70 pp`** (95% CI `[+24.81, +42.96] pp`), **`p_bonferroni = 1.00e-4`**, **`verdict = "confirmed"`**.
   - **Compute & reuse (`confirm54`):** **`136/270` (`50.4%`)** independently verified certificate reuses (`136/236` transport checks verified, `49` invalidation events / `58` invalidated descendant nodes, `152` LRU evictions), **`0` accepted invalid/stale certificates**, **`-26.6%` completion tokens** (`38,593` vs `52,551`; world-clustered 95% CI `[+8.2%, +41.3%]`), **`-5.4%` total tokens** (`125,565` vs `132,701`), **`-18.9%` LLM requests** (`219` vs `270`), **`-19.9%` API wall time** (`1,232.1 s` vs `1,539.1 s`), and **`37.52 ms`** total local CPU time (`0.14 ms/task`).
2. **Ordinary rolling transcript memory and mismatched retrieval actively degrade performance:**
   - Across both `dev24` (`C ∈ {4, 8, 16}`) and `confirm54`, `transcript_memory` drops accuracy by **`-21.1 pp` to `-22.5 pp`** vs cold inference while inflating total tokens by **`+60.6%` to `+60.9%`** and inserting `40–120` unverified wrong answers into rolling context.
   - The matched-overhead `shuffled_retrieval` sham control drops dev accuracy by **`-7.5 pp` to `-10.8 pp`** (`79–83/120` vs `92/120` cold) with `0` verified transports, proving gains come from verified dependency-aware certificate transport rather than extra retrieval tokens or prompt structure.
3. **Explicit `ACQUIRE` is essential under partial observation (dev Step-2 ablation):**
   - Without `ACQUIRE`, cold LCD-14 solves only **`9/24` (`37.5%`)** with `14` wrong completed answers and `4,996` completion tokens.
   - With `ACQUIRE` (`398` billed acquisition tokens) + `dep_dag_memory_repair` (`C = 16`), accuracy jumps to **`23/24` (`95.8%`)** with `23` verified reuses after acquisition, `0` accepted invalid, and only `441` completion tokens.
4. **Honest negative findings preserved:**
   - **Incremental symbolic ceiling (`270/270`, `100%`, `28.1 ms` CPU, `886` total acq tokens, `0` LLM calls)** remains orders of magnitude cheaper and more accurate whenever exact domain solvers exist.
   - **Storyworld repair token overhead:** `dep_dag_memory_repair` raises Storyworld confirmation accuracy from `44/90` (`48.9%`) to `59/90` (`65.6%`, `+16.7 pp`), but `77` repair calls (`11,584` repair completion tokens) increase Storyworld total tokens (`82,050` vs `43,254` cold), causing the overall world-clustered 95% CI on total-token reduction (`[-21.4%, +29.3%]`) to straddle zero even while Boolean (`-49.7%`) and Lean (`-53.7%`) cut total tokens in half.
   - **Small CPU routing controller (`dev24_cpu_controller_loo.json`):** Leave-one-world-out L2 logistic regression over the `16` dev repair candidates failed to beat deterministic DAG+repair—every non-trivial abstention threshold (`≥0.45`) sacrificed `5–8` direct verified recoveries (including `2–3` Step-0 recoveries that unlock downstream DAG amortization). Deterministic DAG+repair was retained.

---

## 2. Persistent Certificate Gym & Isolation Audit (Section A)

Each investigation world executes a 5-step sequential workflow interleaved in waves of `6` concurrent worlds (`_interleaved_stream(..., group_size=6)`) so bounded capacities `C ∈ {4, 8, 16}` induce genuine multi-world LRU eviction pressure:

| Step | Step Kind | Role in Dependency DAG |
|---:|---|---|
| 0 | `base_problem` (`branch_A`) | Establishes root verified certificate (`reachable_path` / `unreachability_bound` / `repair_witness` / `tactic_proof`) |
| 1 | `monotone_transport` / `subproblem_transport` / `structure_transport` (`branch_A`) | Surface prompt changes (monotone horizon shift, additive check gate `Z6`, new Lean salt + reshuffled choices); exact-key misses, DAG transports & independently re-verifies; attaches `mutable_constraint="v0"` derived child |
| 2 | `partial_obs_acquire` (`branch_A`) | Masks one observable premise (`heat=?`, hidden Boolean base bit, or unqueried Lean library candidate); requires billed `ACQUIRE` before independent verification / solve |
| 3 | `assumption_change_invalidate` (`branch_B`) | Mutates `mutable_constraint: "v0" -> "v1"` and switches branch assumptions; invalidates affected descendants transitively while preserving unaffected Step-0 `branch_A` root certificates |
| 4 | `unaffected_reuse` (`branch_A`) | Returns to unaffected `branch_A` under a fresh variant; succeeds via preserved Step-0 certificate iff not evicted |

- **Separate Storyworld transport rules (`verify_transported_certificate`):** `reachable_path` transports only when `start` matches, `len(plan) <= target_horizon`, and `CoupledStoryworldEnv` independently verifies the plan; `unreachability_bound` transports only when `start` matches, `target_horizon <= certified_horizon` (horizon widening strictly blocked), and exact verification confirms `NONE`.
- **Leakage & structure isolation (`suite_manifest.json`):** Zero collisions against all `1,340` prior LCD-12/13/14 tasks (`leakage_ok: true`). Lean 4.34.1 (`lean434_cert.json`: `26/26` golds, `130/130` distractors kernel-certified) is strictly partitioned by proposition structure: `dev24` uses structures `0..7` exclusively (`8` structures) and `confirm54` uses structures `8..25` exclusively (`18` structures, `overlap = {}`).

---

## 3. Development Qualification: 7 Matched Arms × Capacities `C ∈ {4, 8, 16}` (Sections B & C)

`24` fresh independent dev worlds (`8` per domain, `120` tasks total, `budget_cap = 640`, all prompts + completions + acquisitions billed):

| Cap `C` | Arm | Exact | Acc | Reused | Stale Acc. | Raw WC | LLM Reqs | Repairs | Prompt Tok | Comp Tok | Total Tok | Exact/1k Tot | Invs |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | `cold_lcd14` | 92/120 | 76.7% | 0 (0.0%) | 0 | 26 | 120 | 0 | 36,112 | 21,378 | 57,490 | 1.60 | 0 |
| 4 | `transcript_memory` | 77/120 | 64.2% | 0 (0.0%) | 40 | 40 | 120 | 0 | 48,130 | 19,139 | 67,269 | 1.14 | 0 |
| 4 | `exact_key_cache` | 92/120 | 76.7% | 0 (0.0%) | 0 | 26 | 120 | 0 | 36,112 | 21,378 | 57,490 | 1.60 | 0 |
| 4 | `dep_dag_memory` | 95/120 | 79.2% | 20 (16.7%) | 0 | 23 | 100 | 0 | 30,836 | 17,064 | 47,900 | 1.98 | 16 |
| 4 | `dep_dag_memory_repair` | 106/120 | 88.3% | 20 (16.7%) | 0 | 22 | 140 | 40 | 51,761 | 23,707 | 75,468 | 1.40 | 16 |
| 4 | `shuffled_retrieval` | 83/120 | 69.2% | 0 (0.0%) | 0 | 34 | 120 | 0 | 45,284 | 17,745 | 63,029 | 1.32 | 16 |
| 4 | `incremental_symbolic` | 120/120 | 100.0% | 20 (16.7%) | 0 | 0 | 0 | 0 | 398 | 0 | 398 | 301.51 | 16 |
| 8 | `transcript_memory` | 65/120 | 54.2% | 0 (0.0%) | 52 | 52 | 120 | 0 | 58,528 | 16,189 | 74,717 | 0.87 | 0 |
| 8 | `exact_key_cache` | 92/120 | 76.7% | 0 (0.0%) | 0 | 26 | 120 | 0 | 36,112 | 21,378 | 57,490 | 1.60 | 0 |
| 8 | `dep_dag_memory` | 95/120 | 79.2% | 44 (36.7%) | 0 | 23 | 76 | 0 | 23,326 | 13,210 | 36,536 | 2.60 | 23 |
| 8 | `dep_dag_memory_repair` | 107/120 | 89.2% | 41 (34.2%) | 0 | 21 | 116 | 37 | 43,825 | 19,464 | 63,289 | 1.69 | 25 |
| 8 | `shuffled_retrieval` | 82/120 | 68.3% | 0 (0.0%) | 0 | 34 | 120 | 0 | 45,094 | 19,628 | 64,722 | 1.27 | 29 |
| 8 | `incremental_symbolic` | 120/120 | 100.0% | 36 (30.0%) | 0 | 0 | 0 | 0 | 398 | 0 | 398 | 301.51 | 28 |
| 16 | `transcript_memory` | 66/120 | 55.0% | 0 (0.0%) | 52 | 52 | 120 | 0 | 78,106 | 14,227 | 92,333 | 0.71 | 0 |
| 16 | `exact_key_cache` | 92/120 | 76.7% | 0 (0.0%) | 0 | 26 | 120 | 0 | 36,112 | 21,378 | 57,490 | 1.60 | 0 |
| 16 | `dep_dag_memory` | 96/120 | 80.0% | 56 (46.7%) | 0 | 22 | 64 | 0 | 19,898 | 11,841 | 31,739 | **3.02** | 25 |
| 16 | **`dep_dag_memory_repair`** | **110/120** | **91.7%** | **65 (54.2%)** | **0** | **16** | **83** | **28** | **31,682** | **15,256** | **46,938** | **2.34** | **27** |
| 16 | `shuffled_retrieval` | 79/120 | 65.8% | 0 (0.0%) | 0 | 38 | 120 | 0 | 45,062 | 18,322 | 63,384 | 1.25 | 24 |
| 16 | `incremental_symbolic` | 120/120 | 100.0% | 72 (60.0%) | 0 | 0 | 0 | 0 | 398 | 0 | 398 | 301.51 | 28 |

*Notes:* `Stale Acc.` counts unverified/stale memory acceptances (`0` across all verifier-gated arms; for `transcript_memory`, raw wrong completed answers inserted directly into rolling context without verification). `Raw WC` reports raw first-attempt wrong completed proposals separately. Every arm paid identical `24` acquisition calls (`398` acquisition tokens) on Step 2.

### Step-2 Partial-Observation Acquisition Ablation (`dev24`)

| Condition (`n = 24` Step-2 tasks) | Exact | Reused | Wrong Completed | Acq Tokens | Comp Tokens |
|---|---:|---:|---:|---:|---:|
| Cold LCD-14 **without `ACQUIRE`** (masked prompt) | 9/24 (37.5%) | 0 | 14 | 0 | 4,996 |
| `dep_dag_memory_repair` (`C=16`) **with `ACQUIRE`** | **23/24 (95.8%)** | **23** | **0 accepted** | 398 | **441** |

### Repair-Memory Amortization Synergy & LOWO CPU Controller Check

At `C = 16`, repairing Step-0 failures once in `dep_dag_memory_repair` unlocks downstream reuse on Steps 1, 2, and 4—lifting reuse from `56/120` (`dep_dag_memory`) to `65/120` (`+9` reuses) and accuracy from `96/120` (`80.0%`) to `110/120` (`91.7%`) while staying `-18.4%` below cold total tokens (`46,938` vs `57,490`). Testing a leave-one-world-out L2 logistic controller on the `16` dev repair candidates (`dev24_cpu_controller_loo.json`) showed base repair recovery `8/16` (`50.0%`), with every abstention threshold `≥ 0.45` losing `5–8` verified recoveries (including `2–3` Step-0 recoveries). We therefore froze the deterministic `dep_dag_memory_repair` (`C = 16`) policy prior to confirmation.

---

## 4. Clustered Confirmation Qualification (`confirm54`, Section D)

Pre-committed before data collection (`confirm54_preflight.json`, `fsi_confirm54_vs_cold_registration.json`, `fsi_confirm54_vs_transcript_registration.json`): `G = 54` fresh independent investigation worlds (`18` per domain = `270` tasks; `18` strictly unseen Lean 4.34.1 proposition structures `8..25`; `K = 2` planned comparisons; familywise `alpha = 0.025`).

### Overall `confirm54` Results (`C = 16`, `budget_cap = 640`)

| Arm | Exact | Acc | Reused | Stale Acc. | Raw WC | LLM Reqs | Repairs | Prompt Tok | Comp Tok | Total Tok | Exact/1k Comp | Exact/1k Tot | CPU ms | API Wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cold_lcd14` | 200/270 | 74.1% | 0 (0.0%) | 0 | 65 | 270 | 0 | 80,150 | 52,551 | 132,701 | 3.81 | 1.51 | 13.67 | 1,539.1 |
| `transcript_memory` | 143/270 | 53.0% | 0 (0.0%) | 120 | 120 | 270 | 0 | 180,470 | 33,021 | 213,491 | 4.33 | 0.67 | 24.36 | 1,260.5 |
| **`dep_dag_memory_repair`** | **234/270** | **86.7%** | **136 (50.4%)** | **0** | **45** | **219** | **85** | **86,972** | **38,593** | **125,565** | **6.06** | **1.86** | **37.52** | **1,232.1** |
| `incremental_symbolic` | 270/270 | 100.0% | 162 (60.0%) | 0 | 0 | 0 | 0 | 886 | 0 | 886 | — | 304.74 | 28.09 | 0.0 |

### EvalMath FSI-01 World-Clustered Inference (`G = 54` independent worlds)

| Planned Comparison (`K = 2`) | Cluster Macro Effect | 95% Cluster Bootstrap CI | `p_unadjusted` | `p_bonferroni` | Hoeffding Bounds | FSI-01 Verdict |
|---|---:|---|---:|---:|---|---|
| `dep_dag_memory_repair` vs `cold_lcd14` | **`+0.1259`** (`+12.59 pp`) | `[+0.0741, +0.1852]` | `5.00e-5` | **`1.00e-4`** | `[-0.2437, +0.4956]` | **`confirmed`** |
| `dep_dag_memory_repair` vs `transcript_memory` | **`+0.3370`** (`+33.70 pp`) | `[+0.2481, +0.4296]` | `5.00e-5` | **`1.00e-4`** | `[-0.0326, +0.7067]` | **`confirmed`** |

World-clustered bootstrap 95% CIs vs `cold_lcd14` (`10,000` cluster resamples):
- **Completion token reduction:** **`+26.6%`**, 95% CI **`[+8.2%, +41.3%]`** (strictly positive).
- **Total token reduction:** **`+5.4%`**, 95% CI `[-21.4%, +29.3%]` (straddles zero due to Storyworld repair cost).
- **Exact/1k total token gain:** **`+0.356`**, 95% CI `[-0.039, +1.042]`.

### Per-Domain Breakdown (`confirm54`, `90` tasks / `18` independent worlds each)

| Domain | `cold_lcd14` Acc (Tot Tok) | `transcript_memory` Acc (Tot Tok) | `dep_dag_memory_repair` Acc (Reused, Tot Tok, Exact/1k Tot) | `incremental_symbolic` Acc (Reused, CPU ms) |
|---|---|---|---|---|
| **Storyworld** | 44/90 · 48.9% (43,254) | 44/90 · 48.9% (78,083) | **59/90 · 65.6%** (`33` reused, `82,050` tok, `0.72`) | 90/90 · 100% (`54`, `16.66 ms`) |
| **Boolean repair** | 73/90 · 81.1% (52,799) | 35/90 · 38.9% (64,709) | **85/90 · 94.4%** (`49` reused, `26,553` tok, **`3.20`**) | 90/90 · 100% (`54`, `7.49 ms`) |
| **Lean 4.34.1 (unseen `8..25`)** | 83/90 · 92.2% (36,648) | 64/90 · 71.1% (70,699) | **90/90 · 100.0%** (`54` reused, `16,962` tok, **`5.31`**) | 90/90 · 100% (`54`, `3.94 ms`) |

### Per-Step-Kind Audit (`confirm54`, `dep_dag_memory_repair` vs `cold_lcd14`)

| Step Kind (`n`) | Cold Acc (Tot Tok) | DAG+Repair Acc (Reused, Tot Tok, Invs) | Mechanism Verified |
|---|---:|---:|---|
| `base_problem` (54) | 41/54 · 75.9% (26,579) | 45/54 · 83.3% (0 reused, 39,336 tok, 0 invs) | Step-0 repair seeds DAG certificates |
| `structure_transport` (18) | 18/18 · 100.0% (7,272) | **18/18 · 100.0%** (**18/18 reused**, **0 tok**, 0 invs) | Zero-LLM-call Lean tactic transport |
| `subproblem_transport` (18) | 16/18 · 88.9% (11,668) | **17/18 · 94.4%** (**16/18 reused**, **1,501 tok**, 0 invs) | Additive-gate Boolean transport |
| `monotone_transport` (18) | 9/18 · 50.0% (8,618) | **11/18 · 61.1%** (**11/18 reused**, 13,266 tok, 0 invs) | Monotone Storyworld reach/unreach transport |
| `partial_obs_acquire` (54) | 39/54 · 72.2% (27,678) | **49/54 · 90.7%** (**46/54 reused**, **14,253 tok**, 0 invs) | Billed `ACQUIRE` unlocks verified reuse |
| `assumption_change_invalidate` (54) | 43/54 · 79.6% (26,468) | **46/54 · 85.2%** (0 reused, 41,453 tok, **58 invs**) | Assumption change invalidates affected nodes; `0` stale reuse |
| `unaffected_reuse` (54) | 34/54 · 63.0% (24,418) | **48/54 · 88.9%** (**45/54 reused**, **15,756 tok**, 0 invs) | Unaffected `branch_A` certificates survive Step-3 invalidation |

---

## 5. DataGoblin Aleph Export & Baby Goblin Distillation Manifest (Section E)

Exported strictly from `dev24` (`confirm54` excluded and verified: `confirm54_isolation_verified: true`, `confirm54_excluded_tasks: 270`, `schema_version: rlt_gym.aleph_corpus.v1`):

| Stream (`experiments/lcd_campaign/lcd15_20261202/datagoblin_export/`) | Records | SHA-256 |
|---|---:|---|
| `certificate_dependencies.jsonl` | 120 | `077c219397670e533e721c51291b3cf4a1e258423bc735b68416c49d0edf590e` |
| `transport_decisions.jsonl` | 111 | `14cc02741c771c079c1aa06ce9b6217ba1de4b2428504597ae63f98e488388b0` |
| `invalidation_events.jsonl` | 23 | `0afa1aa451c29907dc7a56532890be0de30d4c48a0954b7316613957b1d40378` |
| `repairs.jsonl` | 8 | `6240ff0f7bcaa95c688deb374412d435a9642f002229f4b82d4272b7a911757d` |
| `controller_decisions.jsonl` (`REUSE`/`VERIFY`/`REPAIR`/`ACQUIRE`/`SOLVE`/`ABSTAIN`) | 182 | `dd26f8e4347f222d771cc97a1900e1ff06715f94681004b0f05b00835213c125` |
| `manifest.json` | — | `6700970fa0adca530291007ae65ee932d8c9f77bdd7ed9606db9a5d28aef023d` |
| `baby_goblin_persistent_memory_manifest.json` | — | `status: prepared_only_no_training_initiated` |

---

## 6. Resource Accounting & Epistemic Boundaries

| Phase | Live Requests | Prompt Tokens | Completion Tokens | API Wall s | Paid Spend |
|---|---:|---:|---:|---:|---:|
| `dev-qual` (`24` worlds, 7 arms × `C ∈ {4,8,16}` + Step-2 ablation) | 817 | 351,504 | 122,462 | 4,461.5 | `$0.00` |
| `confirm54` (`54` worlds, 4 arms @ `C=16`) | 619 | 303,140 | 97,077 | 3,212.7 | `$0.00` |
| **Total LCD-15** | **1,436** | **654,644** | **219,539** | **7,674.2** | **`$0.00`** |

- **No architectural overclaims:** All improvements come from external dependency-aware certificate memory, independent domain verification, explicit premise acquisition, and bounded local Inky repair on the frozen LCD-14 rank-8 adapter—not from internal recurrent depth, hidden-state hooks, or weight edits.
- **No provider attestation:** Tinker Native SDK execution is unattested (`provider_execution_attested: false`); all results are backed by deterministic SHA-256 receipts and locally re-verifiable exact verifiers.
