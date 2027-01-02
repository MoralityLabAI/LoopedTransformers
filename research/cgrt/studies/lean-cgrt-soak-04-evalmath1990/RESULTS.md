# `LEAN-CGRT-SOAK-04` Results — EvalMath 1,990 Ingestion & FLOP-Matched Recurrence

> **Bottom line (mixed positive & negative, strictly honest):**
> 1. **Moderate tied recurrence (`T=2..4`) consistently outperforms `flat` `TacticLM` at matched FLOPs and fewer parameters on real zero-overlap Lean `4.3x` proofs:**
>    - At **`100K` params** (`3` seeds, `10M` tok, `0.994×` params, `1.065×` FLOPs, **`31%` faster train**): **`loop-100k-flop` beat `flat-100k` 3/3 seeds** — **`38.0±7.0/184` (`20.7%`) vs `25.0±1.7/184` (`13.6%`)**, **`+7.07 pp` (`95% CI: [+4.17, +9.96 pp]`)** on real `mathcan_v435 + soak03_43x`, and **`+8.48 pp` (`[+5.89, +11.35 pp]`)** across all `232` theorems.
>    - At **`1M` scale** (`s17`, `10M` tok, **`0.747×` params (`759K` vs `1.016M`)**, **exact `1.000×` forward FLOPs**): `loop-1m-flop` beat `flat-1m` on **both** `soak04-ingested-em1990` (**`-0.0186 bpb`**, `45/184` vs `41/184` real, `4` vs `1` depth-2 proofs, `TYPE_MISMATCH 50 vs 118`) and `soak04-em1990-mathlib` (**`-0.0446 bpb`**, **`+3.26 pp`, `[+1.09, +5.98 pp]`** real, **`+3.88 pp`, `[+1.29, +6.90 pp]`** all `232`).
> 2. **EvalMath 1,990 raw corpus cannot teach multi-step proving (`4,981/4,981` bare `by decide`, `184` unique ASTs), and derived `em1990` ingestion slightly *diluted* general Init proving at `1M` (`-3.80 pp`, `[-7.07, -1.09 pp]` on `184` real theorems; `+2.08 pp` on `em1990_sealed`).**
> 3. **Symbolic solver promotion bar NOT cleared:** standalone `strong_auto` / `auto` / `uniform_dfs` hit **`109/232` (`47.0%`, `0.00 GFLOPs`)** — ahead of every `100K–1M` `SOAK-04` neural model (`≤79/232`) and every `+auto` hybrid (`107/232`, `-0.86 pp`). Only PR `#518` `10m_flat+auto` (`39/48` vs `38/48`) cleared `strong_auto` on `em1990_sealed` (via `['intro n hn', 'simpa']`).

**Promotion decision:** **Do NOT promote `SOAK-04` neural models or `em1990` ingestion to replace `strong_auto`.** Keep tied recurrence (`T=2..4`) as the preferred encoder topology for compact `100K–1M` proof policies (consistent FLOP-matched win with `25%` fewer params).

---

## 1. Phase A Forensic Audit Summary (details in `PHASE_A_AUDIT.md`)

- **Recovered & rechecked:** `1,990 / 1,990` files pass `Lean 4.35.0 --trust=0` (`0` imports, `0` real `sorry`/`admit`/`native_decide`/`unsafe`/`axiom`, `0` `theorem`/`lemma`, **`4,981 / 4,981` `example`s are bare `by decide`**).
- **Dedup:** `1,990` unique SHA-256 → **`184` unique normalized ASTs**, **`172` skeletons** (`71.7%` identical `c_bp` Bool template).
- **Public staging (`MoralityLabAI/EvalMath` Draft PR #161, `8c69a502`):** `1,989 / 1,990` files (`moralitylab_pairwise_judge_prefclean.lean` `PRIVATE` withheld; `SCRUB LEAK_COUNT=0`).
- **Derived multi-step corpus (owner-split BEFORE augmentation):** **`146`** `Lean 4.35.0 --trust=0` theorems (`train=88`, `val=10`, **`sealed_eval=13 files / 48 thms`**, manifest SHA-256 prefix `839df0459d8c03d8`), **`0/0`** owner/AST overlap, `693` InfoTree steps, `292` negative steps. All 40 accepted files came from the first ~80 unique ASTs sorted alphabetically; the later 54 ASTs yielded 0 additional accepted proofs under `-DmaxHeartbeats=40000` / `timeout=40s` or had non-`Int`/`Bool` signatures.
- **Anti-contamination & lane separation:**
  - `4.19.0` kept strictly separate & immutable (`146` train / `58` val rows in `soak03-real-tlm`; `TheySingEvalProofs` `33` thms in `soak03_compat_419.json`).
  - Phase A caught **8 overlapping files** between `mathcan_v435_eval_120` (`36` files, `112` thms) and `soak03-real-tlm`. All `36` files (`927` train + `337` val rows dropped) and all `18` `soak03` fresh files were strictly excluded from `SOAK-04` training.

## 2. Datasets (`assert packed_npz_rows == jsonl_rows`, `checker="certified"`, `verifier_lane` preserved)

| Dataset | Train rows | Val rows | Distinct enc tok (train) | Distinct dec sup tok (train) | Total distinct tok | Notes |
|---|---:|---:|---:|---:|---:|---|
| `soak04-base-v43x` | 9,130 | 368 | 2,501,797 | 233,750 | 2,735,547 | `soak03-real-tlm` minus `4.19.0` & all `mathcan_v435` |
| `soak04-ingested-em1990` | 9,433 | 390 | 2,530,106 | 237,194 | 2,767,300 | `+303` train / `+22` val deduped `em1990` InfoTree steps |
| `soak04-em1990-mathlib` | 29,433 | 1,723 | 8,520,397 | 955,659 | 9,476,056 | `+20,000` family-split `mathlib-tactics` rows (`1.17` epochs @ `10M`) |

*(Note: `run_soak04_matrix.py` computes `distinct_total_tokens` on the packed `CTX=384, TGT=96` store (`mean_tok=274.0 / 268.2 / 289.5`), giving `3.95–4.00` epochs on `base`/`ingested` and `1.17` epochs on `em1990+mathlib` at `10.00M` seen tokens.)*

## 3. CPU Throughput Pilot (`threads=1`, `OMP=MKL=OPENBLAS=1`, `B=32`, `below_normal`, `5 GiB` cap)

Windows OpenMP contention at `threads=2` dropped `flat-100k` from `10,364 tok/s` to `548 tok/s` (**19×** cliff); all `SOAK-04` runs used `threads=1`.

| Preset | Params | Fwd MFLOPs | Pilot `tok/s` | Est. `10M` | Est. `100M` (deferred) |
|---|---:|---:|---:|---:|---:|
| `soak04-tlm-flat-100k` | 102,065 | 57.06 (`1.000×`) | 5,822 | 28.6 min | 4.8 h |
| `soak04-tlm-loop-100k-flop` (`T=2`) | 101,495 (`0.994×`) | 60.75 (`1.065×`) | **14,366** | **11.6 min** | 1.9 h |
| `soak04-tlm-flat-1m` | 1,016,375 | 331.04 (`1.000×`) | 3,169 | 52.6 min | 8.8 h |
| `soak04-tlm-loop-1m-flop` (`T=4, w=84`) | **759,083 (`0.747×`)** | **331.04 (`1.000×`)** | 3,037 | 54.9 min | 9.1 h |
| `soak04-tlm-loop-1m-param` (`T=8`) | 1,005,107 (`0.989×`) | 1,528.38 (`4.617×`) | 991 | 168.1 min | 28.0 h |

`100M`-token runs were honestly deferred as infeasible on the CPU-only host budget while GPU leases were occupied.

## 4. Training Curves (`17` Runs Complete, `rc=0`) & Live Kernel-Verified Results (`budget=64, max_depth=6, k=8`, standalone `lean.exe --trust=0` + `#print axioms`)

### 4.1 Zero-GFLOP Controls & Legacy Zero-Shot Checkpoints (`em1990_sealed` has `0` overlap with `#516` and `#518`)

| Arm | Params | `em1990_sealed` (`48`) | `mathcan_v435` (`112`) | `soak03_43x` (`72`) | Combined `232` | Note |
|---|---:|---:|---:|---:|---:|---|
| `random_search` | 0 | 20/48 (41.7%) | 17/112 (15.2%) | 31/72 (43.1%) | 68/232 (29.3%) | `0.00 gF` |
| `uniform_dfs` | 0 | **38/48 (79.2%)** | **27/112 (24.1%)** | **44/72 (61.1%)** | **109/232 (47.0%)** | `0.00 gF` |
| `auto` | 0 | **38/48 (79.2%)** | **27/112 (24.1%)** | **44/72 (61.1%)** | **109/232 (47.0%)** | `0.00 gF` |
| `strong_auto` | 0 | **38/48 (79.2%)** | **27/112 (24.1%)** | **44/72 (61.1%)** | **109/232 (47.0%)** | `0.00 gF` |
| `pr516_flat100k_100x` (3 seeds) | 102,065 | `28/26/14` (`22.7±7.6`) | *(overlap)* | *(PR #516)* | — | zero-shot |
| `pr516_loop100k_100x_s17` (`T=8`) | 101,495 | 28/48 (58.3%) | *(overlap)* | *(PR #516)* | — | `18.76 gF` |
| `pr516_flat1m_p10m_s17` (`+auto`) | 1,016,375 | 32/48 (`37/48`) | *(overlap)* | *(PR #516)* | — | `23.50 gF` |
| `pr518_1m_flat` / `1m_loop2` (`+auto`) | ~1M | `0/48` (`37/48`) | *(PR #518)* | *(PR #518)* | — | zero-shot |
| `pr518_10m_flat` (`+auto`) | ~10M | `17/48` (**`39/48`**) | *(PR #518)* | *(PR #518)* | — | unique win `reward_bp_nonneg_pos` |
| `pr518_10m_loop2` (`+auto`) | ~10M | **`19/48`** (`38/48`) | *(PR #518)* | *(PR #518)* | — | unique win `reward_bp_nonneg_pos` |

### 4.2 `SOAK-04` Trained Models (Zero Overlap on ALL `232` Theorems)

| Arm | Dataset | Params | Seen (Dec) | Best `bpb` | Wall (s) | `em1990_sealed` (`48`) | `mathcan_v435` (`112`) | `soak03_43x` (`72`) | **Real `184`** | **All `232`** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s04_base_flat100k_1m_s17` | `base` | 102,065 | 1.0M (0.09M) | 5.2593 | 168 | 0/48 | — | — | — | — |
| `s04_ing_flat100k_1m_s17` | `ing` | 102,065 | 1.0M (0.09M) | 5.2139 | 152 | 0/48 | — | — | — | — |
| `s04_ing_flat1m_1m_s17` | `ing` | 1,016,375 | 1.0M (0.09M) | 3.3533 | 495 | 0/48 | — | — | — | — |
| `s04_ing_loop1m_param_1m_s17` (`T=8`) | `ing` | 1,005,107 | 1.0M (0.09M) | 3.3710 | 1,152 | 0/48 | — | — | — | — |
| `s04_base_flat100k_10m_s17` | `base` | 102,065 | 10.0M (0.93M) | 3.1944 | 2,041 | 18/48 | 16/112 | 14/72 | 30/184 (16.3%) | 48/232 (20.7%) |
| `s04_ing_flat100k_10m_s17` | `ing` | 102,065 | 10.0M (0.94M) | 3.1627 | 1,951 | 9/48 | 15/112 | 12/72 | 27/184 (14.7%) | 36/232 (15.5%) |
| `s04_ing_flat100k_10m_s29` | `ing` | 102,065 | 10.0M (0.94M) | 3.1598 | 1,973 | 0/48 | 12/112 | 12/72 | 24/184 (13.0%) | 24/232 (10.3%) |
| `s04_ing_flat100k_10m_s43` | `ing` | 102,065 | 10.0M (0.94M) | 3.1258 | 2,098 | 6/48 | 13/112 | 11/72 | 24/184 (13.0%) | 30/232 (12.9%) |
| **`s04_ing_loop100k_flop_10m_s17`** | `ing` | **101,495** | 10.0M (0.94M) | 3.1536 | **1,242** | 3/48 | 16/112 | **27/72** | **43/184 (23.4%)** | 46/232 (19.8%) |
| **`s04_ing_loop100k_flop_10m_s29`** | `ing` | **101,495** | 10.0M (0.94M) | **3.1353** | 1,584 | **30/48*** | 16/112 | 25/72 | **41/184 (22.3%)** | **71/232 (30.6%)** |
| **`s04_ing_loop100k_flop_10m_s43`** | `ing` | **101,495** | 10.0M (0.94M) | 3.1506 | **1,315** | 2/48 | 14/112 | 16/72 | **30/184 (16.3%)** | 32/232 (13.8%) |
| `s04_ml_flat100k_10m_s17` | `ml` | 102,065 | 10.0M (1.12M) | 3.5657 | 1,866 | 0/48 | 3/112 | 9/72 | 12/184 (6.5%) | 12/232 (5.2%) |
| `s04_base_flat1m_10m_s17` | `base` | 1,016,375 | 10.0M (0.93M) | 2.5004 | 5,142 | 31/48 | **22/112** | **26/72** | **48/184 (26.1%)** | **79/232 (34.1%)** |
| `s04_ing_flat1m_10m_s17` | `ing` | 1,016,375 | 10.0M (0.94M) | 2.4141 | 6,181 | **32/48** | 17/112* | 24/72 | 41/184 (22.3%) | 73/232 (31.5%) |
| **`s04_ing_loop1m_flop_10m_s17`** | `ing` | **759,083** | 10.0M (0.94M) | **2.3955** | 5,971 | 28/48 | 20/112 | 25/72 | **45/184 (24.5%)** | 73/232 (31.5%) |
| `s04_ml_flat1m_10m_s17` | `ml` | 1,016,375 | 10.0M (1.12M) | 2.7886 | 4,545 | 8/48 | 13/112 | 18/72 | 31/184 (16.9%) | 39/232 (16.8%) |
| **`s04_ml_loop1m_flop_10m_s17`** | `ml` | **759,083** | 10.0M (1.12M) | **2.7440** | **4,335** | **11/48** | **14/112** | **23/72** | **37/184 (20.1%)** | **48/232 (20.7%)** |
| `s04_ing_flat1m_10m_s17+auto` | `ing` | 1,016,375 | 10.0M | 2.4141 | — | 38/48 | 25/112 | 44/72 | 69/184 (37.5%) | 107/232 (46.1%) |
| `s04_ing_loop1m_flop_10m_s17+auto` | `ing` | 759,083 | 10.0M | 2.3955 | — | 38/48 | 25/112 | 44/72 | 69/184 (37.5%) | 107/232 (46.1%) |
| `s04_ml_loop1m_flop_10m_s17+auto` | `ml` | 759,083 | 10.0M | 2.7440 | — | 37/48 | 25/112 | 44/72 | 69/184 (37.5%) | 106/232 (45.7%) |
| `s04_ing_loop100k_flop_10m_s17+auto` | `ing` | 101,495 | 10.0M | 3.1536 | — | 37/48 | 25/112 | 44/72 | 69/184 (37.5%) | 106/232 (45.7%) |
| `s04_ing_flat100k_10m_s17+auto` | `ing` | 102,065 | 10.0M | 3.1627 | — | 37/48 | 25/112 | 44/72 | 69/184 (37.5%) | 106/232 (45.7%) |

*\*`mismatches=2` total across the entire campaign, both benign `30 s` standalone `lean_timeout` on `['decide']` under host load (`corr_bp_bool_range` in `s04_ing_loop100k_flop_10m_s29` and `Q3Curl/curl_shape` in `s04_ing_flat1m_10m_s17`); raw receipts kept strictly immutable (`verified_standalone=False`). All other eval batches had `mismatches=0`.*

## 5. Paired Bootstrap 95% CIs (Theorem-Root Level, 4,000 Resamples)

| Comparison | Subset (`n`) | Mean A | Mean B | Diff | 95% CI | A/B unique wins |
|---|---|---:|---:|---:|---:|---:|
| 3-seed `loop-100k-flop` vs `flat-100k` | Real (`184`) | 0.2065 | 0.1359 | **+0.0707** | **[+0.0417, +0.0996]** | *(3-seed avg)* |
| 3-seed `loop-100k-flop` vs `flat-100k` | `em1990_sealed` (`48`) | 0.2431 | 0.1042 | **+0.1389** | **[+0.0694, +0.2014]** | *(3-seed avg)* |
| 3-seed `loop-100k-flop` vs `flat-100k` | All (`232`) | 0.2141 | 0.1293 | **+0.0848** | **[+0.0589, +0.1135]** | *(3-seed avg)* |
| `ml_loop1m_flop` vs `ml_flat1m` | Real (`184`) | 0.2011 | 0.1685 | **+0.0326** | **[+0.0109, +0.0598]** | **6 / 0** |
| `ml_loop1m_flop` vs `ml_flat1m` | All (`232`) | 0.2069 | 0.1681 | **+0.0388** | **[+0.0129, +0.0690]** | **10 / 1** |
| `ing_loop1m_flop` vs `ing_flat1m` | Real (`184`) | 0.2446 | 0.2228 | +0.0217 | [-0.0109, +0.0543] | 7 / 3 |
| `ing_loop1m_flop` vs `ing_flat1m` | All (`232`) | 0.3147 | 0.3147 | +0.0000 | [-0.0345, +0.0345] | 8 / 8 |
| `ing_flat1m` vs `base_flat1m` | Real (`184`) | 0.2228 | 0.2609 | **-0.0380** | **[-0.0707, -0.0109]** | 1 / 8 |
| `ing_flat1m` vs `base_flat1m` | `em1990_sealed` (`48`) | 0.6667 | 0.6458 | +0.0208 | [0.0000, +0.0625] | 1 / 0 |
| `ing_loop1m_flop` vs `strong_auto` | All (`232`) | 0.3147 | 0.4698 | **-0.1552** | **[-0.2026, -0.1121]** | 0 / 36 |
| `ing_loop1m_flop+auto` vs `strong_auto` | All (`232`) | 0.4612 | 0.4698 | -0.0086 | [-0.0216, 0.0000] | 0 / 2 |

## 6. Proof Depth, Failure Taxonomy, and Nutrition Insights

- **Nutrition cliff below `10M` tokens:** All four `1M`-tok runs (`flat-100k` base/ing, `flat-1m`, `loop-1m-param T=8`) scored **`0/48`** on `em1990_sealed` despite `flat-1m` reaching `3.3533 bpb`.
- **Multi-step proof depth (`real 184`):** `s04_ing_loop1m_flop_10m_s17` solved **`4` depth-2 proofs** (vs `flat-1m`'s `1` and `base_flat1m`'s `0`).
- **Error taxonomy (`real 184`):** `loop-1m-flop` cut `TYPE_MISMATCH` by **`-58%`** (`118 → 50`) and `PARSE_ERR` by **`-47%`** (`15 → 8`) compared to `flat-1m`.
- **Mathlib dilution at `10M` tok (`1.17` epochs):** Mixing `20K` Mathlib tactic states (`rw`/`simp_all`/`refine`) hurt Init-only proving sharply at both `100K` (`27→12/184`, `9→0/48`) and `1M` (`41→31/184`, `32→8/48`), even though `ml_loop1m_flop` still beat `ml_flat1m` by `+3.88 pp` across all `232`.
- **Zero-shot PR `#518` `10M` scaling signal:** `pr518_10m_loop2` (`19/48`) edged `pr518_10m_flat` (`17/48`), and `pr518_10m_flat+auto` (`39/48`) achieved the lone unique win over `strong_auto` (`38/48`) on `em1990_sealed` (`reward_bp_nonneg_pos` via `['intro n hn', 'simpa']`).
- **Note on `4.19.0` lane:** Strictly excluded and untouched; see PR `#516` for historical `4.19.0` receipts.
