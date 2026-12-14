# INK-CODA-01: Coda Compatibility and LoopedLens Retrospective

- **Study ID**: `INK-CODA-01`
- **Repository / Branch**: `MoralityLabAI/LoopedTransformers` (`research/inkling-coda-01-20261212`, base `0de5d99366d5007892491e1cec9412ed800ee1b7`)
- **Pinned External Sources**:
  - `MoralityLabAI/BPD` archive: `18b225b28ee2f058ab0984e5384680b34538f0c7` (`paired.jsonl` git blob `4450f30cbef8a4bbe0adb0c64934be9219c3b0e6`)
  - `EvalMath` power & FSI-01: `814bc8f4bdac895f13c2811a204ba711503b8516`
  - Official NDIF starter: `c595881e163230ac91a2503c9505d8c32b72a154`
  - HuggingFace `thinkingmachines/Inkling-2-Mini` config/tokenizer revision: `5703cc202c340ac1bfcaa761345d5fd4cfc1d21c`
- **API Spend**: `$0.00` (free hosted `thinkingmachines/Inkling-2-Mini:peft:65536:free` via Thinking Machines Tinker + local RTX 3050 Laptop 4 GiB)
- **Confirmation Gate**: `confirmation_authorized = false` across all artifacts (development-only; no sealed confirmation cohort opened)

---

## 1. Executive Verdict: Does the Coda Bottleneck Hypothesis Survive?

**No — not in its original form.** Rather than a passive coda bottleneck hiding useful BPD intermediate variables, three strictly separated CLV-01 evidence lanes converge on **four concrete mechanisms** that explain both our prior LoopedLens negatives and what BPD's Inkling research program should build next:

1. **Zero incremental BPD gain in real archived Inkling-2-Mini measurements (Lane 1)**: Replaying the pinned 72-root Phase 1 ablation reproduces exact parity between the BPD/SWL hybrid (`30/72`) and the matched edit-free 50:50 logit+coda blend (`30/72`, `0W/0L`, EvalMath `NO_POSITIVE_PILOT_SIGNAL`). On the 92-root readout tournament, dense affine `L2` (`0.1987` root MRR, `47/92` roots) leads, while `bpd.L5` (`0.1791`, `39/92`) ties `svd.L5` (`0.1790`, `39/92`) and **loses** to matched `random.L5` (`0.1848`, `41/92`, `dMRR = -0.00574`, EvalMath `NO_POSITIVE_PILOT_SIGNAL`). Crucially, on 8 native next-token continuation roots, `native_L0` hits `5/8` roots while **all 22 intermediate-fitted translators collapse to `0/8`**.
2. **Real Inkling-2-Mini exhibits a `75.7°` pre-coda writer rotation, a serial depth wall, a prompt-format trap, and `-71.9 pp` downstream-context interference (Lanes 1 & 2)**:
   - On archived 2304D native Inkling-2-Mini vectors (`n=8`), layer-17 writers stay aligned from Pass 1→2 (`cos = 0.9234`, `22.5°`) but rotate **`75.7°`** from Pass 2→3 (`cos = 0.2457`), with `69.2–71.4%` of `bank3` energy residing in `ker(Q_reader)`.
   - Across `800` live `$0.00` hosted `thinkingmachines/Inkling-2-Mini` calls (`0` failed), `4step_cot_low` scores **`100.0%` (`32/32`)** on both `mod10` and `permutation` (proving zero task-comprehension deficit), yet single-pass (`Thinking effort level: 0`) performance diverges sharply by family and depth: `1-step` is `100.0%` on both families; `2-step` pooled across `128` disjoint roots (`dev` + `calibration`) is **`85.9%` exact (`73.4%` joint clean+donor eligible)** on commutative `mod10` vs **`28.9%` (`7.8%` joint)** on serial `permutation`; by `3–4` steps, `permutation` collapses to chance (`9.4%`, `0%` joint).
   - Appending steps 3–4 and querying the exact same step-2 intermediate crashes single-pass `mod10` accuracy from `93.75%` to `21.88%` (**`-71.88 pp`**, FSI-01 `p_bonf = 2.00e-4`, nonasymptotic Hoeffding lower bound `+19.54 pp`).
   - Stripping Inkling's native chat template (`4step_raw`) collapses 4-step accuracy from `28.9%` to `5.5%` (`0/64` joint eligible, `-23.44 pp`, FSI-01 `p_bonf = 1.00e-4`).
3. **The native coda does NOT block native computational states — intermediate-supervised coda optimization rotates states OFF the native manifold (Lane 3)**:
   - On our local RTX 3050 BF16 exact-topology 48-visit `mini_inkling` control (`trained_mini_inkling_topology_control`, trained on disjoint roots with **zero** intermediate supervision; `92.6%` 4-step `mod10`, `99.2%/100.0%` unrelated `QUERY_ECHO_START`, `11.3%` 4-step `permutation` negative control), full last-token donor swap at visit 41 transfers the donor final digit on **`98.3%` (`57/58`)** of qualified `calibration_mod10` roots, and coda-entry (`visit 42`, layer 18) decomposition shows `bank_only = 0.0%` (`0/58`), `last_state_only = 96.6%` (`56/58`), `full_state_no_bank = 98.3%` (`57/58`), and `full_state_plus_bank = 100.0%` (`58/58`).
   - At natural fit-median L2 scale (`dose = 14.0`, visit 41), direct **`raw_donor_delta`** achieves **`94.8%` (`55/58`)** native donor final recovery vs `0.0%` (`0/58`) for both matched random shams (`FSI-01 p_bonf = 2.22e-16`, Hoeffding lower `+55.96 pp`).
   - At the **exact same postcast L2 dose (`14.0`)**, **`coda_compatible_translator`** achieves only **`5.2%` (`3/58`)** native donor final recovery (`-89.66 pp` worse than `raw_donor_delta`, `FSI-01 p_bonf = 1.78e-15`, Hoeffding lower `+50.78 pp`; EvalMath `PILOT_EFFECT_BELOW_FLOOR`) **despite achieving a 4× higher empty-bank coda intermediate replay delta (`+1.267 nats` vs `+0.301 nats`)**! Optimizing a translator for competition-style intermediate readout through the frozen coda improved the proxy metric while destroying native causal transfer and harming unrelated `echo_start` accuracy (`-21.9 pp`).
4. **Under-dosing and steering specificity trade-off (Lanes 1 & 3)**:
   - At `dose = 1.0` (`~7%` of `mini_inkling`'s `14.36` median `||donor - recip||_2`; `~0.4%` of real Inkling-2-Mini's `~250` pass displacement), both `coda_compatible_translator` (`0/58` on `cal_mod10`, `0/32` on `cal_mixed`) and `raw_donor_delta` (`1/33` on `dev`) are severely under-dosed (`TV = 0.02–0.04`), directly explaining archived SWL01's `0.007–0.021` `final_tv` on real Inkling-2-Mini.
   - Conversely, while natural-scale `raw_donor_delta` (`dose = 14.0`) transfers the target `94.8%`, applying that unfactored delta to unrelated `QUERY_ECHO_START` prompts cuts echo accuracy from `98.4%` to `40.6%` (`-57.8 pp`), demonstrating that native transfer without collateral damage requires factored, native-manifold-aligned interventions rather than either intermediate-probe rotations or unfactored state overwrites.

---

## 2. Strict CLV-01 Evidence Separation & Explicit Blockers

No results are conflated across model classes, and no unexecuted stages are claimed:

| Evidence Lane | Evidence Class | Target System | Executed Scope | Key Artifacts |
|---|---|---|---|---|
| **Lane 1** | `retrospective_archived_inkling_measurements` | Pretrained `Inkling-2-Mini` (`BPD@18b225b2`) | 72-root Phase 1 ablation & live bank, 92-root 23-arm tournament, 8-root native continuation, 8-root 2304D vectors, 8-root GPU v17/29/41 deletions, 2-root SWL01 dose repair, public competitor audit | `results/retrospective/retrospective_audit.json`, `evalmath_retro_preflights.json` |
| **Lane 2** | `live_native_inkling_behavioral_tinker_free` | Live hosted `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`$0.00`) | 800 live evaluations (`0` failed): `dev` depth ladder (`1..4` step), `raw` vs `chat0`, `4step_cot_low`, 4-step intermediate-query interference (`dev`), cross-split `2step_chat0` replication (`calibration`) | `results/tinker_live/*.json`, `tinker_live_800cases.jsonl` |
| **Lane 3** | `trained_mini_inkling_topology_control` | Local RTX 3050 BF16 2.97M-param exact 48-visit Inkling topology | Disjoint training (zero intermediate supervision), 12-arm readout tournament + 4-fold CV + CATLOOP audit, 7-arm SWL01-calibrated physical panels (`dev`, `cal_mixed`, `cal_mod10`, `dose=1.0` & `14.0`), coda-entry/within-coda localization + unrelated echo preservation | `results/mini_inkling_control/*.json`, `physical_*.jsonl` |
| **Blocked / Unexecuted** | `BLOCKED_NDIF_DECLINED` | Live remote NDIF activation traces on pretrained `Inkling-2-Mini` | **Not executed.** No NDIF UUID key was present; user explicitly declined NDIF and redirected focus to public contest knowledge + actual hosted `Inkling-2-Mini` + BPD's research program. Zero fabricated traces. | `results/provenance_manifest.json` |

Additional explicit absence / policy records:
- **Local 26.4B resident weights**: Not downloaded or loaded (prohibited by `GOAL.md`; exceeds 4 GiB RTX 3050 VRAM).
- **Saw's `recinterp`**: No public repository or verifiable implementation located across GitHub, HuggingFace, or web search; MoralityLabAI CATLOOP (`LoopedTransformers` PR `#456`, `BPD` PR `#229`) and BPD readout methods were integrated directly.
- **Unlinked Phase 1 leaderboard entries** (e.g., #1 Arnav Raj `0.9700`): Scores recorded strictly as public leaderboard observables; methods deliberately not inferred from rank.
- **Bug found in original `collect_readouts.py` on real `Inkling-2-Mini` tokenizer** (`5703cc20`): Digits `0..9` are single tokens `15..24` and leading spaces are never merged (`' '` is always token `220`). Consequently, `prompt + " " + d` adds two tokens (`[220, 15+d]`), raising `ValueError: non-single-token contextual digit 0`. Using `(prompt + " ") + d` or Inkling's native chat template yields exact single-token contextual digits `15..24`.

---

## 3. Disjoint Synthetic Manifest Audit

All manifests were generated via `gym.py` and audited for zero canonical `root_id` and prompt overlap (`results/split_overlap_audit.json`):

| Split | Seed | Roots | Families | `public_sha256` | Notes |
|---|---:|---:|---|---|---|
| `fit` | `9121201` | 64 | 32 `mod10`, 32 `perm` | `40b976c0...c5bba` | Exclusive fitting/CV split |
| `dev` | `9121202` | 64 | 32 `mod10`, 32 `perm` | `302ab91c...6677` | Development evaluation & pilot |
| `calibration` | `9121205` | 64 | 32 `mod10`, 32 `perm` | `3b74c52d...6d00` | Seeds `9121203` & `9121204` rejected pre-scoring (1 `mod10` collision each with `fit`) |
| `calibration_mod10` | `9121206` | 64 | 64 `mod10` | `1ffdc652...6f4e` | Predeclared solvable-family calibration supplement (`GOAL.md` §2), verified disjoint from all 4,320 `fit`+`dev`+`cal`+`train` roots |
| `train` (Lane 3 only) | `9121200` | 4,128 | 2,064 `mod10`, 2,064 `perm` | — | Verified 0 overlap with all eval splits |

---

## 4. Lane 1: Retrospective Real Inkling-2-Mini Audit (`BPD@18b225b2`)

### 4.1 72-Root Phase 1 Bank & Independent Archive Replay

Independent replay of `paired.jsonl` (SHA-256 `6bc8523af8bb9b45d1368134e744e9e0a52c4be52b5453c7bbcfaac1f89edd59`) matched `archive-receipt.json` on every shared field:

| Contrast (`n = 72` roots) | Arm A | Arm B | W / L / T | Effect | FSI-01 `p` / `p_bonf(4)` | FSI-01 Verdict | EvalMath Preflight |
|---|---:|---:|---|---:|---|---|---|
| `hybrid` vs `zero_component` (edit-free 50:50) | `30/72` | `30/72` | `0 / 0 / 72` | `+0.00 pp` | `1.000 / 1.000` | `inconclusive` | `NO_POSITIVE_PILOT_SIGNAL` (`BLOCKED`, zero-variance) |
| `zero_component` vs matched `coda` | `30/72` | `28/72` | `2 / 0 / 70` | `+2.78 pp` | `0.500 / 1.000` | `inconclusive` | — |
| Full-seq `coda` (`32/72`) vs `incumbent` (`24/72`) | `32/72` | `24/72` | `14 / 6 / 52` | `+11.11 pp` | `0.0574 / 0.2295` | `suggestive` | — |
| Full-seq `coda` (`32/72`) vs same-sched `logit` (`25/72`) | `32/72` | `25/72` | `12 / 5 / 55` | `+9.72 pp` | `0.0654 / 0.2617` | `suggestive` | — |

All three intermediate-only families (`arithmetic_intermediates`, `association`, `chain_intermediates`: `0/12` each across all three ablation arms) failed completely, while all gains sat in surface-transfer families (`multihop_st`: `9 -> 11/12`; `basic_readout_st`: `8/12`; `multilingual_st`: `11/12`).

### 4.2 92-Root Intermediate Readout Tournament vs 8-Root Native Next-Token Continuation

| Arm | 92-Root Int. Macro MRR | 92-Root Top-10 Roots | 92-Root Top-10 Rows (`/552`) | 8-Root Native Top-10 Roots | 8-Root Native Macro MRR |
|---|---:|---:|---:|---:|---:|
| `ladder/native_L0` | `0.00318` | `0/92` | `0/552` | **`5/8`** (`10/48` rows) | **`0.08973`** |
| `ladder/prior` | `0.02535` | `11/92` | `17/552` | `0/8` | `0.00059` |
| `ladder/L2` (dense affine) | **`0.19873`** | **`47/92`** | `189/552` | `0/8` | `0.00020` |
| `ladder/L3` | `0.19045` | `46/92` | `185/552` | `0/8` | `0.00014` |
| `ladder/bpd.L6` | `0.18856` | `40/92` | `199/552` | `0/8` | `0.00083` |
| `ladder/svd.L6` | `0.18806` | `40/92` | `199/552` | `0/8` | `0.00083` |
| `ladder/random.L5` | `0.18483` | `41/92` | `196/552` | `0/8` | `0.00223` |
| `ladder/bpd.L5` | `0.17909` | `39/92` | `188/552` | `0/8` | `0.00032` |
| `ladder/svd.L5` | `0.17897` | `39/92` | `188/552` | `0/8` | `0.00031` |
| `ladder/permuted.L5` | `0.17706` | `38/92` | `187/552` | `0/8` | `0.00028` |
| `ladder/bpd.L4` | `0.15550` | `40/92` | `147/552` | `0/8` | `0.00082` |
| `ladder/random.L4` | `0.17339` | `42/92` | `170/552` | `0/8` | `0.00066` |

- **Negative findings preserved**: `bpd.L5` ties `svd.L5` (`0W/0L`, `dMRR = +0.00012`) and **loses** to `random.L5` (`1W/3L`, `dMRR = -0.00574`; EvalMath preflight `NO_POSITIVE_PILOT_SIGNAL`, 95/95 sham floor `0.2722`). `bpd.L4` loses to `random.L4` (`dMRR = -0.01789`, 95% boot `[-0.032, -0.005]`). Even dense `L2` vs `bpd.L6` (`+0.01017` MRR, `10W/3L`, FSI-01 `p_bonf = 0.831`) fails EvalMath (`TARGET_BELOW_EFFECT_FLOOR`, `0.010 < 0.272`).
- **Endpoint dissociation**: Every fitted intermediate translator achieves `0/8` (`0/48` rows) on native next-token continuation, whereas `native_L0` hits `5/8` roots.

### 4.3 Native 2304D Inkling-2-Mini Writer Rotation, CATLOOP Bank Kernel, & Archived GPU/SWL01 Interventions

- **Pass 1→2→3 geometry (`n=8` native roots)**: Layer-17 writers remain collinear from Pass 1→2 (`mean cos(w1, w2) = 0.9234 ± 0.0113`, angle `22.5°`, `||dw12|| ≈ 82`) but undergo a sharp **`75.7°` phase rotation** from Pass 2→3 (`mean cos(w2, w3) = 0.2457 ± 0.0644`, `||dw23|| ≈ 252`), directly corroborating `vedantpalit/looped-transformer-j-lens`.
- **CATLOOP bank kernel**: **`69.2%`** (Pass 2) and **`71.4%`** (Pass 3) of `bank3` energy lies in the unobservable kernel `ker(Q_reader)` orthogonal to the 4D cross-pass reader query span.
- **8-root GPU visit 17/29/41 deletions & 2-root SWL01 dose repair**: All GPU deletions produced `0/8` top-1 flips (`|Δlogp| ≤ 0.024`); SWL01's 24-step postcast BF16 calibration achieved `<0.08%` relative L2 error at `dose = 1.0`, zero prewrite drift (`0.0`), and zero clean-vs-sham gap (`0.0`), yet `final_tv` was only `0.0076–0.0100` for donor vs `0.0149–0.0217` for matched random (`dose = 1.0` was `~0.4%` of `||dw23|| ≈ 252`).
- **Verified public competitor inventory**:
  - `arihantbansal/looped-lens-challenge` (MIT, 2nd overall `0.8058`, 1st on held-out Dataset F `0.5400`): Explicitly reports static linear readouts plateaued at `48–56%` (`0%` cross-family multi-hop), whereas propagating an RMS-normalized bias-free rank-32 edit through Inkling's remaining layers + native coda ("Run-On Lens") reached `80.58%`.
  - `albertlieyingadrian/steerlab` (MIT): Showed reading `mlp_in` (the depth-attention mix of `block_states` + active block + cross-pass message) beat starter `act_in` by `+4.8 pp` across 8/8 CV folds (`n=867`).
  - `vedantpalit/looped-transformer-j-lens` (MIT): Independently reported near-orthogonal pass 1/2/3 Jacobian readout maps, matching our `75.7°` writer rotation measurement.

---

## 5. Lane 2: Live `$0.00` Hosted Real `thinkingmachines/Inkling-2-Mini` (Tinker)

All `800/800` live requests succeeded (`0` failed, `$0.00` spend) across `dev` (`64` roots) and `calibration` (`64` roots). Note: at `1step_chat0`, model confidence exceeded `97%` so wrong digits fell outside Tinker's `top_logprobs = 20` cap (exact greedy accuracy was `100.0%`, `64/64`).

### 5.1 Step-Depth Horizon, Format Sensitivity, & CoT Upper Bound

| Condition (Split) | Roots / Cases | Overall Exact | `mod10` Exact (Joint Elig.) | `perm` Exact (Joint Elig.) | `mod10` Mean `logp` | `perm` Mean `logp` |
|---|---:|---:|---:|---:|---:|---:|
| `4step_raw` (`dev`) | `64 / 128` | `5.5%` | `7.8%` (`0.0%`) | `3.1%` (`0.0%`) | `-2.306` | `-2.503` |
| `4step_chat0` (`dev`) | `64 / 128` | `28.9%` | `48.4%` (`28.1%`) | `9.4%` (`0.0%`) | `-1.722` | `-2.438` |
| `3step_chat0` (`dev`) | `32 / 64` | `45.3%` | `81.3%` (`62.5%`) | `9.4%` (`0.0%`) | `-0.840` | `-2.652` |
| `2step_chat0` (`dev`) | `64 / 128` | `64.1%` | **`93.8%` (`87.5%`)** | `34.4%` (`9.4%`) | `-0.393` | `-2.032` |
| `2step_chat0` (`calibration`) | `64 / 128` | `50.8%` | **`78.1%` (`59.4%`)** | `23.4%` (`6.3%`) | `-0.520` | `-2.193` |
| **`2step_chat0` (Pooled 128r)** | **`128 / 256`** | **`57.4%`** | **`85.9%` (`73.4%`)** | **`28.9%` (`7.8%`)** | — | — |
| `1step_chat0` (`dev`) | `32 / 64` | **`100.0%`** | **`100.0%` (`100.0%`)** | **`100.0%` (`100.0%`)** | `-0.031` | `-0.045` |
| `4step_cot_low` (`dev`) | `16 / 32` | **`100.0%`** | **`100.0%` (`100.0%`)** | **`100.0%` (`100.0%`)** | — | — |
| `4step_ask_intermediate` (`dev`) | `64 / 128` | `16.4%` | `21.9%` (`-71.9 pp` vs 2step) | `10.9%` (`-23.4 pp` vs 2step) | `-2.628` | `-2.777` |

### 5.2 Live Inkling-2-Mini Root-Clustered FSI-01 Contrasts

| Paired Contrast | Clusters (`n`) | Baseline | Candidate | Macro Effect | `p_bonf` | 95% Cluster Boot | Hoeffding Lower | FSI-01 Verdict |
|---|---:|---:|---:|---:|---:|---|---:|---|
| `4step_chat0` vs `4step_raw` | `64` | `5.47%` | `28.91%` | **`+23.44 pp`** | `1.00e-4` | `[+12.6, +34.4] pp` | `-10.52 pp` | `suggestive` |
| `2step_chat0` vs `4step_chat0` | `64` | `28.91%` | `64.06%` | **`+35.16 pp`** | `1.00e-4` | `[+25.0, +46.1] pp` | **`+1.20 pp`** | `suggestive` |
| `2step_clean` vs `4step_ask_int` (all) | `64` | `16.41%` | `64.06%` | **`+47.66 pp`** | `2.00e-4` | `[+35.2, +60.2] pp` | **`+10.65 pp`** | `suggestive` |
| `2step_clean` vs `4step_ask_int` (`mod10`) | `32` | `21.88%` | `93.75%` | **`+71.88 pp`** | `2.00e-4` | `[+56.3, +85.9] pp` | **`+19.54 pp`** | `suggestive` |
| `4step_cot_low` vs `4step_chat0` | `16` | `25.00%` | `100.00%` | **`+75.00 pp`** | `4.88e-4` | `[+50.0, +93.8] pp` | **`+0.99 pp`** | `suggestive` |

*(Verdicts remain `suggestive` rather than `confirmed` strictly because all runs are unsealed development readouts with `hypothesis_preregistered = false`, `sealed_readout = false`.)*

---

## 6. Lane 3: Local RTX 3050 BF16 Exact-Topology Control (`mini_inkling`)

Architecture: `2,972,816` parameters, `hidden_size = 128`, `4` heads, exact 48-visit Inkling schedule (`6` prelude layers `0..5`, `12` weight-tied core layers `6..17` × `3` passes = visits `6..41`, `6` coda layers `18..23` = visits `42..47`), `block_size = 6` `block_states` archiving and block-entry `BankMixer`, cross-pass core `messages`, `final_input` depth-attention bank mixer, `final_logit_softcapping = 30.0`, exported in BF16. Trained strictly on disjoint roots (`seed=9121200`, `1,850` total steps, `804s` on RTX 3050) with **zero intermediate supervision** (`mod10` 4-step `92.6%`, `echo_start` `99.2%/100.0%`, `permutation` 4-step `11.3%` negative control).

### 6.1 Observational 12-Arm Readout Tournament (`fit -> dev`, Visit 41 Highlight)

| Readout / Translator Arm (Visit 41, `dev` `n=64` roots / `128` cases) | Params | Int. Acc (All) | Int. Acc (`mod10`) | Native Final Acc | Final `logp` |
|---|---:|---:|---:|---:|---:|
| `logit_lens` (zero-param) | `0` | `15.6%` | `21.9%` | **`56.25%`** | `-2.477` |
| `whole_coda_empty_bank` (archived contest) | `0` | `15.6%` | `21.9%` | **`56.25%`** | `-2.608` |
| `whole_coda_native_bank` | `0` | `15.6%` | `21.9%` | **`56.25%`** | `-2.609` |
| `edit_free_blend` (50:50 `logit + coda`) | `0` | `15.6%` | `21.9%` | **`56.25%`** | `-2.487` |
| `tuned_lens` (fit to native final) | `16,512` | `15.6%` | `21.9%` | **`57.03%`** | `-2.548` |
| `dense_ridge_probe` (fit to int.) | — | `10.2%` | `4.7%` | `20.31%` | `-2.217` |
| `dense_translator` (fit to int.) | `16,512` | `10.2%` | `4.7%` | `17.19%` | `-3.040` |
| `bpd_translator` (rank-16, fit to int.) | `2,176` | `10.9%` | `6.3%` | `14.06%` | `-2.856` |
| `pca_translator` (rank-16, fit to int.) | `2,176` | `8.6%` | `3.1%` | `14.06%` | `-3.020` |
| `random_source_translator` (rank-16) | `2,176` | `8.6%` | `7.8%` | `25.00%` | `-2.409` |
| `coda_compatible_translator` (rank-16, fit through frozen coda) | `4,096` | `10.2%` | `6.3%` | `21.09%` | `-2.804` |
| `coda_compatible_random_source` (rank-16) | `2,048` | `12.5%` | `9.4%` | `19.53%` | `-2.576` |

- **Pass progression & CATLOOP quotient**: Native final readout rises `34.4%` (V17; `tuned_lens` `45.3%`) → `50.8%` (V29) → `56.25%` (V41 = `72/128`, `100%` of the model's final answer already formed before coda entry), while logit-kernel residual energy drops `12.2%` (V17) → `7.1%` (V29) → `6.2%` (V41).
- **Direct replication of real Inkling-2-Mini dissociation**: All 6 intermediate-supervised translators score near chance on step-2 intermediates (the model solves commutative `mod10` in parallel without storing a linear step-2 partial sum) and **degrade native continuation from `56.25%` down to `14.1–25.0%`**. Fit 4-fold CV locked `visit = 41`, `candidate = coda_compatible_translator`, `dose = 1.0` prior to calibration access.

### 6.2 Physical Interventions (SWL01 24-Step BF16 Postcast Calibration, `gym.py score`)

Every active panel passed `0` failed deliveries, `0.0` exact prewrite cross-arm drift, `0.0` clean-vs-zero sham probability gap, and `<1%` BF16 postcast L2 dose tolerance (`max_sham = 0` on all calibration panels). Fit-split median `||donor - recip||_2` is `5.87` (V17), `11.45` (V29), and **`14.36`** (V41).

| Panel (`visit`, `dose`, direction) | Elig. / Roots | Cand Hits | `random_a` / `random_b` | Qual. `cand - rand_a` | Native `Δ nats` | Coda Int. `Δ nats` | FSI-01 `p_bonf` (Hoeff. Lo) | EvalMath Preflight (`--strict --report`) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `dev` V17 `dose=1.0` `coda_compat` | `33/64` | `1` | `1 / 0` | `+0.00 pp` | `+0.142` | `+0.170` | — | (dev pilot) |
| `dev` V29 `dose=1.0` `coda_compat` | `33/64` | `1` | `0 / 0` | `+3.03 pp` | `+0.126` | `-0.070` | — | (dev pilot) |
| `dev` V41 `dose=1.0` `coda_compat` | `33/64` | `1` | `0 / 0` | `+3.03 pp` | `+0.102` | `+0.016` | — | (dev pilot) |
| `dev` V41 `dose=14.0` `coda_compat` | `33/64` | `2` | `0 / 0` | `+6.06 pp` | `+2.105` | `+1.370` | — | (dev pilot) |
| `dev` V41 `dose=14.0` `raw_donor` | `33/64` | **`32`** | `0 / 0` | **`+96.97 pp`** | **`+6.146`** | `+0.787` | — | (dev pilot) |
| **`cal_mixed` V41 `dose=1.0` `coda_compat`** *(locked)* | `32/64` | `0` | `0 / 0` | `0.00 pp` | `+0.068` | `+0.106` | `1.000` (`-37.0 pp`) | `NO_POSITIVE_PILOT_SIGNAL` (`BLOCKED`, ITT `n=64`) |
| **`cal_mod10` V41 `dose=1.0` `coda_compat`** *(locked)* | `58/64` | `0` | `0 / 0` | `0.00 pp` | `+0.052` | `+0.012` | `1.000` (`-38.9 pp`) | `NO_POSITIVE_PILOT_SIGNAL` (`BLOCKED`, ITT `n=64`) |
| **`cal_mod10` V41 `dose=14.0` `coda_compat`** | `58/64` | `3` | `0 / 0` | `+5.17 pp` | `+2.097` | **`+1.267`** | `1.000` (`-33.7 pp`) | `PILOT_EFFECT_BELOW_FLOOR` (`BLOCKED`, ITT `n=64`) |
| **`cal_mod10` V41 `dose=14.0` `raw_donor`** | `58/64` | **`55`** | `0 / 0` | **`+94.83 pp`** | **`+6.036`** | `+0.301` | **`2.22e-16` (`+55.96 pp`)** | `ADD_FRESH_ROOTS` (ITT `n=64` `BLOCKED`: unsealed) / `CALIBRATE_SHAMS` (`n=58 < 59`) |
| **Head-to-head `raw_donor` vs `coda_compat` (`dose=14.0`)** | `58/64` | `55` vs `3` | — | **`+89.66 pp`** | — | — | **`1.78e-15` (`+50.78 pp`)** | `suggestive` (unsealed dev) |

### 6.3 Coda-Interface Localization & Unrelated Behavior Preservation (`cal_mod10`, `n=58` Qualified Roots)

| Intervention Site / Mechanism | Donor Final Recovery (`qual`) | Mean Donor `logp` | Mean `TV` vs Clean | Unrelated `QUERY_ECHO_START` Acc (`n=64`) |
|---|---:|---:|---:|---:|
| `zero_sham` / `readout_only_no_edit` | `0.0%` (`0/58`) | `-5.965` | `0.000` | `98.4%` (clean baseline) |
| `core_v17_raw_donor_dose14` | `46.6%` (`27/58`) | `-2.376` | `0.965` | — |
| `core_v29_raw_donor_dose14` | `82.8%` (`48/58`) | `-0.847` | `0.971` | — |
| `core_v41_raw_donor_dose14` | **`94.8%` (`55/58`)** | **`-0.370`** | `0.969` | **`40.6%`** (`-57.8 pp`, `TV=0.587`) |
| `core_v41_coda_compat_dose14` | `5.2%` (`3/58`) | `-4.137` | `0.564` | `76.6%` (`-21.9 pp`, `TV=0.441`) |
| `core_v41_random_dose14` | `0.0%` (`0/58`) | `-4.522` | `0.300` | `93.8%` (`-4.7 pp`, `TV=0.412`) |
| `core_v41_coda_compat_dose1` (`dev`) | `3.0%` (`1/33`) | `-5.821` | `0.024` | `98.4%` (`-1.6 pp`, `TV=0.010`) |
| `core_v41_full_last_token_swap` | `98.3%` (`57/58`) | `-0.248` | `0.934` | — |
| `coda_entry_v42_bank_only_no_state` | **`0.0%` (`0/58`)** | `-4.889` | `0.017` | — |
| `coda_entry_v42_last_state_only` | **`96.6%` (`56/58`)** | `-0.257` | `0.929` | — |
| `coda_entry_v42_full_state_no_bank` | `98.3%` (`57/58`) | `-0.254` | `0.933` | — |
| `coda_entry_v42_full_state_plus_bank` *(positive control)* | **`100.0%` (`58/58`)** | **`-0.238`** | `0.946` | — |

Within-coda layers (`v42..v47`, layers 18..23) preserve `100.0%` (`33/33` on `dev`, `58/58` on `cal_mod10`) across every layer for `full_state_plus_bank`.

---

## 7. Actionable Implications for BPD's Inkling Research Program

1. **Retire intermediate-probe rotation for native causal intervention**: Both archived real `Inkling-2-Mini` (`0/8` native continuation across all 22 intermediate translators) and `mini_inkling` (`5.2%` vs `94.8%` at matched dose `14.0`, `-89.7 pp`) prove that optimizing low-rank edits against intermediate-integer readout rotates activations off the model's native continuation manifold. Future BPD causal work should fit subspaces directly against **native continuation / Run-On / Jacobian objectives** (aligned with `arihantbansal/looped-lens-challenge` and `vedantpalit/looped-transformer-j-lens`) while tracking collateral damage on unrelated tasks.
2. **Use `2-step mod10` in native `chat0` format as the primary single-pass Inkling-2-Mini gym**: Real `Inkling-2-Mini` hits `85.9%` exact / `73.4%` joint clean+donor eligibility on `2-step mod10` (`128` disjoint roots) vs `0%` joint on `4step_raw` and `0%` joint on `4-step permutation`. Fix `collect_readouts.py`'s contextual digit tokenization (`(prompt + " ") + d` or chat template) before any future native weight/hook evaluation.
3. **Calibrate physical doses to natural pass-displacement norms, not `L2 = 1.0`**: `dose = 1.0` is `<1%` of `Inkling-2-Mini`'s `~250` pass-2→3 displacement and `~7%` of `mini_inkling`'s `14.36` displacement, guaranteeing near-zero discrete flips regardless of direction quality. Calibrate target dose as a declared fraction (`0.25×, 0.5×, 1.0×`) of `fit`-split `||donor - recip||_2` and enforce unrelated-task specificity floors.
4. **Target `mlp_in` / `block_states` + Pass 2→3 rotation geometry**: When full native hooks are next run on `Inkling-2-Mini` (e.g., via local multi-GPU / hosted weights), test `mlp_in` (post-depth-attention block mix, `albertlieyingadrian/steerlab`) across the `75.7°` Pass 2→3 rotation boundary rather than single-token pre-layer `act_in` alone.
5. **Respect EvalMath 59+ qualified-root sham calibration before any confirmation release**: Even with `n=64` roots, `90.6%` joint eligibility yielded `58` qualified roots — one short of the `59`-root minimum for a 95/95 nonparametric sham tolerance bound. Future development calibration splits should budget `>= 80` roots so the qualified subset comfortably clears `>= 59` without post-hoc expansion.

---

## 8. Reproducibility, Runtime, and Verification

- **Unit & contract tests**: `test_gym.py` (`7/7`) + `test_inkling_coda_suite.py` (`3/3` with PyTorch; `1/1` pure-stdlib in Python 3.11/3.12 CI with torch tests cleanly skipped) pass with zero errors.
- **Original 8 preparation files**: Unmodified (`SHA256SUMS` lines 1–8 identical to base commit `0de5d99`); all new scripts, `REPORT.md`, and sanitized `results/` receipts are appended to `SHA256SUMS` with LF line endings enforced via `.gitattributes`.
- **Runtimes**: Retrospective audit `<5s`; 800 live Tinker evaluations `~345s` (`$0.00`); `mini_inkling` training + polish `804s` (RTX 3050 CUDA); 12-arm readout tournament `264s`; each 64-root 7-arm physical panel `~9.5s`; coda localization `~118s`.
- **Next action**: If BPD later runs local/cloud weight-hook experiments on pretrained `Inkling-2-Mini`, apply the fixed `chat0` `2-step mod10` gym, natural-fraction SWL01 dose calibration, and native-continuation-aligned factored subspace steering on `>= 80` fresh development roots before requesting separate confirmation authorization.
