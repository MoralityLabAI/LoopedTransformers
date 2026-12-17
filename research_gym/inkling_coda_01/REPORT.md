# INK-CODA-01: Coda Compatibility and LoopedLens Retrospective

- **Study ID**: `INK-CODA-01`
- **Repository / Branch**: `MoralityLabAI/LoopedTransformers` (`research/inkling-coda-01-20261212`, base `0de5d99366d5007892491e1cec9412ed800ee1b7`)
- **Pinned External Sources**:
  - `MoralityLabAI/BPD` archive: `18b225b28ee2f058ab0984e5384680b34538f0c7` (`paired.jsonl` git blob `4450f30cbef8a4bbe0adb0c64934be9219c3b0e6`)
  - `EvalMath` power & FSI-01: `814bc8f4bdac895f13c2811a204ba711503b8516`
  - Official NDIF starter: `c595881e163230ac91a2503c9505d8c32b72a154`
  - HuggingFace `thinkingmachines/Inkling-2-Mini` config/tokenizer revision: `5703cc202c340ac1bfcaa761345d5fd4cfc1d21c`
- **API Spend**: `$0.00` (`2,080/2,080` live calls OK across Phases 1–3 on free hosted `thinkingmachines/Inkling-2-Mini:peft:65536:free` via Thinking Machines Tinker + local RTX 3050 Laptop 4 GiB)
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

- **Unit & contract tests**: `test_gym.py` (`7/7`) + `test_inkling_coda_suite.py` (`7/7` with PyTorch; `3/3` pure-stdlib in Python 3.11/3.12 CI with torch tests cleanly skipped) pass with zero errors.
- **Original 8 preparation files**: Unmodified (`SHA256SUMS` lines 1–8 identical to base commit `0de5d99`); all Phase 1–3 scripts, `REPORT.md`, and sanitized `results/` receipts are sealed in `SHA256SUMS` with LF line endings enforced via `.gitattributes`.
- **Runtimes**: Retrospective audit `<5s`; 800 Phase 1 + 576 Phase 2 + 704 Phase 3 live Tinker evaluations `~603s` (`$0.00` total); `mini_inkling` training + polish `804s` (RTX 3050 CUDA); 12-arm readout tournament `264s`; Phase 2 Jacobian/Run-On fitting `454s`; Phase 3 4-visit gate/Jacobian/early-adapter + 7 `cal128` panels `~15 min` total.
- **Next action**: Phase 3 (`v41_act_in / gate_multicontrol_sharp + jacobian_native_r16`, `n_qual = 117 >= 93`) cleared every statistical, power, and 1-outlier-tolerant sham gate (`EvalMath = SEAL_FRESH_CONFIRMATION`, `BLOCKED` solely on `heldout_sealed = false`). The next authorized step (if/when confirmation is requested) is either (a) opening a separately generated sealed confirmation cohort on `mini_inkling` or (b) porting the exact `16D` native Jacobian + orthogonal internal-state multi-control gate recipe onto live weight hooks of pretrained `thinkingmachines/Inkling-2-Mini` using `gym_2step_mod10.py` + `collect_readouts_v2.py` (`>= 192` symmetric-width roots).

---

## 9. Phase 2: Production `2-Step mod10` `chat0` Gym, Tokenizer Fix, & Native-Continuation Factored Steering

Following Phase 1 (`4ce8d8aa`), Phase 2 executed all three concrete follow-on deliverables on the same development branch (`confirmation_authorized = false`, `$0.00` API spend, zero NDIF): (1) building the production `2-step mod10` `chat0` + unrelated `echo_start` gym (`gym_2step_mod10.py`) and fixing `collect_readouts.py`'s contextual digit tokenizer bug (`collect_readouts_v2.py`), validated live across 192 fresh disjoint roots (`576` calls) on hosted `Inkling-2-Mini`; (2) replacing intermediate-supervised coda rotation with native-continuation analytic Jacobian, Run-On, and BPD echo-nullspace factored steering across `v41_act_in`, `v42_coda_in_mix` (`mlp_in`), `V17`, and `V29` (`native_steering.py`); and (3) expanding the development calibration split to `96` disjoint roots (`calibration_mod10_96`, `n_qual = 89 >= 59`) to clear EvalMath's calibrated 95/95 nonparametric sham threshold.

### 9.1 Tokenizer v2 Verification & Live `$0.00` Hosted `Inkling-2-Mini` `2-Step mod10` Sizing Law (`Lane 2`)

- **Pinned tokenizer verification (`results/phase2/tokenizer_v2_verification.json`)**: Against HF `thinkingmachines/Inkling-2-Mini` (`5703cc202c340ac1bfcaa761345d5fd4cfc1d21c`), `collect_readouts_v2.py` reproduced the exact original `collect_readouts.py` bug (`prompt + " 0"` adds `2` tokens `[220, 15]`) and verified that both `chat0` (`prefix_len = 90`) and `raw_spaced` (`prefix_len = 76`) yield identical single-token contextual digits `[15..24]`.
- **Disjoint 2-step `mod10` gym (`gym_2step_mod10.py`)**: Uses positive non-multiple-of-10 addends `k1, k2 in {1..29} \ {10, 20}` (`729` unique positive bijective structures, avoiding both the 81-root ceiling of `{1..9}^2` and negative-modulo ambiguity). Three disjoint 96-root splits (`fit_2step_96` seed `9121301`, `dev_2step_96` seed `9121302`, `cal_2step_96` seed `9121303`; `0` pairwise root/prompt overlaps in `results/split_overlap_audit.json`) leave `441` unused structures for future sealed cohorts.
- **Live hosted `Inkling-2-Mini` (`576/576` OK, `0` failed, `$0.00`, `results/phase2/tinker_p2_pooled_summary.json`)**:

| Live `Inkling-2-Mini` Split (`chat0`) | Roots / Live Calls | `2-step` Exact | Joint Clean+Donor Eligible | Unrelated `echo_start` | Triple Qualified (`>= 59`?) |
|---|---:|---:|---:|---:|---|
| `dev_2step_96` (`seed=9121302`) | `96 / 288` | `78.6%` (`151/192`) | **`64.6%` (`62/96`)** | **`100.0%` (`96/96`)** | **`62/96` (`True`)** |
| `cal_2step_96` (`seed=9121303`) | `96 / 288` | `71.9%` (`138/192`) | `57.3%` (`55/96`) | **`100.0%` (`96/96`)** | `55/96` (`False`) |
| **Pooled (`dev` + `cal`)** | **`192 / 576`** | **`75.3%` (`289/384`)** | **`60.9%` (`117/192`)** | **`100.0%` (`192/192`)** | `117/192` |

- **Addend-magnitude effect & empirical sizing law**: Pooled across 192 roots, symmetric addend widths outperform mixed widths (`both_2digit`: `82.3%` exact / `72.0%` joint, `n=82`; `both_1digit`: `76.2%` / `66.7%`, `n=21`; `one_2digit`: `68.5%` / `49.4%`, `n=89`). At `p_joint = 0.6094`, a 96-root split has only `50.3%` probability of reaching `>= 59` qualified roots (explaining `62/96` vs `55/96`). Budgeting **`>= 128` roots** gives `P(Bin(128, 0.6094) >= 59) = 99.98%`, while clearing `n >= 93` qualified roots (needed for a 1-outlier-tolerant 95/95 nonparametric sham bound; §9.3) requires **`>= 192` roots** (`P(Bin(192, 0.6094) >= 93) = 99.98%`).

### 9.2 Monotonic Pass-Depth Subspace Convergence & Coda-Entry Conservation Law (`Lane 3`)

On `mini_inkling`, computing exact analytic `10 x 128` digit-logit Jacobians (`J_fin` for `QUERY_FINAL`, `J_echo` for `QUERY_ECHO_START`) on the 32 disjoint `fit` `mod10` roots across all three core loop passes and coda entry (`results/phase2/jacobian_geometry.json`, `results/phase2/early_visit_separability.json`) reveals a **monotonic pass-depth subspace collapse** into a shared 11D digit-output channel:

| Site (Loop Depth) | Median `\|\|Δ\|\|_2` | `k_echo95` | Median `∠(J_fin, J_echo)` | `fit` Δ Energy in `J_fin` (`r=16`) | `fit` Δ Energy in `ker(J_echo)` | `dev` 1× `jacobian_r16` Xfer / Echo | `dev` 1× `bpd_nullspace_r16` Xfer / Echo |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v17_act_in` (Pass 1) | `6.08` | `9` | **`20.65°`** | `86.2%` | **`39.9%`** (`32.9%` in `r=16`) | `40.6%` / `40.6%` | **`15.6%`** / `84.4%` |
| `v29_act_in` (Pass 2) | `11.77` | `10` | **`14.17°`** | `91.6%` | **`18.8%`** (`13.5%` in `r=16`) | `93.8%` / `21.9%` | **`9.4%`** / `87.5%` |
| `v41_act_in` (Pass 3) | `14.03` | `11` | **`9.22°`** | `95.8%` | **`5.5%`** (`3.0%` in `r=16`) | `96.9%` / `31.2%` | **`0.0%`** / `93.8%` |
| `v42_coda_in_mix` (`mlp_in`) | `10.67` | `11` | **`9.10°`** | `95.6%` | **`5.8%`** (`3.1%` in `r=16`) | `90.6%` / `56.2%` | **`0.0%`** / `100.0%` |

- **Mechanistic conservation law**: From Pass 1 (`V17`) to Coda Entry (`V41`/`V42`), median `∠(J_fin, J_echo)` narrows monotonically from `20.65°` to `9.10°` while donor-recipient displacement energy orthogonal to `J_echo` shrinks **7.3×** (`39.9% -> 5.5%`). Exact `90.0°` BPD echo-nullspace projection (`U_bpd_quotient_r`, verified `min_angle = 90.0°`, `overlap = 0.0`) still transfers `15.6%` at `V17` (while preserving `84.4%` echo), drops to `9.4%` at `V29`, and hits **`0.0%`** at `V41`/`V42`. By coda entry, the final-digit and echo-digit readouts share the same 11D output subspace, imposing an architectural trade-off on **any input-independent additive vector**: removing `span(J_echo)` guarantees echo preservation (`99.0%`) at the cost of `100%` transfer loss, while retaining `span(J_fin)` matches full-128D transfer (`92.1%`) in 16 dimensions (`8×` compression) with inevitable echo interference. Decoupling transfer from unrelated-task interference therefore requires either **context/query-gated steering** or **earlier-pass (`V17`/`V29`) factored interventions**.

### 9.3 96-Root Disjoint Calibration (`n_qual = 89 >= 59`), `gym.py score`, EvalMath, & FSI-01 (`Lane 3`)

All six 96-root `calibration_mod10_96` (`seed=9121207`, `0` overlap with all `4,384` prior roots) panels executed with `0` failed deliveries, `0.0` prewrite drift, `0.0` clean-sham gap, `100%` BF16 dose compliance within `<1%`, and `n_qual = 89/96` (`n_triple = 89/96`, clearing EvalMath's `>= 59` threshold with `order_statistic_rank = 89`; `results/phase2/cal96_panels_summary.json`, `results/phase2/evalmath_p2_summary.json`):

| `cal96` Panel (`site`, `method`, dose) | Cand Xfer (`n=89`) | `rand_a` / `rand_b` | Echo Acc (`n=96`) | Joint (`n=89`) | Raw Comparator Xfer / Echo | FSI-01 `p_bonf` (Hoeff. Lo) | EvalMath `--strict` (`rank=89`, `sham_q95`) |
|---|---:|---:|---:|---:|---:|---|---|
| `v42` `runon_native_r16` `0.25×` (`2.67`) *(locked `<=5pp` gate)* | `2.2%` (`2/89`) | `0 / 0` | `100.0%` (`96/96`) | `2.2%` | `4.5%` / `100.0%` | `1.000` (`-30.6 pp`, `inconclusive`) | `PILOT_EFFECT_BELOW_FLOOR` (`q95=0.0`, `floor=0.05`) |
| `v41` `runon_native_r16` `0.25×` (`3.51`) | `3.4%` (`3/89`) | `0 / 0` | `97.9%` (`94/96`) | `3.4%` | `10.1%` / `97.9%` | `1.000` (`-29.4 pp`, `inconclusive`) | `PILOT_EFFECT_BELOW_FLOOR` (`q95=0.0`, `floor=0.05`) |
| **`v41` `jacobian_native_r16` `0.75×` (`10.52`)** | **`92.1%` (`82/89`)** | `1 / 0` | `62.5%` (`60/96`) | **`56.2%`** | `92.1%` / `62.5%` | **`1.04e-22` (`+58.2 pp`, `suggestive`)** | `TARGET_BELOW_EFFECT_FLOOR` (`q95=1.0`, `1/89` sham flip!) |
| **`v42` `jacobian_native_r16` `1.00×` (`10.67`)** | **`84.3%` (`75/89`)** | **`0 / 0`** | `64.6%` (`62/96`) | `52.8%` | `84.3%` / `64.6%` | **`3.18e-22` (`+51.5 pp`, `suggestive`)** | **`ADD_FRESH_ROOTS` (`q95=0.0`, `floor=0.05`, `BLOCKED`: unsealed)** |
| `v41` `runon_factored_r16` `1.00×` (`14.03`) | `76.4%` (`68/89`) | `2 / 0` | `55.2%` (`53/96`) | `42.7%` | `95.5%` / `52.1%` | **`2.81e-18` (`+41.4 pp`, `suggestive`)** | `TARGET_BELOW_EFFECT_FLOOR` (`q95=1.0`, `2/89` sham flips!) |
| `v42` `bpd_echo_nullspace_r16` `1.00×` (`10.67`) | **`0.0%` (`0/89`)** | `0 / 0` | **`99.0%` (`95/96`)** | `0.0%` | `84.3%` / `64.6%` | `1.000` (`-32.8 pp`, `inconclusive`) | `NO_POSITIVE_PILOT_SIGNAL` (`q95=0.0`, `floor=0.05`) |

Key Phase 2 statistical & methodological findings:
1. **`8×`-compressed native Jacobian steering matches full-128D transfer (`+86.9 pp` over Phase 1's coda translator)**: On `gym.py score`-verified `physical_cal96_v41_jacobian_075x.jsonl`, 16D `jacobian_native_r16` hits `92.1%` (`82/89`) transfer (`native_cand_vs_rA = +91.01 pp`, `native_Δ = +5.814 nats`), tying full-128D `raw_donor_comparator` (`92.1%` / `62.5%` echo / `56.2%` joint) while outperforming Phase 1's intermediate-supervised `coda_compatible_translator` (`5.2%`) by `+86.9 pp`.
2. **Head-to-head FSI-01 verification of the coda-entry conservation law**: Across the same 96 roots, `v41_jacobian_075x` beats `v42_bpd_nullspace_1x` by **`+92.13 pp`** on transfer (`82/89` vs `0/89`, `p_bonf = 2.48e-24`, Hoeffding lower `+59.33 pp`), while `v42_bpd_nullspace_1x` beats `v41_jacobian_075x` by **`+36.46 pp`** on unrelated echo preservation (`95/96` vs `60/96`, `p_bonf = 3.49e-10`, Hoeffding lower `+4.88 pp`).
3. **Honest negative on strict `<= 5 pp` low-dose lock**: Requiring `<= 5 pp` echo drop on `dev` forced the selector down to `0.25×` dose (`v42_coda_in_mix / runon_native_r16`, `dose = 2.67`), which preserved `100.0%` echo on `cal96` but yielded only `2.2%` (`2/89`) transfer (FSI-01 `inconclusive`, EvalMath `PILOT_EFFECT_BELOW_FLOOR`) — confirming there is no low-dose free lunch at coda entry.
4. **EvalMath 95/95 binary sham-outlier cliff (`v41` vs `v42` `mlp_in`)**: At `n = 89` qualified roots, the nonparametric 95/95 order statistic is `k = 89` (the sample maximum!). Consequently, **just 1 out of 89** roots having `|random_b - random_a| = 1` on `cal96_v41_jacobian_075x` (and `2/89` on `cal96_v41_runon_factored_1x`) drove `upper_sham_quantile = 1.0`, triggering `TARGET_BELOW_EFFECT_FLOOR`. By contrast, `v42_coda_in_mix` (`mlp_in`) had **0/89** binary sham flips (`upper_sham_quantile = 0.0`, `floor = 0.050`, clearing the sham gate cleanly with `PILOT_SIGNAL_ABOVE_FLOOR`). For binary root metrics, tolerating even a single sham flip (`k = n - 1`) under 95/95 nonparametric calibration requires **`n >= 93` qualified roots** (since `1 - (0.95^n + n * 0.05 * 0.95^(n-1)) >= 0.95` first holds at `n = 93`).

---

## 10. Phase 3: Breaking the Coda-Entry Conservation Law via Orthogonal Internal-State Gating, Falsification of Ungated Early-Pass Factoring, & Prospective 192-Root Live Validation

Following Phase 2 (`538dffff`), Phase 3 directly tested the two hypothesized escape hatches from the coda-entry shared-channel conservation law (`gated_and_early_steering.py`), expanded local development calibration to `128` strictly disjoint roots (`calibration_mod10_128`, `seed=9121208`, `n_qual = 117 >= 93`), and prospectively validated the `192`-root sizing law plus dual unrelated specificity controls live on `$0.00` hosted `thinkingmachines/Inkling-2-Mini` (`cal_2step_192`, `seed=9121304`, `704/704` OK, `0` failed; cumulative `2,080/2,080` OK, `$0.00` spend, `confirmation_authorized = false`).

### 10.1 Prospective 192-Root Live Hosted `Inkling-2-Mini` Replication & Compulsive-Addition Discovery (`Lane 2`)

- **Prospective sizing-law replication (`results/phase3/tinker_cal_2step_192_summary.json`, `tinker_pooled_384_2step_summary.json`)**: On `192` brand-new disjoint `2-step mod10` roots (`0` overlap with all `288` prior 2-step roots, leaving `249/729` unused), hosted `Inkling-2-Mini` scored `75.8%` (`291/384`) exact, **`62.0%` (`119/192`) joint** (vs Phase 2's predicted `60.9%`), and **`100.0%` (`192/192`) `echo_start`**, yielding **`119/192` triple-qualified roots** — cleanly clearing BOTH `>= 59` and **`>= 93`** (`+26` roots margin).
- **384-root pooled symmetry law**: Across all `384` disjoint `2-step mod10` roots (`768` task cases + `384` `echo_start` cases), `echo_start` is **`384/384 (100.0%)`**, and Phase 2's addend-width symmetry effect replicated cleanly out-of-sample: `both_1digit` (`n=48`) = **`81.3%` exact / `68.8%` joint**; `both_2digit` (`n=163`) = **`80.1%` / `68.7%` joint**; vs asymmetric `one_2digit` (`n=173`) = **`69.7%` / `52.6%` joint** (`-16.1 pp` joint penalty solely for mixed 1-digit/2-digit addends).
- **Dual unrelated specificity controls & compulsive modular addition (`results/phase3/tinker_p3_secondary_controls.json`)**:
  - Clean second unrelated control (`(start + 1) mod 10`, ignoring the two steps, `n=64`): **`93.8%` (`60/64`)** exact (`0` failed, `9.3s`, `$0.00`), establishing a second verified high-accuracy specificity control alongside `echo_start` (`100.0%`).
  - **Compulsive-operator failure mode on `step2_units`** (`"ignore the starting digit and step 1, and repeat only the units digit of the number added in Step 2"`, `n=64`): scored only **`3.1%` (`2/64`)** exact — and diagnostic audit proved **`64/64 (100.0%, other = 0)`** of outputs were compulsive modular additions (`41/64` `(k1 + k2) mod 10`, `19/64` exclusive `(start + k2) mod 10`, `2/64` full `(start + k1 + k2) mod 10`, plus `2/64` where `start = 0` made `(start + k2) mod 10 == k2 mod 10`). Whenever a single-pass prompt queries `"Step 2"`, `Inkling-2-Mini` cannot suppress the `add` operator circuit.

### 10.2 Orthogonal Control / Multiplexed Output Geometry & Falsification of Ungated Early-Pass Factoring (`Lane 3`)

- **Orthogonal Control / Multiplexed Output Architecture (`results/phase3/phase3_geometry_audit.json`)**: Across loop passes on `mini_inkling`, while the digit-readout subspaces collapse monotonically (`∠(J_fin, J_echo)` = **`21.44° (V17) -> 15.43° (V29) -> 9.22° (V41) -> 9.10° (V42)`**), the task/horizon context separator `w_multi` (129-param linear hyperplane fitted solely on `fit` hidden states) moves **away** from the digit channel and remains nearly orthogonal to BOTH `J_fin` and `J_echo`:

| Site | `∠(J_fin, J_echo)` (Digit Channel) | `∠(w_bin, J_fin)` (Query-Only) | `∠(w_multi, J_fin)` (Task+Horizon) | `∠(w_multi, J_echo)` | `fit` Δ Energy in `ker(J_echo)` |
|---|---:|---:|---:|---:|---:|
| `v17_act_in` (Pass 1) | `21.44°` | `24.55°` | **`63.60°`** | `66.57°` | `28.0%` |
| `v29_act_in` (Pass 2) | `15.43°` | `38.18°` | **`79.41°`** | `72.86°` | `14.4%` |
| `v41_act_in` (Pass 3) | `9.22°` | `53.86°` | **`76.43°`** | `76.48°` | `5.5%` |
| `v42_coda_in_mix` (`mlp_in`) | `9.10°` | `47.51°` | **`74.44°`** | `73.29°` | `5.8%` |

- **Decisive falsification of ungated early-pass / multi-pass linear factoring (`results/phase3/phase3_dev_benchmark.json`)**: Across all **31** ungated `V17`, `V29`, and simultaneous `V17+V29` configurations swept on `dev` (`bpd_nullspace_r16`, `bpd_raw_null`, `runon_factored_v17`, `runon_factored_v29`, `runon_factored_v17_v29`, and `strongkl` over `0.5×..2.5×` doses), **not a single ungated early/multi-pass method exceeded `9.4%` (`3/32`)** quad-joint (`transfer AND mod10_echo AND perm_echo AND mod10_2step`), and even `transfer AND mod10_echo` peaked at `18.8%` (`6/32`)! Even though `runon_factored_v17_v29` drove `fit` CE+KL loss down to `0.0851` (nearly `5×` lower than Phase 2's `V41` `0.398`), on held-out `dev` roots input-independent early pushes amplify nonlinearly through the remaining recurrent passes into `mod10_echo` (`40.6%`), `perm_echo` (`50.0%`), and `mod10_2step` (`62.5%`).
- **Adversarial OOD gate audit on `dev` (ZERO prompt/token access — purely from 128D `h`, `results/phase3/sharp_gate_audit.json`)**:
  - `gate_binary_echo` (fitted ONLY on `mod10_4step_final` vs `mod10_4step_echo`): blocks `mod10_echo` (`g = 0.075`) and generalizes zero-shot to unseen-family `perm_echo` (`100.0%` preserved), **but false-positive fires (`g = 0.966–0.988`) on adversarial same-query-token `mod10_2step_final` and `perm_4step_final`**, proving it detects the query-mode token rather than task/horizon state.
  - `gate_positive_manifold_ood` (ZERO negative examples; 10D PCA orthogonal residual): **honest negative** (`g = 0.951–0.989` on all 4 controls!) because digit-output variation (`||Δ|| ≈ 14.0`, `99.1%` variance in 10D) dwarfs the orthogonal task-context shift.
  - `gate_multicontrol_sharp` (`l2_reg = 1e-4` strictly on `fit`, 129 params): achieves **perfect `1.000` AUROC separation** across all 5 held-out `dev` distributions (`target`: `mean = 0.988`, `min = 0.891`; `mod10_echo`: `0.009`; `perm_echo`: `0.0004`; `mod10_2step`: `0.0095`; `perm_final`: `0.0090` at `V41`).

### 10.3 128-Root Disjoint Calibration (`n_qual = 117 >= 93`), `EvalMath = SEAL_FRESH_CONFIRMATION`, & FSI-01 (`Lane 3`)

On `calibration_mod10_128` (`seed=9121208`, `0` overlap with all `4,480` prior roots; `n_qual = 117/128`, `n_quad = 115/128`, `0` failed deliveries, `0.0` prewrite & clean-sham drift; `results/phase3/cal128_panels_summary.json`, `results/phase3/evalmath_p3_summary.json`), internal-state multi-control gating **breaks the Phase 2 conservation bound completely**:

| `cal128` Panel (`site`, `gate`, `jacobian_native_r16`) | Cand Xfer (`n=117`) | `rA / rB` (Worst Sham) | `mod10` Echo (`n=128`) | `perm` Echo (`n=128`) | Adv. `2-step` (`n=128`) | Quad Joint (`n=115`) | FSI-01 `p_bonf` (Hoeff. Lo) | EvalMath `--strict` (`n=117`, **`rank=116`**) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| *(Comparator)* Ungated `raw_donor` (`V41`, `0.75×`) | `93.2%` | — | `50.8%` | `78.9%` | `75.0%` | `35.7%` | — | — |
| **`v41` `gate_multicontrol_sharp` (`0.75×`, `10.52`)** | **`93.2%` (`109/117`)** | `1 / 1` (`0.0`) | **`98.4%`** | **`100.0%`** | **`98.4%`** | **`92.2%` (`106/115`)** | **`7.40e-32` (`+61.7 pp`)** | **`SEAL_FRESH_CONFIRMATION`** (`q95=0.0`, `BLOCKED`: unsealed) |
| **`v42` `gate_multicontrol_sharp` (`1.00×`, `10.67`)** | **`88.9%` (`104/117`)** | `0 / 1` (`1.0`) | **`98.4%`** | **`100.0%`** | **`98.4%`** | **`87.8%` (`101/115`)** | **`1.18e-30` (`+58.3 pp`)** | **`ADD_FRESH_ROOTS`** (**`q95=0.0` despite `worst=1.0`!**) |
| `v41` `gate_multicontrol_linear` *(soft `l2=1e-2`)* | `76.1%` (`89/117`) | `1 / 1` (`1.0`) | `93.0%` | `100.0%` | `97.7%` | `68.7%` | `7.76e-26` (`+44.6 pp`) | `TARGET_BELOW_EFFECT_FLOOR` (`2/117` sham flips -> `q95=1.0`) |
| `v42` `gate_multicontrol_linear` *(soft `l2=1e-2`)* | `69.2%` (`81/117`) | `0 / 0` (`0.0`) | `93.8%` | `100.0%` | `97.7%` | `62.6%` | `9.93e-24` (`+38.6 pp`) | `ADD_FRESH_ROOTS` (`q95=0.0`, `BLOCKED`: unsealed) |
| `v42` `gate_binary_echo` *(query-only control)* | `80.3%` (`94/117`) | `0 / 2` (`1.0`) | `99.2%` | `100.0%` | **`78.1%`** | `60.9%` | `1.21e-27` (`+49.7 pp`) | `TARGET_BELOW_EFFECT_FLOOR` (`2/117` sham flips -> `q95=1.0`) |
| `v41` `gate_positive_manifold_ood` *(0 negatives)* | `93.2%` (`109/117`) | `2 / 1` (`1.0`) | `55.5%` | `78.9%` | `74.2%` | `40.0%` | `1.48e-31` (`+60.8 pp`) | `SEAL_FRESH_CONFIRMATION` (`q95=0.0` despite `1/117` sham!) |
| `v42` `gate_positive_manifold_ood` *(0 negatives)* | `88.9%` (`104/117`) | `1 / 2` (`1.0`) | `59.4%` | `82.8%` | `79.7%` | `43.5%` | `2.37e-30` (`+57.4 pp`) | `ADD_FRESH_ROOTS` (`q95=0.0` despite `1/117` sham!) |

Head-to-head Phase 3 FSI-01 & methodological takeaways (`results/phase3/evalmath_p3_summary.json`):
1. **Breaking the conservation law with zero transfer loss**: `v41 / gate_multicontrol_sharp` matches full-128D ungated `raw_donor` transfer identically (`93.2%` vs `93.2%`, `0.0 pp` loss) while beating `raw_donor` by **`+47.66 pp`** on `mod10_echo` (`98.4%` vs `50.8%`, `p_bonf = 1.67e-16`, Hoeffding lower `+18.39 pp`), **`+23.44 pp`** on adversarial same-query-token `mod10_2step` (`98.4%` vs `75.0%`, `p_bonf = 1.84e-07`), and **`+56.52 pp`** on quad-joint simultaneous success (`92.2%` vs `35.7%`, `p_bonf = 6.51e-19`, Hoeffding lower `+25.65 pp`). `v42` (`mlp_in`) replicates the breakthrough (`88.9%` transfer, `98.4%` echo, `100.0%` `perm_echo`, `98.4%` 2-step, **`+49.57 pp`** quad-joint vs `raw_donor`, `p_bonf = 1.67e-16`), and beats `v42 / gate_binary_echo` by **`+20.31 pp`** on adversarial `mod10_2step` (`98.4%` vs `78.1%`, `p_bonf = 2.59e-06`).
2. **Exact empirical proof of 1-outlier-tolerant 95/95 sham calibration (`n = 117 >= 93`, `rank = 116`)**: On `cal128_v42_multicontrol_sharp`, `cal128_v41_manifold_ood`, and `cal128_v42_manifold_ood`, `1/117` binary sham flip gave `observed_worst_sham = 1.0`, yet `order_statistic_rank = 116` kept **`upper_sham_quantile = 0.0` (`floor = 0.050`)**, whereas `2/117` flips (`cal128_v42_binary_echo`, `cal128_v41_multicontrol`) still triggered `upper_sham_quantile = 1.0`. Notably, `cal128_v41_multicontrol_sharp` cleared every statistical, power, and sham gate cleanly (`EvalMath = SEAL_FRESH_CONFIRMATION`, blocked solely on `heldout_sealed = false`).
3. **Continuous-gate SWL01 dose contract nuance**: On `cal128_v41_multicontrol_sharp`, `90/117` qualified roots satisfied `g(h) >= 0.99` (passing `gym.py score`'s strict `<1%` fixed-dose tolerance with `cand_vs_rA = +90.0 pp`), while `27/117` roots had `g(h) in [0.90, 0.99)`. For strict fixed-dose `<1%` contract compliance on target inputs while retaining `0.0` dose on controls, a `fit`-calibrated Schmitt/step gate (`g >= 0.5 -> 1.0, g < 0.5 -> 0.0` around `w_multi^T h + b = 0`, where `dev` AUROC is `1.000`) is directly implied by these measurements.
