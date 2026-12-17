# LCD-14: Certificate-conditioned reasoning and local repair

**Repository / Branch:** `MoralityLabAI/LoopedTransformers` PR #439 (`research/lcd-01-signed-spectral-loopcd`), continuing from frozen LCD-13 commit `09d381482befe6fc916e0214b4c02fcfcd1b3911`.
**Model & Budget:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` (Tinker Native SDK `0.41.0`, free tier only, paid spend `$0.00`).
**Preservation & Isolation:** All LCD-12 (`inky_qual_20261201/`) and LCD-13 (`lcd13_20261201/`) receipts remain untouched. All **672 prior tasks** were excluded (`leakage_ok: true`). Lean 4.34.1 propositions are grouped by underlying theorem/proof structure across **26 kernel-certified disjoint structures** (`14` train / `6` unseen dev / `6` unseen confirm300; `26/26` golds pass, `130/130` distractors rejected; `lean_structure_disjoint: true`).

**Epistemic boundaries:** No native Layer-11/Layer-17 activation access or FP-Solve weight repair exists on the Tinker API. Every prompt token, completion token, repair call, verifier call (count and CPU ms), and wall second is charged in full. Raw wrong proposals are reported separately from accepted invalid certificates (`0` for all verifier-gated policies).

---

## Stage A & Stage B: Certificate Curriculum and Adapter Training

- **Stage A curriculum** ([`suite_manifest.json`](lcd14_20261202/suite_manifest.json), root bases `train: 71M+`, `dev: 72M+`, `confirm300: 73M+`):
  - `train` (`320` fresh roots): `128` Storyworld (compact transition certificates, legal action masks, reachable subgoals, finite-BFS unreachability invariants) + `128` Lean tactics (14 train structures: goal transforms, premise preconditions, kernel-valid transitions) + `64` 4-family replay (`16` each of `boolean_world_repair`, `pointer_chase`, `bpd_nullspace`, `recurrent_stopping`).
  - Collected `192` baseline `lcd13_concise_sft` rollouts on `train` (`52` real failures across Storyworld, Lean, Boolean, Recurrent) to build non-leaking localized repair pairs (`earliest invalid transition` / `Lean 4.34.1 kernel rejection` only — never exposing answers).
- **Stage B rank-8 LoRA SFT** ([`stage_b_train_receipt.json`](lcd14_20261202/stage_b_train_receipt.json)):
  - Initialized from LCD-13 concise SFT (`tinker://7c39ad32-9730-5a2d-84be-4437aade1f60:train:0/weights/lcd13-concise-sft-r8`); ordinary `cross_entropy` SFT only (no unclipped `importance_sampling` RL).
  - `460` training examples across 3 target types: `320` verified compact certificates, `116` localized failed-certificate repairs, `24` explicit abstention / `ACQUIRE_EVIDENCE` targets (`mean_target_comp_tokens = 138.03`).
  - `28` optimizer steps (`batch_size=16`, `lr=8e-5`, `203,299` train tokens, `752.6 s`, `$0.00`).
  - **Saved sampler URI:** `tinker://7d28f130-71c8-5044-b9ca-25134fc1ceea:train:0/sampler_weights/lcd14-cert-r8-s28-sampler`.

---

## Stage C & Stage D: Local Repair Controller, Actual Cumulative Budgets & CPU LDT Distillation

Evaluated on `48` fresh LCD-14 dev roots (`8` × 6 families; Lean on 6 completely unseen structures) under **actual cumulative completion-token budgets `384`, `640`, and `1024`** ([`stage_c_dev_summary.json`](lcd14_20261202/stage_c_dev_summary.json)):

| Actual Cum. Cap | Arm | Exact / 48 | Raw1 Wrong | Acc. Inv. | Rep/FB Calls | Cum. Comp Tok | Total Prompt+Comp | Rep/FB Comp Tok | Exact / 1k Comp | Wall Sum (s) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 384 | `lcd13_frozen_routed` | 27 (56.2%) | 3 | 0 | 3 | 13,744 | 23,885 | 724 | 1.964 | 227.2 |
| 384 | `lcd14_cert_alone` | 31 (64.6%) | 3 | 0 | 0 | 11,222 | 20,494 | 0 | 2.762 | 272.6 |
| 384 | `lcd14_cert_repair1` | 32 (66.7%) | 3 | 0 | 3 | 11,574 | 22,094 | 352 | 2.765 | 240.6 |
| 384 | `lcd14_cert_repair2` | 32 (66.7%) | 3 | 0 | 5 | 11,788 | 23,486 | 566 | 2.715 | 231.2 |
| 640 | `lcd13_frozen_routed` | 36 (75.0%) | 6 | 0 | 6 | 17,892 | 28,772 | 2,026 | 2.012 | 318.8 |
| 640 | `lcd14_cert_alone` | 44 (91.7%) | 3 | 0 | 0 | 13,200 | 22,472 | 0 | 3.333 | 232.1 |
| 640 | `lcd14_cert_repair1` | 45 (93.8%) | 3 | 0 | 3 | 13,552 | 24,072 | 352 | 3.321 | 234.9 |
| **640** | **`lcd14_cert_repair2`** | **46 (95.8%)** | **3** | **0** | **5** | **13,827** | **25,525** | **627** | **3.327** | **237.4** |
| 1024 | `lcd13_frozen_routed` (cum) | 43 (89.6%) | 6 | 0 | 6 | 21,204 | 32,084 | 4,325 | 2.028 | 341.0 |
| 1024 | `lcd13_frozen_routed` (per-req audit) | 46 (95.8%) | 6 | 0 | 6 | 22,465 | 33,345 | 5,586 | 2.048 | — |
| 1024 | `lcd14_cert_alone` | 45 (93.8%) | 3 | 0 | 0 | 13,368 | 22,640 | 0 | 3.366 | 232.5 |
| 1024 | `lcd14_cert_repair1` | 46 (95.8%) | 3 | 0 | 3 | 13,720 | 24,240 | 352 | 3.353 | 235.1 |
| **1024** | **`lcd14_cert_repair2`** | **47 (97.9%)** | **3** | **0** | **5** | **13,995** | **25,693** | **627** | **3.358** | **238.9** |
| — | `symbolic_solver_control` (separate non-LLM control) | 48 (100%) | 0 | 0 | 0 | 0 | 0 | 0 | — | 0.004 (`4.18 ms`) |

- **Stage D LDT controller distillation** ([`stage_d_ldt_report.json`](lcd14_20261202/stage_d_ldt_report.json)): Exported `303` counterfactual lattice transitions across `{UNPROPOSED, VALID_CERT, INVALID_DIAGNOSED, TRUNCATED, UNVERIFIABLE}` and `{SOLVE, VERIFY, REPAIR, ACQUIRE_EVIDENCE, ABSTAIN}`. Trained a small CPU ridge LDT controller (`0.651 ms`) with leave-one-root-out CV over the `15` repair decision points: it tied simple deterministic verifier repair (`total_utility = 4.636`, `5` recoveries, `1,820` repair tokens; `cpu_beats_deterministic: false`). Preserved as a negative complexity result; selected **`deterministic_verifier_repair`** (`lcd14_cert_repair2`).

---

## Stage E: Prospective 300-Root Confirmation vs Frozen LCD-13 Routed Policy

Frozen candidate `lcd14_cert_repair2` (`deterministic_verifier_repair`) vs `lcd13_frozen_routed` on **300 fresh independent confirmation roots** (`50` × 6 families; Lean strictly on 6 unseen structures; pre-data FSI-01 preflight [`stage_e_confirm300_preflight.json`](lcd14_20261202/stage_e_confirm300_preflight.json), `planned_comparisons = 3`).

### E.1 Overall Confirmation & Target Audit

| Metric (`confirm300`, `n = 300`) | Target | `lcd13_frozen_routed` (Cum. 1024) | `lcd13_frozen_routed` (Per-Req 1024 Audit) | **`lcd14_cert_repair2` (Cum. 1024)** | Paired Effect / 95% CI / Gate |
|---|---|---:|---:|---:|---|
| **Full-cap exact (`<=1024`)** | — | 262/300 (87.3%) | 269/300 (89.7%) | **287/300 (95.7%)** | **+8.33 pp** vs cum (`28W/3L`, $p_{\text{Bonf}}=1.39\times 10^{-5}$, CI `[+4.3, +12.7 pp]`, **FSI-01 `confirmed`**); **+6.00 pp** vs per-req (`22W/4L`, CI `[+2.7, +9.3 pp]`, NI passed boot/Wald) |
| **Budget-bounded exact (`<=640` cum)** | Preserve/improve | 231/300 (77.0%) | — | **269/300 (89.7%)** | **+12.67 pp** (`45W/7L`, $p_{\text{Bonf}}=2.09\times 10^{-7}$, CI `[+7.0, +18.0 pp]`, **FSI-01 `confirmed`**) |
| **Storyworld accuracy (`n=50`)** | `>= 70%` | 30/50 (60.0%) | 30/50 (60.0%) | **40/50 (80.0%)** | **MET (+20.0 pp)** (`34/50` raw1 + `6` local repairs) |
| **Lean accuracy (`n=50`, 6 unseen structures)** | `>= 85%` | 39/50 (78.0%) | 39/50 (78.0%) | **50/50 (100.0%)** | **MET (+22.0 pp)** (`47/50` raw1 + `3` local repairs) |
| **SW + Lean combined (`n=100`)** | — | 69/100 (69.0%) | 69/100 (69.0%) | **90/100 (90.0%)** | **+21.0 pp** (`22W/1L`, $p_{\text{Bonf}}=1.72\times 10^{-5}$, CI `[+11.0, +32.0 pp]`, **FSI-01 `suggestive`**; Hoeffding lower `-0.076` at $G=100$) |
| **Four-family retention (`n=200`)** | Retain | 193/200 (96.5%) | 200/200 (100%) | **197/200 (98.5%)** | **MET** (+4 vs cum; -3 vs per-req on `boolean_world_repair`) |
| **Fallback / repair comp. tokens** | `>= 30%` reduction | 17,403 | 28,540 | **7,256** | **MET: -58.3%** vs cum / **-74.6%** vs per-req (95% CI `[66.1%, 81.8%]`) |
| **Zero accepted invalid certificates** | `0` | 0/300 | 0/300 | **0/300** | **MET** |
| **Raw call-1 wrong completed proposals** | Audit separately | 20/300 (6.7%) | 20/300 (6.7%) | **27/300 (9.0%)** | Reported separately; verifier rejected 100% of raw errors |
| **Total completion tokens** | — | 133,418 | 144,555 | **92,603 (-30.6%)** | 95% CI `[24.1%, 36.5%]` vs cum (`-35.9%` vs per-req) |
| **Total prompt + completion tokens** | Audit separately | 198,324 | 212,274 | **173,427 (-12.6%)** | `-18.3%` vs per-req (`80,824` prompt + `92,603` comp) |
| **Exact / 1k completion tokens** | — | 1.9638 | 1.8609 | **3.0993 (+57.8%)** | 95% CI `[+0.863, +1.427]` |
| **Exact / 1k total (prompt+comp) tokens** | — | 1.3211 | 1.2672 | **1.6549 (+25.3%)** | — |
| **Wall time & verifier overhead** | — | 2,393.6 s (`16.5 ms` ver) | — | **1,726.4 s (-27.9%, `21.9 ms` ver)** | `348` LLM reqs vs `320` |
| `symbolic_solver_control` (separate control) | — | — | — | 300/300 (`162.1 ms` CPU, `0` LLM tok) | Separate non-LLM control |

### E.2 Per-Family Confirmation Breakdown & Unseen Lean Structure Generalization

| Family (`n=50`) | LCD-13 Cum (Per-Req) | LCD-14 Final (`Raw1`, `RawWC`, `RepCalls`) | LCD-13 Comp (Tot) | LCD-14 Comp (Tot) | LCD-14 Rep Tok | LCD-14 Exact/1k Comp |
|---|---|---|---:|---:|---:|---:|
| `boolean_world_repair` | 43/50 (50/50) | **47/50** (`41`, `8`, `14`) | 26,005 (36,732) | **23,037** (37,010) | 1,986 | 2.040 |
| `pointer_chase` | 50/50 (50/50) | **50/50** (`50`, `0`, `0`) | 6,601 (11,501) | 6,626 (11,526) | 0 | 7.546 |
| `lean_tactic` | 39/50 (39/50) | **50/50** (`47`, `3`, `3`) | 32,573 (46,903) | **5,855** (**21,334**) | 337 | **8.540** |
| `storyworld` | 30/50 (30/50) | **40/50** (`34`, `16`, `31`) | 24,142 (46,242) | **10,572** (**44,195**) | 4,933 | **3.784** |
| `bpd_nullspace` | 50/50 (50/50) | **50/50** (`50`, `0`, `0`) | 18,114 (27,063) | 21,393 (30,342) | 0 | 2.337 |
| `recurrent_stopping` | 50/50 (50/50) | **50/50** (`50`, `0`, `0`) | 25,983 (29,883) | **25,120** (**29,020**) | 0 | 1.990 |

**Unseen Lean 4.34.1 structure groups (`confirm300`, 0 overlap with train/dev structures):** `countP_append_reverse` `9/9` (LCD-13 `3/9`), `drop_take_map` `8/8` (`5/8` raw1 + `3` local repairs; LCD-13 `7/8`), `filterMap_reverse_append` `8/8` (`8/8`), `flatMap_append_length` `8/8` (`6/8`), `gcd_dvd_sum` `9/9` (`9/9`), `reverse_zipWith_map` `8/8` (`6/8`).

**Preserved negative results & tradeoffs:**
1. **Higher raw call-1 wrong rate (`9.0%` vs `6.7%`):** LCD-14's certificate-conditioned adapter still emitted `27/300` wrong raw first proposals (`16/50` Storyworld, `8/50` Boolean, `3/50` Lean; `0/150` across pointer/BPD/recurrent). Zero accepted invalid certificates (`0/300`) strictly requires verifier gating; unverified deployment remains unsafe on Storyworld and Boolean repair.
2. **Per-request cap vs cumulative budget audit:** On `boolean_world_repair`, LCD-13's per-request-capped base fallback reached `50/50` (spending `7,137` extra fallback tokens beyond the 1,024 cumulative budget), whereas under strict cumulative `1024`, LCD-13 dropped to `43/50` and LCD-14 local repair reached `47/50` (`1,986` repair tokens).
3. **Prompt-token overhead of multi-round repairs:** Re-sending task context + diagnostics across `48` repair calls increased prompt tokens (`64,906 -> 80,824`), so total prompt+completion reduction (`-12.6%` cum / `-18.3%` per-req) is smaller than completion-only reduction (`-30.6%` cum / `-35.9%` per-req).
4. **Stage D CPU LDT controller:** Did not outperform simple `deterministic_verifier_repair` on LOO dev utility (`4.636` vs `4.636`), so added routing complexity was rejected.
5. **Conservative Hoeffding non-asymptotic bounds:** `fsi_sw_lean` (`n=100`, `minimum_effect=0.05`, `planned_comparisons=3`) is `suggestive` (`+21.0 pp`, $p_{\text{Bonf}}=1.72\times 10^{-5}$, Hoeffding lower `-0.076`), and Hoeffding noninferiority at `delta_NI=0.03` vs per-req LCD-13 (`-8.1 pp` lower) is not met despite bootstrap/Wald NI passing (`+3.3 pp > -3.0 pp`).

---

## Stage F: DataGoblin Aleph Transfer & Resource Accounting

- **Training-only Aleph corpus** (`rlt_gym.aleph_corpus.v1`, [`datagoblin_export/manifest.json`](lcd14_20261202/datagoblin_export/manifest.json); `confirm300_isolation_verified: true`, `dev_isolation_verified: true`, `348` eval tasks strictly excluded):
  - `sft.jsonl`: `320` verified train certificates (`128` Storyworld, `128` Lean, `64` 4-family replay)
  - `repairs.jsonl`: `116` localized repair pairs (`57` Lean, `51` Storyworld, `5` Boolean, `3` Recurrent)
  - `outcomes.jsonl`: `192` train verifier outcomes
  - `routing.jsonl`: `192` train routing decisions
  - `abstention.jsonl`: `24` abstention / `ACQUIRE_EVIDENCE` examples
- **Baby Goblin distillation manifest** ([`baby_goblin_distillation_manifest.json`](lcd14_20261202/datagoblin_export/baby_goblin_distillation_manifest.json)): Prepared with certificate validity, repair locality, and compute cost/routing supervision targets (`status: prepared_only_no_training_initiated`).
- **Actual LCD-14 free-tier resource usage (`paid_spend_usd = $0.00`):**
  - Primary inference: `1,475` requests (`192` train + `615` Stage C dev + `668` Stage E confirm300) = `320,191` prompt + `464,948` completion = `785,139` tokens (plus `34,126` extra completion tokens in the separate LCD-13 per-request-cap fallback audit).
  - Training: `28` Stage B SFT steps = `203,299` train tokens (`752.6 s`).
  - **Grand total:** `988,438` primary tokens (+ `34,126` per-request audit completion tokens), **`$0.00` paid spend**.
