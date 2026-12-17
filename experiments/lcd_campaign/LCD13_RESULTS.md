# LCD-13: Precision-preserving stopping-policy distillation

**Repository / Branch:** `MoralityLabAI/LoopedTransformers` PR #439 (`research/lcd-01-signed-spectral-loopcd`), continuing from frozen LCD-12 commit `a2557f83c5cdf170d33f358fc537b52d4a83886c`.
**Model & Budget:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` (Tinker Native SDK `0.41.0`, free tier only, paid fallback disabled, paid spend `$0.00`).
**Preservation & Isolation:** All LCD-12 files (`inky_qual_20261201/`, `LCD_INKY_QUAL_RESULTS.md`) are untouched and preserved as frozen evidence. All 204 LCD-12 tasks (`train`, `dev8`, `eval60`) were explicitly excluded from LCD-13 (`leakage_ok: true` across `lcd12_frozen`, `lcd13_train`, `lcd13_dev`, and `lcd13_confirm300`).

**Epistemic boundaries:** No native Layer-11/Layer-17 activation access or FP-Solve weight repair exists on the Tinker API. Reasoning effort (`low` via `chat_template.jinja`) is a prompt/budget control, not observed internal recurrent depth. All verifier-triggered fallbacks are charged in full (both requests, all prompt/completion tokens, and both wall times) and apply only to verifier-backed tasks.

---

## 1. Expanded Curricula & Disjoint Splits

Root ranges: `train: 61_000_000+` (`120` tasks = `20` × 6), `dev: 62_000_000+` (`48` tasks = `8` × 6), `confirm300: 63_000_000+` (`300` fresh independent roots = `50` × 6), filled priority-first `confirm300 -> dev -> train` with `confirm300` IDs hashed prior to development ([`suite_manifest.json`](lcd13_20261201/suite_manifest.json)).

- **Storyworld (`lcd13.make_storyworld_progressive`):** 3 progressive difficulty tiers on `CoupledStoryworldEnv` (Tier 0: horizon 2–3 / scene 2–3; Tier 1: horizon 3–4 / scene 1–2; Tier 2: horizon 4–6 / scene 0–2), balanced reachable/unreachable (`NONE`), carrying exact step-by-step simulator subgoal traces or compact finite-BFS unreachability invariants (`train` supervision only).
- **Recurrent stopping (`lcd13.make_recurrent_stopping_progressive`):** 3 progressive tiers across moduli `m ∈ {11..31}` (Tier 0: 3–8 steps; Tier 1: 8–14 steps; Tier 2: 12–24 steps) with exact orbit certificates.
- **Lean tactic selection:** `DataGoblin` `rlt_lean_grounded` goals + distractors certified by local **Lean 4.34.1** (`9/9` gold tactics pass, `45/45` distractors rejected; [`lean434_cert.json`](lcd13_20261201/lean434_cert.json)).
- **Boolean world repair, pointer chasing, BPD nullspace:** Reused directly from `inky_qual.py` and `ink_fp_audit_02.gyms`.

---

## 2. Prospective Qualification of LCD-12 Family-Aware Routing (Item 2)

Evaluated prospectively on the 48 fresh LCD-13 dev roots (`max_tokens=1024`, `temperature=0`, charging all fallback requests):

| Policy (Fresh LCD-13 Dev, 48 roots) | Exact / 48 | Wrong Completed | Exact `<=640` | Reqs (FB) | Comp. Tokens | Exact / 1k Tok |
|---|---:|---:|---:|---:|---:|---:|
| Untouched base (`native_base_low`) | 35 (72.9%) | 0 | 20 (41.7%) | 48 (0) | 32,877 | 1.065 |
| Old `lcd12_lora_low` alone (distribution shift) | 30 (62.5%) | 8 | 28 (58.3%) | 48 (0) | 23,990 | 1.251 |
| Prospective LCD-12 family route (no fallback) | 34 (70.8%) | 3 | 31 (64.6%) | 48 (0) | 24,657 | 1.379 |
| **Prospective LCD-12 family route + verifier fallback** | **37 (77.1%)** | **0** | **31 (64.6%)** | **53 (5)** | **29,384 (-10.6%)** | **1.259** |

- **Negative transfer preserved:** Unrouted `lcd12_lora_low` degraded on the expanded LCD-13 curriculum (`30/48`, `8` wrong completed: `5/8` wrong on harder `recurrent_stopping`, `3/8` on `boolean_world_repair`).
- **Prospective routing confirmed:** Routing `recurrent_stopping` and `storyworld` to base and using verifier-triggered fallback elsewhere recovered `37/48` (`+2` over base), `0` wrong completed answers, and `-10.6%` completion tokens on fresh roots.

---

## 3. LCD-13 Training Comparison (Item 3) & Dev Results

Harvested `96/120` verified base train rollouts (0 wrong completed answers) + `19` exact Storyworld/recurrent-stopping subgoal certificates (`115` train examples across all 6 families) and trained three rank-8 LoRA arms on `thinkingmachines/Inkling-2-Mini:peft:65536:free`:

1. **`lcd13_concise_sft`:** Trimmed concise stopping SFT (`20` steps, `106,100` train tok, `mean_target_comp_tokens=270.5`; [`lora_concise_sft_receipt.json`](lcd13_20261201/lora_concise_sft_receipt.json)).
2. **`lcd13_prec_sft`:** Correctness-preserving lossless-derivation SFT — strips boilerplate/formatting monologue only without cutting middle derivation lines (`20` steps, `144,616` train tok, `mean_target_comp_tokens=438.0`; [`lora_prec_sft_receipt.json`](lcd13_20261201/lora_prec_sft_receipt.json)).
3. **`lcd13_verifier_rl`:** Initialized from `lcd13_prec_sft`; sampled `192` distinct on-policy rollouts (`48` train tasks × `4` seeds, `temperature=0.85`: `169` exact, `13` truncated, `10` wrong completed; `182` informative datums) with reward `exact = 1.0 - 0.35*(tok/1024)`, `truncated = -0.25`, **`wrong_completed = -2.0`**, trained for `16` steps via Tinker's native `importance_sampling` loss (`lr=3e-5`, `119,863` train tok; [`lora_verifier_rl_receipt.json`](lcd13_20261201/lora_verifier_rl_receipt.json)).

### 3.1 Fresh Dev Comparison (48 Roots, `max_tokens=1024`)

| Arm / Policy | Exact / 48 | Wrong Comp. | Exact `<=640` | Exact `<=384` | Mean Comp. Tok | Exact / 1k Tok |
|---|---:|---:|---:|---:|---:|---:|
| `native_base_low` | 35 (72.9%) | 0 | 20 (41.7%) | 10 (20.8%) | 684.9 | 1.065 |
| `lcd13_concise_sft` (raw) | 42 (87.5%) | 5 | 38 (79.2%) | 28 (58.3%) | 346.0 | **2.529** |
| `lcd13_prec_sft` (raw) | 42 (87.5%) | 3 | 29 (60.4%) | 20 (41.7%) | 457.8 | 1.911 |
| `lcd13_verifier_rl` (raw) | 39 (81.2%) | 5 | 27 (56.2%) | 17 (35.4%) | 484.6 | 1.677 |
| LDT router (`verifier_blind`, dev LOO, 40 reqs) | 38 (79.2%) | 1 | 28 (58.3%) | 19 (39.6%) | 384.8 | 2.057 |
| LDT router (`with_fallback`, dev LOO, 52 reqs) | 42 (87.5%) | 1 | 38 (79.2%) | 28 (58.3%) | 431.3 | 2.029 |
| **LDT router (`with_fallback`, frozen policy, 53 reqs)** | **43 (89.6%)** | **0** | **38 (79.2%)** | **28 (58.3%)** | **449.8** | **1.992** |

Key dev findings (including negative results):
- **Expanded curriculum unlocked Storyworld & harder recurrent stopping:** `storyworld` rose from `0/8` (base & LCD-12) to `5/8` (`lcd13_prec_sft`) and `4/8` (`lcd13_concise_sft`); harder `recurrent_stopping` rose from `7/8` (base) and `3/8` (LCD-12) to `8/8` (`0` wrong) across all three LCD-13 arms.
- **Precision-preserving SFT vs Concise SFT:** `lcd13_prec_sft` matched `42/48` exact while reducing raw wrong completed answers (`3` vs `5`, achieving `8/8`, `0` wrong on `boolean_world_repair`), at higher token cost (`457.8` vs `346.0`).
- **Negative RL refinement outcome (preserved):** 16 unclipped `importance_sampling` RL steps on `48` small groups slightly degraded `lcd13_prec_sft` on dev (`39/48`, `5` wrong, `1.677` exact/1k vs `42/48`, `3` wrong, `1.911` exact/1k), driven by `storyworld` (`5/8 -> 2/8`).
- **LDT routing controller (Item 5):** Maximizing `E[exact] - 2.0*E[wrong_completed] - 0.20*E[tok/1000]` over `{base, compressed, continue_fallback, abstain}` selected:
  - *Verifier-backed (`ldt_routed`, frozen for confirmation):* `continue_fallback` on `boolean_world_repair` and `storyworld`, `compressed` (`lcd13_concise_sft`) on `pointer_chase`, `lean_tactic`, `bpd_nullspace`, `recurrent_stopping`.
  - *Verifier-blind (`ldt_blind`):* `abstain` on `storyworld`, `base` on `boolean_world_repair`, `compressed` elsewhere (`38/48` exact, `1` wrong, `2.057` exact/1k LOO).

### 3.2 Actual Capped Inference vs Retrospective Length Slicing (Item 6)

Ran `192` actual capped Native SDK requests (`max_tokens=384` and `max_tokens=640`, `temperature=0`) on all 48 dev roots for `native_base_low` and `lcd13_concise_sft` ([`dev_actual_caps_records.jsonl`](lcd13_20261201/dev_actual_caps_records.jsonl)):

| Cap | Arm | Actual Capped Exact | Retrospective `<=cap` Exact | Exact Agreement | Mismatches |
|---:|---|---:|---:|---:|---:|
| 384 | `native_base_low` | 10/48 | 10/48 | **48/48 (100%)** | 0 |
| 384 | `lcd13_concise_sft` | 28/48 | 28/48 | **48/48 (100%)** | 0 |
| 640 | `native_base_low` | 20/48 | 20/48 | **48/48 (100%)** | 0 |
| 640 | `lcd13_concise_sft` | 38/48 | 38/48 | **48/48 (100%)** | 0 |

Deterministic `temperature=0` sampling exhibits **192/192 (100%)** prefix invariance between actual hard-capped inference and retrospective length slicing on Tinker Native SDK.

---

## 4. Frozen 300-Root Fresh Confirmation & EvalMath FSI-01 / Noninferiority Gates (Item 7)

Pre-data frozen preflight ([`confirm300_preflight_frozen.json`](lcd13_20261201/confirm300_preflight_frozen.json)): `G = 300` fresh independent roots (`50` per family × 6), Hoeffding half-width `0.1568` at `family_alpha = 0.025` (`planned_comparisons = 2`), requiring point effect `> +0.2068` to reach FSI-01 `confirmed` above the `0.05` floor. Independent full-cap noninferiority margin pre-registered at `delta_NI = 0.03` (`3.0 pp`) with wrong-completed-rate cap `<= 0.01`.

### 4.1 Overall Paired Confirmation Results (`300` Fresh Independent Roots)

| Endpoint | Untouched Base (`native_base_low`) | Frozen LCD-13 LDT-Routed Candidate | Paired Effect / 95% CI | Gate Verdict |
|---|---:|---:|---|---|
| **Budget-bounded exact (`<=640` total tok)** | 132/300 (44.0%) | **225/300 (75.0%)** | **+93/300 (+31.0 pp)**, `96W / 3L`; exact McNemar $p=5.11\times 10^{-25}$, $p_{\text{Bonf}}=1.02\times 10^{-24}$; boot CI `[+25.0, +37.0 pp]`; Hoeffding lower **`+0.1532 > 0.05`** | **EvalMath FSI-01 `confirmed`** |
| **Full-cap exact (`<=1024` tok)** | 230/300 (76.7%) | **259/300 (86.3%)** | **+29/300 (+9.67 pp)**, `35W / 6L`; exact McNemar $p=4.87\times 10^{-6}$, $p_{\text{Bonf}}=9.75\times 10^{-6}$; boot CI `[+5.06, +14.33 pp]` | **EvalMath FSI-01 `confirmed`** |
| **Independent full-cap NI (`delta_NI = 0.03`)** | 76.67% | 86.33% | One-sided 95% lower: bootstrap **`+6.33 pp > -3.0 pp`** (PASS), Wald **`+6.27 pp > -3.0 pp`** (PASS), conservative Hoeffding `-4.47 pp` (fails conservative bound) | **NI passed (boot & Wald); Hoeffding conservative** |
| **Wrong completed answer rate** | **0/300 (0.00%)** | **0/300 (0.00%)** | **0 wrong completed answers** across all 300 confirmation roots | **PASS (`0.00% <= 1.0%`)** |
| Budget-bounded exact (`<=384` total tok) | 63/300 (21.0%) | **148/300 (49.3%)** | +85/300 (+28.3 pp) | — |
| **Total completion tokens (incl. 33 fallbacks)** | 200,174 (mean 667.2) | **146,831 (mean 489.4)** | **-26.6%**; 95% boot CI `[21.0%, 32.2%]` | — |
| **Exact / 1k completion tokens** | 1.1490 | **1.7639 (+53.5%)** | **+0.6149**; 95% boot CI `[+0.4408, +0.8132]` | — |
| Sum request wall time (300 vs 333 calls) | 2,155.4 s | **1,877.3 s (-12.9%)** | -278.1 s | — |

### 4.2 Per-Family Confirmation Breakdown (`n = 50` per family)

| Family | LDT Action (FB) | Base Exact (`<=640`) | Cand Exact (`<=640`) | Cand Wrong Comp. | Base Mean Tok | Cand Mean Tok | Cand Exact/1k | Raw Unrouted LoRA Ablation |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `boolean_world_repair` | `continue_fallback` (7) | 50/50 (2) | **50/50 (39)** | 0 | 818.3 | **556.2** | 1.798 | 43/50 (`4` wrong, 434 tok) |
| `pointer_chase` | `compressed` (0) | 50/50 (50) | **50/50 (50)** | 0 | 173.7 | **135.2** | 7.395 | 50/50 (`0` wrong, 135 tok) |
| `lean_tactic` | `compressed` (0) | 33/50 (8) | **35/50 (25)** | 0 | 816.7 | **675.5** | 1.036 | 35/50 (`0` wrong, 676 tok) |
| `storyworld` | `continue_fallback` (26) | 0/50 (0) | **24/50 (23)** | 0 | 1,024.0 | **701.0** | 0.685 | 24/50 (`22` wrong, 168 tok) |
| `bpd_nullspace` | `compressed` (0) | 50/50 (41) | **50/50 (50)** | 0 | 574.7 | **373.0** | 2.681 | 50/50 (`0` wrong, 373 tok) |
| `recurrent_stopping` | `compressed` (0) | 47/50 (31) | **50/50 (38)** | 0 | 596.1 | **495.6** | 2.018 | 50/50 (`0` wrong, 496 tok) |

**Critical safety boundary (preserved transparently):**
- On the 4 directly compressed families (`200` roots: `pointer_chase`, `lean_tactic`, `bpd_nullspace`, `recurrent_stopping`), `lcd13_concise_sft` achieved `185/200` vs base `180/200` with **`0/200` wrong completed answers** and zero fallbacks.
- On `boolean_world_repair` (`4/50` wrong raw) and especially `storyworld` (`22/50` wrong raw), raw unrouted `lcd13_concise_sft` is **not precision-safe without a verifier**: the `0/300` confirmation wrong-answer rate depends directly on the LDT controller's verifier-triggered fallback (`33` fallbacks total, all charged in tokens and wall time). Without an executable verifier, the verifier-blind LDT controller correctly abstains on `storyworld` and routes `boolean_world_repair` to base.

---

## 5. DataGoblin Aleph Export & Resource Usage (Item 8)

- **Aleph export** (`rlt_gym.aleph_corpus.v1`, [`datagoblin_export/manifest.json`](lcd13_20261201/datagoblin_export/manifest.json), `confirm300_isolation_verified: true`, `300` confirmation roots excluded):
  - `sft.jsonl`: `103` verified train solutions across all 6 families
  - `repairs.jsonl`: `17` verified train repair pairs (`boolean_world_repair`: 2, `lean_tactic`: 6, `storyworld`: 9)
  - `outcomes.jsonl`: `168` checked train attempts
  - `routing.jsonl`: `103` train routing records
  - `counterfactual_routing_dev.jsonl`: `48` full 4-action dev counterfactual routing records
- **Actual LCD-13 free-tier resource usage (`paid_spend_usd = $0.00`):**
  - Inference: `1,344` requests (`120` train + `192` RL rollouts + `240` dev@1024 + `192` dev actual caps + `600` confirm300 paired) = `263,065` prompt + `716,750` completion = **`979,815` inference tokens**.
  - Training: `56` optimizer steps (`20` concise SFT + `20` precision SFT + `16` verifier RL `importance_sampling`) = **`370,579` train tokens**.
  - **Grand total:** `1,350,394` free-tier tokens, `$0.00` paid spend.

## 6. Key Receipt SHA-256 Manifest

- `suite_manifest.json`: `confirm300_reserved_ids_sha256 = a5e4f0b32802dbaf8e03e8d006fc46491af82c4447cd2b9541623e7049d5b0ab`
- `dev_1024_records.jsonl`: `875eff73a185aca75fef37b53a90e3d9bbf7f14e224e7a969ec0158f4ab1a929`
- `dev_actual_caps_records.jsonl`: `e745f49f66e1bd93c300bf5f8e380a0e9b7826036464fd45b5727888cf3798b6`
- `confirm300_paired_records.jsonl`: `62fcd24ac5814c421e1a0989a0562d3511677624533edbe475f47696a07b8229`
- `confirm300_routed_candidate_records.jsonl`: `c94a235951cda82fbe2dffccece32729a7c0a963772b9c122aec3c5f9b9fe04b`
- `datagoblin_export/sft.jsonl`: `c7e92f8f6e37d76f777124e731c7f2c883f28e84c209fc611436cbc8cb9f6ef6`
- `datagoblin_export/repairs.jsonl`: `708199a94f183a3e50b298740bdf53078ab14a63202264460305c477ac8d8c0c`
- `datagoblin_export/counterfactual_routing_dev.jsonl`: `c901b086174d05f9c07878c55cee7866d7dbca1f311f64adbf6259b9fc82c94e`
