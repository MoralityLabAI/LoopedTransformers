# LCD-12: Hydrogen Inkling-2-Mini API gym qualification

**Model:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` (free tier only; paid fallback disabled; paid spend `$0.00`).
**Scope:** Live Tinker API capability qualification, six-family verified gym routing (8 dev roots per family = 48 dev tasks), external adaptive continuation baseline, free-tier rank-8 LoRA stopping-policy training on verified disjoint train rollouts, frozen 60-root fresh paired expansion under the EvalMath FSI-01 gate, and DataGoblin/Aleph corpus export (`rlt_gym.aleph_corpus.v1`). Prior CPU synthetic studies and 12/12 Lean proofs were not rerun; the negative learned projection-routing result under distribution shift is preserved unchanged (`LCD_PROJECTION_RESULTS.md`).

**Epistemic boundaries:** API `reasoning_effort` is a prompt/budget control, **not** an observed internal recurrent depth. No Layer-11/Layer-17 activation access, no latent intervention (`paired_native.py` / `terminal_hook.py`), and no FP-Solve weight-matrix repair were available or performed through the Tinker API.

---

## 1. API Capability Matrix

Full machine-readable receipt: [`inky_qual_20261201/api_capability_matrix.json`](inky_qual_20261201/api_capability_matrix.json).

| Interface | Supported (Free Tier) | Client / Route | Observed Capabilities & Limits |
|---|---|---|---|
| OAI chat inference | **Yes** | `research_gym.ink_fp_audit_01.tinker_remote` | Verified `reasoning_effort` in `{none, minimal, low, medium, high, xhigh}`, `max_completion_tokens`, `temperature=0`, `content`, `reasoning_content`, `usage`. No token IDs/logprobs; requires non-default HTTP User-Agent. |
| Native SDK sampling | **Yes** | `tinker.ServiceClient.create_sampling_client` (`tinker==0.41.0`) | Returns sampled token IDs, logprobs, `stop_reason`; supports trained LoRA `sampler_path`. Server refuses `get_tokenizer()`; local Inkling-2-Mini `AutoTokenizer` + `chat_template.jinja` achieved **exact integer parity** with OAI across all 48 dev tasks (`9,408` prompt tokens, `32,303` completion tokens, `37/48` exact). |
| Native SDK LoRA training | **Yes** | `tinker.ServiceClient.create_lora_training_client` | Supports `forward`, `forward_backward`, `forward_backward_custom`, `optim_step`, `save_state`, `save_weights_for_sampler`, `save_weights_and_get_sampling_client`; losses `cross_entropy`, `importance_sampling`, `ppo`, `cispo`, `dro`, `gspo`, `stable_reinforce`, `custom`. |
| Native activation hooks / FP-Solve | **No** | `paired_native.py`, `terminal_hook.py` (blocked) | API returns logprobs/loss scalars only; no Layer-11/Layer-17 activations, message banks, forward hooks, cache-disabled pass control, or raw weight tensors. Step 5 native activation arms are unsupported via API; executed Step 6 (free-tier LoRA stopping adapter) and Step 7 (behavioral adaptive policy) instead. |

---

## 2. Six-Family Verified Gym Suite & Leakage Control

Disjoint root ranges (`train: 51_000_000+`, `dev: 52_000_000+`, `eval60: 53_000_000+`), filled priority-first (`eval60 -> dev -> train`) and verified leakage-free (`leakage_ok: true`, zero world/semantic-id/prompt/certificate collisions; [`suite_manifest.json`](inky_qual_20261201/suite_manifest.json)).

| Family | Generator / Reuse | Exact Verifier | Train / Dev / Eval60 |
|---|---|---|---|
| `boolean_world_repair` | Single-bit boolean circuit repair extending `ink_fp_audit_02.gyms.boolean_parity` | `boolean_repair.v1` (exact circuit replay) | 16 / 8 / 10 |
| `pointer_chase` | `research_gym.ink_fp_audit_01.core.roots` via `ink_fp_audit_02.gyms.pointer_chase` | `exact_int.v1` | 16 / 8 / 10 |
| `lean_tactic` | `DataGoblin` `rlt_lean_grounded.propositions` + distractors | `exact_token.v1`, **Lean 4.34.1 kernel-certified**: 9/9 gold tactics pass, 45/45 distractors rejected ([`lean434_cert.json`](inky_qual_20261201/lean434_cert.json)) | 16 / 8 / 10 |
| `storyworld` | `ink_fp_audit_02.gyms.storyworld` (`CoupledStoryworldEnv.reachable`) | `storyworld_plan.v1` (exact simulator) | 16 / 8 / 10 |
| `bpd_nullspace` | `ink_fp_audit_02.gyms.bpd_nullspace` (`X_keep d = 0`) | `exact_set.v1` | 16 / 8 / 10 |
| `recurrent_stopping` | `ink_fp_audit_02.gyms.recurrent_stopping` (affine cycle halting) | `exact_int.v1` | 16 / 8 / 10 |

---

## 3. Development Qualification (8 Independent Roots × 6 Families = 48 Tasks)

All arms evaluated on identical prompts, exact verifiers, `temperature=0`, `max_tokens=1024`.

### 3.1 Reasoning-Budget Sweep (OAI) & Behavioral Baseline (Step 7)

| Arm | Route | Exact / 48 | Completed | Truncated | Mean Comp. Tok | Exact / 1k Comp. Tok |
|---|---|---:|---:|---:|---:|---:|
| `oai_none` (`effort=0`) | OAI | 28 (58.3%) | 28 | 20 | 757.8 | 0.770 |
| **`oai_low` (`effort=0.2`)** | OAI | **37 (77.1%)** | **37** | **11** | **673.0** | **1.145** |
| `oai_medium` (`effort=0.7`) | OAI | 30 (62.5%) | 30 | 19 | 764.7 | 0.817 |
| `oai_high` (`effort=0.9`) | OAI | 21 (43.8%) | 21 | 27 | 822.1 | 0.532 |
| `oai_adaptive_vgc` (`low@384 -> low@1024`) | OAI (86 reqs) | 35 (72.9%) | 35 | 13 | 947.4 | 0.770 |

Key dev findings:
- **Zero wrong completed answers across all 278 base OAI calls** (`completed == correct` everywhere). Every base failure is a thinking-budget truncation (`finish_reason == "length"`).
- `oai_none` still emits lengthy thinking chains and underperforms `oai_low` (`0/8` vs `5/8` on `lean_tactic`).
- External verifier-guided continuation (`oai_adaptive_vgc`) loses compute efficiency (`0.770` vs `1.145` exact/1k) because truncated `384`-token first passes are paid in addition to the `1024`-token retry.

### 3.2 Free-Tier LoRA Stopping-Policy Adapter (Step 6)

Collected `96` base Native SDK rollouts on the disjoint `train` split (`max_tokens=1024`, `1536` for `lean_tactic`, `4096` for `storyworld`), yielding **78/96 verified train rollouts** across all six families (`boolean_world_repair` 16, `pointer_chase` 16, `bpd_nullspace` 16, `recurrent_stopping` 14, `lean_tactic` 12, `storyworld` 4; 0 wrong completed answers). Constructed compact stopping targets strictly from these 78 verified train rollouts by stripping boilerplate preamble and post-solution formatting-deliberation loops (`mean_orig_comp_tokens: 694.7 -> mean_target_comp_tokens: 297.2`) and emitting `ANSWER: <verified_answer>` directly.

Trained a rank-8 LoRA adapter on `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`lr=1.5e-4`, `batch_size=8`, `3` epochs, `30` optimizer steps, `109,425` train tokens, `743.4 s`, `$0.00`; checkpoint `tinker://6853ef50-3920-53cd-9d3a-2e52ef581cc3:train:0/sampler_weights/lcd12-stop-r8-e3-s42-sampler`, [`lora_train_receipt.json`](inky_qual_20261201/lora_train_receipt.json)).

Paired Native SDK dev comparison (`native_base_low` vs `native_lora_stop_low`, identical tokenizer/template/route):

| Arm | Exact / 48 (@1024) | Exact / 48 (`<=640`) | Exact / 48 (`<=512`) | Mean Comp. Tok | Exact / 1k Comp. Tok |
|---|---:|---:|---:|---:|---:|
| `native_base_low` | 37 (77.1%) | 19 (39.6%) | 15 (31.2%) | 673.0 | 1.145 |
| `native_lora_stop_low` | 36 (75.0%) | **33 (68.8%)** | **24 (50.0%)** | **546.7 (-18.8%)** | **1.372 (+19.8%)** |

Paired dev counts: `@1024` 2 wins / 3 losses (`lean_tactic` `5/8 -> 6/8`, `-22.4%` mean tokens on 34 both-pass tasks); `@640` **15 wins / 1 loss (+29.2 pp)**; `@512` **11 wins / 2 losses (+18.8 pp)**. Dev results justified freezing the checkpoint and expanding to 60 fresh independent roots.

---

## 4. Frozen 60-Root Fresh Expansion & EvalMath FSI-01 Gate

Pre-data frozen registrations (`planned_comparisons=2`, Bonferroni $\alpha = 0.025$, `minimum_effect=0.05`, 60 fresh independent roots = 10 per family, zero overlap with `train`/`dev`):
- Endpoint 1 (primary compute-budgeted): exact verified completion within `<=640` completion tokens ([`fsi_eval60_budget_registration.json`](inky_qual_20261201/fsi_eval60_budget_registration.json)).
- Endpoint 2 (full-cap parity): exact verified completion within `<=1024` completion tokens ([`fsi_eval60_exact_registration.json`](inky_qual_20261201/fsi_eval60_exact_registration.json)).

### 4.1 Eval60 Overall Paired Results (120 Native SDK Requests)

| Metric | Untouched Base (`native_base_low`) | Frozen LoRA (`native_lora_stop_low`) | Paired Delta / CI | EvalMath FSI-01 Verdict |
|---|---:|---:|---|---|
| **Exact / 1k comp. tokens (@1024)** | 1.2358 | **1.4703 (+19.0%)** | **+0.2345**; 95% boot CI `[+0.0542, +0.4735]` | — (ratio metric) |
| **Total completion tokens (@1024)** | 38,841 (mean 647.4) | **30,605 (mean 510.1)** | **-21.2%** (`-26.0%` on 45 both-pass); 95% CI `[13.7%, 28.9%]` | — |
| **Budget-bounded exact (`<=640` tok)** | 28/60 (46.7%) | **41/60 (68.3%)** | **+13/60 (+21.7 pp)**, 15W/2L; exact McNemar $p=0.00235$, $p_{\text{Bonf}}=0.00470$; boot CI `[+0.083, +0.350]` | **`suggestive`** (Hoeffding lower bound `-0.134` at $G=60$) |
| Budget-bounded exact (`<=512` tok) | 21/60 (35.0%) | 36/60 (60.0%) | +15/60 (+25.0 pp), 16W/1L (descriptive) | — |
| Budget-bounded exact (`<=384` tok) | 14/60 (23.3%) | 24/60 (40.0%) | +10/60 (+16.7 pp), 10W/0L (descriptive) | — |
| **Full-cap exact (`<=1024` tok)** | **48/60 (80.0%)** | 45/60 (75.0%) | -3/60 (-5.0 pp), 0W/3L; exact McNemar $p=0.25$, $p_{\text{Bonf}}=0.50$ | **`inconclusive`** |

### 4.2 Eval60 Per-Family Breakdown (`@1024`)

| Family (n=10 each) | Base Exact | LoRA Exact | Base Mean Tok | LoRA Mean Tok | Base Exact/1k | LoRA Exact/1k |
|---|---:|---:|---:|---:|---:|---:|
| `boolean_world_repair` | 10/10 | 9/10 | 825.1 | **416.9 (-49.5%)** | 1.212 | **2.159 (+78.1%)** |
| `pointer_chase` | 10/10 | 10/10 | 163.8 | **121.2 (-26.0%)** | 6.105 | **8.251 (+35.1%)** |
| `lean_tactic` | 8/10 | 7/10 | 872.1 | **562.0 (-35.6%)** | 0.917 | **1.246 (+35.8%)** |
| `storyworld` | 0/10 | 0/10 | 1024.0 | 1024.0 | 0.000 | 0.000 |
| `bpd_nullspace` | 10/10 | 10/10 | 506.4 | **432.1 (-14.7%)** | 1.975 | **2.314 (+17.2%)** |
| `recurrent_stopping` | 10/10 | 9/10 | 492.7 | 504.3 (+2.4%) | 2.030 | 1.785 (-12.1%) |

**Honest failure modes & limits:**
1. **Precision-compression tradeoff:** Untouched base produced 0 wrong completed answers across all 590 campaign calls (`completed == correct` everywhere); the stopping-policy LoRA introduced 2 wrong completed answers on dev (`boolean_world_repair`, `recurrent_stopping`) and 2 on eval60 (`boolean_world_repair`, `lean_tactic`) plus 1 extra truncation (`recurrent_stopping`), causing a `-5.0 pp` (`0W/3L`) full-cap regression at `1024` tokens even as it delivered `+21.7 pp` (`15W/2L`, $p_{\text{Bonf}}=0.0047$) within `<=640` tokens and `+19.0%` verified exact completions per 1k tokens.
2. **Long-horizon planning (`storyworld`):** Neither arm solved `storyworld` within `1024` tokens (`0/8` dev, `0/10` eval60); only `4/16` train rollouts solved at `4096` tokens, insufficient to compress multi-turn planning below `1024` tokens.
3. **FSI-01 non-asymptotic power floor:** At $G=60$ clusters, Hoeffding's conservative one-sided half-width (`0.351`) prevents `confirmed` for a `+0.217` binary effect even with $p_{\text{Bonf}}=0.0047$; the EvalMath FSI-01 verdict is therefore strictly `suggestive` for budget-bounded completion and `inconclusive` for unconstrained `1024`-token completion.

---

## 5. DataGoblin Export & Actual Resource Usage

- **DataGoblin / Aleph export** (`rlt_gym.aleph_corpus.v1`, train split only; [`datagoblin_export/manifest.json`](inky_qual_20261201/datagoblin_export/manifest.json)): `sft.jsonl` (`78` unique verified examples across `78` roots and all `6` families), `outcomes.jsonl` (`96` checked attempts), `routing.jsonl` (`78` verified route rows).
- **Actual resource usage (100% free tier, `paid_spend_usd = 0.00`):**

| Phase | Requests / Steps | Prompt Tokens | Completion / Train Tokens | Sum Request Wall (s) |
|---|---:|---:|---:|---:|
| `dev8_oai` (48 × 4 efforts) | 192 reqs | 37,536 | 144,843 | 1,196.1 |
| `dev8_adaptive` (48 tasks, VGC) | 86 reqs | 18,712 | 45,474 | 407.0 |
| `train_rollouts` (96 tasks, Native) | 96 reqs | 18,752 | 111,533 | 1,445.8 |
| `lora_train` (rank 8, 3 epochs) | 30 steps | — | 109,425 | 743.4 |
| `dev8_native_paired` (48 × 2 arms) | 96 reqs | 18,816 | 58,544 | 888.8 |
| `eval60_paired` (60 × 2 arms) | 120 reqs | 23,424 | 69,446 | 1,017.2 |
| **Total** | **590 inf reqs + 30 train steps** | **117,240** | **429,840 comp + 109,425 train (656,505 total)** | **Paid spend: `$0.00`** |

## 6. Key Artifact SHA-256 Manifest

- `experiments/lcd_campaign/inky_qual.py`: `cdaf4c2b33302af8...` (exact hash recorded in Git commit)
- `dev8_oai_records.jsonl`: `9a805dbddd3dd3a8713f67c73bdc81d34f97aa35d8720a5773e683f37eec0f10`
- `dev8_adaptive_records.jsonl`: `9f154d7e3271d8b648bf8a8f4e9a5d5744811561ffea2c9bf6af20091b5534ee`
- `train_rollouts.jsonl`: `e4f67ad052e13359a82a87b51350c431ce099cac4a9cf64ed906e7a8ac3f6558`
- `dev8_native_paired_records.jsonl`: `5caa9fd44d8c0ca9d664faaa3a717b220a957a7498d9b041eac93d87c198049a`
- `eval60_paired_records.jsonl`: `dbedff620055752b2519dd22646370ae400dad992e285072a5745cd68436cfce`
- `fsi_eval60_budget_report.json`: `3a0aff4950f0d036...` (`registration_sha256: 9619a3ae817ea64572d57c7532c813f50b2db9a42ec4e2d03d89bbcadfcb4cdc`, `outcomes_sha256: d0c1664f7e8836a6eebc463c97824420e79f8e90b16ff4c629e1425d824bd9be`)
- `fsi_eval60_exact_report.json`: `708aa4e50fe19ea8...` (`registration_sha256: 422a16f28a27da4698dc7ceecfea1bd2ed00f0e497d318760045f2a6fb0c9b81`, `outcomes_sha256: 8830f76c616348dbe16d643dba56561e2411f2d59a91ccd2079f83fd1ec6791c`)
- `datagoblin_export/sft.jsonl`: `c724b0568a8dcc5b33cf2240d380772f58aa21d3fdcbb58350ab4e580186a706`
