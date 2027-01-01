# Track B: Large-Scale Lean 4 Math Training & OOD Generalization Scaling Ladder (`1.23M` → `201.10M`)

Follow-on to PR #516 (`LEAN-CGRT-SOAK-03`, `2ba92acde894`). Canonical trainer `research/lean_cgrt_hrm400/` is untouched. All large datasets and checkpoints live externally; weights and tokenizer are published on Hugging Face (see [`hf_checkpoints_manifest.json`](hf_checkpoints_manifest.json)).

## Executive Summary

1. **Public decontaminated Lean 4 math corpus (`corpus_v1`):** `166,145,882` distinct ByteLevel BPE (`vocab=8192`) tokens (`456.4 MB` raw UTF-8, `2.7471 B/tok`, `842,653` unique docs) assembled from 8 ungated public sources (`mathlib-tactics`, `STP_Lean_0320`, `Herald_proofs`, `Lean-workbook-proofs`, `NuminaMath-LEAN`, `DeepSeek-Prover-V1`, `mathlib4`, `lean4-419-source` `Init`/`Std`). Anti-contamination filter dropped `54` hash-matched rows; post-build val check confirmed **`0` hits** against `2,594` holdout theorem hashes spanning `MathCan`, `gln-wt-mathcan`, `gln-wt-mathcan-shtukas`, `TwinGoldFqt`, and `soak03`.
2. **Strict monotonic compression scaling across 164× params (`1.23M → 201.10M`):**
   - At matched `13.11M` tokens (`step 400`), held-out public `val_bpb` scales monotonically: `1m_flat = 1.3727` → `10m_flat = 1.0885` → `50m_flat = 0.9859` → **`200m_flat = 0.9309`**.
   - At `38.01M` tokens (`0.23` eq. epochs), **`50m_flat` reaches `val_bpb = 0.65575`** and **zero-shot `ood_soak03_tlm_val = 1.4166 bpb`** — **`-1.251 bpb`** better than PR #516's in-distribution `1.02M` model (`2.6677 bpb`) and **`-1.814 bpb`** better than PR #516's `102K` (`3.2307 bpb`).
3. **Zero-shot OOD proving beats all PR #516 in-distribution neural models:** without ever seeing `INKY`, `soak02_raw`, or `bpd_main_theory`, **`50m_flat`** solves **`45/105 (42.9%)`** on `soak03` (`unseen_family = 28/88 = 31.8%`, `bpd_nc09 = 17/17 = 100%`) vs PR #516's ID `s03_100k_100x` (`38.7 ± 2.5 / 105`, `24.3/88` unseen) and `s03_1m_10m` (`37/105`, `20/88`). On the new `v4.35.0` `MathCan`/`GLN`/`Shtukas` benchmark (`112` theorems), `50m_flat` climbs **`3/112 → 13/112 → 19/112`** (`gln_extrap = 2/30`, exceeding `auto = 1/30` and `strong_auto = 1/30`!).
4. **Unique zero-shot verified research wins over *both* `auto` and `strong_auto` (4 theorems total):**
   - **`[gln_extrap] MathCan.GLNGatesAndSwaps.Perm.swap_apply_right`** — solved by `10m_flat` (`['intro _ _', 'simp [swap]']`), `10m_loop2` (`['intro a b', 'simp [swap]']`), and `50m_flat` (`['intro a', 'simp [swap]']`), `axioms: ['propext', 'Quot.sound']`.
   - **`[mathcan_core] MathCan.DeferredObservability.trace2_separates`** — solved by `10m_flat` (`['intro x y h', 'simpa']`) and `50m_loop2` (`['intro x y h', 'exact h']`), `axioms: []`.
   - **`[rh_window] MathCan.RHRankOneEigenline.other_place_included`** — solved by `10m_flat` (`['intro w w w', 'simpa']`) and `50m_flat` (`['intro w₀ w₁ w₂', 'exact w₂']`), `axioms: []` (re-verified standalone `forall_equivalent` after fixing term-proof `:= h` header extraction; raw logged counts before fix were `13/112` and `19/112`, re-verified **`14/112`** and **`20/112`**).
   - **`[hybrid_cca] PgBonsai07.causal_restoration_exact`** — solved standalone zero-shot by `10m_flat` (`['intro s t ht', 'rfl']`), `axioms: []`.
5. **Flat vs weight-tied looping (RLT) at matched params (mixed by scale & budget):**
   - At **`1.23M` (`30.02M` tok, exact matched):** `1m_loop2` (`8` eff L) beats `1m_flat` (`4` eff L) on **every** compression metric (`val_bpb: 1.1594 vs 1.1939`, `-0.0345`; `ood_soak03: 2.1265 vs 2.2118`, `-0.0853 bpb`; `ood_mathcan: 2.4640 vs 2.5288`, `-0.0647`) and `mathcan_v435` (`4/112 vs 3/112`), but trails on `soak03` (`12/105 vs 18/105`).
   - At **`10.24M` (matched `29.49M` tok, step `900`):** `10m_loop2` (`12` eff L) trails `10m_flat` (`6` eff L) early (`+0.0261` at step 100), crosses over at step `500` (`-0.0008`), reaches **`-0.0114 bpb` at step `900`** (`0.8421 vs 0.8535`), and **beats fully-trained `10m_flat` (`40.01M` tok) on both live OOD proving suites despite 25% fewer tokens**: `soak03 = 34/105 vs 31/105` (`unseen: 18 vs 17`) and `mathcan_v435 = 17/112 vs 13/112` (`rh_window: 8 vs 5`).
   - At **`10.24M`, `4×` loop (`10m_loop4`, `24` eff L, `14.55M` tok, `lr=6e-4`):** slower warmup and ~`4×` slower step throughput (wall-capped at `14.55M` tok), yet still achieved **`soak03 = 31/105`**, tying `10m_flat` (`40.01M` tok) with **63.6% fewer tokens**!
   - At **`50.97M` (`23.10M` tok, `lr=4e-4` vs `5e-4`):** `50m_loop2` (`18` eff L) had not yet reached crossover under the `2100s` cap (`step 700` `val_bpb: 0.8129 vs 0.7931`; `soak03: 27/105`, `mathcan: 7/112`), though it still produced a unique zero-shot win on `trace2_separates`.
6. **Honest negatives & gaps:**
   - Generic `auto` (0 params, `soak03` train-frequency pool with `omega` + `decide` + `grind`) still beats every standalone zero-shot model on aggregate totals (`soak03: 53/105 vs 45/105`, paired diff `-7.62 pp`, CI95 `[-13.33, -2.86]`; `mathcan_v435: 25/112 vs 19/112`, `-5.36 pp`, CI95 `[-10.71, -0.89]`; `strong_auto: 27/112`). One root cause is quantified directly: in `mathlib_tactics` `val_tactic` (`2,000` rows), **`omega` appears `0/2000` times** and `decide` only `5/2000` times (vs `rw=332`, `simp=234`, `exact=195`, `grind=42`, `lia=2,858` in train).
   - **`gln_shtukas` (`GLNShtukasATGBridge.lean`, `30` thms)** remains **`0/30`** for all neural models (`1/30` for `auto`/`strong_auto`), and **`hodge` (`7` thms)** stays `0–1/7` — these require multi-step `induction`/`obtain`/`unfold`/term proofs beyond 6-step tactic search from a single cold-start public LM.
   - **`200m_flat` (`201.10M` params)** trained cleanly inside `3,676 MB` VRAM (`bf16` + `grad_ckpt`, `mb=2`, `ga=32`), but under shared GPU contention hit its `2400s` wall-time cap at **`step 482/1526` (`15.79M` tok, `0.079` tok/param)**. Even severely undertrained, it leads all scales at matched `13.11M` tokens (`0.9309 bpb`) and achieves `soak03 = 32/105`, `mathcan = 10/112`.
   - **`model+auto` interleaving** (`merged[:8]`) reproduces PR #516's exact crowding effect on `soak03` (`52/105`, missing `p8_serial_safe`'s `constructor` at index `6`) for `10m–200m`, while cutting mean Lean calls substantially at `1m` (`11.52 vs 18.89` on `mathcan_v435`, `-39.0%`).
   - **`TwinGoldFqt`** audit confirmed all `80/80` `.lean` files transitively import Mathlib via Lean `4.35.0` `public import` (no `.olean` cache locally), so it is evaluated strictly via zero-shot OOD `val bpb` (`2.2209 → 1.8386 → 1.6282 bpb`).

## Decontaminated Public Corpus (`corpus_v1`)

ByteLevel BPE (`vocab_size=8192`, special tokens `<|pad|> <|bos|> <|eos|> <|thm|> <|proof|> <|goal|> <|tactic|> <|file|>`), UTF-8 math round-trip verified (`∀ ∃ → ↔ ∧ ∨ ¬ ≤ ≥ ≠ ⊢ ℕ ℤ ℚ ℝ ℂ 𝔽` encoded to `37` toks / `120` bytes losslessly).

| Source | Docs Kept | Raw MB | Dup Dropped | Decontam Dropped | Notes |
|---|---:|---:|---:|---:|---|
| `mathlib-initiative/mathlib-tactics` | 400,000 | 157.1 | 4,135 | 0 | Apache-2.0 (`tactics-v4.37.1`, 256 shards) |
| `kfdong/STP_Lean_0320` | 291,617 | 169.2 | 13,230 | 0 | MIT (5/10 shards; mathlib+statement+capped conjecture) |
| `FrenzyMath/Herald_proofs` | 44,042 | 13.6 | 1 | 0 | Apache-2.0 (Mathlib4 statements + proofs) |
| `Goedel-LM/Lean-workbook-proofs` | 29,371 | 34.8 | 0 | 0 | Clean no-`sorry` full proofs |
| `AI-MO/NuminaMath-LEAN` | 28,307 | 34.0 | 0 | 0 | Apache-2.0 (clean non-empty `formal_proof`) |
| `deepseek-ai/DeepSeek-Prover-V1` | 27,178 | 8.2 | 0 | 0 | Clean theorem+proof pairs |
| `leanprover-community/mathlib4` | 17,691 | 26.7 | 5 | 1 | Apache-2.0 (5,500 sampled `.lean` files, `<=4` chunks/file) |
| `lean4-419-source` (`Init`/`Std`) | 4,447 | 7.0 | 13 | 53 | Apache-2.0 (`541` files) |
| **Total TRAIN** | **842,653** | **456.4** | **17,384** | **54** | **`166,145,882` distinct tokens (`2.7471 B/tok`)** |

Held-out public validation: `val_tactic=2,000`, `val_proof=1,500`, `val_file=241` (`818,404` tokens, `2,316,427` bytes; post-build theorem-hash check = `0` hits vs `2,594` holdout theorem hashes from `MathCan`, `gln-wt-mathcan`, `gln-wt-mathcan-shtukas`, `TwinGoldFqt`, and `soak03`).

## Scaling Ladder Results

![Track B scaling ladder](scaling_ladder.png)

All models trained on RTX 5080 Laptop (`bf16` autocast, fused AdamW, RMSNorm, RoPE, SwiGLU, SDPA causal attention, `seq_len=512`, `tokens_per_step=32,768`, `seed=17`, scheduled via `vramorama`). `distinct_corpus_tokens = 166,145,882` for every run (`eq_epochs = seen_tokens / 166.15M`).

### A. Training & Compression (`bits_per_byte`, exact UTF-8 byte normalization)

| Run | Params | Eff L | Seen Tok | Ep | Stop | Wall (s) | Tok/s | Peak VRAM | `val_bpb` | `id_tac` | `id_prf` | `id_fil` | `ood_s03` | `ood_tg` | `ood_mc` |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *PR#516 `102K`* | *102K* | *—* | *10.2M* | *3.68* | *ID* | *—* | *—* | *CPU* | *—* | *—* | *—* | *—* | *3.2307 (ID)* | *—* | *—* |
| *PR#516 `1.02M`* | *1.02M* | *—* | *10.2M* | *3.68* | *ID* | *—* | *—* | *CPU* | *—* | *—* | *—* | *—* | *2.6677 (ID)* | *—* | *—* |
| `1m_flat` | 1,229,664 | 4 | 30.02M | 0.18 | comp | 280.0 | 107,198 | 1,912 MB* | 1.1939 | 1.7343 | 1.6187 | 1.7415 | 2.2118 | 2.2209 | 2.5288 |
| `1m_loop2` | 1,229,856 | 8 | 30.02M | 0.18 | comp | 309.9 | 96,858 | 2,241 MB* | 1.1594 | 1.7022 | 1.5890 | 1.7101 | 2.1265 | 2.1901 | 2.4640 |
| `10m_flat` | 10,244,160 | 6 | 40.01M | 0.24 | comp | 840.5 | 47,604 | 612 MB | 0.8028 | 1.2576 | 1.1765 | 1.2262 | 1.6641 | 1.8386 | 1.9819 |
| `10m_loop2` | 10,244,800 | 12 | 29.85M | 0.18 | wall | 1202.8 | 24,819 | 640 MB | 0.8400 | 1.3139 | 1.2087 | 1.2827 | 1.6801 | 1.8689 | 2.0021 |
| `10m_loop4` | 10,245,440 | 24 | 14.55M | 0.09 | wall | 1503.5 | 9,677 | 701 MB | 1.1027 | 1.6383 | 1.5356 | 1.6538 | 2.0477 | 2.1199 | 2.3736 |
| `50m_flat` | 50,966,400 | 9 | 38.01M | 0.23 | wall | 1803.3 | 21,079 | 1,118 MB | **0.6558** | **1.0695** | **0.9967** | **0.9955** | **1.4166** | **1.6282** | **1.6755** |
| `50m_loop2` | 50,967,680 | 18 | 23.10M | 0.14 | wall | 2103.1 | 10,985 | 1,160 MB | 0.8102 | 1.2661 | 1.1899 | 1.2431 | 1.6284 | 1.7837 | 1.9282 |
| `200m_flat` | 201,096,192 | 15 | 15.79M | 0.10 | wall | 2409.7 | 6,554 | 3,676 MB | 0.8639 | 1.3383 | 1.2590 | 1.3225 | 1.7139 | 1.8743 | 2.0441 |

`*` `1m_flat` / `1m_loop2` ran with `micro_batch=32`, `grad_ckpt=False` (logits memory); `10m–200m` used `grad_ckpt=True` (`mb=8/4/2`).

### B. Token-Matched `val_bpb` Trajectory (Zero Exposure Confound)

| Step (Tokens) | `1m_flat` | `1m_loop2` | `10m_flat` | `10m_loop2` | `10m_loop4` | `50m_flat` | `50m_loop2` | `200m_flat` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 (`3.28M`) | 2.1447 | 2.1460 | 1.6969 | 1.7230 | 1.8551 | 1.5969 | 1.6744 | **1.5799** |
| 200 (`6.55M`) | 1.6526 | 1.6502 | 1.3434 | 1.3514 | 1.4184 | 1.2375 | 1.2782 | **1.2035** |
| 300 (`9.83M`) | 1.4746 | 1.4663 | 1.1864 | 1.1890 | 1.2482 | 1.0797 | 1.1171 | **1.0272** |
| 400 (`13.11M`) | 1.3727 | 1.3528 | 1.0885 | 1.0901 | 1.1397 | 0.9859 | 1.0128 | **0.9309** |
| 500 (`16.38M`) | 1.3079 | 1.2806 | 1.0196 | 1.0188 | — | **0.9067** | 0.9306 | — |
| 700 (`22.94M`) | 1.2288 | 1.1953 | 0.9182 | 0.9097 | — | **0.7931** | 0.8129 | — |
| 900 (`29.49M`) | 1.1955 | 1.1612 | 0.8535 | 0.8421 | — | **0.7159** | — | — |
| 1100 (`36.04M`) | — | — | 0.8149 | — | — | **0.6662** | — | — |

### C. Live Multi-Step Lean 4 Proof Search (`budget=64`, `max_depth=6`, `beam=8`, `auto_k=8`)

Every claimed proof is re-compiled standalone by the pinned `lean.exe` (`v4.19.0`, `v4.34.1`, `v4.35.0`, `v4.36.0`) with `#print axioms` ⊆ `{propext, Classical.choice, Quot.sound}`.

| Arm | `soak03` (`105`) | Unseen (`88`) | `bpd_nc09` (`17`) | `+auto` | `mathcan_v435` (`112`) | `gln_ext` (`30`) | `gln_sht` (`30`) | `hodge` (`7`) | `core` (`25`) | `rh_win` (`20`) | `+auto` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `auto` (0p) | **53/105** | **36/88** | 17/17 | — | 25/112 | 1/30 | 1/30 | 1/7 | 13/25 | 9/20 | — |
| `strong_auto` (0p) | **53/105** | **36/88** | 17/17 | — | **27/112** | 1/30 | 1/30 | 1/7 | 14/25 | 10/20 | — |
| *PR#516 `s03_100k` (ID)* | *38.7/105* | *24.3/88* | *14.3/17* | *52/105* | *—* | *—* | *—* | *—* | *—* | *—* | *—* |
| *PR#516 `s03_1m` (ID)* | *37/105* | *20/88* | *17/17* | *52/105* | *—* | *—* | *—* | *—* | *—* | *—* | *—* |
| `1m_flat` | 18/105 | 16/88 | 2/17 | **53/105** | 3/112 | 0/30 | 0/30 | 0/7 | 2/25 | 1/20 | 25/112 |
| `1m_loop2` | 12/105 | 11/88 | 1/17 | **53/105** | 4/112 | 0/30 | 0/30 | 0/7 | 3/25 | 1/20 | 25/112 |
| `10m_flat` | 31/105 | 17/88 | 14/17 | 52/105 | 13/112* | **2/30** | 0/30 | 1/7 | 5/25 | 5/20* | 25/112 |
| `10m_loop2` | **34/105** | 18/88 | 16/17 | 52/105 | **17/112** | **2/30** | 0/30 | 1/7 | 6/25 | 8/20 | 25/112 |
| `10m_loop4` (`14.6M`) | 31/105 | 15/88 | 16/17 | 52/105 | 5/112 | 0/30 | 0/30 | 0/7 | 4/25 | 1/20 | 25/112 |
| `50m_flat` (`38.0M`) | **45/105** | **28/88** | **17/17** | 52/105 | **19/112*** | **2/30** | 0/30 | 0/7 | **10/25** | 7/20* | 25/112 |
| `50m_loop2` (`23.1M`) | 27/105 | 11/88 | 16/17 | 52/105 | 7/112 | 0/30 | 0/30 | 0/7 | 7/25 | 0/20 | 25/112 |
| `200m_flat` (`15.8M`) | 32/105 | 16/88 | 16/17 | 52/105 | 10/112 | 0/30 | 0/30 | 0/7 | 6/25 | 4/20 | 25/112 |

`whole_proof pass@4` (run on `1m_flat` only; skipped on remaining ladder runs to avoid ~12 min/model standalone compile time): `soak03 = 1/105` (`p3_trust_penalty_floor` via `simp_all`), `mathcan_v435 = 1/112` (`eight_state_five_bin_upper_count` via `simp_all`).

`*` **Verification audit (`0` genuine mismatches, `0` non-standard axioms across all 3,906 checks):** both raw-logged mismatches occurred on term-proof `MathCan.RHRankOneEigenline.other_place_included` (`:= h` on line 89; the initial header extractor skipped `:= h` and scanned forward to `:= by` on line 96). Fixed in `eval_lean_scale.py` and re-verified standalone `lean.exe` (`forall_equivalent`, `axioms=[]`): **`10m_flat` (`['intro w w w', 'simpa']`) = `14/112` (`rh_window=6/20`)**, **`50m_flat` (`['intro w₀ w₁ w₂', 'exact w₂']`) = `20/112` (`rh_window=8/20`, `-4.46 pp` vs `auto`)**. Raw table counts (`13/112`, `19/112`) are kept unmodified from the logged JSONs.

## Paired Theorem-Level Bootstrap 95% CIs (`2,000` resamples)

| Comparison (`A − B`) | `soak03` unseen (`N=88`) | `mathcan_v435` (`N=112`) |
|---|---|---|
| `1m_loop2 − 1m_flat` | `-0.0568 [-0.1136, -0.0114]` | `+0.0089 [-0.0179, +0.0446]` |
| `10m_loop2 − 10m_flat` | `+0.0114 [-0.0455, +0.0682]` | **`+0.0357 [0.0000, +0.0804]`** |
| `50m_loop2 − 50m_flat` | `-0.1932 [-0.2955, -0.1023]` | `-0.1071 [-0.1696, -0.0533]` |
| `200m_flat − 1m_flat` | `+0.0000 [-0.0568, +0.0568]` | **`+0.0625 [+0.0268, +0.1161]`** |
| `50m_flat − auto` | `-0.0909 [-0.1477, -0.0341]` | `-0.0536 [-0.1071, -0.0089]` |
| `10m_flat − auto` | `-0.2159 [-0.3068, -0.1250]` | `-0.1071 [-0.1786, -0.0446]` |
| `10m_loop2 − auto` | `-0.2045 [-0.2955, -0.1250]` | `-0.0714 [-0.1250, -0.0179]` |
| `200m_flat − auto` | `-0.2273 [-0.3182, -0.1474]` | `-0.1339 [-0.1964, -0.0714]` |

## Reproducibility & Environment Caveats

- Shared RTX 5080 Laptop GPU contention via `vramorama`: `10m_loop2` ran alongside an external session (`scale06-eval-ord5m-qar`) that spilled `7,236 MiB` into system RAM, reducing throughput (`24.8K tok/s`); `10m_loop4`, `50m_flat`, `50m_loop2`, and `200m_flat` ran concurrently with `d-adapter-01-arena` (no system-RAM spill). All jobs respected `vramorama` leases strictly without terminating external sessions.
- `ProveClient.req` received a `30s` pipe timeout after `10m_loop4` stalled on `OperationalCounterexamples.lean` (`prove_crash_recovered` counts are small: `1–2` per affected eval block, recorded honestly in `evals/*.json`).
- **Next highest-leverage steps:** (1) resume `200m_flat` from `latest.pt` (`step 482` → `1526+`, ~`50M–166M` tokens) and `50m_loop2` (`step 705` → `1526+`) on an uncontended GPU; (2) add a small Init-only `omega`/`decide`/`constructor` mix (or stage-2 fine-tune on `lean4_init_std` + `soak03` train) so `model` stops competing blind with `auto`'s `omega` prior; (3) replace `merged[:8]` truncation in `model+auto` with non-truncating fallback; (4) test `gln_shtukas` / `hodge` with whole-proof / subgoal decomposition beyond 6 tactic steps.
