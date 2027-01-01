# LEAN-CGRT-SOAK-03: Full Multi-Step Lean 4 Proofs on Fresh Theorem Families

Follow-on to [PR #515 (`LEAN-CGRT-SOAK-02`)](https://github.com/MoralityLabAI/LoopedTransformers/pull/515) (immutable at `4ae41fdca531cf54483dea8d97f31a11efe2c77e`). Canonical trainer `research/lean_cgrt_hrm400/` is untouched.

## Executive Summary

1. **PR #515 checkpoints banked & reload-verified** ([`banked/BANKED_MANIFEST.json`](banked/BANKED_MANIFEST.json), `8.74 MB`): all 3 seeds of the `105,762`-param `flat + DFS` specialist (`test_family b4=1.0`, `120/120` Lean `4.19.0` certified) plus the two `soak02` `TacticLM` champions (`102,065` and `1,016,375` params). Four `soak03-real-tlm` checkpoints are also banked ([`banked_soak03/BANKED_SOAK03_MANIFEST.json`](banked_soak03/BANKED_SOAK03_MANIFEST.json), `5.39 MB`).
2. **Properly feeding `102K` causes a phase transition on real full-Lean proofs:** increasing exposure on real InfoTree `goals_before -> tactic` supervision from `10×` (`1.02M` tok, `0.37` ep) to `100×` (`10.21M` tok, `3.68` ep) takes `TacticLM-flat-100k` from **`0/105 (0.0%)` → `38.7 ± 2.5 / 105 (36.8%)`** across 3 seeds (`s17=41`, `s29=36`, `s43=39`; **`unseen_family`: `0/88 → 24.3 ± 3.1 / 88 (27.7%)`**; `val bpb`: `4.5662 → 3.2307 ± 0.0150`).
3. **Real InfoTree supervision crushes synthetic `-- done:` signatures:** on `unseen_family` (`N=88`), `soak03` beats `soak02` by **`+23.1 pp` mean** at `102K` (`24.3/88` vs `4/88`; `s17` diff `+26.1 pp`, 95% CI `[+18.2, +35.2]`) and **`+19.3 pp`** at `1.02M` (`s03_1m_5m` `22/88` vs `s02_1m` `5/88`, CI `[+10.2, +28.4]`). Synthetic `soak02` models collapsed onto `decide` (`19×`, `0` multi-step proofs).
4. **Sharp decoupling of held-out `val bpb` from OOD proof search (`102K` vs `1.02M`):** at the exact same token budget (`10.21M` seen tok, `3.68` ep), `1.02M` achieves far better in-distribution prediction (**`val bpb = 2.6677`** vs `3.2307 ± 0.0150`) and solves **`17/17` `bpd_nc09` (`seen_repo_new_file`) in `1.06` mean Lean calls**, yet drops to **`20/88 (22.7%)` standalone on `unseen_family`** (vs `102K` `3`-seed mean **`24.3/88 = 27.7%`**; `s17` paired diff `-8.0 pp`, CI `[-13.6, -3.4]`) at `5×` slower CPU eval (`285.1s` vs `56.4s`).
5. **Flat vs tied loop (`102K`, `100×` matched):** both solve `41/105 (39.1%)` at seed 17. `flat-100k` leads `unseen_family` (`27/88` vs `24/88`), `val bpb` (`3.2134` vs `3.2570`), and train wall time (`560.9s` vs `1530.2s`, `2.7×` faster). `loop-100k` leads `bpd_nc09` (`17/17` vs `14/17`), mean Lean calls (`7.40` vs `11.44`), and verified multi-step `simp ; decide` proofs (`6` vs `2`).
6. **Honest negative vs generic `auto` (`0` params):** on this Init-only suite (`budget=64`, `auto_k=8`, `beam=8`), train-frequency `auto` solves **`53/105 (50.5%)`**, **`36/88 (40.9%)` unseen** in **`7.94s`** — driven largely by unconditional `grind` (`13` wins, #2 train tactic) vs `0–1` `grind` emissions by standalone models. Pairing with `auto` (`model+auto`) scores `52/105` across most models (crowding `constructor` out of `merged[:8]` on `p8_serial_safe`), while `s02_1m+auto` ties `53/105` at `-44%` Lean calls (`7.04` vs `12.62`) and **`s03_1m_10m+strong` ties `53/105` (`36/88` unseen) with 1 unique verified win over both `auto` and `strong_auto`: `PgBonsai07.causal_restoration_exact` via `['intros', 'rfl']` (`axioms=[]`, `19` calls, `3` forwards)**.

## Fresh Evaluation Suite & Verification Contract

See [`fresh_suite_manifest.json`](fresh_suite_manifest.json) (`18` Init-only standalone Lean 4 files, `0` basename overlap with all training/val splits, **`105` target tactic theorems**):

| Cohort | Family | Toolchain | Files | Theorems | Note |
|---|---|---|---:|---:|---|
| `unseen_family` | `theysing_eval` | `4.19.0` | 1 | 33 | `TheySingEvalProofs.lean` |
| `unseen_family` | `hybrid_cca` | `4.34.1` | 13 | 47 | `AnytimeBounds`, `DualLDT*`, `RecoveryThreshold`, `RepairComposition`, `PgBonsai05–07` |
| `unseen_family` | `spiral_tensor` | `4.34.1` | 1 | 8 | `CryptoFrontier/Basic.lean` |
| `seen_repo_new_file` | `bpd_nc09` | `4.36.0` | 3 | 17 | `Fixed12Budget`, `TangentBudget`, `GrassmannBudget` (same repo family as train `bpd_main_theory`; reported separately!) |

- **Native proof servers** ([`lean_servers/`](lean_servers/)): preserve exact pre-theorem `Environment`, `currNamespace`, and `openDecls` (zero self-reference/forward leakage), propagate `cst'.env` across steps so `omega` private helper lemmas stay valid in kernel checks, reject `sorry`/`admit`/`native_decide`/`unsafe`/metaprogramming, and enforce `axioms ⊆ {propext, Classical.choice, Quot.sound}`.
- **Independent standalone verification:** every internally closed proof is re-compiled from scratch by the pinned `lean.exe` with `#print axioms` (exact header first, falling back to definitionally identical `∀`-binder header when tactics act on Lean's pre-`intro` kernel `Expr` type). Across all `26 × 105 = 2,730` evaluations: **`0` internal-vs-standalone mismatches**, **`0` non-standard axioms**.
- **Excluded:** `TwinGoldFqt` requires Mathlib `56a00585` (`.lake/build` absent locally).

## Real InfoTree Training Dataset (`soak03-real-tlm`)

See [`real_tlm_manifest.json`](real_tlm_manifest.json) and [`build_real_tlm.py`](build_real_tlm.py):
- Sources: `48/48` `INKY` train + `6/7` `INKY` dev Init-only files (`Canonical.lean` failed standalone elaboration) + `34/34` `soak02_raw` train + `7/7` `soak02_raw` val files. Fresh test families strictly excluded by assertion.
- **Train:** `10,203` unique `(goal, tactic)` steps, `2,846,961` raw bytes, **`2,771,000` distinct packed tokens** (`enc_len=2,513,340`, `dec_len=257,660`, `4,501` terminal). Top tactics: `omega (900)`, `grind (489)`, `decide (379)`, `simp (156)`, `intro h_all (154)`, `rfl (127)`, `split (123)`.
- **Val:** `763` unique steps, `200,063` raw bytes, **`195,575` distinct packed tokens** (`enc_len=179,205`, `dec_len=16,370`, `314` terminal).

## Training Ladder (`soak03-real-tlm`, CPU-only, `5 GiB` cap, `threads=2`)

Distinct corpus tokens (`2,771,000`) are kept separate from repeated training exposure:

| Run | Params | Seen Tok | `×` Params | Eq. Epochs | Wall (s) | Peak GiB | Val bpb (`763` states) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `flat-100k_10x_s17` | 102,065 | 1,021,166 | `10.01×` | `0.37` | 65.0 | 0.955 | `4.5662` |
| `flat-100k_100x_s17` | 102,065 | 10,207,318 | `100.01×` | `3.68` | 560.9 | 0.959 | **`3.2134`** |
| `flat-100k_100x_s29` | 102,065 | 10,207,318 | `100.01×` | `3.68` | 661.6 | 0.954 | `3.2401` |
| `flat-100k_100x_s43` | 102,065 | 10,207,318 | `100.01×` | `3.68` | 664.6 | 0.960 | `3.2387` |
| `loop-100k_100x_s17` | 101,495 | 10,207,318 | `100.57×` | `3.68` | 1530.2 | 1.128 | `3.2570` |
| `flat-1m_p2.5m_s17` | 1,016,375 | 2,498,598 | `2.46×` | `0.90` | 404.5 | 1.107 | `3.1449` |
| `flat-1m_p5m_s17` | 1,016,375 | 5,001,542 | `4.92×` | `1.80` | 833.0 | 1.107 | `2.8720` |
| `flat-1m_p10m_s17` | 1,016,375 | 10,207,318 | `10.04×` | `3.68` | 1664.9 | 1.108 | **`2.6677`** |

3-seed `flat-100k_100x` `val bpb`: **`3.2307 ± 0.0150`**.

## Full Multi-Step Lean 4 Proof Results (`budget=64`, `max_depth=6`, `beam=8`, `auto_k=8`)

| Arm | Params | All (`105`) | Unseen (`88`) | `bpd_nc09` (`17`)* | `hybrid_cca` (`47`) | `spiral` (`8`) | `theysing` (`33`) | Mean Calls | Fwds | Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `auto` | 0 | **53/105 (50.5%)** | **36/88 (40.9%)** | 17/17 | 19/47 | 8/8 | 9/33 | 12.62 | 0 | **7.94** |
| `strong_auto` | 0 | **53/105 (50.5%)** | **36/88 (40.9%)** | 17/17 | 19/47 | 8/8 | 9/33 | 12.25 | 0 | 42.54 |
| `s02_100k` | 102,065 | 20/105 (19.1%) | 4/88 (4.5%) | 16/17 | 2/47 | 0/8 | 2/33 | 7.90 | 136 | 31.58 |
| `s02_100k+auto` | 102,065 | 52/105 (49.5%) | 35/88 (39.8%) | 17/17 | 19/47 | 8/8 | 8/33 | 8.18 | 141 | 32.12 |
| `s02_1m` | 1,016,375 | 20/105 (19.1%) | 5/88 (5.7%) | 15/17 | 2/47 | 0/8 | 3/33 | 7.64 | 125 | 142.85 |
| `s02_1m+auto` | 1,016,375 | **53/105 (50.5%)** | **36/88 (40.9%)** | 17/17 | 19/47 | 8/8 | 9/33 | **7.04** | 126 | 136.04 |
| `s03_100k_10x` | 102,065 | 0/105 (0.0%) | 0/88 (0.0%) | 0/17 | 0/47 | 0/8 | 0/33 | 0.00 | 105 | 35.51 |
| `s03_100k_10x+auto` | 102,065 | **53/105 (50.5%)** | **36/88 (40.9%)** | 17/17 | 19/47 | 8/8 | 9/33 | 12.62 | 203 | 78.31 |
| `s03_100k_100x` (s17) | 102,065 | **41/105 (39.1%)** | **27/88 (30.7%)** | 14/17 | 11/47 | 8/8 | 8/33 | 11.44 | 204 | 56.36 |
| `s03_100k_100x_s29` | 102,065 | 36/105 (34.3%) | 21/88 (23.9%) | 15/17 | 7/47 | 6/8 | 8/33 | 9.18 | 158 | 47.30 |
| `s03_100k_100x_s43` | 102,065 | 39/105 (37.1%) | 25/88 (28.4%) | 14/17 | 9/47 | 8/8 | 8/33 | 15.57 | 279 | 85.94 |
| `s03_100k_100x+auto` (s17/29/43) | 102,065 | 52/105 (49.5%) | 35/88 (39.8%) | 17/17 | 19/47 | 8/8 | 8/33 | 9.87–15.26 | 166–237 | 51.9–75.7 |
| `s03_100k_100x+strong` (s17) | 102,065 | 52/105 (49.5%) | 35/88 (39.8%) | 17/17 | 19/47 | 8/8 | 8/33 | 17.06 | 262 | 105.49 |
| `s03_loop_100k` | 101,495 | **41/105 (39.1%)** | 24/88 (27.3%) | 17/17 | 10/47 | 8/8 | 6/33 | 7.40 | 145 | 49.18 |
| `s03_loop_100k+auto` | 101,495 | 52/105 (49.5%) | 35/88 (39.8%) | 17/17 | 19/47 | 8/8 | 8/33 | 8.16 | 144 | 53.75 |
| `s03_loop_100k+strong` | 101,495 | 52/105 (49.5%) | 35/88 (39.8%) | 17/17 | 19/47 | 8/8 | 8/33 | 13.05 | 210 | 99.62 |
| `s03_1m_2.5m` | 1,016,375 | 38/105 (36.2%) | 21/88 (23.9%) | 17/17 | 6/47 | 7/8 | 8/33 | 7.30 | 161 | 297.00 |
| `s03_1m_2.5m+auto` | 1,016,375 | 52/105 (49.5%) | 35/88 (39.8%) | 17/17 | 19/47 | 8/8 | 8/33 | 10.12 | 171 | 316.02 |
| `s03_1m_5m` | 1,016,375 | 37/105 (35.2%) | 22/88 (25.0%) | 15/17 | 8/47 | 6/8 | 8/33 | 14.98 | 244 | 303.31 |
| `s03_1m_5m+auto` | 1,016,375 | 52/105 (49.5%) | 35/88 (39.8%) | 17/17 | 19/47 | 8/8 | 8/33 | 15.01 | 234 | 320.93 |
| `s03_1m_5m+strong` | 1,016,375 | 52/105 (49.5%) | 35/88 (39.8%) | 17/17 | 19/47 | 8/8 | 8/33 | 19.55 | 298 | 426.98 |
| `s03_1m_10m` | 1,016,375 | 37/105 (35.2%) | 20/88 (22.7%) | **17/17** (`1.06` calls) | 7/47 | 7/8 | 6/33 | 18.02 | 278 | 285.13 |
| `s03_1m_10m+auto` | 1,016,375 | 52/105 (49.5%) | 35/88 (39.8%) | 17/17 | 19/47 | 8/8 | 8/33 | 16.99 | 260 | 272.45 |
| `s03_1m_10m+strong` | 1,016,375 | **53/105 (50.5%)** | **36/88 (40.9%)** | 17/17 | **20/47** | 8/8 | 8/33 | 22.11 | 330 | 373.87 |

`*` `bpd_nc09` is `seen_repo_new_file`, kept separate from `unseen_family` (`N=88`).

3-seed `flat-100k_100x` (`102,065` params): **`all = 38.67 ± 2.52 / 105 (36.8%)`**, **`unseen = 24.33 ± 3.06 / 88 (27.7%)`**.

## Paired Theorem-Level Bootstrap 95% CIs (2,000 resamples)

| Comparison (`A − B`) | All (`N=105`) | `unseen_family` (`N=88`) |
|---|---|---|
| `s03_100k_100x − s03_100k_10x` | **`+0.3905 [+0.2952, +0.4857]`** | **`+0.3068 [+0.2159, +0.4091]`** |
| `s03_100k_100x_s29 − s03_100k_10x` | `+0.3429 [+0.2476, +0.4381]` | `+0.2386 [+0.1477, +0.3295]` |
| `s03_100k_100x_s43 − s03_100k_10x` | `+0.3714 [+0.2762, +0.4571]` | `+0.2841 [+0.1932, +0.3864]` |
| `s03_100k_100x − s02_100k` | **`+0.2000 [+0.1143, +0.2857]`** | **`+0.2614 [+0.1818, +0.3523]`** |
| `s03_1m_5m − s02_1m` | `+0.1619 [+0.0857, +0.2476]` | `+0.1932 [+0.1023, +0.2841]` |
| `s03_1m_2.5m − s03_100k_100x` | `-0.0286 [-0.0857, +0.0286]` | `-0.0682 [-0.1250, -0.0227]` |
| `s03_1m_5m − s03_100k_100x` | `-0.0381 [-0.0952, +0.0095]` | `-0.0568 [-0.1136, -0.0114]` |
| `s03_1m_10m − s03_100k_100x` | `-0.0381 [-0.0952, +0.0190]` | **`-0.0795 [-0.1364, -0.0341]`** |
| `s03_loop_100k − s03_100k_100x` | `+0.0000 [-0.0476, +0.0476]` | `-0.0341 [-0.0795, +0.0000]` |
| `s03_100k_100x − auto` | `-0.1143 [-0.1810, -0.0571]` | `-0.1023 [-0.1705, -0.0455]` |
| `s03_1m_10m − auto` | `-0.1524 [-0.2190, -0.0857]` | `-0.1818 [-0.2614, -0.1136]` |
| `s03_1m_10m+strong − auto` | `+0.0000` (net: `+1` `PgBonsai07.causal_restoration_exact`, `-1` `p8_serial_safe`) | `+0.0000` |

## Mechanism: Tactic Histograms & Multi-Step Proofs

- `auto` (`53/105`): `decide (28)`, `grind (13)`, `omega (11)`, `constructor ; simp (1)`.
- `s02_100k` (`20/105`): `decide (19)`, `dsimp (1)` — `0` multi-step proofs.
- `s02_1m` (`20/105`): `decide (19)`, `grind (1)` — `0` multi-step proofs.
- `s03_100k_100x` (s17, `41/105`): `decide (23)`, `omega (10)`, `simp (5)`, `simp ; decide (2)`, `grind (1)` (`bxor_comm`, `bxor_self`).
- `s03_loop_100k` (`41/105`): `decide (23)`, `omega (8)`, `simp ; decide (6)`, `simp (4)` — **6 verified multi-step proofs** (`ch_false`, `maj_comm12`, `maj_comm23`, `maj_idem`, `bxor_assoc`, `bxor_comm`, all `['propext', 'Quot.sound']`).
- `s03_1m_2.5m` (`38/105`): `decide (27)`, `omega (11)` — `0` multi-step proofs.
- `s03_1m_5m` (`37/105`): `decide (22)`, `omega (9)`, `simp (2)`, `simp ; decide (2)`, `grind (1)`, `rfl (1)`.
- `s03_1m_10m` (`37/105`): `decide (26)`, `omega (7)`, `simp (2)`, `simp only ; decide (1)`, `simp ; decide (1)`.
- **Unique verified win (`s03_1m_10m+strong`):** `PgBonsai07.causal_restoration_exact` closed via `['intros', 'rfl']`, **`axioms: []`** (`19` Lean calls, `3` model forwards, `2.959s`).

## Protocol Audit & Caveats

1. **Three harness bugs caught and fixed before final numbers:**
   - Pre-fix `budget=32` baseline (`auto=25/105`, `unseen=8/88`) starved `depth >= 1` because `auto` tried all `32` tactics at `depth=0`. Fixed symmetrically with `--auto-k 8` matching `--beam 8` at `--budget 64`.
   - `prove.exe` starts from Lean's closed kernel `∀`-type `Expr`; `to_forall_header` fallback inside `standalone_lean_verify` verifies the definitionally identical `∀`-binder header (resolved `8/8` `spiral_tensor` + `DualLDT` false negatives).
   - Naive `":=" in line` split on `let sValid :=` inside `PgBonsai06.identical_sum_distinct_auth`; fixed to match `:= by` first, eliminating all `8/8` mismatches.
2. **Capacity vs exposure confound noted honestly:** at `10.21M` seen tokens (`3.68` ep), `102K` gets **`100.0×`** params while `1.02M` gets **`10.04×`** params; `1.02M` was evaluated with `1` seed per exposure point vs `3` seeds for `102K` `100×`. A `102M`-token `1.02M` run (~4.5h CPU) remains open.
3. **Why `model+auto` missed `p8_serial_safe`:** `constructor` sits at index `6` in `auto_pool[:8]`; interleaving `merged[:8]` kept only the top `4` auto tactics (`omega, grind, decide, simp`) plus top `4` model proposals, terminating at `calls=8` (`budget=64`) without trying `constructor`. Using a non-truncating fallback pool would avoid that loss.
4. **Byte-level LM limitation:** after rank 2 on short unseen goals, `102K` byte-level beam search can emit garbled UTF-8 bytes with very low log-probs (`< -30`), whereas `1.02M` remains syntactically fluent (`omega`, `simp`, `intro i`, `intro h`) — suggesting a subword/Lean-token vocabulary and larger multi-repo corpus (incl. Mathlib) as the next step beyond Init-only families.
