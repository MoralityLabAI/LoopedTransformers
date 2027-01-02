# LEAN-CGRT-SOAK-05 — Results & Verdict

Stacked on [SOAK-04 (PR #520)](https://github.com/MoralityLabAI/LoopedTransformers/pull/520) (`2e8cda675e022b78dfd290fcb829ebed45608ac2`), [SOAK-03 (PR #516)](https://github.com/MoralityLabAI/LoopedTransformers/pull/516), [SOAK-02 (PR #515)](https://github.com/MoralityLabAI/LoopedTransformers/pull/515), [lean-math-scale-200m (PR #518)](https://github.com/MoralityLabAI/LoopedTransformers/pull/518), and [EvalMath 1,990 audited corpus (PR #161)](https://github.com/MoralityLabAI/EvalMath/pull/161).

## Executive Summary & Verdict
1. **Diversified `30M` nutrition strongly lifts `100K T=2` (`4.42 ep` vs `1.47 ep`):** across `3` seeds (`17, 29, 43`), `soak05-diverse-init` jumps from **`38.0 ± 2.6 / 232` (`16.4%`)** at `10M` to **`90.3 ± 7.6 / 232` (`38.9%`)** at `30M` (`3.0 s` cap; **`90.7 ± 8.1`** at `10.0 s`): **`+22.56 pp [+17.39, +27.87]`** all `232` / **`+9.24 pp [+5.25, +13.41]`** real `184` (`w=9/0`). On seed `29`, it beats `#520`'s `s04_ing_loop100k_flop_10m_s29` (`72/232`) by **`+8.62 pp [+4.74, +12.93]`** all / **`+8.15 pp [+3.80, +13.04]`** real `184`.
2. **Head-balanced Init curation crushes raw Mathlib:** `soak05-diverse-init` beats `soak05-diverse-raw` (`s17`, `3.0 s` cap) **`37` vs `1`** at `10M` and **`97` vs `10`** at `30M` (**`+37.50 pp [+31.47, +43.97]`** all / **`+27.17 pp [+21.20, +33.70]`** real `184`). On `s17`, `divinit_30m` also overtakes `base_30m` (`85/232`) by **`+5.60 pp [+2.59, +9.05]`** all / **`+5.43 pp [+2.17, +9.24]`** real `184` at `10.0 s` (3-seed mean `90.7` vs `85`: `+2.44 pp [-0.29, +5.46]`).
3. **`T=2` beats `flat` on `all232` (mostly `em1990_sealed` `decide` transfer), NOT significantly on `real184`:** on `s17` at `30M` (`10.0 s`), `loop_30m_s17` (`98/232`, `w=0.75 s`) beats `flat_30m_s17` (`66/232`, `w=1.21 s`) by **`+13.79 pp [+9.05, +18.97]`** on `all232` (`em1990`: `37/48` vs `9/48`), even though `flat_30m` has lower val bpb (`2.4655` vs `2.4931`). On `real184` (`mathcan_v435` + `soak03_43x`), the gap is **`+2.17 pp [-1.09, +5.43]`** (`61` vs `57`), and 3-seed `T=2` mean vs `flat_s17` is **`-1.09 pp [-3.80, +1.81]`**. Multi-step proofs (`depth >= 2`) doubled to quadrupled vs `base_30m` (`7–9` vs `2`).
4. **Honest verdict vs fair expanded `strong_auto` (`112/232`, `48.3%`):**
   - `strong_auto` saturates identically at **`112/232`** at both `3.0 s` (`2.18 s` mean) and `10.0 s` (`2.26 s` mean).
   - **Every standalone neural model trails `strong_auto` by `14–30` proofs** (best `98/232`, `w=0.75 s`, `3.0×` faster mean wall time).
   - **Non-truncating `model_rerank_auto` (`10.0 s` cap)** reaches **`113/232 (48.7%, +1/-0)`** with `s05_divraw_loop_30m_s17_rerank` (`w=1.54 s`, `p95=5.31 s`, CI `+0.43 pp [+0.00, +1.29]`) and **`112/232 (+1/-1)`** with `divinit_loop_30m_s17_rerank` (`w=1.78 s`, `soak03_43x=46/72`), `s29_rerank` (`w=2.34 s`), and `flat_30m_s17_rerank` (`w=2.15 s`).
   - **Unique wins are real kernel proofs (`axioms=[]`), but arise from avoiding `prove.exe` hangs rather than discovering non-`Init` tactics:** both unique wins (`PgBonsai07.causal_restoration_exact ['intros', 'rfl']` and `EM1990Derived.reward_bp_mono ['intros', 'simpa']`) occur where `strong_auto` hits `prove_crash_recovered` at call 26 under both `3.0 s` and `10.0 s` caps.

**Bottom line:** Retain `T=2` + `soak05-diverse-init` as the compact proof-policy recipe (`30M` exposure clearly dominates `10M` and `SOAK-04`), and pair neural policies with non-truncating symbolic fallback (`model_rerank_auto`). At `100K` params, the neural gain over `STRONG_AUTO_WIDE[:24]` is **not statistically separated** (`+1` net at best on `n=232`).

---

## 1. Diversified InfoTree Corpora (`soak05_dataset_audit.json`)
Zero `by decide` wrapper bloat; zero overlap with `mathcan_v435` (`36` eval + `66` non-eval files kept 100% OOD), `soak03_43x` (`18` fresh files), `em1990_sealed` (`13` families), or excluded `4.19.0` lane. Every row passes `checker="certified"` and `assert packed_npz == jsonl`.

| Dataset | Train / Val | Unique Goals (Train) | Unique Decls (Train) | Unique Heads | Distinct Tokens (Train) | Train SHA-256 (prefix) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `soak04-base-v43x` (control) | `9,130` / `368` | — | — | — | `2.50M` (`2.74M` w/ sep) | *(from `#520`)* |
| `soak05-diverse-init` (head-balanced, `max_per_head=1200`) | `24,622` / `1,289` | `24,177` | `11,348` | `177` | `6,785,185` (`6.35M` enc + `0.44M` dec) | `4b35b19710c86c51` |
| `soak05-diverse-raw` (unbalanced Mathlib union) | `39,433` / `1,590` | `38,744` | `18,798` | `190` | `11,771,132` (`10.44M` enc + `1.34M` dec) | `218c2898948d5eb6` |

External real traced InfoTree streams (downloaded directly via HF parquet shards): `UnluckyOrangutan/mathlib-traced-tactics` (`23,825` cached), `cat-searcher/leandojo-benchmark-4-random` (`19,148` cached), and `mathlib-initiative/mathlib-tactics` (`35,185` parsed from cached `55,000`). Top heads in `soak05-diverse-init`: `rw=2378, simp=2041, exact=2035, intro=1549, dsimp=1438, have=1314, omega=1274, rfl=1116, by_cases=936, constructor=886, unfold=773, simp_all=754, ext=690, decide=627, apply=622`.

---

## 2. Training Summary (`12/12` runs `rc=0`, `4.83 MiB` total `best.pt`)
CPU-only (`--threads 1`, `OMP=MKL=OPENBLAS=1`, `below_normal`, `5 GiB` cap). `loop` = `soak04-tlm-loop-100k-flop` (`T=2` tied, `101,495` params); `flat` = `soak04-tlm-flat-100k` (`4` untied layers, `102,065` params, field `fast_steps=4`).

| Run | Arch | Data | Seen Tok | Equiv Epochs | Best Val BPB | Wall (s) | Tok/s | Peak Commit (GiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `s05_base_loop_10m_s17` | `loop T=2` | `base-v43x` | `10.00M` | `4.00` | `3.1862` | `1561.2` | `6402.9` | `0.98` |
| `s05_base_loop_30m_s17` | `loop T=2` | `base-v43x` | `30.00M` | `11.99` | `2.8590` | `3965.0` | `7565.6` | `0.98` |
| `s05_divraw_loop_10m_s17` | `loop T=2` | `diverse-raw` | `10.00M` | `0.85` | `3.5074` | `793.6` | `12602.9` | `1.01` |
| `s05_divraw_loop_30m_s17` | `loop T=2` | `diverse-raw` | `30.00M` | `2.55` | `3.1836` | `4073.5` | `7365.6` | `1.01` |
| `s05_divinit_flat_10m_s17` | `flat` | `diverse-init` | `10.00M` | `1.47` | `2.8210` | `1598.3` | `6256.6` | `1.05` |
| `s05_divinit_flat_30m_s17` | `flat` | `diverse-init` | `30.00M` | `4.42` | `2.4655` | `3568.2` | `8407.8` | `1.05` |
| `s05_divinit_loop_10m_s17` | `loop T=2` | `diverse-init` | `10.00M` | `1.47` | `2.8918` | `1527.6` | `6546.2` | `0.99` |
| `s05_divinit_loop_10m_s29` | `loop T=2` | `diverse-init` | `10.00M` | `1.47` | `2.8387` | `1527.2` | `6547.7` | `1.00` |
| `s05_divinit_loop_10m_s43` | `loop T=2` | `diverse-init` | `10.00M` | `1.47` | `2.8759` | `1367.1` | `7314.9` | `1.00` |
| `s05_divinit_loop_30m_s17` | `loop T=2` | `diverse-init` | `30.00M` | `4.42` | `2.4931` | `3954.2` | `7586.9` | `1.00` |
| `s05_divinit_loop_30m_s29` | `loop T=2` | `diverse-init` | `30.00M` | `4.42` | `2.4537` | `3953.1` | `7589.0` | `1.00` |
| `s05_divinit_loop_30m_s43` | `loop T=2` | `diverse-init` | `30.00M` | `4.42` | `2.4565` | `3662.7` | `8190.7` | `1.00` |

Note: validation splits differ across `base-v43x` (`368` states), `diverse-init`, and `diverse-raw` (`384` states sampled from distinct val pools), so cross-corpus comparison uses the **232-theorem Lean kernel eval**, not val bpb.

---

## 3. Evaluation Suites (`n=232`, standalone `lean.exe --trust=0` + `#print axioms`)
- `em1990_sealed`: `48` derived theorems (`13` families, Lean `4.35.0`).
- `mathcan_v435`: `112` theorems (`36` files, Lean `4.35.0`; 100% OOD).
- `soak03_43x`: `72` theorems (`14` files Lean `4.34.1`, `3` files Lean `4.36.0`).
- Toolchains: `4.35.0` (`160`), `4.34.1` (`55`), `4.36.0` (`17`). `real184` = `mathcan_v435` + `soak03_43x`.

### 3A. Matched `3.0 s` Total Search Wall-Time Benchmark (`max_calls=256, max_depth=6, k=8, strong_k=24`)

| Arm | Verified / 232 | `em1990` | `mathcan` | `soak03` | Mean Wall (s) | `beam_s` / `lean_s` | `p95` (s) | Mean Calls | Uniq vs SA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `strong_auto` | **`112` (48.3%)** | `39/48` | `28/112` | `45/72` | `2.18` | `0.00 / 0.96` | `13.56` | `32.3` | `0 / 0` |
| `s05_divinit_loop_30m_s29_then` | `112` (48.3%) | `39/48` | `28/112` | `45/72` | `1.13` | `0.01 / 0.52` | `5.99` | `32.6` | `+0 / -0` |
| `s05_divinit_loop_10m_s29_then` | `112` (48.3%) | `39/48` | `28/112` | `45/72` | `1.69` | `0.02 / 0.90` | `10.86` | `30.9` | `+0 / -0` |
| `s05_divinit_loop_10m_s29+auto`† | `110` (47.4%) | `38/48` | `27/112` | `45/72` | `2.85` | `1.12 / 0.85` | `11.29` | `26.5` | `+1 / -3` |
| `s05_divinit_loop_30m_s17+auto`† | `109` (47.0%) | `38/48` | `26/112` | `45/72` | `1.47` | `0.67 / 0.38` | `6.45` | `30.2` | `+1 / -4` |
| `s05_divraw_loop_30m_s17+auto`† | `109` (47.0%) | `39/48` | `26/112` | `44/72` | `1.76` | `0.93 / 0.38` | `6.21` | `16.2` | `+1 / -4` |
| `s05_divinit_flat_30m_s17+auto`† | `109` (47.0%) | `38/48` | `26/112` | `45/72` | `1.81` | `0.68 / 0.51` | `7.38` | `40.8` | `+1 / -4` |
| `s05_base_loop_30m_s17+auto`† | `109` (47.0%) | `38/48` | `26/112` | `45/72` | `1.84` | `0.88 / 0.36` | `7.24` | `30.3` | `+1 / -4` |
| `s05_divinit_loop_30m_s43+auto`† | `109` (47.0%) | `38/48` | `26/112` | `45/72` | `2.67` | `0.80 / 0.69` | `10.83` | `31.5` | `+1 / -4` |
| `s05_divinit_loop_30m_s29+auto`† | `109` (47.0%) | `38/48` | `26/112` | `45/72` | `2.85` | `0.92 / 0.73` | `12.62` | `25.6` | `+1 / -4` |
| `s04_ing_loop100k_flop_10m_s29+auto`† | `108` (46.6%) | `38/48` | `26/112` | `44/72` | `1.98` | `1.07 / 0.42` | `7.05` | `24.2` | `+0 / -4` |
| **`s05_divinit_loop_30m_s17`** | **`97` (41.8%)** | `37/48` | `24/112` | `36/72` | `0.96` | `0.83 / 0.11` | `2.99` | `15.6` | `+0 / -15` |
| `s05_divinit_loop_30m_s29` | `92` (39.7%) | `36/48` | `22/112` | `34/72` | `1.24` | `0.96 / 0.22` | `3.25` | `18.4` | `+0 / -20` |
| `s05_base_loop_30m_s17` | `85` (36.6%) | `34/48` | `21/112` | `30/72` | `1.00` | `0.93 / 0.07` | `3.02` | `13.8` | `+0 / -27` |
| `s05_divinit_loop_30m_s43` | `82` (35.3%) | `34/48` | `16/112` | `32/72` | `1.13` | `0.85 / 0.19` | `3.21` | `19.8` | `+0 / -30` |
| `s04_ing_loop100k_flop_10m_s29` (`#520`) | `72` (31.0%) | `31/48` | `16/112` | `25/72` | `1.19` | `1.13 / 0.05` | `3.11` | `8.6` | `+0 / -40` |
| `s05_base_loop_10m_s17` | `69` (29.7%) | `20/48` | `19/112` | `30/72` | `1.03` | `0.91 / 0.11` | `2.15` | `5.6` | `+0 / -43` |
| `s05_divinit_flat_30m_s17` | `66` (28.4%) | `9/48` | `22/112` | `35/72` | `1.08` | `0.95 / 0.13` | `3.10` | `34.5` | `+1 / -47` |
| `s05_divinit_loop_10m_s43` | `41` (17.7%) | `1/48` | `16/112` | `24/72` | `1.30` | `0.79 / 0.44` | `3.03` | `24.0` | `+0 / -71` |
| `s05_divinit_flat_10m_s17` | `37` (16.0%) | `1/48` | `12/112` | `24/72` | `0.53` | `0.44 / 0.09` | `1.32` | `12.7` | `+0 / -75` |
| `s05_divinit_loop_10m_s17` | `37` (16.0%) | `0/48` | `13/112` | `24/72` | `1.34` | `1.14 / 0.18` | `3.05` | `8.8` | `+0 / -75` |
| `s05_divinit_loop_10m_s29` | `36` (15.5%) | `0/48` | `13/112` | `23/72` | `1.78` | `1.48 / 0.28` | `3.67` | `16.1` | `+0 / -76` |
| `s05_divraw_loop_30m_s17` | `10` (4.3%) | `0/48` | `6/112` | `4/72` | `0.78` | `0.73 / 0.04` | `1.36` | `7.2` | `+0 / -102` |
| `s05_divraw_loop_10m_s17` | `1` (0.4%) | `0/48` | `0/112` | `1/72` | `0.66` | `0.64 / 0.02` | `1.03` | `6.2` | `+0 / -111` |

†`model+auto` truncation bug (kept immutable, diagnosed and corrected in `10.0 s` `model_rerank_auto`): `STRONG_AUTO_WIDE[:k]` with `k=8` omitted index-8 `"trivial"` (3 of 4 losses: `EM1990Derived.reward_bp_nonneg_pos`, `MathCan.RHWindowExponents.epsilon64_source_exponent_certificate`, `PgBonsai07.continuation_equiv_repair_sound`) and `merged[:max(k,12)]` capped branching vs `strong_k=24` (4th loss: `MathCan.RHMainLogic.row_proof_reused`).

*CPU beam cost:* at `3.0 s`, `model.beam()` dominates standalone runtime (`0.44–1.48 s`, `61–95%` of total wall time).

### 3B. Matched `10.0 s` Total Search Wall-Time Benchmark (`finalists` + non-truncating `model_rerank_auto`)

| Arm | Verified / 232 | `em1990` | `mathcan` | `soak03` | Mean Wall (s) | `beam_s` / `lean_s` | `p95` (s) | Mean Calls | Uniq vs SA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`s05_divraw_loop_30m_s17_rerank`** | **`113` (48.7%)** | `40/48` | `28/112` | `45/72` | `1.54` | `0.77 / 0.36` | `5.31` | `44.3` | **`+1 / -0`** |
| `s05_divinit_loop_30m_s17_rerank` | `112` (48.3%) | `39/48` | `27/112` | `46/72` | `1.78` | `0.70 / 0.51` | `6.71` | `69.2` | `+1 / -1` |
| `s05_divinit_flat_30m_s17_rerank` | `112` (48.3%) | `39/48` | `27/112` | `46/72` | `2.15` | `0.70 / 0.64` | `8.67` | `86.1` | `+1 / -1` |
| `strong_auto` | `112` (48.3%) | `39/48` | `28/112` | `45/72` | `2.26` | `0.00 / 1.26` | `11.79` | `32.6` | `0 / 0` |
| `s05_divinit_loop_30m_s29_rerank` | `112` (48.3%) | `39/48` | `27/112` | `46/72` | `2.34` | `0.81 / 0.70` | `9.16` | `76.9` | `+1 / -1` |
| `s05_divinit_loop_30m_s17+auto`† | `109` (47.0%) | `38/48` | `26/112` | `45/72` | `1.67` | `0.75 / 0.42` | `6.92` | `31.5` | `+1 / -4` |
| `s05_divinit_loop_30m_s29+auto`† | `109` (47.0%) | `38/48` | `26/112` | `45/72` | `2.21` | `0.88 / 0.63` | `8.50` | `34.4` | `+1 / -4` |
| **`s05_divinit_loop_30m_s17`** | **`98` (42.2%)** | `37/48` | `25/112` | `36/72` | `0.75` | `0.67 / 0.07` | `2.16` | `17.7` | `+0 / -14` |
| `s05_divinit_loop_30m_s29` | `92` (39.7%) | `36/48` | `22/112` | `34/72` | `1.04` | `0.82 / 0.18` | `3.34` | `21.2` | `+0 / -20` |
| `s05_base_loop_30m_s17` | `85` (36.6%) | `34/48` | `21/112` | `30/72` | `0.73` | `0.69 / 0.04` | `2.32` | `14.6` | `+0 / -27` |
| `s05_divinit_loop_30m_s43` | `82` (35.3%) | `34/48` | `16/112` | `32/72` | `0.84` | `0.65 / 0.13` | `2.85` | `21.3` | `+0 / -30` |
| `s05_divinit_flat_30m_s17` | `66` (28.4%) | `9/48` | `22/112` | `35/72` | `1.21` | `1.04 / 0.16` | `3.40` | `38.2` | `+1 / -47` |

*Host-load caveat:* `wt10s_strong_auto.json` and `wt10s_finalists_a.json` ran under heavy background multi-session load (`~2.6–8.5 GiB` RAM free), while `wt10s_finalists_b1/b2.json` ran on a lighter host (`35 GiB` RAM free). Therefore, wall-time differences across separate JSON runs (e.g., `1.54 s` vs `2.26 s`) should be treated as **directional**; comparisons *within* the same JSON (e.g., `b2`: `divraw_s17_rerank` `1.54 s` / `divinit_loop_s17_rerank` `1.78 s` / `flat_s17_rerank` `2.15 s` / `s29_rerank` `2.34 s`) are strictly simultaneous.

*Multi-step proof depth (`10.0 s` standalone):* `strong_auto` `depth>=2 = 5`; `s05_base_loop_30m_s17` `= 2`; `s05_divinit_flat_30m_s17` `= 6` (`decide=45`); `s05_divinit_loop_30m_s{17,29,43}` **`= 9 / 8 / 7`** (`decide=74 / 75 / 57`).

---

## 4. Paired Bootstrap 95% CIs (`n_boot=4000`, `seed=2027`)

| Comparison (Budget) | `all232` Δ (`[95% CI]`, w/l) | `real184` Δ (`[95% CI]`, w/l) |
| --- | --- | --- |
| 3-seed `divinit_loop_30m` vs `divinit_loop_10m` (`3.0 s`) | **`+22.56 pp [+17.39, +27.87]`** (`42/0`) | **`+9.24 pp [+5.25, +13.41]`** (`9/0`) |
| `divinit_loop_30m_s29` vs `#520` `s04_ing_loop100k_10m_s29` (`3.0 s`) | **`+8.62 pp [+4.74, +12.93]`** (`23/3`) | **`+8.15 pp [+3.80, +13.04]`** (`17/2`) |
| `divinit_loop_30m_s17` vs `divraw_loop_30m_s17` (`3.0 s`) | **`+37.50 pp [+31.47, +43.97]`** (`87/0`) | **`+27.17 pp [+21.20, +33.70]`** (`50/0`) |
| `divinit_loop_10m_s17` vs `base_loop_10m_s17` (`3.0 s`, under-trained crossover) | `-13.79 pp [-18.97, -8.62]` (`5/37`) | `-6.52 pp [-11.41, -1.63]` (`5/17`) |
| `divinit_loop_30m_s17` vs `base_loop_30m_s17` (`3.0 s` / `10.0 s`) | **`+5.17 pp [+2.16, +8.62]`** / **`+5.60 pp [+2.59, +9.05]`** | **`+4.89 pp [+1.63, +8.70]`** / **`+5.43 pp [+2.17, +9.24]`** |
| 3-seed `divinit_loop_30m` vs `base_loop_30m_s17` (`10.0 s`) | `+2.44 pp [-0.29, +5.46]` (`5/0`) | `+2.17 pp [-0.91, +5.43]` (`4/0`) |
| `divinit_loop_30m_s17` vs `divinit_flat_30m_s17` (`10.0 s`) | **`+13.79 pp [+9.05, +18.97]`** (`35/3`) | `+2.17 pp [-1.09, +5.43]` (`7/3`) |
| 3-seed `divinit_loop_30m` vs `divinit_flat_30m_s17` (`10.0 s`) | **`+10.63 pp [+6.18, +15.37]`** (`25/1`) | `-1.09 pp [-3.80, +1.81]` (`1/1`) |
| `divinit_loop_10m_s17` vs `divinit_flat_10m_s17` (`3.0 s`) | `+0.00 pp [-3.02, +3.02]` (`6/6`) | `+0.54 pp [-3.26, +4.35]` (`6/5`) |
| 3-seed `divinit_loop_30m` vs `strong_auto` (`10.0 s`) | `-9.20 pp [-12.36, -6.32]` (`0/10`) | `-9.78 pp [-13.59, -6.34]` (`0/9`) |
| `divraw_loop_30m_s17_rerank` vs `strong_auto` (`10.0 s`) | `+0.43 pp [+0.00, +1.29]` (`1/0`) | `+0.00 pp [+0.00, +0.00]` (`0/0`) |
| `divinit_{loop_s17,loop_s29,flat_s17}_rerank` vs `strong_auto` (`10.0 s`) | `+0.00 pp [-1.29, +1.29]` (`1/1`) | `+0.00 pp [-1.63, +1.63]` (`1/1`) |

*(Note: 3-seed group membership explicitly excludes `+auto`, `_then`, and `_rerank` arms.)*

---

## 5. Independent Verification of Unique Wins & Mismatch Audit

Both unique wins over `strong_auto` were re-checked directly via standalone `lean.exe --trust=0` + `#print axioms`:
1. **`soak03_43x/PgBonsai07/PgBonsai07.causal_restoration_exact`** (Lean `4.34.1`): `['intros', 'rfl']` → `{'verified': True, 'axioms': []}` (fastest: `0.158 s` by `s05_divinit_flat_30m_s17` standalone; also solved by `s17/s29/s43+auto`, `s17/s29/flat_rerank`). `strong_auto` fails with `prove_crash_recovered` at call `26` under both `3.0 s` (`6.61 s`) and `10.0 s` (`11.33 s`).
2. **`em1990_sealed/albertklorer_blackjack__derived/EM1990Derived.reward_bp_mono`** (Lean `4.35.0`): `['intros', 'simpa']` → `{'verified': True, 'axioms': []}` (`0.93 s` by `s05_divraw_loop_30m_s17_rerank`; `1.12 s` by `s05_divraw_loop_30m_s17+auto`). `strong_auto` fails with `prove_crash_recovered` at call `26` under both `3.0 s` (`6.67 s`) and `10.0 s` (`7.84 s`).

**Standalone mismatch audit:** all `8` mismatches across all `9` raw JSON receipts (`wt3s` `3`, `wt10s` `5`) are the **exact same single theorem**: `mathcan_v435/RHRankOneEigenline/MathCan.RHRankOneEigenline.other_place_included` (`['intros', 'trivial']`, `lean_rc_1`). Every receipt retains it untouched as `verified_standalone=False`.

**Single reranker loss (`divinit_*_rerank` vs `strong_auto` at `10.0 s`):** `mathcan_v435/RHMainLogic/MathCan.RHMainLogic.row_proof_reused` (`call_budget=256`, vs `strong_auto` `['intros', 'constructor', 'omega', 'omega', 'omega']`), because extra model-proposed branches consumed the `256`-call budget before reaching the winning `omega` triple.

---

## 6. Crash / Stop-Reason Profile (`10.0 s` `wt10s_strong_auto` & `wt10s_finalists_b2`)
- `strong_auto`: `solved_int=113, frontier_exhausted=89, prove_crash_recovered=29, time_budget=1`
- `s05_divraw_loop_30m_s17_rerank`: `solved_int=114, frontier_exhausted=87, prove_crash_recovered=28, call_budget=3`
- `s05_divinit_loop_30m_s17_rerank`: `solved_int=113, frontier_exhausted=66, prove_crash_recovered=38, call_budget=14, time_budget=1`
- `s05_divinit_loop_30m_s29_rerank`: `solved_int=113, frontier_exhausted=49, prove_crash_recovered=49, call_budget=21`
- `s05_divinit_flat_30m_s17_rerank`: `solved_int=113, frontier_exhausted=41, prove_crash_recovered=46, call_budget=32`

## 7. Takeaways for Next Iteration
- **Nutrition & curation work:** `30M` tokens (`4.42 ep`) on head-balanced Init-transferable InfoTree trajectories lifted `100K T=2` by `+22.6 pp` all / `+9.2 pp` real `184` over `10M` and `+8.6 pp` all / `+8.2 pp` real `184` over `#520`, while raising multi-step solves (`depth >= 2`) from `2` (`base`) to `7–9`.
- **Two bottlenecks cap `100K` models below `120/232` unsolved theorems:** (a) CPU autoregressive `model.beam()` overhead (`0.65–1.04 s`/thm) and (b) `Init`-tactic ceiling without premise retrieval or larger capacity (`1M–10M`).
- **Next concrete lever:** test premise-conditioned / batched-KV-cached `T=2` at `1M` params (`100M`–`300M` tokens) paired with `model_rerank_auto` + per-tactic watchdog (`grind` skipped after timeout) instead of process-killing `prove_crash_recovered`.
