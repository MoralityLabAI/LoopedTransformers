# Arm 3C Report: LCGRT-v4 Multi-Step Proof-DAG Reasoner on `TwinGoldFqt` + Bhatt–Kollár `Resolutions`

**Date:** `2026-12-18`  
**Evidence Tier:** `development_only` — strictly whole-module disjoint `dev_train` / `dev_val` splits across `patrickdugan/TwinGoldFqt` (`Lean v4.35.0`) and Bhatt & Kollár `Resolutions` (`Lean v4.33.1`); zero contact with any sealed `test_*` cohort (`SealGuard` enforced throughout).  
**Compute:** `100%` CPU FP32 (`0 MiB` GPU VRAM), 2 independent seeds (`17`, `29`), live Windows → WSL2 `PyPantograph 0.3.19` multi-step BFS + mandatory standalone `lake env lean` `#print axioms` certification (`{propext, Classical.choice, Quot.sound}` only, zero `sorryAx`).

---

## 1. Benchmark & Strictly Causal Multi-Hop DAG Setup

Built by [`data_dag.py`](data_dag.py) from [`../leandojo_gym/twingold_fqt_slice.json`](../leandojo_gym/twingold_fqt_slice.json) (`73` modules / `48` DAG layers, `583` tactic theorems) and [`../leandojo_gym/resolutions_leaf_slice.json`](../leandojo_gym/resolutions_leaf_slice.json) (`12` leaf modules, `265` tactic theorems):

- **Disjoint Module Split (`0` module overlap):**
  - `dev_train`: **`63` modules**, **`594` proof trajectories**, **`2,776` causal proof steps** (capped at `10` steps/theorem).
  - `dev_val`: **`22` unseen modules**, **`254` proof trajectories**, **`1,103` causal proof steps**.
- **32-Node Multi-Hop Causal Proof Graph:** `GOAL` (slot `0`), up to `8` local hypotheses (`1..8`), `10` strictly preceding in-file declarations (`< line`, `9..18`), `10` strictly upstream cross-module declarations (`dag_layer < d`, `19..28`), and `3` prior-step context nodes (`< k`, `29..31`), linked by `8` typed causal edge relations including `INFILE_A -> INFILE_B` and `CROSS_MOD -> INFILE` multi-hop edges (computed strictly from upstream bodies; zero target proof visibility).
- **Structural Density on `dev_val`:**
  - **`92.20%`** of held-out proof graphs contain genuine multi-hop causal DAG edges (`INFILE_DEP` / `CROSS_INFILE_DEP`).
  - **`61.29%`** of individual proof steps contain `>= 1` step-level ground-truth premise inside the 32-node causal graph (`26.93%` in-file, `15.96%` upstream cross-module).
  - **`68.27%`** of steps contain candidate premises used at *later* steps (`> k`) of the same proof — directly motivating **`NonNegativePUPolicyLoss`** (keeping future-step premises unlabeled in `U_t` instead of falsely punishing them as hard negatives).

---

## 2. Two-Seed Held-Out `dev_val` Scorecard (`seeds = [17, 29]`, `K_eval = 6`)

All four architectures share the exact `head_rank = 16` low-rank bottleneck (`80D` dark fiber `ker(P_head)` in `d=96`) and are param-matched (`Flat-4L`, `LCGRT-v3B-Loop`, `LCGRT-v4-Core` within `1.28%`; `LCGRT-v4-Full` adds `14.5k` params for `PerNodeOrthogonalCarry`):

| Model | Params | Fam Acc@1 | Prem R@1 | Prem R@3 | Prem MRR | INFILE MRR | CROSS_MOD MRR | Deep `L16+` MRR | Late Steps (`k>=1`) MRR | Lyap Descent Rate | `||W_s||_2` (`SV>1`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`Flat-4L`** (4 untied blocks, CE+BCE) | `213,194` | `0.4882` | `0.5111` | `0.7956` | `0.6707` | `0.6269` | `0.6777` | **`0.6806`** | `0.6558` | `0.6266` | — |
| **`LCGRT-v3B-Loop`** (Arm 3B baseline, CE+BCE) | `210,474` | **`0.4928`** | `0.5000` | `0.7742` | `0.6605` | `0.6217` | `0.6705` | `0.6596` | `0.6460` | `0.6396` | `0.9200` (`0`) |
| **`LCGRT-v4-Core`** (+nnPU +PCGrad +Coh +Lyap) | `210,474` | `0.4914` | **`0.5149`** | **`0.8009`** | **`0.6719`** | `0.6194` | **`0.6912`** | `0.6764` | **`0.6602`** | `0.6172` | `0.9200` (`0`) |
| **`LCGRT-v4-Full`** (+`PerNodeOrthogonalCarry`) | `225,002` | `0.4765` | `0.5000` | `0.7897` | `0.6606` | **`0.6345`** | `0.6556` | `0.6575` | `0.6434` | **`0.8599`** | `0.9200` (`0`) |

### Key Offline Findings (`summary.json`)
1. **Pure Objective & PCGrad Upgrade (`LCGRT-v3B-Loop` → `LCGRT-v4-Core`, exact same `210,474` params):**
   - Lifts overall **`Prem R@1 +1.49 pp`** (`50.00% → 51.49%`), **`Prem R@3 +2.67 pp`** (`77.42% → 80.09%`), and **`Prem MRR +1.14 pp`** (`0.6605 → 0.6719`), **beating `Flat-4L` across `Prem R@1`, `Prem R@3`, `Prem MRR`, `CROSS_MOD MRR`, `Late Steps MRR`, and `Fam Acc@1`!**
   - Strongest gain is on **48-layer multi-hop `CROSS_MOD` premise retrieval (`0.6912`)**, beating `LCGRT-v3B-Loop` by **`+2.07 pp`** and `Flat-4L` by **`+1.35 pp`** consistently on both seeds (`s17: 0.6938`, `s29: 0.6886` vs `Flat-4L 0.6783 / 0.6771`).
   - **Monotone depth extrapolation (`K = 3 → 6 → 10`):** `0.6703 → 0.6719 → 0.6721` (`ws_sigma1 = 0.9200`, `0` singular values `> 1`, `pcgrad_mean_cos = +0.8781`, `0.0%` conflict rate).
   - **Active-Row `Adaptive-K` (`run_adaptive_loop`, Seed 17):** cuts mean iterations from `K=10` to **`7.42` (`25.8%` FLOP reduction)** with **exact `0.0000` MRR loss (`0.6152 == 0.6152`)**, **exact `0.0000` Fam Acc loss (`0.5677 == 0.5677`)**, and real CPU wall-clock speedup (`0.638s → 0.576s`).
2. **Causal `PerNodeOrthogonalCarry` Diagnostics (`LCGRT-v4-Full` vs `Carry_Zeroed`, 2-seed means):**
   - **#1 `INFILE MRR` (`0.6345`)**, beating `LCGRT-v3B-Loop` (`+1.28 pp`) and `Flat-4L` (`+0.76 pp`).
   - **#1 Monotone Remaining-Step Lyapunov Descent (`85.99%` vs `62.66%` `Flat-4L` / `63.96%` `v3B`)** — zeroing carry (`Carry_Zeroed`) collapses Lyapunov descent by **`-26.2 pp`** (`0.8740 → 0.6125` on `s17`), proving the unitary carry register tracks multi-step proof progress cleanly.
   - **Failed-Attempt Retry Suppression:** after a single `OUTCOME_ERR` + `EVT_TRIED_ERR` carry write on the top false-positive candidate, `LCGRT-v4-Full` suppresses its logit by **`-3.06`** (`-3.61` on `s17`) and demotes **`95.87%`** of failed decoys (`0.0%` when carry is zeroed).
   - **Dead-End `bot_head` Calibration:** **`0.0074`** mean probability on solvable states vs **`0.9934`** on exhausted dead-ends.
3. **Exact `80D` LSA Dark-Fiber (`ker(P_head)`) Audit (Seed 17):**
   - Across all three looped architectures, exact `fiber_preserving_dark_patch` (`chord = 0.25`) at final loop `r = 6` achieves `radius_rel_err = 2e-7`, `head_rel_err = 0.0`, and `max |Δlogit| <= 2.38e-6` (`1.43e-6` on `v3B`, `2.38e-6` on `v4-Core` and `v4-Full`).

---

## 3. Live Pantograph Mining (`dev_train`) & Held-Out `dev_val` Multi-Step BFS Certification

### Phase 3A — Live `SafeKernelNegativeMiner` on `TwinGoldFqt` `dev_train` (`Lean v4.35.0`)
- Probed `8` `dev_train` theorems across `Pole`, `Bounds`, and `PrimePairs` (`0` contact with `dev_val`) via live Windows→WSL2 Pantograph `0.3.19` (`v4.35.0`).
- Mined **`18` real kernel `err` transitions**, **`6` verified child-conditioned 1-ply `dead_end` transitions**, and kept **`8` valid `ok_unlabeled` transitions** safely in `U_t` (`7` premise graphs used for 1 lightweight `4`-epoch mined-nnPU fine-tuning round → `LCGRT-v4-Mined`).

### Phase 3B — Head-to-Head Live Multi-Step `SoftQuarantineFrontier` BFS on Unseen `dev_val` Modules
Evaluated all `6` policies on the exact same `17` unseen `dev_val` theorems (`15` loaded cleanly: `11` across `6` unseen `TwinGoldFqt` modules `L16–L36` on **`Lean v4.35.0`**, plus `4` across `2` unseen Bhatt–Kollár `Resolutions` leaf modules on **`Lean v4.33.1`**; budget `max_expansions = 8`, `beam = 6`, mandatory standalone `lake env lean` + `#print axioms` certification; full receipts in [`live_bfs_receipts.json`](live_bfs_receipts.json)):

| Policy | Live Certified (`dev_val`) | `TwinGoldFqt` (`v4.35.0`) | `Resolutions` (`v4.33.1`) | Mean Expansions (Solved) | Standalone-Certified Unseen Theorems |
|---|---:|---:|---:|---:|---|
| **`Auto-Baseline`** (generic tactics only) | **`0 / 15` (`0.0%`)** | `0 / 11` | `0 / 4` | — | *(none)* |
| **`LCGRT-v3B-Loop`** | `2 / 15` (`13.3%`) | `1 / 11` | `1 / 4` | `3.0` | `singularDeviation_nonneg`, `substitution_constant` |
| **`LCGRT-v4-Core`** | `2 / 15` (`13.3%`) | `1 / 11` | `1 / 4` | **`2.0`** | `singularDeviation_nonneg`, `parameter_mul_parameterInverse` |
| **`LCGRT-v4-Full`** (+Carry) | `2 / 15` (`13.3%`) | `1 / 11` | `1 / 4` | **`2.0`** | `singularDeviation_nonneg`, `parameter_mul_parameterInverse` |
| **`Flat-4L`** | **`3 / 15` (`20.0%`)** | `1 / 11` | `2 / 4` | **`2.0`** | `singularDeviation_nonneg`, `substitution_constant`, `parameter_mul_parameterInverse` |
| **`LCGRT-v4-Mined`** (+Carry + Live Kernel Mining) | **`3 / 15` (`20.0%`)** | **`1 / 11`** | **`2 / 4`** | **`2.0`** | **`singularDeviation_nonneg`, `substitution_constant`, `parameter_mul_parameterInverse`** |

**Verified Multi-Step Proofs Discovered Live by `LCGRT-v4-Mined` (All 3 Axiom-Clean):**
1. **`TwinGoldFqt.singularDeviation_nonneg`** (`TwinGoldFqt` `L25` unseen `dev_val`, `Lean v4.35.0`, `exp = 2`, SHA `317ddcf12cd8ec49`, axioms `['propext', 'Classical.choice', 'Quot.sound']`):
   `['unfold singularDeviation', 'split_ifs <;> positivity']`
2. **`ChartIsomorphism.substitution_constant`** (`Resolutions` unseen `dev_val`, `Lean v4.33.1`, `exp = 2`, SHA `6da1a4f6d37268f5`, axioms `['propext', 'Classical.choice', 'Quot.sound']`):
   `['unfold substitution', 'simp [substitution_parameter]']` *(uses causal in-file lemma `substitution_parameter`; rescued zero-shot after `TwinGoldFqt`-only `dev_train` kernel mining!)*
3. **`ChartIsomorphism.parameter_mul_parameterInverse`** (`Resolutions` unseen `dev_val`, `Lean v4.33.1`, `exp = 2`, SHA `52ea8e6167001b5f`, axioms `['propext', 'Classical.choice', 'Quot.sound']`):
   `['unfold parameterInverse', 'simp [parameterMap_algebraMap]']` *(novel 2-step proof using causal in-file lemma `parameterMap_algebraMap`)*

---

## 4. `LCGRT-v4` + AMD XDNA2 NPU Hybrid Multi-Step Prover (`npu_hybrid_prover.py`)

To overcome template-synthesis limits with **`0 MiB` discrete GPU VRAM** and `< 1` host CPU core for LLM inference, [`npu_hybrid_prover.py`](npu_hybrid_prover.py) pairs our trained `210k–225k` `LCGRT-v4` proof-DAG retriever/value/carry backbone with **`Nanbeige-4.2-3B` (`Q4_1`, `n_loops = 2`, 44 effective layers)** running natively on the **AMD Ryzen AI XDNA2 NPU** via wave-synchronous `NanbeigeNPURunner.generate_batched` (`batch_tile = 12`, `max_new = 40`, `2` waves + 1-ply closer probe, `90` total batched NPU prompts peaking at `14.11 tok/s` aggregate decode / `31.03 tok/s` prefill, `0 MiB` GPU VRAM).

Evaluated head-to-head on the **exact same `15` Arm 3C unseen `dev_val` theorems** plus **`5` additional unseen multi-step `TwinGoldFqt` `dev_val` theorems** (`20` loaded unseen `dev_val` theorems total: `16` `TwinGoldFqt` `L16–L36` on `Lean v4.35.0`, `4` Bhatt–Kollár `Resolutions` on `Lean v4.33.1`; full receipts in [`npu_hybrid_receipts.json`](npu_hybrid_receipts.json)):

| Policy / System | Arm 3C Core-15 (`dev_val`) | Full 20 Unseen (`dev_val`) | `TwinGoldFqt` (`v4.35.0`) | `Resolutions` (`v4.33.1`) | Newly Certified Unseen Theorems |
|---|---:|---:|---:|---:|---|
| **`Auto-Baseline`** (generic tactics only) | `0 / 15` (`0.0%`) | — | `0 / 11` | `0 / 4` | *(none)* |
| **`NPU-Only-Blind`** (`Nanbeige-4.2-3B` XDNA2 NPU, no `LCGRT-v4` retrieval) | `1 / 15` (`6.7%`) | `2 / 20` (`10.0%`) | `2 / 16` | **`0 / 4` (`0.0%`)** | `singularDeviation_nonneg`, `linear_family_wronskian` |
| **`LCGRT-v4-Core` / `Full`** (template-only) | `2 / 15` (`13.3%`) | — | `1 / 11` | `1 / 4` | `singularDeviation_nonneg`, `parameter_mul_parameterInverse` |
| **`Flat-4L` / `LCGRT-v4-Mined`** (template-only) | `3 / 15` (`20.0%`) | — | `1 / 11` | `2 / 4` | + `substitution_constant` |
| **`LCGRT-v4-Core + XDNA2 NPU` (Hybrid)** | **`4 / 15` (`26.7%`)** | **`5 / 20` (`25.0%`)** | **`2 / 16`** | **`3 / 4` (`75.0%`)** | **`+ tail_nonnegative (L30), + substitution_parameter`** |
| **`LCGRT-v4-Full (+Carry) + XDNA2 NPU` (Full Hybrid)** | **`4 / 15` (`26.7%`)** | **`5 / 20` (`25.0%`)** | **`2 / 16`** | **`3 / 4` (`75.0%`)** | **`+ tail_nonnegative (L30), + substitution_parameter`** |

### Key Hybrid Prover Findings (`npu_hybrid_receipts.json`)
1. **`4×` Gain Over Blind NPU (`4/15` vs `1/15` on Core-15; `3/4 = 75%` vs `0/4 = 0%` on Unseen `Resolutions`):** Without `LCGRT-v4`'s causal in-file and cross-module premise retrieval, blind `Nanbeige-4.2-3B` solves `0/4` unseen `Resolutions` theorems and misses Layer-30 `GateDeletion.tail_nonnegative` because it cannot guess project-local definitions (`binomialTail`, `substitution`, `parameterInverse`).
2. **Clears Every Template-Only Model (`4/15 = 26.7%` vs `3/15` `Flat-4L`/`LCGRT-v4-Mined`, `2/15` `v3B`/`v4-Core`, `0/15` `Auto-Baseline`):** Conditioning `Nanbeige-4.2-3B` on `LCGRT-v4`'s retrieved signatures unlocked **`ChartIsomorphism.substitution_parameter`** (`['rw [substitution]', 'norm_num']`, SHA `c37bae7401b72f81` — unsolved by all 6 template-only models and blind NPU!) AND unseen Layer-30 **`GateDeletion.tail_nonnegative`** (`['unfold binomialTail', 'positivity']`, SHA `8447d188298bda1e`, shorter than the original Astra proof!) — every proof standalone `#print axioms` certified (`['propext', 'Classical.choice', 'Quot.sound']` only, `0` `sorryAx`).
3. **Hard RPC Deadlock Protection (`bridge.py`):** Added a daemon reader + `30s` per-step / `180s` startup RPC timeout in [`../leandojo_gym/bridge.py`](../leandojo_gym/bridge.py) plus per-wave disk caching so stalled Lean tactics auto-recover cleanly without deadlocking multi-wave search.

---

## 5. Honest Gaps & Next Scaling Priorities

1. **Multi-step tactic argument synthesis is now the primary live-BFS bottleneck (not premise ranking):** Our models already rank the right causal premises at **`80.1% R@3` / `0.691 CROSS_MOD MRR`**, yet `12/15` unseen `dev_val` theorems require multi-argument instantiation (`have`, `obtain`, `calc`, `induction`, or explicit binders like `by_cases hx : x = 0`) beyond template-based synthesis (`unfold`/`rw`/`simp`/`apply`). Pairing `LCGRT-v4`'s premise/value/carry backbone with a small NPU-served (`Dexys-NPU-Runners`) conditional tactic generator is the highest-leverage next step.
2. **Small-batch mined-nnPU regularization:** Fine-tuning on only `7` mined `dev_train` premise graphs lifted live held-out certification **`2/15 → 3/15`** (including zero-shot cross-corpus rescue on `Resolutions`), while slightly lowering static teacher-forced `val` MRR (`0.6636 → 0.6346`). Scaling live mining to `>= 100` `dev_train` theorems or gating the fine-tuning step with `bpd_nullspace_update` will preserve static MRR while compounding live search gains.
3. **Carry on static vs interactive rollouts:** On static teacher-forced `dev_val` trajectories (which contain zero failed attempts), `LCGRT-v4-Full` (`0.6606`) trails `LCGRT-v4-Core` (`0.6719`) by `1.13 pp` because `PerNodeOrthogonalCarry` dedicates capacity to failed-attempt suppression (`95.9%` decoy demotion) and multi-step Lyapunov descent (`86.0%` vs `61.7%`). Decoupling carry training into a second-stage fine-tune on top of `LCGRT-v4-Core` will combine `v4-Core`'s `#1` static MRR (`0.6719` / `0.6912 CROSS_MOD`) with `v4-Full`'s `95.9%` retry suppression and `86.0%` Lyapunov descent.

---

## 6. Reproduce

```powershell
$env:CUDA_VISIBLE_DEVICES = ""
$env:OMP_NUM_THREADS = "2"
python -m unittest lcgrt_v3.arm3c_twingold_v4.test_arm3c -v
python -m lcgrt_v3.arm3c_twingold_v4.run_arm3c --seeds 17 29 --threads 2
# Hybrid LCGRT-v4 + AMD XDNA2 NPU (0 MiB GPU VRAM; requires NPU_DELI_MODELS_DIR & NPU_DELI_FLM_DIR):
python -m lcgrt_v3.arm3c_twingold_v4.npu_hybrid_prover --ckpt-dir <ckpt_dir> --waves 2 --max-new 40 --batch-tile 12
```
