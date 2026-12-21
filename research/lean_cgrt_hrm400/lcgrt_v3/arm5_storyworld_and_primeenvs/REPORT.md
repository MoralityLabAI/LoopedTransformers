# Arm 5: Beyond Sudoku — Storyworld Gallery & Official PrimeEnvs Variable-Topology Benchmark

![Arm 5 Storyworld Gallery and PrimeEnvs Results](fig_arm5_storyworld_primeenvs.png)

## 1. Scientific Motivation — Testing the Static-Grid vs. Variable-Topology Hypothesis

In [Arm 4B](../arm4b_sudoku_2x2_ablation/REPORT.md) and [Arm 4C](../arm4c_brutal_sudoku_stress/REPORT.md), **stabilized fixed-slot `TRM_MLP_Stab`** dominated 9×9 Sudoku (`89.4%` Arm 4B Fresh Hard; `50.3% / 48.0% / 59.5%` on Norvig `top95` & World-Record-5, cracking Arto Inkala 2012 zero-shot) while hard 1-hop peer masking showed a negative `Graph × Stability` interaction (`-12.1 to -30.0 pp`). **Why?** Because every 9×9 Sudoku puzzle shares **one static 81-node grid topology**, allowing a fixed `81 × 81` token-mixing MLP to hardcode the 27 row/column/box constraints into static weights.

**Arm 5** tests the decisive converse across **5 real, non-Sudoku, variable-topology reasoning environments** — spanning **GPTStoryworld's Storyworld Gallery** (`TS-HG-03` 7-agent hypergame + all **20 curated SweepWeave 0.1.9 Storyworlds**) and **3 official Prime Intellect `reasoning-core-env` (`1.0.7`) PrimeEnvs** verified with `reasoning_core.score_answer`:

- **Zero-Strawman Input Contract:** Every example compiles into a **randomly permuted Levi token-graph sequence** (`x: [L_MAX=96, F_NODE=24]`, with random per-instance orthogonal 4D entity/vertex/slot ID tags). **All 6 tightly param-matched models (`476k–484k` params, `1.61%` spread) receive 100.0% identical input tensors `x`** — zero hidden features. The **only** architectural difference is **Dense Attention (`G0`) vs. Instance-Graph-Masked Attention (`G1`) vs. Fixed-Slot MLP-Mixer (`TRM`)**, crossed with **Pre-LN (`S0`) vs. `4-RMSNorm Sandwich + ContractiveAdapter (‖W_s‖₂ ≤ 0.92)` (`S1`)**.
- **Protocol:** `3` independent seeds (`17, 29, 43`), trained for `1,200` steps (`B=128`, BF16, AdamW + cosine + EMA `0.99`) at `K=8` (loop2x2) or `T=2, n_latent=4` (TRM), evaluated zero-shot out to **`8×` training depth** (`K ∈ {8, 16, 32, 64}` vs. `T ∈ {2, 4, 8, 16}`) with **uncontended idle-GPU (`0 MiB` background) interleaved round-robin latency calibration (`ms/instance`)**.
- **Strict Seal & World-Disjoint Discipline:** `TS-HG-03` uses `split="train"` and `split="dev_pilot"` **only** (`sealed_confirm` strictly untouched). Top-20 Storyworld Gallery uses a **world-disjoint split** (`14` train worlds vs. `6` completely unseen held-out worlds).

| # | Arena | Authentic Source | Train (ID) | Primary OOD Stress Split | Verifier / Oracle |
|---|---|---|---|---|---|
| 1 | `sw_tshg03_hypergame` | `GPTStoryworld/storyworlds/theysing_hypergame` (`TS-HG-03`) | `train` R1–R5 (`1–12` hops, `N=2,000`) | `dev_pilot` **OOD `16` & `24`-hop** (`N=200` ea) + R5 `36.7%` abstention + R4 `do_intervention` vs `matched_sham` | Exact `Fraction` Bayes `P4` + published shortcut baselines |
| 2 | `sw_top20_gallery` | `GPTStoryworld/storyworlds/top20_visual_suite` (20 SweepWeave 0.1.9 worlds) | `14` Gallery Worlds (`N=1,230`, `id_val=216`) | **`6` UNSEEN Held-Out Gallery Worlds** (`N=253`: `97` shallow `d=2..3`, `156` deep `d=4..7`) | Exact SweepWeave 0.1.9 interpreter + counterfactual ending reachability |
| 3 | `prime_graph_pathfinding` | Prime `reasoning-core-env` (`1.0.7`) | Weighted directed graphs `N ∈ {6, 8}` (`N=1,800`) | **OOD `N=12` & `N=16`** (`N=240` ea) + **full autoregressive shortest-path rollout** | Official Prime `rc.score_answer` & exact optimal cost |
| 4 | `prime_rule_switching` | Prime `reasoning-core-env` (`1.0.7`) | Mode-switched $S_6$ register DAGs `steps ∈ {6, 8}` (`N=1,800`) | **OOD `14` & `20` steps** (`min_dep=8..12`, `N=240` ea) | Official Prime `rc.score_answer` |
| 5 | `prime_belief_tracking` | Prime `reasoning-core-env` (`1.0.7`) | Multi-agent ToM `modal=1`, traps (`N=540`) | **OOD Zero-Shot 2nd-Order ToM (`modal=2`) + deceptive traps & conflicts** (`N=150`) | Official Prime `rc.score_answer` |

---

## 2. The Double Dissociation — Static Sudoku (Arm 4B/4C) vs. Variable-Topology Storyworlds & PrimeEnvs (Arm 5)

### 2A. Primary OOD Accuracy @ `8×` Depth (`K=64` vs `T=16`, 3-Seed Mean ± Std) & 2×2 Factorial Decomposition

| Arena (Primary OOD) | `G0_S0` Dense PreLN | `G1_S0` Graph PreLN | `G0_S1` Dense Stab | **`G1_S1` Graph Stab** | `TRM_Base` | `TRM_Stab` | `ΔGraph@S1` (`G1,S1−G0,S1`) | **`G1,S1 − TRM_Stab`** | `Graph×Stab` Interaction |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Ref: Sudoku (Arm 4B Hard, Static)* | *62.2%* | *58.9%* | *88.0%* | *67.8%* | *0.0%* | ***89.4%*** | *-20.2 pp* | *-21.6 pp* | *-16.9 pp* |
| **1. `TS-HG-03` Hypergame (OOD 24-Hop)** | `49.0±1.7%` | **`58.0±2.6%`** | `44.2±2.1%` | **`53.0±1.0%`** | `33.0±2.6%` | `38.3±3.0%` | **`+8.8 pp`** | **`+14.7 pp`** | `-0.2 pp` |
| **2. Top-20 Gallery (6 Unseen Worlds)** | `48.5±3.3%` | `81.5±31.9%` | `47.4±2.1%` | **`100.0±0.0%`** | `50.7±2.2%` | `49.0±1.1%` | **`+52.6 pp`** | **`+51.0 pp`** | **`+19.5 pp`** |
| **3. PrimeEnv: `graph_pathfinding` (N=16)** | `61.7±1.9%` | **`86.8±1.5%`** | `63.5±0.6%` | **`82.5±1.1%`** | `62.8±1.3%` | `63.5±2.7%` | **`+19.0 pp`** | **`+19.0 pp`** | `-6.1 pp` |
| **4. PrimeEnv: `rule_switching` (20-step)** | `16.5±1.7%` | `17.6±2.7%` | `13.8±2.3%` | **`17.9±2.5%`** | `15.6±1.5%` | `16.5±0.9%` | `+4.2 pp` *(~chance)* | `+1.4 pp` *(~chance)* | `+3.1 pp` |
| **5. PrimeEnv: `belief_tracking` (ToM-2)** | `79.6±0.8%` | `88.2±2.0%` | `86.0±3.1%` | **`90.7±0.7%`** | `25.3±2.4%` | `23.3±1.8%` | **`+4.7 pp`** | **`+67.3 pp`** | `-4.0 pp` |

### 2B. Matched Uncontended GPU Wall-Clock Time (`t_K64 = 1.1525 ms/instance`, `0 MiB` Background Load)

Clean idle-GPU latencies at `8×` depth: `G0_S1 = 1.115 ms`, `G1_S0 = 1.138 ms`, **`G1_S1 = 1.153 ms`**, `G0_S0 = 1.196 ms`, `TRM_Base = 1.264 ms`, `TRM_Stab = 1.815 ms`. At matched `1.1525 ms/instance`:

| Arena (Primary OOD) | `G0_S0` | `G1_S0` | `G0_S1` | **`G1_S1`** | `TRM_Base` | `TRM_Stab` |
|---|---:|---:|---:|---:|---:|---:|
| `sw_tshg03_hypergame` (`ood_24hop`) | `49.0%` | **`58.0%`** | `44.2%` | **`53.0%`** | `33.0%` | `37.9%` |
| `sw_top20_gallery` (`6 unseen worlds`) | `48.4%` | `81.5%` | `47.4%` | **`100.0%`** | `50.7%` | `48.4%` |
| `prime_graph_pathfinding` (`ood_n16`) | `61.6%` | **`86.8%`** | `63.5%` | **`82.5%`** | `62.8%` | `62.8%` |
| `prime_rule_switching` (`ood_s20`) | `16.5%` | `17.6%` | `13.8%` | **`17.9%`** | `15.6%` | `16.2%` |
| `prime_belief_tracking` (`ood_tom2`) | `79.6%` | `88.2%` | `86.0%` | **`90.7%`** | `25.3%` | `23.8%` |

---

## 3. Domain-Specific Diagnostics & Autoregressive / Causal Verifications

### 3A. PrimeEnv `graph_pathfinding` — Full Autoregressive Shortest-Path Rollout (`ood_n16`, exact Prime optimal cost)

| Model | `id_val` Optimal Path (Reach) | `ood_n12` Optimal Path (Reach) | **`ood_n16` Optimal Path (Reach)** | Final `‖h‖₂` (`8×`) |
|---|---|---|---|---:|
| `G0_S0_Dense_PreLN` | `20.8%` (`21.9%`) | `9.2%` (`10.6%`) | `5.6%` (`7.2%`) | `1,329.6` |
| **`G1_S0_Graph_PreLN`** | **`61.1%`** (`68.1%`) | **`50.3%`** (`59.4%`) | **`50.0%`** (`61.4%`) | `2,580.7` |
| `G0_S1_Dense_Stab` | `25.6%` (`27.8%`) | `11.4%` (`13.6%`) | `8.9%` (`10.8%`) | **`12.40`** |
| **`G1_S1_Graph_Stab`** | **`40.0%`** (`42.8%`) | **`31.1%`** (`37.0%`) | **`28.9%`** (`35.8%`) | **`12.73`** |
| `TRM_MLP_Base` | `18.3%` (`24.4%`) | `7.2%` (`8.6%`) | `4.5%` (`6.4%`) | `3.92×10¹³` |
| `TRM_MLP_Stab` | `11.4%` (`13.6%`) | `5.6%` (`6.4%`) | `2.8%` (`3.1%`) | **`12.43`** |

Under multi-hop autoregressive rollout on `N=16` weighted directed graphs, fixed-slot `TRM_MLP_Stab` collapses to **`2.8%`** (`G0_S1` `8.9%`), whereas graph-coupled **`G1_S1_Graph_Stab`** reaches **`28.9%` (`10.3×` over `TRM_Stab`)** and **`G1_S0_Graph_PreLN`** reaches **`50.0%` (`17.9×`)**.

### 3B. Storyworld Gallery `TS-HG-03` — R5 3-Class Abstention & R4 Causal Interventions (`do_intervention` vs `matched_sham`)

| Model | `dev_r1_r5` (`@8×`) | **R5 3-Class Acc (`@8×`)** | R5 Abstain Recall | `ood_16hop` | `ood_24hop` | R4 `do_flip` / `sham_inv` / Selectivity | `‖h‖₂` (`8×`) |
|---|---:|---:|---:|---:|---:|---|---:|
| `G0_S0_Dense_PreLN` | `65.8±1.3%` | `39.6±4.5%` | `34.8%` | `45.5±1.8%` | `49.0±1.7%` | `48.4% / 53.6% / +2.1 pp` | `1,407` |
| `G1_S0_Graph_PreLN` | `69.9±2.5%` | `47.9±5.0%` | `34.8%` | `52.2±3.2%` | **`58.0±2.6%`** | `49.7% / 55.7% / +5.5 pp` | `1,427` |
| `G0_S1_Dense_Stab` | `66.2±2.6%` | `40.6±5.6%` | `37.7%` | `46.8±2.9%` | `44.2±2.1%` | `46.4% / 48.4% / -5.2 pp` | **`12.15`** |
| **`G1_S1_Graph_Stab`** | **`71.0±1.5%`** | **`54.7±4.7%`** | `36.2%` | **`53.0±4.0%`** | `53.0±1.0%` | `47.7% / 51.8% / -0.5 pp` | **`12.30`** |
| `TRM_MLP_Base` | `69.3±1.4%` | `34.4±5.6%` | `37.7%` | `31.7±3.0%` | `33.0±2.6%` | `50.8% / 55.2% / +6.0 pp` | `3.28×10¹³` |
| `TRM_MLP_Stab` | `69.1±1.9%` | `41.7±5.5%` | `46.4%` | `35.2±3.2%` | `38.3±3.0%` | `49.2% / 48.2% / -2.6 pp` | **`12.13`** |

*Published `TS-HG-03` Reference Baselines on `ood_24hop`:* `SHORTCUT_last_packet = 45.0%`, `SHORTCUT_global_invert_parity = 53.5%`, `SHORTCUT_strongest_witness = 84.0%`, `P4_exact_full_bayes = 100.0%`.

---

## 4. Key Takeaways & Honest Frontier Breaking Points

1. **Pocket Goblin Architectural Resolution (Why BOTH Stability AND Dynamic Graph Coupling Matter):**
   - **Recurrence stability (`4-RMSNorm Sandwich + ContractiveAdapter ≤ 0.92`)** is universally necessary to prevent exponential norm divergence (`‖h‖ = 11.5–13.3` flat vs. `1,260–30,257` for Pre-LN and `2.5–7.4×10¹³` for `TRM_Base`) and eliminates catastrophic seed collapse (`G1_S0` drops from `100%` to `81.5±31.9%` on unseen Top-20 Storyworlds, while `G1_S1` locks **`100.0±0.0%`** across all 3 seeds and wins `prime_belief_tracking` **`90.7±0.7%`** without `8×`-depth degradation).
   - **Dynamic Graph Coupling (`G1`)** is **indispensable the moment problem topology varies per instance**. Fixed-slot `TRM_MLP_Stab` (the Arm 4B/4C Sudoku champion) collapses to chance on `prime_belief_tracking` (**`23.3%`** vs. `G1_S1` **`90.7%`**, `-67.3 pp`), collapses on unseen Storyworld Gallery worlds (**`49.0%`** vs. `G1_S1` **`100.0%`**, `-51.0 pp`), collapses on `TS-HG-03` 24-hop pointer graphs (**`38.3%`** vs. `53.0–58.0%`), and collapses on `N=16` shortest-path rollout (**`2.8%`** vs. `28.9–50.0%`).
2. **Honest Breaking Points & Next Engineering Levers:**
   - **Contraction-Sharpness Trade-Off (`‖W_s‖₂ ≤ 0.92` vs. Pre-LN on Weighted/Parity Accumulation):** While `G1_S1` decisively wins Top-20 Gallery (`100.0%` vs `81.5%`), `prime_belief_tracking` (`90.7%` vs `88.2%`), and `TS-HG-03` R5 (`54.7%` vs `47.9%`), unstabilized `G1_S0` outperforms `G1_S1` on weighted shortest-path rollout (`50.0%` vs `28.9%`) and `TS-HG-03` 24-hop (`58.0%` vs `53.0%`). Contractive damping (`0.92`) attenuates long-range numerical weights and XOR bits over 16–24 hops — pointing directly to **`PerNodeOrthogonalCarry` (`LCGRT-v4`)** or a looser contraction cap (`0.96–0.98`) as the exact next upgrade.
   - **Deep 24-Hop XOR Parity & Causal Selectivity (`TS-HG-03`):** Without step-level chain supervision, even `G1` only reaches `53.0–58.0%` on 24-hop distractor pointer graphs with near-zero R4 causal selectivity (`-0.5 to +5.5 pp`).
   - **Non-Abelian $S_6$ Group Composition (`prime_rule_switching`):** Remains an honest `~17%` chance frontier wall across all 6 `483k`-param architectures from `1,800` examples without intermediate-step register supervision.
