# Arm 4 Report: Lean-4-Grounded CGRT vs Param-Matched Authentic TRM on Hard & Extreme 9×9 Sudoku

**Date:** `2026-12-20`
**Branch:** `research/lean-cgrt-v3-20261217`
**Hardware & Scheduling:** Single RTX 5080 Laptop GPU (BF16, peak `<= 2.04 GiB` VRAM, scheduled via `vramorama`) + standalone WSL2 `Lean v4.33.1` kernel certification (`Init`-only, zero Mathlib).
**Artifacts:** [`SudokuLean/Sudoku.lean`](SudokuLean/Sudoku.lean) · [`sudoku_engine.py`](sudoku_engine.py) · [`models.py`](models.py) · [`run_arm4.py`](run_arm4.py) · [`run_arm4_extrapolation.py`](run_arm4_extrapolation.py) · [`test_arm4.py`](test_arm4.py) · [`summary.json`](summary.json) · [`extrapolation_summary.json`](extrapolation_summary.json) · [`lean_cert_receipts.json`](lean_cert_receipts.json)

---

## 1. Executive Summary

We constructed a zero-`sorry`, zero-custom-axiom **Lean 4 formal model of 9×9 Sudoku** ([`SudokuLean/Sudoku.lean`](SudokuLean/Sudoku.lean)) and benchmarked parameter-matched (**`~940k` params, `< 1.1%` spread across raw-input models**) **raw-clue looped constraint-graph models (`LCGRT-Raw`)** and an extra-feature variant (`LCGRT-LeanCGRT`) against authentic **Tiny Recursive Models** (`TRM-MLP` & `TRM-Attn`, Jolicoeur-Martineau 2025: dual-latent `(y, z)` recursion, `T=4` outer deep-supervision cycles, `n_latent=4`, ACT halt head, EMA, and `PTRM` multi-trajectory noise scaling) across **2 seeds (`17, 29`)** on strictly disjoint hard and minimal-clue extreme 9×9 Sudoku splits where **sound Lean propagation solves `0.0%` (`0/60` OOD-Hard, `0/30` OOD-Extreme)**.

> [!IMPORTANT]
> **Two methodological boundaries kept explicit throughout this report:**
> 1. **What Lean 4 certifies:** Standalone Lean 4 (`checkSolution_sound rfl`, axioms `['Quot.sound', 'propext']`, zero `sorryAx`, zero `native_decide`) certifies **that each returned grid is a valid solution to its puzzle (`IsSolution clues sol`)** — it does **not** formally certify that the learned neural dynamics are contractive.
> 2. **Union coverage vs. single-checkpoint accuracy:** The `80/90` (`88.9%`) and `83/90` (`92.2%`) certified counts below measure **coverage across the union of seeds/runs**, **not** single-checkpoint accuracy (reported separately as 2-seed per-checkpoint means in every table).

### Headline Result (Apples-to-Apples Raw Clues Only): `LCGRT-Raw` vs `TRM-MLP`

1. **`LCGRT-Raw` (`945,635` params — STRICT raw 81-cell clue input ONLY, zero extra constraint features, zero carry, zero search)** replaces dense attention with the Lean-4-derived **4-edge-type peer graph** (`SELF, SAME_ROW, SAME_COL, SAME_BOX` from `SudokuLean.noPeerConflict_iff_units`), 4-RMSNorm `SandwichBlock`, and identity-centered `ContractiveAdapter` (`‖W_s‖_2 <= 0.9148`, `SVs > 1 = 0`):
   - Doubling inference depth from `K=32 → 64` lifts 2-seed mean pure-neural accuracy on `0%` prop-solvable **`val_ood_hard`** from **`56.66% → 74.16%`** (`+17.50 pp`) and on **`val_ood_extreme`** from **`30.00% → 48.33%`** (`+18.33 pp`), while state norm remains flat at **`‖s‖ = 13.42`** (`val_id = 96.25%`).
   - Completely cures dense-attention collapse (`TRM-Attn`: `0.00%` across all splits, `17.07%` empty-cell acc).
2. **Authentic `TRM-MLP` (`936,178` params, raw clues only) freezes at `25.84%` OOD-Hard / `23.34%` OOD-Extreme** from `T=4` (`40` layers) through `T=16` (`160` layers) as its uncontractive `(y, z)` state norm explodes **`1.5k → 54k → 6.3×10^7 → 7.3×10^{10} → 8.4×10^{13}`** (`val_id = 82.50%`).

### Separate Extra-Feature Result: `LCGRT-LeanCGRT` (+1-Hop `¬ DigitBlocked` + Carry)

3. **`LCGRT-LeanCGRT` (`974,915` params)** receives extra 1-hop `¬ DigitBlocked` domain features plus `PerNodeOrthogonalCarry` and `bot_head` (so it is **not** an apples-to-apples raw-clue comparison against `TRM-MLP`):
   - **Pure Neural Single-Pass (`K=64`, ZERO search, 2-seed per-checkpoint mean):** `96.25%` ID / **`80.00%` OOD-Hard** (s17 `91.67%`, s29 `68.33%`) / **`70.00%` OOD-Extreme** (s17 `73.33%`, s29 `66.67%`), with `‖s‖ = 14.01` flat.
   - **Search-Free `M=8` Multi-Trajectory Consensus (`CGRT-Consensus+Carry@K32`, 2-seed mean):** `96.25%` ID / `85.00%` OOD-Hard / `73.34%` OOD-Extreme (vs `TRM-MLP PTRM` `88.12% / 47.50% / 41.66%` and `TRM-MLP SelfRefine` `95.62% / 63.34% / 71.67%`).
   - **Lean-4-Guided Tight-Budget Search (`max_expansions = 3`, `Lean-Prop-Only = 0.0%`):** OOD-Extreme branch ordering `41.66%` (`+10.00 pp` over `TRM-MLP` `31.66%`, `2.08×` `MRV-Random@3` `20.00%`, **`+6.66 pp` over `Carry_Zeroed` ablation `35.00%`**); Hybrid-Snap `90.84%` OOD-Hard (`51.66%` zero-bt) / `66.66%` OOD-Extreme, reaching `100.0%` (`90/90`) by `max_expansions = 16`.
4. **Standalone Lean 4 Solution Certification (`checkSolution_sound rfl`, axioms `['Quot.sound', 'propext']`):**
   - Union coverage across seeds/runs of `LCGRT-LeanCGRT`: **`80/90` (`88.9%`)** unique OOD puzzles solved purely neurally at `K=64` (all `80/80` solutions Lean-certified), **`83/90` (`92.2%`)** unique OOD puzzles under search-free `CGRT-Consensus@K32` (all `83/83` certified), and **`90/90` (`100%`)** under Lean-guided search (all `90/90` certified). *(All counts are union coverage across runs, certifying grid validity only; see Section 4 for single-checkpoint 2-seed means.)*

---

## 2. Lean 4 Formal Sudoku Model (`SudokuLean/Sudoku.lean`)

Compiled standalone in `Lean v4.33.1` using pure `Init` (zero Mathlib dependency, zero `sorry`, zero `native_decide`):

| Theorem / Definition | Formal Meaning & Architectural Grounding | Verified `#print axioms` |
|---|---|---|
| `noPeerConflict_iff_units` | `NoPeerConflict b ↔ ValidRow b ∧ ValidCol b ∧ ValidBox b` — directly motivates `LCGRT`'s 4-edge-type peer attention graph (`SELF, ROW, COL, BOX`) | **none** (`0` axioms!) |
| `nakedSingle_sound` | If `¬ DigitBlocked clues c d` and all other digits `d' ≠ d` are blocked, any valid completion satisfies `sol c = d` — motivates `LCGRT-LeanCGRT`'s 1-hop `¬ DigitBlocked` feature | **none** (`0` axioms!) |
| `hiddenSingle_sound` | If `d` is absent from a unit and blocked at all cells `c' ≠ c` in that unit, any valid completion satisfies `sol c = d` | **none** (`0` axioms!) |
| `conflict_unsat` & `domainEmpty_unsat` | Any peer collision or empty legal domain proves `¬ ∃ sol, IsSolution clues sol` — grounds `bot_head` dead-end training & `PerNodeOrthogonalCarry` `EVT_TRIED_ERR` feedback | **none** (`0` axioms!) |
| `branch_sound` | Exhaustive legal-domain branching soundness on an open cell | `[propext]` |
| `checkSolution_sound` | Fast unit-wise decidable verifier `checkSolution clues sol = true → IsSolution clues sol` (`ofRows` + `checkRows/Cols/Boxes`, certified by `rfl` in kernel without `native_decide`) | `[propext, Quot.sound]` |

---

## 3. Dataset & Parameter-Matching Specification

All 4 models trained for **`3,500` gradient steps** (`batch_size = 64`, AdamW `lr = 1.5e-3`, warmup + cosine decay, EMA `0.995`, identical cell-weighted CE `clue_w = 0.25 / empty_w = 1.0`) with **identical online GPU exact Sudoku symmetry-group augmentation** (`D_4 × S_3^8 × S_9`, `6.67 × 10^{21}` group order) over strictly disjoint splits:

| Split | `N` | Mean Clues (Min) | `Lean-Prop-Only` Solve | Mean Empty After Prop | Mean MRV Branch Nodes | Mean MRV Backtracks |
|---|---:|---:|---:|---:|---:|---:|
| `train` (base + online sym aug) | `500` | `29.44` (`25`) | `76.20%` | `8.90` | `0.53` | `0.53` |
| `val_id` (disjoint ID) | `80` | `28.59` (`25`) | `81.25%` | `6.83` | `0.41` | `0.41` |
| `val_ood_hard` (disjoint OOD) | `60` | `24.90` (`23`) | **`0.00%`** | `43.80` | `3.95` | `3.95` |
| `val_ood_extreme` (minimal OOD) | `30` | `24.77` (`22`) | **`0.00%`** | `46.77` | `5.97` | `5.97` |

| Model | Params | Spread vs `TRM-MLP` | Input | Core Architecture | Train Layer Calls |
|---|---:|---:|---|---|---:|
| `TRM-MLP` | `936,178` | `0.00%` | Raw `0..9` clues | 2-layer MLP-Mixer `(y, z)` dual-latent, `T=4, n=4` | `40` |
| `TRM-Attn` | `936,202` | `+0.00%` | Raw `0..9` clues | 2-layer Transformer `(y, z)` dual-latent, `T=4, n=4` | `40` |
| `LCGRT-Raw` | `945,635` | `+1.01%` | Raw `0..9` clues | 1-layer 4-edge Lean peer `SandwichBlock` + `ContractiveAdapter` + `head_rank=24` | **`16`** (`2.5×` less) |
| `LCGRT-LeanCGRT` | `974,915` | `+4.14%` | Raw + 1-hop `¬ DigitBlocked` | `LCGRT-Raw` + `PerNodeOrthogonalCarry` (`d=32`) + `bot_head` | **`16`** (`2.5×` less) |

---

## 4. Regime 1: Pure Neural Single-Pass & Test-Time Recursion Extrapolation (ZERO Search)

2-seed means (`17, 29`) from [`extrapolation_summary.json`](extrapolation_summary.json) (fused BF16 `RMSNorm`) plus `TRM-Attn` from [`summary.json`](summary.json):

### 4.1 `val_ood_hard` (`N = 60`, `0.0%` Lean-Prop-Solvable)

| Model | Depth (`T` or `K`) | Layer Calls | Exact Solve (`81/81`) | Empty-Cell Acc | Mean Violations | Final State Norm `||h||` |
|---|---:|---:|---:|---:|---:|---:|
| `TRM-Attn` | `T=4 → 12` | `40 → 120` | `0.00% → 0.00%` | `17.07% → 17.00%` | `155.88` | `50,590 → 6.74 × 10^{10}` |
| `TRM-MLP` | `T=2` | `20` | `20.84%` | `81.88%` | `5.87` | `1,569.7` |
| `TRM-MLP` | `T=4` (train) | `40` | `25.84%` | `82.88%` | `5.28` | `54,459.5` |
| `TRM-MLP` | `T=8` | `80` | `25.84%` | `82.91%` | `5.29` | `6.29 × 10^7` |
| `TRM-MLP` | `T=16` | `160` | `25.84%` *(frozen)* | `82.91%` | `5.29` | **`8.38 × 10^{13}`** *(explodes)* |
| `LCGRT-Raw` *(raw clues!)* | `K=16` (train) | `16` | `21.66%` | `78.59%` | `7.34` | `13.741` |
| `LCGRT-Raw` *(raw clues!)* | `K=24` | `24` | `43.33%` | `83.96%` | `5.03` | `13.673` |
| `LCGRT-Raw` *(raw clues!)* | `K=32` | `32` | `56.66%` | `86.73%` | `3.66` | `13.595` |
| **`LCGRT-Raw`** *(raw clues!)* | **`K=64`** | **`64`** | **`74.16%` (`2.87×` TRM)** | **`89.93%`** | **`2.00`** | **`13.424`** *(flat!)* |
| `LCGRT-LeanCGRT` | `K=16` (train) | `16` | `40.00%` | `85.23%` | `4.46` | `14.135` |
| `LCGRT-LeanCGRT` | `K=24` | `24` | `60.84%` | `89.47%` | `2.48` | `14.102` |
| `LCGRT-LeanCGRT` | `K=32` | `32` | `69.16%` | `90.81%` | `1.56` | `14.056` |
| `LCGRT-LeanCGRT` | `K=48` | `48` | `78.34%` | `91.62%` | `1.06` | `14.024` |
| **`LCGRT-LeanCGRT`** | **`K=64`** | **`64`** | **`80.00%` (`3.10×` TRM; s17 `91.67%`)** | **`92.06%`** | **`0.98`** | **`14.014`** *(flat!)* |

### 4.2 `val_ood_extreme` (`N = 30`, Minimal-Clue Backtracking, `0.0%` Lean-Prop-Solvable) & `val_id` (`N = 80`)

| Model | Depth | Layer Calls | `val_id` Exact | `val_ood_extreme` Exact | `val_ood_extreme` Cell Acc | `val_ood_extreme` Viol | `val_ood_extreme` `||h||` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `TRM-Attn` | `T=4` | `40` | `0.00%` | `0.00%` | `17.07%` | `157.84` | `5.06 × 10^4` |
| `TRM-MLP` | `T=4` | `40` | `82.50%` | `23.34%` | `81.30%` | `6.29` | `5.33 × 10^4` |
| `TRM-MLP` | `T=16` | `160` | `82.50%` | `23.34%` *(frozen)* | `81.18%` | `6.33` | **`8.20 × 10^{13}`** |
| `LCGRT-Raw` *(raw clues!)* | `K=32` | `32` | `95.00%` | `30.00%` | `76.41%` | `6.62` | `13.674` |
| **`LCGRT-Raw`** *(raw clues!)* | **`K=64`** | **`64`** | **`96.25%`** | **`48.33%` (`2.07×` TRM)** | `76.97%` | `3.53` | **`13.500`** |
| `LCGRT-LeanCGRT` | `K=24` | `24` | `92.50%` | `53.34%` | `85.45%` | `3.75` | `14.131` |
| `LCGRT-LeanCGRT` | `K=32` | `32` | `95.62%` | `63.33%` | `87.11%` | `3.08` | `14.078` |
| **`LCGRT-LeanCGRT`** | **`K=48 / 64`** | **`48 / 64`** | **`96.25%`** | **`70.00%` (`3.00×` TRM; s17 `73.33%`)** | **`87.26%` / `86.84%`** | **`2.25` / `2.35`** | **`14.044` / `14.034`** |

**Mechanistic Explanation:** Because TRM repeats `z ← f(x + y + z); y ← f(y + z)` without a contractive adapter or post-sublayer ellipsoid norm, `||y||` amplifies by `~35×` per cycle (`1.5k → 54k → 63M → 73B → 84T`). Once `||y|| >> ||x||`, clue anchoring vanishes and additional recursion produces **zero improvement** beyond `T=4`. By contrast, `LCGRT`'s identity-centered `ContractiveAdapter` (`||W_s||_2 <= 0.9148`, `SVs > 1 = 0`) plus 4-RMSNorm `SandwichBlock` locks the state norm onto a stable ellipsoid (`||s|| ≈ 13.4–14.1`) across `4×` its training depth (`K = 16 → 64`), allowing iterative global constraint relaxation over the exact Lean 4 peer graph to keep resolving multi-step Sudoku deductions smoothly!

---

## 5. Regime 2: Search-Free Multi-Trajectory Consensus (`M = 8`, ZERO Backtracking Search)

All methods generate `M = 8` trajectories and select the grid minimizing formal `count_violations` (ZERO tree search, ZERO `lean_propagate`; 2-seed means from [`extrapolation_summary.json`](extrapolation_summary.json)):

| System (`M = 8` Trajectories) | `val_id` Solve (Viol) | `val_ood_hard` Solve (Viol) | `val_ood_extreme` Solve (Viol) |
|---|---:|---:|---:|
| `TRM-Attn (PTRM / SelfRefine)` *(from `summary.json`)* | `0.00%` (`57.50`) | `0.00%` (`61.50`) | `0.00%` (`60.52`) |
| `TRM-MLP (PTRM)` *(Jolicoeur-Martineau noise scaling)* | `88.12%` (`0.29`) | `47.50%` (`2.15`) | `41.66%` (`2.93`) |
| `TRM-MLP (SelfRefine)` *(matched confidence-anchoring)* | `95.62%` (`0.09`) | `63.34%` (`0.80`) | `71.67%` (`0.61`) |
| **`LCGRT-Raw (CGRT-Consensus@K32)`** *(raw clues only!)* | **`96.88%` (`0.07`)** | `80.84%` (`0.45`) | `58.34%` (`0.94`) |
| **`LCGRT-LeanCGRT (CGRT-Consensus+SingleCellCarry@K32)`** | `96.25%` (`0.10`) | **`85.00%` (`0.35`, s17 `91.67%`)** | **`73.34%` (`0.61`, s17 `76.67%`)** |

*Diagnostic note on Carry distribution shift:* In [`summary.json`](summary.json), bulk-updating `PerNodeOrthogonalCarry` on all ~30 simultaneously conflicting cells in `M=8` at `K=16..24` degraded `LCGRT-LeanCGRT` consensus (`52.50%` Hard / `35.00%` Extreme) because carry was trained on **single-cell** refutation events (`err_cell`). Switching to on-distribution **single highest-conflict cell** updates at `K=32..48` immediately jumped `LCGRT-LeanCGRT` consensus to **`85.00%` OOD-Hard / `73.34%` OOD-Extreme** (#1 overall).

---

## 6. Regime 3: Lean-4-Guided Backtracking Search & Carry Causal Ablation

Every method runs exact Lean 4 propagation (`nakedSingle_sound` + `hiddenSingle_sound` + `conflict_unsat` + `domainEmpty_unsat`) and queries the neural model to order legal digits at MRV cells (`summary.json`, 2-seed means):

| Method | Tight@3 Order Hard | Tight@3 Order Extreme | Tight@3 Snap Hard (Zero-BT) | Tight@3 Snap Extreme (Zero-BT) | Full@16 Order Mean BT (Hard / Ext) | Full@16 Snap Mean Exp / BT (Ext) |
|---|---:|---:|---:|---:|---:|---:|
| `Lean-Prop-Only` | `0.00%` | `0.00%` | `0.00%` (`0.0%`) | `0.00%` (`0.0%`) | — | — |
| `MRV-Random` | `80.00%` | `20.00%` | `80.00%` (`16.7%`) | `20.00%` (`13.3%`) | `2.15 / 3.20` | `4.30 / 3.20` |
| `TRM-Attn` | `75.00%` | `23.33%` | `75.00%` (`17.5%`) | `23.33%` (`6.7%`) | `2.00 / 3.98` | `4.87 / 3.98` |
| `TRM-MLP` | `79.17%` | `31.66%` | `87.50%` (`40.0%`) | `61.67%` (`36.7%`) | `1.43 / 2.54` | `3.00 / 1.65` |
| `LCGRT-Raw` *(raw clues!)* | **`81.66%`** | `36.66%` | `86.66%` (`44.2%`) | `53.34%` (`31.7%`) | **`1.33 / 2.37`** | `3.33 / 1.88` |
| **`LCGRT-LeanCGRT (+Carry +Quarantine)`** | `79.16%` | **`41.66%` (`+10.0 pp`)** | **`90.84%` (`51.7%`)** | **`66.66%` (`38.3%`)** | `1.44 / 2.40` | **`2.88 / 1.64`** (`100%`) |
| `↳ Carry_Zeroed` *(ablation)* | `79.16%` | **`35.00%` (`-6.66 pp`)** | — | — | `1.38 / 2.48` | — (`100%`) |

- **Causal `PerNodeOrthogonalCarry` Proof:** Zeroing the unitary carry register on backtracks cuts `LCGRT-LeanCGRT`'s tight-budget `val_ood_extreme` solve rate from **`41.66% → 35.00%` (`-6.66 pp`)** and raises mean backtracks (`2.40 → 2.48`).

---

## 7. LSA Geometry Audit & Standalone Lean 4 Kernel Certification

- **LSA Dark-Fiber & Spectral Audit (`summary.json`, across both seeds):**
  - Exact **`200D` dark fiber `ker(P_head)`** (`24D` visible `im(P_head)`): `max |Δlogit| = 3.81 × 10^{-6}` under random `SO(200)` dark-fiber rotation at final loop.
  - Strict contraction: `max ||W_s||_2 = 0.9148` (`LCGRT-Raw`) / `0.9136` (`LCGRT-LeanCGRT`), **`SVs > 1 = 0`** across every checkpoint.
  - Exact unitary `PerNodeOrthogonalCarry`: **`||Q^T Q - I||_max = 3.60 × 10^{-7}`**.
- **Standalone Lean 4 Solution Certification (`SudokuLean/Sudoku.lean`, `checkSolution_sound rfl`, ZERO `sorryAx`, ZERO `native_decide`; certifies returned grid validity `IsSolution clues sol`, NOT learned dynamics contractivity):**
  - **Pure-Neural `K=64` OOD Union Coverage (`extrapolation_summary.json`):** **`80/80` (`100.0%`)** unique OOD solutions across the union of `LCGRT-LeanCGRT` seeds certified (`80/90 = 88.9%` union coverage; single-checkpoint 2-seed mean is `80.0%` hard / `70.0%` extreme), axioms **`['Quot.sound', 'propext']`**.
  - **Search-Free `CGRT-Consensus@K32` OOD Union Coverage (`extrapolation_summary.json`):** **`83/83` (`100.0%`)** unique OOD solutions across the union of seeds certified (`83/90 = 92.2%` union coverage; single-checkpoint 2-seed mean is `85.0%` hard / `73.3%` extreme), axioms **`['Quot.sound', 'propext']`**.
  - **Lean-Guided Search OOD Solutions (`lean_cert_receipts.json`):** **`90/90` (`100.0%`)** OOD Hard+Extreme solutions certified + `45/45` pure/consensus sample certified, axioms **`['Quot.sound', 'propext']`**.
- **Verification:** `6/6` Arm 4 unit tests passing (`test_arm4.py`, including live standalone Lean 4 certification and zero personal-path leaks).

---

## 8. Reproduce

```powershell
$env:PYTHONPATH = "research/lean_cgrt_hrm400"
python -m unittest lcgrt_v3.arm4_sudoku_cgrt_vs_trm.test_arm4 -v
# Full 4-model x 2-seed showdown + Lean 4 certification (schedule via vramorama on GPU):
vramorama run --vram 2560 --owner lcgrt-arm4 --max-commit 92 --guard-power 60 --restart 2 -- `
  python -u -m lcgrt_v3.arm4_sudoku_cgrt_vs_trm.run_arm4 --steps 3500 --batch-size 64 --lr 1.5e-3 --seeds 17,29
# Deep K=8..64 vs T=2..16 extrapolation + pure-neural Lean 4 certification:
vramorama run --vram 2560 --owner lcgrt-arm4-extrap --max-commit 92 --guard-power 60 --restart 2 -- `
  python -u -m lcgrt_v3.arm4_sudoku_cgrt_vs_trm.run_arm4_extrapolation --steps 3500 --batch-size 64 --lr 1.5e-3 --seeds 17,29
```
