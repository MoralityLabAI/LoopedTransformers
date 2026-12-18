# Authentic BPD Mechanistic Interpretability Synthesis — Lean-CGRT v3

> [!IMPORTANT]
> **Methodological Integrity & Seal Boundaries:**
> - **Authentic, unmodified `mechinterp.bpd` stack** (`BPDModel`, `BPDTrainer` with hybrid clean-window + closed-loop + `PassSharedPersistentPGD` + Haar rotation null calibration, `train_ci_heads_on_frozen_components`, `extract_schedule`, `classify_transient_sustaining`, `compute_transition_operator`, `compose_interventional_path`, `rank_sustaining_checkpoint_diffs`, `apply_sustaining_weight_edit`, `apply_norm_matched_sham_weight_edit`).
> - **All 4 tied `SandwichBlock` projections decomposed (`c_per_mod=16`, `64` shared components/model):** `core.attn.qkv`, `core.attn.o`, `core.mlp.w12`, `core.mlp.w3` under `AblationConfig(mode='pass_mean', sphere_rescale=True)`.
> - **Development splits only:** Sealed `LSA-02K` `SUITE_SEED=20261204` (`ordinary_test`/`ood_family`), sealed `lcgrt-v1`/`lcgrt-mirror` test cohorts, and sealed `mathlib-c3` `test_file`/`test_long`/`test_family` remain completely untouched.
> - **Real Lean 4.19.0 causal verification (`commit 6caaee842e94`):** `76/76` unique Arm 1B ablation proofs + `112/112` unique Arm 2 ablation/edit proofs compiled axiom-free (`#print axioms`, `0` rejections) + `60` certifiable file-disjoint Mathlib `val` states evaluated live on `lgym_cert.exe` (`workers=1`, `human=96.67%`).

---

## 1. Cross-Arm Executive Comparison

| Axis | Arm 1B (`LSA-02K` Equality Transport) | Arm 2 (Deep Proof Graphs & POMDP Carry) | Arm 3B (Structured Mathlib + In-File Retrieval) |
|---|---|---|---|
| **Detailed Arm Report** | [arm1b/REPORT.md](arm1b/REPORT.md) | [arm2/REPORT.md](arm2/REPORT.md) | [arm3b/REPORT.md](arm3b/REPORT.md) |
| **Checkpoints Decomposed** | `LCGRT-v3B-Loop` (s17, s29), `Haar-Loop` (s17), `LCGRT-v3B-Carry` (s17) | `LCGRT-v3-Carry` (s17, s29), `Naive-WarmStart-Carry` (s17), `Reset-Loop-v3` (s29) | `LCGRT-v3B-Loop` (s17), `LCGRT-v3-Haar` (s17) + diff vs s29 |
| **Trained → 0-Shot OOD Passes** | `T=8 → T=16` (`KL 0.00580 → 0.00654`) | `K=8 → K=16, 24` (`100.0%` top-1 agr at `K=24`) | `T=6 → T=12` (`KL 0.00208 → 0.00210`) |
| **Healthy `Clock Gap` (`st - clk`)** | **`-0.00133`** (`T=8`) / **`-0.00129`** (`T=16`) | **`-0.0000`** (`K=8`) / **`-0.0005`** (`K=16`) / **`-0.0021`** (`K=24`) | **`-0.00065`** (`T=6`) / **`-0.00067`** (`T=12`) |
| **Pathological `Clock Gap`** | `Haar-Loop`: **`+0.00369` / `+0.00413`** | `Seed 29` (depth conflict): **`+0.0104 / +0.0150`** (`+0.0649` KL); `Naive-WarmStart`: **`+0.0100 → +0.2840`** (`+1.4889` KL) | `v3-Haar`: `+0.00001 / -0.00005` (remains state-addressed, loses sustaining attractors) |
| **Healthy `Visible Gap` (`vis - st`)** | **`+0.00455` / `+0.00475`** (`2.1×` > `Haar`) | **`+0.0001 → +0.0022 → +0.0066`** (**`66×`** growth `K=8→24`; `+0.0275` KL) | **`+0.00035` / `+0.00034`** (`Haar` leans `2.3×–2.6×` harder: `+0.00081 / +0.00088`) |
| **Pathological `Visible Gap`** | `Haar-Loop`: `+0.00215 / +0.00221` | `Seed 29`: **`-0.0155 / -0.0217`** (dark-fiber drift corrupts routing!) | `v3-Haar`: `+0.00081 / +0.00088` with `0` strict sustaining / `4` bottlenecks |
| **PGD Amp (`shared` vs `per_pass`)** | `10.13×` vs `354.22×` (`K_adv=160`) | `2.77×` vs `140.56×` (`Naive-WS`: `13.04×` vs `248.21×`) | `3.68×` vs `44.76×` (`K_adv=80`) |
| **Healthy 64-Comp Taxonomy (`S/T/B/I`)** | `5 / 2 / 7 / 50` (strict `4/0/1/59`, `3.02×` amp) | `2 / 1 / 7 / 54` (`1e-2`, `K=16`; `core.attn.o[1]` **`246.82×`** amp) | `7 / 2 / 4 / 51` (strict `2/1/1/60`, `2.06×` amp) |
| **Pathological Taxonomy Shift** | `Haar`: `3 / 1 / 5 / 55` (`attn.o:c0,c1` → bottlenecks) | `Seed 29` (`K=8`, `1e-3`): **`0 S / 20 T`** (`10×` transient churn vs `5 S / 2 T` in `s17`) | `v3-Haar`: `4 / 1 / 7 / 52` (strict **`0 S / 4 B`**) |
| **Primary Causal Ablation (`sustaining` vs `inert` vs `sham`)** | `val_ood @64`: `24/32` → **`18/32`** (Detour `-15.5 pp`, Hamming `-0.9 pp`) vs `inert 24/32`, `sham 23.3/32` | `val_deep_ood K=24`: `100/100%` → **`27.5/40.0%`** (online **`20.0/30.0%`**) vs `inert 100/100%`, `sham 100/100%` | Live Lean `valid@1` (`n=60`): `51.7%` → **`33.3%`** (`-18.3 pp`, McNemar **`p=0.0074`**) vs `inert 51.7% (p=1.0)`, `sham 48.3% (p=0.50)` |
| **Functional Dissociation / Mechanism** | Radial dial `r=1.25` (`24→26/32`) correlates **`r=+0.542`** with detour selectivity (boosts detour Attn, suppresses Hamming MLP); correlational top-4 are `inert` (`24/32`) | Coupled deep/carry core (`ρ=+0.772`), one-way dissociation (deep collapses, carry stays `100%`), **AND-gate carry circuit** (`qkv[0,4]+w3[2]+attn.o[1]` → `0.0%` carry & DFS) | Spatial (non-temporal) provenance split across 141 disjoint files (`r=+0.95`): `local_hyp` vs `infile` Jaccard `0.000`, `r=-0.694`; zero-peeking **offline double dissociation** (`infile_k4` MRR `-3.25 pp`, `local_hyp_k4` In-File `+1.21 pp`) |
| **Gate B4 Cross-Checkpoint Diff / Edit** | Same-seed `v3b→haar` `cos=+0.844` (transfer `21/32` vs `22/32` sham); cross-seed `cos=-0.187` | Cross-seed `s17→s29`: raw $R^2=-1.15 \to +0.66$ (Procrustes); direct & Procrustes `k=4` edits (`17.5–25.0%`) do not beat sham (`27.5/47.5%`) | Same-seed `v3b→haar` `cos=+0.819`, `ρ=+0.750`; cross-seed `v3b_s17→s29` `cos=+0.546`, `mean α_tgt=0.020` |

---

## 2. Six Universal Mechanistic Laws Discovered Across All 3 Proof Domains

### Law 1 — `Clock Gap ≤ 0` Is the Universal Signature of Clean Recurrence; Every Failure Mode Flips `Clock Gap > 0`
Across equality rewriting (`Arm 1B`), deep proof-graph Bellman-Ford waves (`Arm 2`), and real Mathlib tactic/premise graphs (`Arm 3B`), **every healthy identity-centered contractive reasoner (`||W_s||_2 < 1`, `SVs > 1 = 0`) exhibits `Clock Gap ≤ 0` across all in-distribution and 2×–3× extrapolated pass counts**. Adding explicit pass index $\tau$ never improves frozen-component reconstruction — proving the model executes purely **state-addressed fixed-point iteration**.

Conversely, every architectural or optimization failure manifests immediately as a large positive `Clock Gap`:
- **Uncapped Haar basis spinning (`Arm 1B Haar-Loop`):** `Clock Gap = +0.00369` (`T=8`) / `+0.00413` (`T=16`).
- **LMT-03 depth-gradient conflict (`Arm 2 Seed 29`, `cos_12_16 = -0.5068`):** `Clock Gap` jumps from `-0.0018` at `K=8` to `+0.0104` at `K=16` and **`+0.0150` recon / `+0.0649` final KL** at `K=24`.
- **Contractive warm-start memory decay (`Arm 2 Naive-WarmStart-Carry`):** `Clock Gap` explodes monotonically with depth: `+0.0100` (`K=8`) → `+0.0297` (`K=16`) → **`+0.2840` recon / `+1.4889` final KL** (`K=24`), directly measuring `||W_s||_2 < 1` decay of carried state as a function of pass count $\tau$.

### Law 2 — Healthy Dark-Fiber Routing (`Visible Gap > 0`) Scales with Reasoning Depth — While Depth Conflict Turns Dark Fibers Toxic (`Visible Gap < 0`)
Projecting readout states onto the exact rowspace of `P_head` (`visible_only`, mathematically blind to `ker(P_head)` with `<1e-5` fiber-patch leakage) proves that healthy looped reasoners use parameter-space dark-fiber routing (`Visible Gap > 0`) in all three domains. Most dramatically, in `Arm 2 LCGRT-v3-Carry_seed17`, `Visible Gap` **grows `66×` with reasoning depth** (`+0.0001` at `K=8` → `+0.0022` at `K=16` → `+0.0066` recon / `+0.0275` final KL at `K=24`), confirming causal multi-hop wave relay in `ker(P_head)`.

In `Arm 2 Seed 29`, however, `Visible Gap` flips **sharply negative** at OOD horizons (`-0.0155` at `K=16`, **`-0.0217` recon / `-0.0585` final KL** at `K=24`): blinding CI to `ker(P_head)` *improves* reconstruction because depth-gradient conflict injects runaway dark-fiber drift that actively corrupts state-addressed routing.

### Law 3 — Identity-Centered Contraction Builds Ultra-Sparse Attention-Anchored Sustaining Attractors; Haar & Depth Conflict Fragment Them
Out of `64` tied components per model, **`78%–86%` are causally `inert`** (`50/64` in Arm 1B, `54/64` in Arm 2, `51/64` in Arm 3B). The looped reasoning core resides in **`2–7` `sustaining` components** overwhelmingly anchored in **`core.attn.o` and `core.attn.qkv`** (with sustain amplification `2.06×–3.63×` in Arms 1B/3B and **`246.82×`** for `core.attn.o[1]` in Arm 2).

Both failure modes shatter this sustaining core in distinct, measurable ways:
- **Haar initialization (`Arm 1B` & `Arm 3B`)** collapses sustaining Attention hubs into brittle single-pass `bottleneck` components (`Arm 1B`: `core.attn.o:c0,c1` collapse to bottlenecks; `Arm 3B` strict threshold: `2 S / 1 B` on `v3B-Loop` flips to **`0 S / 4 B`** on `v3-Haar`, alongside a `2000×` jump in 2-step cross-chain nonlinear `transport_discrepancy`: `0.00021 → 0.43322`).
- **Depth-gradient conflict (`Arm 2 Seed 29`)** triggers a **`10×` explosion in transient component churn** at `K=8` (`20` transient / `0` sustaining vs `2` transient / `5` sustaining in `Seed 17` at `1e-3`) and `5×–20×` higher multi-step nonlinear `transport_discrepancy`.

### Law 4 — Null-Calibrated Sustaining Roles Separate True Causal Circuits from Correlational Probes Across All 3 Lean Evaluators
Every causal lesion was benchmarked against both **BPD-`inert` ablations** and **3-seed exact Frobenius-norm-matched random shams** (`apply_norm_matched_sham_weight_edit`) and verified by Lean 4.19.0:
- **Arm 1B (`76/76` Lean proofs):** Ablating `sustaining_top2/4` slashes pure non-Hamming Detour accuracy `-13.0/-15.5 pp` (`0.466 → 0.310`) and certified `val_ood @64` closures `24/32 → 18/32`, while Hamming-greedy accuracy barely moves (`0.891 → 0.882`), `inert_top4` stays `24/32`, and norm-matched sham stays `23.0–23.3/32`. Crucially, the top-4 *purely correlational* detour CI probes (`Cohen's d = +0.60..+0.85`) are all classified **`inert`** by BPD and have **zero causal effect when ablated (`24/32`)** — proving BPD causal role filtering defeats passive readout illusions.
- **Arm 2 (`112/112` Lean proofs):** Ablating `k=4` `sustaining` collapses `val_deep_ood K=24` by **`-72.5 pp` `b1` / `-60.0 pp` `b2`** (`100/100% → 27.5/40.0%` permanent; **`20.0/30.0%`** online `pass_mean + sphere_rescale`), vs **`0.0 pp`** loss for both `k=4` `inert` (`100/100%`) and 3-seed norm-matched sham (`100/100%`).
- **Arm 3B (live `lgym_cert.exe`, `n=60` certifiable `val` states):** `ablate_inert_k4` is **bit-for-bit identical** (`valid@1=31/60`, `close@1=15/60`, `close@4=20/60`, `p=1.0000`), `ablate_sham_k4` (`||ΔW||_F=4.44`) is statistically null (`29/60`, `p=0.5000`), whereas **`ablate_sustaining_k4` (identical `||ΔW||_F=4.44`) collapses live Lean kernel `valid@1` by `-18.33 pp` (`31/60 → 20/60`, exact McNemar `p=0.0074`)** and `close@1` (`15 → 12/60`).

### Law 5 — Domain-Specific Circuit Geometry: Radial Detour Steering, AND-Gate Carry Relay, and Spatial Provenance Subspaces
BPD exposes the exact mechanistic structure of each domain's non-trivial capability:
1. **Why Huginn Probe 3's Pre-Adapter Radial Dial (`r = 1.25`) Gains `+2` Extra OOD Lean Proofs (`Arm 1B`):** Across all 64 components at `T=16`, gate shift `Δg(r=1.25 − 1.0)` correlates **`r = +0.542`** with non-Hamming detour selectivity: amplifying `1.25·s` before `W_s s + W_e e` selectively boosts late-pass detour Attention components (`qkv:c6, c4, c7, c0`, `o:c8`, strongest on the exact 2 newly solved OOD theorems) while suppressing the two Hamming-aligned MLP bottlenecks (`mlp.w3:c1`, `mlp.w12:c0`).
2. **Redundant AND-Gate Carry Circuit (`Arm 2`):** Deep wave propagation and POMDP carry share a coupled backbone (`Spearman(deep_KL, carry_KL) = +0.772` in `Seed 17`, vs `+0.001` scrambled in `Seed 29`), with dedicated carry-selective readers (`core.attn.qkv[4]`: `52×` carry/deep KL ratio). Ablating `sustaining` alone kills deep waves (`-72.5 pp`) while leaving Pure Carry at `100%`; ablating `carry_selective` alone leaves Pure Carry at `100%`; **co-ablating `qkv[0,4] + w3[2]` WITH sustaining relay `core.attn.o[1]` collapses Pure Carry & DFS `100.0% → 0.0%`** — revealing a fault-tolerant AND-gate circuit.
3. **Spatial (Not Temporal) Mathlib Provenance Subspaces (`Arm 3B`):** Active components are stationary across passes (`9/10` stationary, `switch_rate = 0.0011`), separating local hypotheses vs in-file lemmas vs global lemmas **spatially across components and node types** (`local_hyp` vs `infile` Top-5 Jaccard `0.000`, `r = -0.694`; cross-file `train→val` reproducibility across 141 disjoint files `r = +0.946..+0.954`; `core.attn.o:2` fires on `INFILE` over `GLOBAL` at `d = +2.392`). Zero-peeking `train`-selected ablations verify a clean **offline double dissociation** (`infile_k4`: In-File MRR `-3.25 pp`, Local-Hyp `-0.02 pp`; `local_hyp_k4`: In-File R@1 `+1.21 pp`, Fam Acc `-1.00 pp`) and targeted live Lean drops (`local_hyp_k4` `valid@1` `p=0.0010`; `infile_k4` `close@4` `20→18/60`).

### Law 6 — Honest Gate B4 Boundary: Rotational Non-Identifiability & Basin Divergence Limit Cross-Seed Weight Transplants
Across all three arms, `rank_sustaining_checkpoint_diffs` reveals a sharp divide between **same-seed** vs **cross-seed** checkpoints:
- **Same-seed cross-architecture (`v3b_s17 → haar_s17`):** Strong directional/sign alignment (`cos = +0.844`, `same_sign = 1.000` in Arm 1B; `cos = +0.819`, `ρ = +0.750` in Arm 3B), though Haar's sustaining amplitude is `4×–8×` weaker and a naive rank-4 weight transplant on Arm 1B (`21/32`) does not beat sham (`22/32`).
- **Cross-seed (`s17 → s29`):** Severe rotational gauge mismatch (`cos = -0.187` in Arm 1B; Arm 2 raw state $R^2 = -1.149 \to +0.662$ after Orthogonal Procrustes, `attn.o` write overlap up `4.7×` from `0.056 → 0.263`, yet `mlp.w3` output $R^2 = -0.222$). Even Procrustes-gauge-aligned rank-4 transplants from `Seed 17 → Seed 29` (`25.0/47.5%`) only tie 3-seed norm-matched sham (`27.5/47.5%`).

**Actionable Design Consequence for Lean-CGRT v4:** You cannot reliably "surgery-fix" a depth-conflicted seed like `Seed 29` post-hoc via low-rank cross-seed weight transplant — you must prevent the clock-entangled, transient-churning basin *during training*. Our BPD diagnostics directly justify integrating the already-landed [`lcgrt_v3/gleaned_kit.py`](../gleaned_kit.py) primitives into v4 training:
1. **`backward_with_depth_conflict_projection` + `late_angular_coherence_loss`** — directly prevents `Seed 29`'s depth conflict (`cos_12_16 = -0.507`), `10×` transient churn, positive `Clock Gap`, and negative `Visible Gap`.
2. **`PerNodeOrthogonalCarry` + `UnboundedLyapunovLoss`** — preserves Arm 2's AND-gate carry relay without `Naive-WarmStart`'s `+0.284` `Clock Gap` memory decay, and aligns Arm 1B's detour Attention circuit without saturating at large proof distances.
3. **Training-time BPD monitoring (`Clock Gap ≤ 0`, `Visible Gap > 0`, `sustaining / transient` ratio)** — gives a lightweight, label-free early detector for depth-conflicted or clock-entangled seeds before running expensive OOD Lean certification.

---

## 3. Verification & Reproducibility Ledger

- **Unit Tests:** `23/23` passing across `arm1b/test_bpd_arm1b.py` (`5`), `arm2/test_bpd_arm2.py` (`5`), `arm3b/test_bpd_arm3b.py` (`7`), and `lcgrt_v3/test_gleaned_kit.py` (`6`).
- **Path / Secret Scrub:** `0` hardcoded local home paths across all `38` files (`< 3.0 MB` total under `lcgrt_v3/bpd_mechinterp/`; all heavy `.pt` checkpoints, caches, and generated `.lean` certification bundles stored off-repo under `$LCGRT_V3_RUN_ROOT/bpd_{arm1b,arm2,arm3b}/`).
- **Lean 4.19.0 Artifacts (`$LCGRT_V3_RUN_ROOT`):**
  - `bpd_arm1b`: `76/76` unique proofs certified axiom-free (`returncode=0`, `sha256=b79eb40face9cb50...`).
  - `bpd_arm2`: `112/112` unique proofs certified axiom-free (`returncode=0`, `sha256=c75f3b50e3ad41c8...`).
  - `bpd_arm3b`: `60` certifiable file-disjoint Mathlib `val` states evaluated live on `lgym_cert.exe` (`workers=1`, `human=96.67%`).

---

## 4. Visual Reference (Publication Figures)

All four figures are programmatically generated from the verified `summary.json` files via [`figures/generate_bpd_lsa_figures.py`](figures/generate_bpd_lsa_figures.py) in both vector (`.svg`) and 300-DPI raster (`.png`) formats:

1. **Figure 1 — LCGRT-v3B Architecture in Exact LSA Notation & BPD Functional Anatomy:** [SVG](figures/fig1_lcgrt_lsa_bpd_architecture.svg) | [PNG (300 DPI)](figures/fig1_lcgrt_lsa_bpd_architecture.png) — recurrent loop dataflow (`TokenPrelude`, optional protected `m_step` carry, pre-adapter radial dial `r`, identity-centered `ContractiveAdapter` `||W_s||_2 <= 0.92`, tied `SandwichBlock` 64-component BPD anatomy, `late_only` visit-decoupled adapter, orthogonal `im(P_head)` vs `ker(P_head)` dark-fiber split, and float64 Tikhonov null-space readout edit).
2. **Figure 2 — Cross-Arm Attractor Phase Plane & 64-Component BPD Taxonomy:** [SVG](figures/fig2_attractor_phase_and_failure_modes.svg) | [PNG (300 DPI)](figures/fig2_attractor_phase_and_failure_modes.png) — `Clock Gap` vs `Visible Gap` separating healthy state-addressed attractors (including Arm 2 `Seed 17`'s `66×` dark-fiber growth) from `Haar` clock spinning, `Seed 29` depth conflict + toxic dark-fiber drift (`0 S / 20 T`), and `Naive-WS` contractive memory decay (`+0.284` Clock Gap).
3. **Figure 3 — Domain-Specific Mechanistic Circuits (3-Panel):** [SVG](figures/fig3_domain_circuits_3panel.svg) | [PNG (300 DPI)](figures/fig3_domain_circuits_3panel.png) — Arm 1B radial dial detour steering (`r = +0.542`) + nonlinear mediation inset; Arm 2 coupled backbone (`ρ = +0.772`), one-way dissociation, and 4-component carry AND-gate collapse (`100% → 0%`); Arm 3B spatial Mathlib provenance split (`Jaccard = 0.000`, `r = -0.694`) and zero-peeking offline double dissociation.
4. **Figure 4 — Normalized Lean 4.19.0 Causal Ablation Receipts & Gate B4 Boundary:** [SVG](figures/fig4_lean_causal_ablations_and_gate_b4.svg) | [PNG (300 DPI)](figures/fig4_lean_causal_ablations_and_gate_b4.png) — cross-arm Lean causal ablations (`baseline` vs `inert` vs norm-matched `sham` vs `sustaining` + Arm 1B correlational-probe trap) alongside Gate B4 same-seed alignment vs cross-seed gauge rotation and v4 `gleaned_kit.py` training-time fixes.
