# BD-COMPACT-01: Darboux-Style Loop Compression (Preregistered Study Design)

**Status:** Frozen before full 5-seed execution (`CPU-only`, zero GPU use).

## 1. Pins & Lineage
- **Astra KdV-07:** `MoralityLabAI/RSITopology @ b2bc6bfff489c2cb32d8029b6f3cef705a17e407`
  (`research/kdv-holonomy-01/fixed/README.md`)
- **`FixedKP.lean`:** `MoralityLabAI/RSITopology @ b2bc6bfff489c2cb32d8029b6f3cef705a17e407`
  (`research/kdv-holonomy-01/FixedKP.lean`, Lean `4.35.0`)
- **`Lean-CGRT-SOAK-02`:** `MoralityLabAI/LoopedTransformers @ 4ae41fdca531cf54483dea8d97f31a11efe2c77e`
  (`research/cgrt/studies/lean-cgrt-soak-02/RESULTS.md`)

## 2. Research Questions
1. **Algebraic / Lean 4:** Prove $A(BA + \lambda I_n) = (AB + \lambda I_m)A$ for arbitrary finite rectangular
   operators, its power/polynomial intertwining, exact constructive bijection of all nonzero generalized
   eigenspaces ($\mu \neq 0$, shifted $\mu \neq \lambda$), and explicit counterexamples separating common
   nonzero spectrum from zero modes, nonnormal transient growth, readout coupling, activation commutation,
   and nonlinear trajectory equivalence.
2. **Controlled linear regime (`nonnormal_linear`, `n=32 -> m in {8,12,16,20,24}`, `5` seeds):**
   When dynamics are exactly affine-recurrent with strong nonnormal shear ($\rho \approx 0.992$,
   $\max_{t\le 32} \|W^t\|_2 \approx 28.8$), how do isotropic Jacobian-fitted Darboux (`A, B, lam*`),
   state-weighted Darboux, SVD (`lam=0`), state-PCA, bad-gauge Darboux ($\kappa=20$), fine-tuned variants,
   ordinary distillation, and parameter-matched low-rank bottleneck compare on spectral residual,
   transient norm, trajectory/logit error, and retained recall/decay skills at unseen depths?
3. **Competent nonlinear looped-FFN regime (`nonlinear_ffn_res`, `n=32, d_ff=32 -> m in {8,12,16,20,24}`, `5` seeds):**
   Train a competent `n=32` residual looped-FFN teacher (`alpha=1.0`, curriculum `T in {1,2,4,6,8,10}`,
   `3,000` steps) on exact discrete state transitions (`mod-8` counter, `XOR` parity, 4-state non-abelian
   `FSM`, leaky accumulator) plus retained skills (`2`-bit KV recall from `t=0`, nonnormal `2`-mode decay).
   Fit `(A, B, lam)` strictly to train local Jacobians (`K=256`, zero eval/unseen-depth leakage), then
   compare FLOP/parameter-matched students on unseen interpolation (`T in {5,7,9}`) and extrapolation
   (`T in {12,16,24,32}`) depths.

## 3. Experimental Unit, Splits & Statistical Reporting
- **Unit of inference:** Independent training seed (`n = 5`, seeds `0..4`); sequences and depths within
  a seed are correlated measurements aggregated per seed before computing 2,000-resample bootstrap 95% CIs
  and paired seed differences (`darboux_ft` vs `ordinary_distill`, `svd_ft`, `pca_ft`).
- **Disjoint splits (separate RNG namespaces):**
  - Train pool: `T in {1, 2, 4, 6, 8, 10}` (`1,024` / depth nonlinear; `512` / depth linear)
  - In-depth eval / checkpoint selection (`id`): `T in {4, 6, 8, 10}` (`128` / depth)
  - Unseen interpolation (`mid`): `T in {5, 7, 9}` (`128` / depth)
  - Unseen extrapolation (`long`): `T in {12, 16, 24, 32}` (`128` / depth)
- **Compute matching:** All width-`m` arms (`svd_*`, `pca_*`, `darboux_zero_shot`, `darboux_weighted_*`,
  `darboux_ft`, `ordinary_distill`) share identical architecture, `params`, and `flops_per_step`.
  `learned_bottleneck` keeps width `n=32` and matches `d_ff` / `rank` to total `params` as closely as
  integer width allows; `darboux_lin_op` runs the pure swapped linear operator (`~50%` fewer FLOPs,
  explicitly labeled).

## 4. Non-Claim Guardrails
- No claim of nonlinear equivalence from matched spectrum.
- Report negative results faithfully (including any regime where state-PCA, ordinary distillation,
  or learned bottleneck beats Darboux).
- Report `rho`, `transient_norm_max_32`, `schur_nonnormality`, and `eigvec_cond` alongside every
  spectral residual so isospectral nonnormal blow-up cannot hide behind small Hausdorff error.
