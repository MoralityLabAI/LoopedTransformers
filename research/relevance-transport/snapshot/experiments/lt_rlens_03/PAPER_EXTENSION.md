# Scaling Laws and Fundamental Limits of Linear Interpretability
## Paper Extension to LT-RLENS-01 and LT-RLENS-02

**Working Paper Extension · 14 December 2026 · MoralityLabAI / LoopedTransformers · LT-RLENS-03**

Extends [`experiments/lt_rlens_02/PAPER.md`](../lt_rlens_02/PAPER.md) (pinned starting commit `57e144e9eb198ea3cb339f3cf3d819bc6dd4b5ab`). All empirical measurements were executed locally on a single RTX 3050 4 GiB GPU (7.13 hours measured GPU run time, strictly inside the 8-hour budget; zero Colab compute units; zero RTX 5080 usage). Formal mathematical theorems were verified independently in Lean 4.36.0 (`15/15` theorems, zero `sorryAx`, standard kernel axioms only). **No prospective empirical confirmation is claimed**: all empirical causal results are unsealed development pilots and remain strictly separated from formal statements about abstract mathematical constructions.

---

### Abstract of Extension

We extend our investigation of Jacobian lenses (J-lens), relevance-propagation lenses (R-lens), and hybrid transport across three dimensions: (i) exact mathematical limits formalized in Lean 4.36.0, (ii) within-family dense language model scaling from 135M to 4.0B parameters (`SmolLM2-135M/360M/1.7B` and `Qwen3-0.6B/1.7B/4B`), and (iii) capability-qualified recurrent core-versus-coda experiments on `Basil-1B` and `Basil-1B-TSD` alongside native CUDA integration of the `LT-RLENS-02` partial-restoration factorial (`SRT-01/02/03`).

Four principal findings emerge:
1. **Exact Limits of Averaged Linear Interpretability.** Population averaging suffers exact sensitivity collapse $S_{\text{shared}} / S_{\text{context}} = \sqrt{\kappa(1 + \mathrm{CV}(\|g\|)^2)}$; both J-lens and R-lens admit exact two-way cancellation separations under LayerNorm; an isotropic unit-gradient distribution over $d$ dimensions satisfies the exact finite-$d$ conditional capacity bound $S_K \le \sqrt{2\ln K / d}$ (with intrinsic transport rank $r$, not ambient width $d$, governing capacity); exact Boolean XOR and two-token secret-sharing networks preserve 100% task accuracy and 100% donor mediation while rendering every readout in a declared averaged linear (or single-token) class uninformative; and a unit-norm orthogonal-rotation transport operator ($\|\widetilde M_{0,T}\|_2 = 1$ for all $T$) achieves zero cosine alignment and zero first-order sensitivity, proving that norm stability alone cannot certify interpretability.
2. **Dense Scaling Ladder (`135M → 4.0B`, 33 model-task cells).** Across capable tasks ($\text{acc} \ge 0.70$), parameter scale correlates positively with bounded $R - J$ ($r = +0.519$; multivariate OLS slope $+0.0355$ per decade controlling for depth, rank, coherence, and accuracy), shrinking R-lens's deficit as wider RMSNorm layers attenuate $O(1/d)$ radial discrepancies. Yet **in 33 of 33 dense cells (100%), bounded $R - J < 0$** (`NO_POSITIVE_PILOT_SIGNAL`), never clearing zero or the 0.05 scientific floor. A crucial measurement-methodology finding appears on `Qwen3-1.7B / context_routing`: unclipped raw mean damage favors R (`1.248` vs `1.008`, FSI `suggestive`) solely due to heavy right-tail spikes (`max = 6.625`), whereas J wins on 53.1% of prompts and doubles R's median damage (`0.750` vs `0.375`, bounded $D = -0.0116$).
3. **Architecture-Specific Recurrent Instability (`SRT-03` vs `SCALE-04`).** Native CUDA `SRT-01/02/03` on 100%-accurate `LoopedChase` (`mb24816_lam0p1`) confirms that LayerNorm scale detachment (`LN_only`) drives essentially all R-lens degradation at $T \in \{2, 4, 8\}$, and partial radial restoration `a50` clears both the scientific floor (`0.05`) and 95% sham tolerance (`0.0285`) at $T = 4$ (`a50 - R = +0.05514`, EvalMath `SEAL_FRESH_CONFIRMATION`, unsealed exit 2). Strikingly, on capability-qualified `Basil-1B / register_overwrite_fs` (`90.6%` clean dev accuracy, `82.8%` on `Basil-1B-TSD`, vs `12.5%` prompt prior), the mechanism inverts: `coda_only_R` (`core_alpha=1, core_beta=1`) eliminates `terminal_R`'s $6.3\times$ blowup (`frob 34.41 → 6.81`, `cos +0.086 → +0.994`, recovering `84.5%` of `terminal_J` damage), whereas restoring core LN radial terms (`core_alpha = 0.25..0.75`) while leaving core `GELU-tanh` modified (`core_beta = 0`) *monotonically worsens* norm blowup across all 6 Basil cells (`frob 34.41 → 40.09 → 47.78 → 57.89`).
4. **Three-Axis Separation, Conditional Lenses, and Subspace Concentration.** Across all tested models, semantic probe accessibility (Axis A), local causal sensitivity (Axis B), and donor-specific mediation (Axis C) dissociate cleanly. Label-free spherical $k$-means routing ($K = 16$) recovers `+26.2%` to `+106.2%` additional early-layer causal damage on 100%-accurate `register_overwrite` across `135M → 4B` while matched-$K$ random partitioning degrades it, and context partitioning explains $3.0\times\text{–}3.3\times$ more variance than backward-rule choice in low-coherence tied recurrent checkpoints. Meanwhile, mid-layer terminal transport overlap with the static candidate unembedding span shrinks monotonically with width (`12.0% → 9.3% → 6.3%` across SmolLM2; `11.5% → 7.3% → 6.0%` across Qwen3), yet rank `2–8` gradient PCs capture $\ge 80\%$ of transport norm even at $d = 2560$ (`Qwen3-4B`, 95% CI `[4, 4]`).

---

## Fundamental Limits of Averaged Linear Interpretability

Why do averaged linear transport lenses—both exact Jacobian lenses ($J$) and relevance-propagation lenses ($R$)—fail even in networks with perfect task accuracy, and which failures can be repaired by better backward rules versus richer readout classes? We separate five distinct mathematical mechanisms (`LTB-01` through `LTB-04`), formalizing the exact finite theorems in Lean 4.36.0 ([`LT_RLENS_03.lean`](lean/LT_RLENS_03.lean); [`lean_compile_receipt.txt`](lean/lean_compile_receipt.txt)).

### 1. Context Cancellation and Exact Two-Way J/R Separation (`LTB-01`)

Let $g(x) \in \mathbb R^d$ denote the context-dependent local target gradient on prompt $x$, with averaged lens $\bar g = \mathbb E[g(x)]$ and population coherence $\kappa = \|\bar g\|^2 / \mathbb E[\|g(x)\|^2] \in [0, 1]$. For any shared unit direction $v \in \mathbb S^{d-1}$, expected first-order signed sensitivity is $\mathbb E[g(x)^\top v] = \bar g^\top v$. By Cauchy–Schwarz (formalized over exact integer arithmetic in `LTRlens03.cauchy_schwarz_int` and `LTRlens03.shared_direction_optimum_attained`), the shared optimum is $S_{\text{shared}} = \sup_{\|v\|=1} \mathbb E[g^\top v] = \|\bar g\|$, attained at $v^* = \bar g / \|\bar g\|$, whereas the context-conditioned oracle optimum is $S_{\text{context}} = \mathbb E[\|g(x)\|]$. Expanding $\mathbb E[\|g\|^2] = (\mathbb E\|g\|)^2 (1 + \mathrm{CV}(\|g\|)^2)$ yields the exact identity:

$$\frac{S_{\text{shared}}}{S_{\text{context}}} = \sqrt{\kappa\bigl(1 + \mathrm{CV}(\|g\|)^2\bigr)}, \qquad \mathrm{CV}(\|g\|) = \frac{\sqrt{\mathrm{Var}(\|g\|)}}{\mathbb E[\|g\|]}.$$

When gradient norms are constant ($\mathrm{CV} = 0$), $S_{\text{shared}}/S_{\text{context}} = \sqrt{\kappa}$ exactly; norm heterogeneity can lift the ratio above $\sqrt{\kappa}$ only by weighting high-norm contexts, never rescuing $\bar g = 0$. We verify this identity to $< 3 \times 10^{-17}$ across five analytic distributions (`ltb01_context_cancellation.json`) and exhibit six explicit networks with **100% task accuracy**, arbitrarily large context-specific sensitivity ($S_{\text{context}} = 10.0$), and exact population collapse ($\bar g = 0$, $\kappa = 0$): (i) opposing context-dependent directions (`LTRlens03.context_cancellation_opposing_exact`), (ii) signed orthogonal computational routes (and unsigned $m=8$ routes where $\kappa = 1/m = 0.125$, $S_{\text{shared}}/S_{\text{context}} = 1/\sqrt{8}$), (iii) antipodal randomly rotated workspaces in $O(d)$, (iv) cyclic feature permutations in $\mathbb Z_d$, and (v) mixtures of copy versus inverted-parity algorithms.

Crucially, **neither J-lens nor R-lens universally avoids cancellation**. Consider a 3D centered LayerNorm block $y = \mathrm{LN}_\epsilon(h)$ with exact Jacobian $J(h) = \sigma^{-1}(P - \frac{zz^\top}{d\sigma^2})$ and detached-scale R-lens operator $R_0(h) = \sigma^{-1} P$, evaluated on two equally probable contexts $h_1 = (1, -1, 0)$ and $h_2 = (1, 1, -2)/\sqrt{3}$ with $\epsilon = 1/3$ ($\sigma^2 = 1$). Because $h_1$ is an eigenvector of $J(h_1)$ with radial eigenvalue $1/3$ (and $1$ under $R_0$) while $h_1 \perp h_2$ implies $J(h_2) h_1 = R_0(h_2) h_1 = h_1$, choosing downstream targets $(w_1, w_2)$ yields an exact two-way separation (both verified in Lean 4 without `sorryAx`):
- **R-lens avoids cancellation while J-lens cancels (`LTRlens03.ln_separation_R_avoids_J_cancels`):** With $(w_1, w_2) = (3h_1, -h_1)$, $\bar g_J = \tfrac{1}{2}(h_1 - h_1) = 0$ while $\bar g_R = \tfrac{1}{2}(3h_1 - h_1) = h_1$, $\|\bar g_R\| = \sqrt{2}$.
- **J-lens avoids cancellation while R-lens cancels (`LTRlens03.ln_separation_J_avoids_R_cancels`):** With $(w_1, w_2) = (h_1, -h_1)$, $\bar g_R = \tfrac{1}{2}(h_1 - h_1) = 0$ while $\bar g_J = \tfrac{1}{2}(\tfrac{1}{3}h_1 - h_1) = -\tfrac{1}{3}h_1$, $\|\bar g_J\| = \sqrt{2}/3$.
- **Simultaneous cancellation:** Any symmetric antipodal pairing cancels both $\bar g_J = 0$ and $\bar g_R = 0$ simultaneously.

### 2. The Conditional Lens Capacity Bound (`LTB-02`)

Replacing a single averaged lens by a bank of $K$ unit directions $\{v_1, \dots, v_K\} \subset \mathbb B^d$ yields oracle-routed sensitivity $S_K = \sup_{\|v_j\| \le 1} \mathbb E_x[\max_{1 \le j \le K} g(x)^\top v_j]$. Two exact non-asymptotic bounds characterize the capacity-sensitivity frontier:

1. **Exact finite orthogonal-context bound (`LTRlens03.orthogonal_context_capacity_bound`):** If $g(x)$ is uniform over $m$ mutually orthogonal unit vectors $\{e_1, \dots, e_m\}$, partitioning contexts across $K$ directions satisfies
   $$S_K \le \sqrt{\frac{K}{m}},$$
   with exact equality whenever $K \mid m$. Achieving fraction $\gamma \in (0, 1]$ of context-specific sensitivity requires $K \ge \gamma^2 m$ directions.
2. **Exact finite-$d$ isotropic spherical bound:** Let $g \sim \mathrm{Unif}(\mathbb S^{d-1})$ and $Z = g^\top v$ for any fixed unit vector $v$. Every odd moment of $Z$ vanishes and every even moment satisfies
   $$\mathbb E[Z^{2k}] = \frac{(2k-1)!!}{d(d+2)\cdots(d+2k-2)} \le \frac{(2k-1)!!}{d^k} = \mathbb E\!\left[\left(\frac{G}{\sqrt{d}}\right)^{2k}\right], \qquad G \sim \mathcal N(0, 1).$$
   Term-by-term comparison of the power series for $\cosh(\lambda Z)$ yields the exact sub-Gaussian MGF bound $\mathbb E[e^{\lambda g^\top v}] \le e^{\lambda^2 / (2d)}$ for **every finite $d \ge 1$** with **no extra additive constant**. Applying the Pisier / maximal-inequality trick over $K$ directions yields
   $$S_K \le \sqrt{\frac{2\ln K}{d}} \qquad (\forall\, d \ge 1,\; K \ge 1),$$
   requiring $K \ge \exp(d\gamma^2 / 2)$ directions—exponential in ambient dimension $d$—to recover fraction $\gamma$ of isotropic sensitivity.

![LTB-02 Conditional Lens Capacity Bounds](figures/fig1_ltb02_capacity_bounds.png)

Crucially, Monte Carlo verification across $d \in \{8, 16, 32, 64, 128, 256, 512\}$ and $K \in \{1, \dots, 64\}$ (`ltb02_conditional_capacity.json`, 49 isotropic grid points + low-rank & clustered sweeps) confirms that **intrinsic transport rank $r$, not ambient width $d$, governs conditional lens capacity**: embedded in $d = 256$ with intrinsic rank $r = 4$, $K = 16$ achieves $S_{16} = 0.856$ (vs the ambient-$d$ isotropic bound $0.147$), while label-free activation routing incurs an additional routing penalty relative to oracle routing that vanishes only when activation geometry aligns with transport clusters.

### 3. Nonlinear and Distributed Semantic Accessibility (`LTB-03`)

We construct five exact finite-domain networks (`ltb03_nonlinear_accessibility.json`) separating linear separability, statistical recoverability, and causal mediation:

| Construction | Task Acc | Averaged Linear Readout | Richer Readout | Donor Causal Mediation |
|---|---:|---:|---:|---:|
| Direct linear state | 100% | 100% ($R^2=1.0$) | Quadratic 100% | Single-token 100% |
| Boolean XOR / bilinear binding | 100% | $\le 75\%$ threshold, $R^2=0$ ($\text{MSE} \ge 1$) | Quadratic / cond. linear 100% | Full-state 100% |
| Cyclic $C_4$ context rotation | 100% | 25% chance ($R^2=0$) | Context-cond. linear 100% | Matched-context 100% |
| Distributed 2-token secret sharing | 100% | Single-token $\le 50\%$ ($\mathrm{MI}=0$ bits) | Joint 2-token quadratic 100% | Joint 100% (0% off-target); single-token 50% (100% off-target) |
| Compositional FSM ($\mathbb Z_2 \times \mathbb Z_2$) | 100% | $R^2=0$ | Bilinear 100% | Donor-state 100% |

Three exact impossibility results are formalized in Lean 4: `boolean_xor_affine_linear_impossibility`, `boolean_xor_zero_correlation_and_mse_floor` (exact $\text{MSE} \ge 1$ floor across all affine predictors), and `distributed_two_token_single_token_zero_correlation` (exact zero correlation for *every* arbitrary single-token function $f: \mathbb Z \to \mathbb Z$, linear or nonlinear, when the intermediate variable is secret-shared across two tokens). These impossibility claims apply strictly to the declared averaged linear or single-token readout classes, never to arbitrary nonlinear or joint multi-token methods.

### 4. Relevance-Rule Instability Across Dimension and Depth (`LTB-04`)

Extending the `LT-RLENS-02` partial-restoration operator $R_\alpha = \frac{\Gamma}{\sigma}\bigl(P - \alpha\frac{zz^\top}{d\sigma^2}\bigr)$ (exact radial, tangent, and rank-1 residual identities proved in Lean 4 as `partial_ln_radial_identity`, `partial_ln_tangent_identity`, `partial_ln_rank1_residual`; fixed-point ratio $3^k$ and contraction threshold $\alpha > 3/4$ proved as `fixed_point_witness_forward_and_eigs`, `fixed_point_radial_ratio_pow_k`, `fixed_point_contraction_threshold`), we establish six distinct analytical behaviors (`ltb04_instability_at_scale.json`):

![LTB-04 Three Dimension-Scaling Regimes](figures/fig2_ltb04_instability_scaling.png)

1. **Width-independent instability:** Embedding the 3D fixed-point witness into $\mathbb R^d$ ($d = 4 \dots 128$) holds $\|R_0^T\| / \|J^T\| = 3^T$ (`6561.0` at $T = 8$) invariant to width ($\lambda_{\text{FTLE}}(R_0) = +\ln 2$, $\lambda_{\text{FTLE}}(J) = -\ln(3/2)$).
2. **Dimension-growing instability:** When the active tangent norm scales as $\sqrt{d}$, radial restoration error compounds as $\propto d^{T/2}$, driving $\|R_0^4\| / \|J^4\|$ from `104.9` ($d=4$) to `107,374.2` ($d=128$).
3. **Dimension-vanishing instability:** For balanced isotropic spectra where the rank-1 radial projector norm scales as $2 / (d\sigma^3)$, local deviation shrinks from `0.272` ($d=4$) to `0.0153` ($d=128$) and $\|R_0^8\|/\|J^8\| = 1.000$.
4. **Noncommuting locally stable operators:** Alternating pairs with spectral radii $\rho(A) = \rho(B) = 0$ (or $0.1$) but Henrici nonnormality $2.0$ expand exponentially as $\sigma_1((BA)^{T/2}) \approx 2^T$ (`65,536` at $T = 16$).
5. **Larger norm with better semantic alignment:** An explicit radial-signal block shows $\|g_R\| / \|g_J\| = 2.225$ yet semantic cosine improves from `0.100` ($J$) to `0.894` ($R$).
6. **Unit-norm stability with zero explanatory power:** Choosing modified step operator $\widetilde M_t = \mathrm{Rot}(\pi / (2T))$ keeps $\|\widetilde M_{0,T}\|_2 = 1.000$ and gradient norm ratio $1.000$ for every depth $T \in \{1, 2, 4, 8, 16\}$, while cosine alignment with exact transport and first-order causal sensitivity are identically $0$ ($< 2 \times 10^{-16}$). **Norm stability is therefore necessary to prevent blowup, but mathematically insufficient to certify interpretability.**

Finally, a telescoping matrix-product bound $\|M_{0,T} - \widetilde M_{0,T}\| \le \sum_{t=0}^{T-1} (\prod_{j<t} \|M_j\|) \|M_t - \widetilde M_t\| (\prod_{j>t} \|\widetilde M_j\|)$ yields an explicit sufficient condition for bounded deviation (verified across contractive $L=0.7$, critical $L=1.0$, and expanding $L=1.2$ regimes).

---

## 5. Native LT-RLENS-02 CUDA Integration (`SRT-01/02/03`)

Executing `research_gym.scripts.rlens02_transport` natively on CUDA (`mb24816_lam0p1`, $k=2$, $T \in \{2, 4, 8, 16\}$, 32 fit / 64 dev roots, exact bitwise forward parity, 0 degenerate arms, `24–28 MiB` peak reserved VRAM) resolves the `LN` vs `GELU` factorial cleanly:

![SRT-01/02/03 CUDA Factorial](figures/fig3_srt_factorial_restoration.png)

| Horizon $T$ | Clean Acc | `J` (1,1) | `GELU_only` (1,0) | `LN_only` (0,1) | `R` (0,0) | `a25` (.25,0) | `a50` (.50,0) | `a75` (.75,0) | Primary `a50 - R` | EvalMath Verdict (unsealed) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2 | 100.0% | 5.030 | 5.012 | 4.778 | 4.839 | 5.230 | 5.319 | 5.224 | +0.0065 | `PILOT_EFFECT_BELOW_FLOOR` |
| 4 | 100.0% | 1.325 | 1.301 | 1.054 | 1.084 | 1.277 | 1.319 | 1.317 | **+0.0551** | **`SEAL_FRESH_CONFIRMATION`** (`sham95=0.0285`) |
| 8 | 100.0% | 0.121 | 0.117 | 0.069 | 0.073 | 0.093 | 0.106 | 0.113 | +0.0083 | `PILOT_EFFECT_BELOW_FLOOR` |
| 16 | 100.0% | -0.001 | -0.007 | -0.010 | -0.003 | +0.001 | +0.005 | +0.007 | +0.0020 | `PILOT_EFFECT_BELOW_FLOOR` |

In `LoopedChase`, detaching LayerNorm scale (`LN_only`) accounts for virtually 100% of R-lens's damage drop, whereas `GELU_only` stays within $2\text{–}4\%$ of exact `J`. Restoring half the radial term (`a50`) recovers `99.5%` of `J` at $T=4$ and clears both the `0.05` scientific floor and `0.0285` matched-sham 95% upper bound (the single `SEAL_FRESH_CONFIRMATION` pilot across the entire 83-pilot campaign; unsealed exit 2). At $T=16$, loop-1 sensitivity vanishes across all arms as fixed-point contraction attenuates early perturbations.

---

## 6. Empirical Scaling Ladder (`SCALE-01` through `SCALE-04`)

### 6.1 `SCALE-01`: Where Does R-Lens Start Winning? (135M to 4.0B)

We evaluated six locally resident dense checkpoints spanning two within-family ladders—`SmolLM2` (`135M`, `360M`, `1.7B`; 6 tasks each, `fit=32, dev=64`) and `Qwen3` (`0.6B`, `1.7B` on 6 tasks `fit=32, dev=64`; `4B` CPU-streamed INT8 on 3 core tasks `fit=16, dev=64`, hitting the 8-hour GPU cap cleanly)—for 33 total model-task cells. All quantized models (`int8_wo_gpu` at 1.7B, `int8_wo_cpu` at 4B) passed exact internal bitwise forward parity (`0.0` max diff) and separate CPU-BF16 reference gradient audits: remarkably, across all three quantized dense checkpoints, INT8 quantization induces **less than half the relative L2 gradient error on R-lens (`11.2%–14.0%`, $\cos \ge 0.9905$) than on J-lens (`15.2%–30.0%`, $\cos \ge 0.9696$)**, inverting the `Basil-1B` recurrent pattern (`45.8%` for R vs `6.0%` for J) because untied dense RelP attenuates rather than amplifies norms ($A_T \in [0.16, 2.01]$).

![SCALE-01 Dense Scaling Ladder](figures/fig4_scale01_dense_scaling_ladder.png)

**Core finding:** Across all **33/33 dense cells from 135M to 4.0B**, bounded primary $R - J$ is **strictly negative** (`NO_POSITIVE_PILOT_SIGNAL`), ranging from `-0.1807` (`Qwen3-0.6B / two_hop_factual`) to `-0.0009` (`SmolLM2-360M / multi_slot_binding`). Restricting to capability-qualified cells ($\text{acc} \ge 0.70$, $n = 15$), bounded $R - J$ correlates positively with $\log_{10}(\text{params})$ ($r = +0.519$) and hidden width $d$ ($r = +0.466$); in multivariate OLS controlling simultaneously for remaining depth, effective rank $r_{\text{eff}}(J)$, coherence $\kappa$, and clean accuracy ($R^2 = 0.384$), the scale coefficient survives at $\hat\beta_{\log_{10} P} = +0.0355$ per parameter decade. Within-family examples illustrate this narrowing clearly: on `two_hop_factual`, `SmolLM2` narrows `-0.0973 → -0.0710 → -0.0662` (`135M → 360M → 1.7B`) and `Qwen3` narrows `-0.1807 → -0.0162 → -0.0015` (`0.6B → 1.7B → 4B`), while on 100%-accurate `register_overwrite`, `Qwen3` remains flat near `-0.025` across a $6.7\times$ scale jump (`-0.0274 → -0.0259 → -0.0248`). Tail-scoped hybrid transport (`hybrid`) reduces R-lens's deficit by $2\times\text{–}4.7\times$ on nearly every task (`Qwen3-4B`: `-0.0248 → -0.0057` on register, `-0.0290 → -0.0062` on boolean) but reaches at most `+0.0167` (`PILOT_EFFECT_BELOW_FLOOR`).

**Bounded vs. unbounded causal metric caveat:** On `Qwen3-1.7B / context_routing` (`84.4%` acc), unclipped mean raw damage favors R over J (`1.248` vs `1.008`, $+23.8\%$) and binary FSI-01 flags `suggestive`, yet bounded $D = -0.0116$. Per-root inspection reveals that R has a heavy right tail (`std = 1.747`, `p90 = 3.925`, `max = 6.625`) while **J beats R on 53.1% of prompts and doubles R's median damage (`0.750` vs `0.375`)**. Unclipped mean margin damage can thus misreport high-variance spikes as systematic superiority.

### 6.2 Independent Separation of the Three Interpretability Axes

![Three-Axis Separation](figures/fig5_three_axes_separation.png)

Measuring Axis A (semantic accessibility), Axis B (local causal sensitivity), and Axis C (donor-specific causal mediation) separately reveals stark dissociations on 100%-accurate `register_overwrite` across all six dense models:
- **Axis A vs. Axis B:** A fit-only supervised ridge probe decodes the final register value at `94%–100%` top-1 from mid-layers (`SmolLM2-135M/360M/1.7B`), where `J/R/logit` lenses sit near chance (`11%–28%`). Yet perturbing along the ridge direction causes near-zero causal margin damage (`0.004–0.055`, up to $20\times$ weaker than `J`), confirming that linear decodability does not imply local causal leverage.
- **Axis B vs. Axis C:** At 72% depth, `J` achieves strong local margin damage while last-token donor activation patching yields **`0%–25%`** donor flips across `135M → 4B` (`0%` on `Qwen3-4B`), whereas full-sequence patching at the same layer yields **`94%–100%`** donor flips (`100%` on `Qwen3-4B`). Even at 4B parameters, the overwritten register value remains distributed across earlier prompt tokens until the final quarter of the network.

### 6.3 `SCALE-02`: Conditional Lenses Repair Context Cancellation

![SCALE-02 Conditional Lenses](figures/fig6_scale02_conditional_lenses.png)

Fitting label-free spherical $k$-means conditional lens banks ($K \in \{1, 2, 4, 8, 16\}$) on early-layer fit activations yields consistent gains on `register_overwrite` across every scale: `+26.2%` (`SmolLM2-135M`), `+12.5%` (`360M`), `+66.7%` (`1.7B`), **`+106.2%`** (`Qwen3-0.6B`), **`+79.4%`** (`Qwen3-1.7B`), and **`+59.1%`** (`Qwen3-4B`), whereas equal-parameter random partitioning collapses sensitivity (`-27.5%` to `-82.7%` across 135M–1.7B). On `LoopedChase` (`T8_lam0`, $\kappa = 0.030$), `K = 16` nearly doubles causal damage (`0.0051 → 0.0099`, `struct_start = 0.0114`, vs random `-0.0006`). Conversely, on binary `boolean_two_write` ($C=2$), small per-cluster sample sizes at $K=16$ induce variance overfitting (`Qwen3-0.6B`: `0.562 → -0.094`). ANOVA variance decomposition resolves when context partitioning outweighs backward rule choice: in low-coherence regimes (`Qwen3-0.6B/register` $\kappa = 0.360$: `frac_K = 64.7%` vs `frac_rule = 29.5%`; `SPC-04`: `72.7%` vs `22.0%`; `T8_lam0`: `28.6%` vs `9.6%`), context partitioning explains $2.2\times\text{–}3.3\times$ more variance, whereas in high-coherence dense models or sign-collapsing untied models (`untied16_T8`: `55.9%` vs `13.2%`), backward-rule choice accounts for more variance (mean dense `frac_rule = 66.1%` vs `frac_K = 24.8%`).

### 6.4 `SCALE-03`: Relevance Outside the Unembedding Span

![SCALE-03 Subspace Retention](figures/fig7_scale03_subspace_retention.png)

Mid-layer terminal transport norm captured by the static candidate unembedding span shrinks monotonically with model width across both families:
- `SmolLM2`: **`12.0%`** (`135M`, $d=576$) $\to$ **`9.3%`** (`360M`, $d=960$) $\to$ **`6.3%`** (`1.7B`, $d=2048$).
- `Qwen3`: **`11.5%`** (`0.6B`, $d=1024$) $\to$ **`7.3%`** (`1.7B`, $d=2048$) $\to$ **`6.0%`** (`4B`, $d=2560$).

Despite $>93\%$ of terminal transport lying outside the unembedding span (and outside supervised ridge and activation-PC subspaces) at 1.7B–4B, the **minimal gradient-PC rank $r_{80}$ retaining $\ge 80\%$ of terminal transport norm remains constant at $r = 2\text{–}8$ across a $30\times$ increase in parameter count** (`Qwen3-4B / register_overwrite`: `grad_r4 = 82.7%`, 95% bootstrap CI `[4, 4]`, representing just `0.156%` of $d = 2560$). Scale thus separates the intermediate transport subspace further from static unembedding directions while preserving ultra-low intrinsic causal rank.

### 6.5 `SCALE-04`: Coda vs. Recurrent Core in `Basil-1B` and `Basil-1B-TSD`

Few-shot calibration lifted `Basil-1B` (`P2 C5^4 D7`, `2374 MiB` peak VRAM) to **`90.6%`** clean dev accuracy (`87.5%` calib, `12.5%` prior) on `register_overwrite_fs` and `Basil-1B-TSD` to **`82.8%`** (`87.5%` calib), enabling capability-qualified recurrent core-vs-coda analysis:
- **Core vs. Coda separation:** On `Basil-1B / register_overwrite_fs`, `terminal_J` (`+1.603`) reaches `98.6%` of `ctx_vjp` (`+1.625`). Full `terminal_R` collapses by `81.7%` (`+0.293`, `frob = 34.41` [$6.3\times$ blowup], `cos = +0.086`), whereas **`coda_only_R` (`+1.354`) restores `84.5%` of `J`, eliminates norm blowup (`frob = 6.81` vs `5.45`), and recovers `cos = +0.994`**. However, `coda_only_R - J` remains negative on all 6 Basil cells (`NO_POSITIVE_PILOT_SIGNAL`).
- **Mechanism inversion under partial LN restoration:** Opposite to `LoopedChase` (`SRT-03`), restoring core LN radial terms (`core_alpha = 0.25, 0.50, 0.75`) while leaving core `GELU-tanh` modified (`core_beta = 0`) *monotonically increases* `r1` Frobenius blowup across all 6 cells of both `Basil-1B` (`34.41 → 40.09 → 47.78 → 57.89` on register) and `Basil-1B-TSD` (`27.70 → 31.79 → 37.63 → 45.55`), lowering causal damage (`+0.293 → +0.203`). In Basil's `adaLN + GELU-tanh` recurrent core, `GELU-tanh` linearization interacts constructively with radial LN terms; stabilizing transport requires keeping the entire recurrent core exact (`core_alpha = core_beta = 1`).
- **Pre-coda low-rank interface & KV-bypass mediation:** Across all 6 Basil cells, unembedding overlap grows $2.3\times\text{–}10.1\times$ from `r1_core` (`2.4%–5.3%`) to `r4_precoda` (`12.1%–28.8%`), and rank-16 gradient PCs capture `90.6%–98.2%` of $d = 2048$ transport at the pre-coda interface—confirming that the 7-layer coda operates through a compact low-rank interface. Yet `r3` full-block activation patching yields **`0%` donor flips** (`dMarg = +0.03` on Basil-1B) because the 7-layer coda cross-attends directly to the frozen `past_kvs` prompt cache, bypassing the recurrent block state.

---

## 7. Hypothesis-Generating Interpretability Phase Diagram

Combining 51 empirical points across `LT-RLENS-01` toy looped/untied reasoners, `LT-RLENS-03` dense models (`135M–4B`), and `Basil-1B / TSD` in the dimensionless plane $(\log_{10} A_T, \kappa)$ alongside effective rank $r_{\text{eff}}$, probe gap, distributed mediation gap, and conditional $K$-gain yields a seven-regime synthesis (`phase_diagram_data.json`):

![Interpretability Phase Diagram](figures/fig8_interpretability_phase_diagram.png)

| Regime | Operational Criterion | Observed Count ($n=51$) | Representative Landmarks |
|---|---|---:|---|
| **R1: Stable ordinary transport** | Capable, $A_T < 5$, $\kappa \ge 0.15$, low distrib. gap, $J \ge R$ | 13 | `Basil-1B reg coda-R`, `SmolLM2-1.7B boolean`, `Qwen3-1.7B ctx_rout`, `SPC-04 T=3` |
| **R2: Stable relevance propagation** | Capable, $A_T < 2.5$, bounded $R - J \ge +0.02$ | **0** | Populated only by exact `LTB-01/LTB-04` analytical witnesses |
| **R3: RelP backward instability** | Capable, $A_T \ge 5$ | 3 | `T8_lam0 T=16` ($1401\times$), `T8_lam0 T=8` ($39\times$), `Basil-1B reg all-R` ($6.3\times$) |
| **R4: Context cancellation** | Capable, $A_T < 5$, $\kappa < 0.15$, $K$-gain $< 1.35$ | 2 | `untied16_T8`, `mb24816 T=16` |
| **R5: Recoverable conditional linear** | Capable, $\kappa$ low/mod, $K=16$ gain $\ge 1.20\text{–}1.35$ | 1 (+5 in R6 reg.) | `Qwen3-0.6B/1.7B/4B` & `SmolLM2-1.7B` `register_overwrite` (`+59%..+106%`) |
| **R6: Nonlinear / distributed workspace** | Capable, full-seq vs last-tok gap $\ge 0.50$ or probe gap $\ge 0.45$ | 10 | All 6 dense `register_overwrite` (`135M–4B`), `Qwen3` `multi_slot_binding`, `two_hop_factual` |
| **R7: Insufficient capability** | $\text{acc} < \max(0.55, \text{chance}+0.15)$ | 22 | `pointer_chase` (all dense), `Basil` `slot_echo`/`boolean`, `Qwen3-4B two_hop` |

> **Scope Warning.** This phase diagram is explicitly **hypothesis-generating**: its boundaries are synthesized from unsealed development pilots and exact constructions, and require preregistered prospective testing on fresh sealed populations before any regime boundary can be treated as a confirmatory law.

---

## 8. Limitations and Open Questions

1. **No prospective confirmation:** `0 / 83` EvalMath strict preflights authorized confirmation (all populations unsealed; only `SRT-03 a50 vs R` at $T = 4$ reached `SEAL_FRESH_CONFIRMATION`).
2. **Scale boundary and budget cap:** `SmolLM3-3B` and `Qwen3-4B / context_routing` were capped cleanly at the 8-hour RTX 3050 GPU budget; `7–8B` models were unavailable locally and exceed the 4 GiB hardware envelope. Whether dense `R - J` eventually crosses zero at `7B–70B` (consistent with the $+0.0355$/decade OLS trend) remains an open empirical question.
3. **Candidate-bank estimator scope:** Like `LT-RLENS-01/02`, our instrument evaluates exact candidate-token VJPs on synthetic exact-answer tasks, not full-vocabulary open-ended semantic benchmarks.
4. **Formal vs. empirical boundary:** Our 15 Lean 4 theorems establish exact mathematical properties of idealized operators and finite Boolean/linear constructions; they constrain what *any* averaged linear transport estimator can represent, without proving that pretrained LLMs realize those adversarial worst cases.
