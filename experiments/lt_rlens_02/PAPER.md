# When relevance transport breaks in recurrent reasoners
## A small-model study of backward stability, coda-scoped lenses and distributed workspaces

**Working paper, 13 December 2026 · MoralityLabAI / LoopedTransformers · LT-RLENS-01 and LT-RLENS-02**

Empirical source: [immutable LT-RLENS-01 report and receipts](https://github.com/MoralityLabAI/LoopedTransformers/tree/e3724a073e0343e6afcf08ba08a6a361684a3338/experiments/lt_rlens_01). The present paper separates the exploratory empirical record from an exact synthetic construction and a registered follow-up. Authorship and release venue remain for review. No prospective empirical confirmation is claimed.

### Abstract

Relevance propagation modifies the backward pass of a neural network while retaining its forward computation. In a recurrent network, the modified operators are repeatedly composed along state-dependent trajectories. We examine this interaction using compact dense language models, small trained graph reasoners, and a 1B-parameter recurrent diffusion language model. The development campaign spans 21 checkpoints and models, with 58 valid scored pilot directories and one retained prompt-collision audit; repeated smoke and evaluation populations mean these are not 58 independent model replications. No pilot passed its prespecified effect-floor and confirmation gates. On one tied reasoner, the ratio of root-level RMS class-gradient norms under relevance propagation and ordinary differentiation grows from 1.1 to 1,401.4 as the number of loops rises from 2 to 16. On a variable-budget checkpoint, accuracy stays at 98.4–100% while early averaged map alignment deteriorates. Compact untied dense models exhibit milder norm changes but lower terminal-margin sensitivity for relevance-derived directions. A scope ablation in Basil-1B separates relatively stable coda-only relevance propagation from strongly amplified core-modified transport. Donor transplantation shows that cursor-only interventions can miss information accessible through the full residual sequence. We derive an exact normalization-rule family and a three-dimensional fixed-point witness in which its ordinary derivative is contractive while its detached-scale backward operator expands. These results motivate architecture-scoped lenses, measurement of finite-time transport products and multi-token causal tests. The experimental claims are restricted to unsealed development populations and the endpoints measured.

### 1. Introduction

The Jacobian lens (J-lens) fits an averaged downstream transport into the final representation basis and uses the model's unembedding to obtain a vocabulary readout [1]. Blank, Bhatia and Nanda [2] introduced R-lens by replacing selected local derivatives with relevance-propagation coefficients; their semantic readout advantage increased across the larger models studied, with no aggregate readout gain on their smallest tested dense and MoE models. Transformer relevance methods also have a broader attribution literature [3]. The results invite a question about architecture: how does a backward surrogate behave when one learned transition is executed repeatedly?

Compact recurrent reasoners make this question tractable. Tied weights permit large effective depth without proportionate growth in unique parameters. Architectures with a prelude, recurrent core and coda further permit scope-specific backward rules. Their computational workspace can extend across persistent context tokens.

We study three separable phenomena: stability of a backward surrogate along recurrent trajectories; the relationship between terminal sensitivity and intermediate semantic decoding; and the spatial support required for donor-specific causal transfer. Our interventions target exact synthetic task answers, so the measurements are cheap enough for local GPU experimentation.

### 2. Methods and estimands

Let a prompt x initialize a full sequence state, and let a recurrent model satisfy

$$h_0=P(x),\qquad h_{t+1}=F_\theta(h_t;x),\qquad z=C(h_T).$$

The explicit x in the transition accommodates prompt reinjection. At a fixed prompt and trajectory define the local derivative $J_t=D_h F_\theta(h_t;x)$ and coda derivative $J_C=D C(h_T)$. A local relevance rule gives an operator $\widetilde J_t$ with the same forward values; it need not be the derivative of the native model or a globally integrable field.

The LT-RLENS-01 adaptation uses class-targeted VJPs:

$$A_{s,c}^{J}=\mathbb E_{x\sim\mathcal F}[\nabla_{h_s} z_c(x)|_{\text{cursor}}],\quad
A_{s,c}^{R}=\mathbb E_{x\sim\mathcal F}[\widetilde\nabla_{h_s} z_c(x)|_{\text{cursor}}].$$

Here $\mathcal F$ is a separate fit bank and the score for class c is the inner product with the source cursor. The estimator uses a small answer-class or candidate-token bank. It differs from the full residual transport, source/target-position aggregation and vocabulary ranking in [1,2]. On toy centered-LayerNorm/GELU networks we detach normalization scale and the activation factor; for compact RMSNorm/SwiGLU networks we also use the half-product rule. Attention is unmodified. A custom backward proxy preserves native forward values.

For a known answer a and wrong foil b define $m=z_a-z_b$. A direction v is tested by a native forward pass with source state perturbed by $-d v/\|v\|_2$, where d is 0.1 times the median fit-state norm on the corresponding support. The terminal margin damage is $\Delta m=m(h)-m(h-dv/\|v\|)$. The prespecified bounded root effect for the R-versus-J comparison is

$$D=\tfrac12[\tanh(\Delta m_R/2)-\tanh(\Delta m_J/2)].$$

Random directions have the same delivered dose. Context-specific true VJPs provide a local sensitivity reference. The first-order identity $\Delta m=d\,\nabla m^\top v/\|v\|+O(d^2)$ implies that the true context-specific VJP is optimal to first order over unit directions on the chosen support. Its strong performance on this endpoint is therefore partly a property of the objective. Semantic readout, deletion of an intermediate variable, and donor-specific transfer require their own tests.

Map geometry includes cosine alignment, Frobenius norm, squared-singular-value entropy effective rank, and cross-prompt coherence $\|\mathbb E g\|^2/\mathbb E\|g\|^2$. Root-level gradient RMS and averaged-map norms are distinct. The ratio of two such norms can grow because its numerator grows, its denominator shrinks, or both.

**Models and data.** The campaign uses LoopedChase, matched-width and parameter-budget UntiedChase controls, CodaChase, SmolLM2-135M (FP32), Qwen3-0.6B (BF16), and Basil-1B (BF16; pinned revision in the report), covering approximately 102K–1B parameters. Some historical checkpoints were unavailable locally and were retrained with the documented matched data and optimizer protocol. Toy fit/dev banks usually contain 128/64 roots; dense models use 32/64 and Basil 24/64. A generated prompt collision in one initial dense run is retained and superseded by a deduplicated rerun. The primary sample unit is a fresh graph or prompt conditional on a frozen checkpoint. Roots reused across model arms, horizons or sites remain paired, and checkpoints are a separate axis. All final runs used an RTX 3050 4 GiB; peak reported final board use was at most 2.28 GiB.

**Statistical policy.** LT-RLENS-01 used the EvalMath mechanistic-power preflight and FSI-01 bridge [4], a prespecified scientific effect floor 0.05 on D, planning target 0.15, development sham tolerance estimates and comparison-family accounting. All populations were unsealed. No confirmatory holdout was evaluated. The master ledger has 59 directories: 45 NO_POSITIVE_PILOT_SIGNAL, nine PILOT_EFFECT_BELOW_FLOOR, four TARGET_BELOW_EFFECT_FLOOR, and one VALIDATION_ERROR. The first 58 have strict exit 2 and FSI inconclusive. They include two five-root twin engineering smokes and 56 valid 64-root pilot runs. The inference is conditional on the checkpoint and generator, and no equivalence conclusion follows from gate failure.

### 3. Empirical results

#### 3.1. Depth, amplification and alignment

![Fixed-target alignment](../lt_rlens_01/figures/fig2a_phase_c_depth_cosine.png)

![RMS gradient amplification](../lt_rlens_01/figures/fig2b_phase_c_relp_amplification.png)

The fixed-target variable-budget checkpoint with auxiliary supervision holds the requested second hop, first-loop source site and clean accuracy fixed across four horizons. Ordinary early sensitivity decreases while alignment of the relevance and ordinary averaged maps deteriorates.

| Remaining experimental horizon T | Clean accuracy | J RMS | R RMS | Mean class-map cosine |
|---:|---:|---:|---:|---:|
| 2 | 100.0% | 0.1300 | 0.1439 | +0.9893 |
| 4 | 100.0% | 0.0268 | 0.0388 | +0.9441 |
| 8 | 100.0% | 0.0071 | 0.0277 | +0.6659 |
| 16 | 100.0% | 0.0061 | 0.0154 | -0.0410 |

A different fixed-depth answer-only checkpoint, evaluated at different target depths, has much stronger amplification. This second sweep changes the target and its accuracy, so it does not isolate path length on its own.

| T | Clean accuracy | J RMS | R RMS | R/J | Effective rank of averaged R map |
|---:|---:|---:|---:|---:|---:|
| 2 | 71.9% | 0.2674 | 0.2920 | 1.1 | 9.53 |
| 4 | 96.9% | 0.0873 | 0.2359 | 2.7 | 3.23 |
| 8 | 100.0% | 0.0195 | 0.7646 | 39.2 | 1.19 |
| 16 | 96.9% | 0.0198 | 27.7004 | 1401.4 | 1.56 |

Across ten toy checkpoint evaluations, J maps were more stable across adjacent loop boundaries than R maps. On the depth-8 reasoners, mean-map coherence was low (0.008–0.034 at loop 1), making prompt averaging an additional source of information loss. For qualified same-width tied/untied controls at auxiliary weight 0.1 and 16 executed blocks, the untied model has R/J 4.3 and cosine +0.573, while tied checkpoints show heterogeneous outcomes across seeds. The width/unique-parameter controls that failed clean capability are retained, so architecture-level causation cannot yet be assigned to tying alone.

#### 3.2. Dense compact language models

![Compact dense controls](../lt_rlens_01/figures/fig3_phase_d_dense_lm.png)

The six deduplicated model-task evaluations have negative primary R-minus-J effects on terminal-margin damage.

| Model | Task | Clean accuracy | Prompt prior | Bounded R-J |
|---|---|---:|---:|---:|
| SmolLM2-135M | register overwrite | 95.3% | 21.9% | -0.03206 |
| SmolLM2-135M | Boolean two-write | 59.4% | 50.0% | -0.04874 |
| SmolLM2-135M | pointer chase | 14.1% | 17.2% | -0.03801 |
| Qwen3-0.6B | register overwrite | 100.0% | 21.9% | -0.02833 |
| Qwen3-0.6B | Boolean two-write | 70.3% | 50.0% | -0.04901 |
| Qwen3-0.6B | pointer chase | 20.3% | 18.8% | -0.03581 |

Norm ratios generally range from approximately 0.9 to 2.0 in these untied dense models. The strongly amplified tied model regime is absent here, yet the modified backward directions damage the terminal margin less than ordinary averaged directions on the measured endpoint. The clean register-overwrite performance allows this observation independently of obvious task failure. Low-capability pointer-chase results mainly describe model sensitivity to an externally supplied target. We do not call this a direct replication of the large-model semantic benchmark in [2]: its candidate generation, readout estimator, target intermediate and ablation method differ. Candidate-bank sizes also differ across our tasks.

#### 3.3. Separating recurrent core and coda

![Basil scope experiment](../lt_rlens_01/figures/fig4_phase_e_basil_coda.png)

Basil-1B uses a two-block prelude, a five-block core repeated four times, and a seven-block coda. We compare modified backward rules in all downstream components, the core only, or the coda only, while preserving bitwise forward values across scopes.

| Task | Clean accuracy | Coda-only R/J map norm ratio | All-R/J ratio | Coda-only cosine vs J | All-R cosine vs J | J margin damage | Coda-only damage |
|---|---:|---:|---:|---:|---:|---:|---:|
| Register overwrite | 28.1% | 1.24 | 33.7 | +0.527 | +0.033 | 0.3198 | 0.0249 |
| Boolean two-write | 64.1% | 0.97 | 30.3 | +0.856 | +0.074 | 0.3384 | 0.3955 |
| Pointer chase | 0.0% | 1.08 | 66.4 | +0.543 | +0.002 | 0.2925 | 0.1846 |

Core-only damage is 0.0103, 0.0195 and 0.0376, respectively. Coda-only rules stabilize map norms and improve alignment compared with full relevance on these runs; their damage exceeds J on only one task and is much smaller on register overwrite. None of the three tasks reaches the toy 90% capability qualification threshold; pointer-chase accuracy is zero. The Boolean result is a candidate signal for an explicitly new contrast, using a raw margin endpoint and not yet an independently registered hybrid-over-J effect. The previously registered terminal-R-over-terminal-J contrast is negative in all three cases and is closed to further scaling.

A corresponding toy CodaChase sweep has 100% clean accuracy across four configurations and finds similar qualitative scope separation; the observed raw improvements over J are very small. These paired scope interventions motivate a test of the hybrid transport

$$g_s^{HT}=J_s^\top J_{s+1}^\top\cdots J_{T-1}^\top\widetilde J_C^\top g_z.$$

The symbol HT specifies the operator; it carries no implication of causal faithfulness or superior semantic decoding. The coda may be the natural place for relevance-style readout in this architecture while the recurrent dynamics require ordinary derivative transport.

A projected composition experiment in Basil loses 90–98% of measured transport norm when transitions are restricted to the candidate unembedding span. This is evidence of a restrictive projection for that measured transport, not a direct inventory of latent semantic dimensions. Weight-only INT8 eager-dequant on the audited layers gives 6.0% relative L2 J-gradient error and 45.83% R-gradient error versus BF16, with respective cosines 0.9982 and 0.9755. Hard INT8 activation casting without a surrogate was non-differentiable.

#### 3.4. Donor-specific transfer and token support

![BPD transfer](../lt_rlens_01/figures/fig5_phase_f_bpd_transfer.png)

Graph pairs preserve degree and are constructed to change the desired answer or intermediate, or to alter an irrelevant edge. At the late loop-7 site in two tied depth-8 models the cursor replacement alone changes no answer to the donor answer, whereas a full sequence replacement transfers 87.5% and 60.9% of outputs. Bidirectional consistency is 84.4% and 42.2%, respectively. In shallow SPC-04 (three loops), cursor replacement transfers 45.3% and 54.7% at two sites. Rank-four terminal J/R directions transfer 0–1.6% across the eight runs; wrong-donor controls can cause larger target-margin shifts than correct-donor directions.

These development observations establish an empirical support dependence under the specified intervention. Full residual replacement includes original input information retained in edge positions. It does not isolate the intermediate computation, and the full-state intervention differs from the cursor patch in dose and support. A follow-up must separate edited input positions, unedited positions, prompt reinjection and time-localized computational state. Claiming proof of distributed reasoning from the observed flip contrast would overstate the experiment.

### 4. Exact backward-operator analysis

Let $P=I-\mathbf1\mathbf1^\top/d$, $z=Ph$, $\sigma^2=\|z\|^2/d+\epsilon$, and $\Gamma=\operatorname{diag}(\gamma)$. Centered affine LayerNorm is $L(h)=\Gamma z/\sigma+\beta$. Its ordinary Jacobian and a partial restoration family are

$$J_L=\frac{\Gamma}{\sigma}\left(P-\frac{zz^\top}{d\sigma^2}\right),\qquad
R_\alpha=\frac{\Gamma}{\sigma}\left(P-\alpha\frac{zz^\top}{d\sigma^2}\right),\quad 0\le\alpha\le1.$$

Differentiate $z$ to obtain P and $\sigma^{-1}$ to obtain $-z^\top/(d\sigma^3)$. Consequently $R_0-J_L=\Gamma zz^\top/(d\sigma^3)$, a rank-at-most-one correction. Without affine scaling, the mean direction is annihilated. A centered tangent vector orthogonal to z has eigenvalue $1/\sigma$, and the radial vector z has eigenvalue

$$\frac{1-\alpha+\alpha\epsilon/\sigma^2}{\sigma}.$$

With nonuniform affine gain these eigenvectors generally change. For ordinary RMSNorm the same derivation applies with P replaced by I. A GELU restoration parameter $\eta$ can independently interpolate the derivative between its frozen activation factor and the full derivative. A backward proxy can implement both rules without altering forward values. This provides a factorial mechanism test.

**Proposition (exact fixed-point witness).** Take $d=3$, $z=(1,-1,0)^\top$, $\epsilon=1/3$, $Q=zz^\top/2$, $W=2Q+(P-Q)/2$ and $b=-z$. Let $F(h)=W L(h)+b$ with unit gain and zero affine bias in L. Then $F(z)=z$. Its ordinary derivative at z has eigenvalues $0,1/2,2/3$. Its partial surrogate has eigenvalues $0,1/2,2(1-2\alpha/3)$. In particular the ordinary derivative contracts in Euclidean norm while the detached-scale surrogate expands by two on the radial line. After k transitions the radial magnitudes are $(2/3)^k$ and $2^k$; their ratio is $3^k$. Strict contraction of this surrogate holds exactly when $\alpha>3/4$.

*Proof.* At z, $\|z\|^2=2$ gives $\sigma=1$, and $Wz=2z$. Thus the forward fixed point follows. The orthogonal subspaces spanned by the mean, z, and the remaining centered tangent direction are eigenspaces of P and Q. Multiplying $W$ by $P-(2\alpha/3)Q$ yields the stated eigenvalues. The trajectory remains at z, so products are powers of the same diagonalizable symmetric operator. The contraction threshold follows from $2(1-2\alpha/3)<1$. □

This construction establishes that the proposed failure mode is possible with a single tied transition even without a GELU modification. It does not identify the source of instability in any trained checkpoint. A float64 CPU test reproduces the complete three-dimensional singular spectra at four transitions and verifies direct versus composed VJP agreement; the analytic result is exact and the test is numerical qualification.

For state-dependent trajectories define $M_{s,T}=J_{T-1}\cdots J_s$ and $\widetilde M_{s,T}$ analogously. The product identity

$$\widetilde M_{s,T}-M_{s,T}
=\sum_{i=s}^{T-1}\widetilde J_{T-1}\cdots\widetilde J_{i+1}
(\widetilde J_i-J_i)J_{i-1}\cdots J_s$$

follows by telescoping replacements. It bounds deviation by the product of upstream and downstream norms and each local perturbation norm. Individual local spectral radii are insufficient for general noncommuting products. For example, the two nilpotent matrices with sole nonzero entries $A_{12}=2$ and $B_{21}=2$ each have spectral radius zero, while $BA$ has eigenvalue four. A repeated weight tensor also does not imply repeated identical local Jacobians.

Finite-time singular exponents are $\log\sigma_j(M_{s,T})/(T-s)$ where defined. A small orthonormal output sketch $Q_o$ allows the singular values of $Q_o^\top M$ to be measured via VJPs without materializing M. They are lower bounds on corresponding full singular values; a small sketch cannot certify contraction of M. The measured class-map RMS ratios in Section 3 are not finite-time Lyapunov spectra. A direct matrix-free product study is needed to distinguish radial amplification, nonnormal growth, state variation and averaging cancellation.

### 5. Discussion

This study suggests a difference between compact dense and compact recurrent interpretability regimes. The dense models tested display comparatively bounded modified gradients and negative terminal-margin sensitivity effects; the tied models additionally exhibit strong transport changes across some trajectories. A single scale curve indexed by parameter count cannot explain these two observations by itself. This is a hypothesis about architecture and measurement; no matched large-scale sweep has been completed.

Useful instruments may depend on the question. Local VJPs supply a mathematically defined sensitivity reference. Intermediate supervision makes the native head a practical direct readout at the supervised sites. Coda-scoped relevance is worth testing against both ordinary transport and full relevance. Distributed donor patches can identify which token supports warrant further analysis. Any claim that these instruments recover a semantic workspace requires exact intermediate labels, context and prompt-only controls, donor-specific effects and fresh populations.

### 6. Limitations and next experiment

The empirical record is exploratory. Root reuse, model-selection exposure, capability variation, architecture and precision differences constrain generalization; small roots do not establish equivalence. Full R-over-J contrasts failed the effect-floor gate. Phase E uses a diffusion-model adapter, small candidate banks and low clean accuracy. The scope comparison is a mechanism diagnostic. The norm and alignment measures do not establish the precise local operator responsible for expansion. Neither a single-token intervention nor a full-state transplant establishes a uniquely identified reasoning representation. Quantization audits cover one scheme and selected layers.

The follow-up [LT-RLENS-02](README.md) isolates normalization and GELU rules, tests partial radial restoration on a frozen fixed-target checkpoint, and measures restricted finite-time products. A separate workspace atlas uses changed-edge controls and prompt-reinjection factorials to distinguish input copying from causal transfer of a computed state. A coda-only lens will receive its own development preflight before any new confirmation bank is considered. The fixed-point witness is kept separate from trained-model inference. No model training objective is proposed for deployment until the instrument qualifies.

### 7. Reproducibility and references

[LT-RLENS-01 report](../lt_rlens_01/REPORT.md), [SHA-256 manifest](../lt_rlens_01/reproducibility_manifest.json), [master EvalMath ledger](../lt_rlens_01/evalmath_master_summary.json), and [figures](../lt_rlens_01/figures/) give the full empirical details. The first campaign reports 10/10 tests and remote commit verification; the present authorship pass inspected the report and master ledger, but did not rerun the RTX 3050 campaign or independently hash every archived artifact. No model weights or Basil text traces are included. The additional [transport implementation](../../research_gym/scripts/rlens02_transport.py) and [CPU tests](../../tests/test_rlens02_transport.py) qualify the mathematical witness and backward rules independently of the trained models.

1. *Verbalizable Representations Form a Global Workspace in Language Models*. Anthropic, 2026. [Reference Jacobian lens implementation](https://github.com/anthropics/jacobian-lens).
2. Camila Blank, Agam Bhatia and Neel Nanda. *R-lens: Making J-lens More Faithful on Early Layers*. 5 August 2026. [Research post](https://www.lesswrong.com/posts/nv8oedrnLXKRzNEL9/r-lens-making-j-lens-more-faithful-on-early-layers).
3. Ameen Ali et al. *XAI for Transformers: Better Explanations through Conservative Propagation*. ICML, PMLR 162:435–451, 2022. [Proceedings](https://proceedings.mlr.press/v162/ali22a.html).
4. MoralityLabAI. *FSI-01: Small-sample inference for looped-transformer evaluation*. [EvalMath](https://github.com/MoralityLabAI/EvalMath/blob/main/paper/finite_sample_inference.md); [mechanistic-resolution protocol](https://github.com/MoralityLabAI/EvalMath/tree/main/skills/evalmath-mechinterp-power).
