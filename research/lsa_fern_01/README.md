# LSA-FERN-01: fixed-evidence recurrence and clock observability

2026-12-15. Source audit, mathematical addendum and standalone reference checks. No pretrained checkpoint replay or training. Extends [LSA v0](../../reports/looped_transformer_algebra_v0.md), [typed calculus](../../docs/lsa_typed_architecture_calculus_v0.md) and [pretraining scope](../lsa_pretrain_scope_02/README.md) without changing canonical identities or prior sealed studies.

Upstream: [FERN, Jiajun Xu, pinned source](https://github.com/kongtou20070406/FERN-Looped-LM/tree/500a88e32f925c85bd1a7ac385f649c2764d6d6e). LoopedTransformers base: 549670cccd4a62b04dec8a8aece36d35ce0094a2. MIT upstream. This is a mathematical registry extension, not a native adapter.

## 1. The seven-coordinate object

Keep \(\mathcal A=(S,\Phi,w,\rho,g,\sigma,\pi)\). Let \(P_p=P_1\cdots P_p,\ C_c=C_1\cdots C_c,\ D_d=D_1\cdots D_d\) denote ordered stacks (subscripts on the stack names are lengths; use the individual block names in serialized words). Use \(R\) for recurrent depth to avoid confusing context length \(L\) with LSA's expanded word length.

The projected physical-stack word is
\[
w_R=P_p C_c^R D_d.
\]
The typed expanded word is
\[
\widetilde w_R=P_p C_c^{[E]}(A C_c^{[E,B]})^{R-1}D_d H.
\]
Here \(A\) is the shared anchor projection, \(H\) is the readout, and bracket superscripts specify a mode of the SAME physical core, rather than fresh parameter objects. The first pass starts from the prelude and builds evidence at each layer's actual input; subsequent passes reset the core entry and read both banks. Count \(A\) visits, embedding/conv, norms and the head separately from the core-layer count. At 125M the projection is \(P_2 C_6^R D_2\); at R=4 it gives 28 stack-layer visits, R=32768 gives 196608 core-layer visits and 196612 stack-layer visits (arithmetic, not a benchmark). The reported 50M arm has one prelude, four core and two coda blocks, hence \(P_1 C_4^R D_2\).

| Coordinate | FERN specialization |
|---|---|
| \(S\) | fixed prelude evidence \(x_0\), recurrent workspace \(h\), per-core-layer evidence \(E_j=(K^E_j,V^E_j)\), live bank \(B_{t,j}\), original token positions, active/valid mask, and readout; decoding also needs convolution and prelude/coda caches |
| \(\Phi\) | embedding/conv, prelude stack, six distinct core blocks (125M), shared \(W_h\), coda, LM head with actual aliasing counted once; distinguish optional router/adapter parameter objects |
| \(w\) | first-pass initialization and repeated anchor/core calls, with explicit coda/readout; state-dependent routing selects a dispatch subprogram |
| \(\rho\) | anchored entry below; within-block residual additions remain in their actual order |
| \(g\) | full BPTT for the released 125M bare preset (tbptt_steps=0); stop gradient on the evidence RMS multiplier only; record checkpointing and detach edges independently; truncated variants require own gradient contract |
| \(\sigma\) | sampled terminal-depth language-model loss; trainer also adds 0.05 times the positive part of terminal NLL minus detached first-pass NLL for R>1; distinguish 50M mixed-task objectives |
| \(\pi\) | hold evidence across passes, overwrite logical live bank at current pass, retain positions/masks; reset per new sequence; incremental generation has a different physical carry policy (section 4) |

The 125M training depth pool is 65% R=1, 20% R=2 and 15% R=4. Frozen evidence is a forward value, not automatically a detached gradient edge. Do not serialize FERN as identical full-state maps from the first pass onward.

Sources: [first pass and loop](https://github.com/kongtou20070406/FERN-Looped-LM/blob/500a88e32f925c85bd1a7ac385f649c2764d6d6e/src/fern_v4.py#L635-L730), [anchor and bank execution](https://github.com/kongtou20070406/FERN-Looped-LM/blob/500a88e32f925c85bd1a7ac385f649c2764d6d6e/src/fern_v5_dualbank.py#L668-L779), [trainer](https://github.com/kongtou20070406/FERN-Looped-LM/blob/500a88e32f925c85bd1a7ac385f649c2764d6d6e/scripts/02_train_fern.py#L93-L150). Inspect actual tensor identity and objective paths when building a native adapter.

## 2. Anchor geometry

Let \(P(x)=(x_0,\ldots)\), and \((h_1,E)=C^{[E]}(x_0)\). For fixed evidence and masks, the later dense passes are an autonomous map:
\[
a(h;x_0)=x_0+r_\epsilon(x_0)W_h N_\epsilon(h),\quad
r_\epsilon(v)=\sqrt{\|v\|_2^2/m+\epsilon},\quad N_\epsilon(v)=v/r_\epsilon(v),
\]
\[
h_{t+1}=F_\theta(h_t;x_0,E)=C_\theta^{[E,B(h_t)]}(a(h_t;x_0);E),\qquad y_R=H(D(h_R)).
\]
Here \(m\) is hidden width; normalization is tokenwise. The notation for \(B\) includes its layer-by-layer generation. Epsilon is 1e-6 in the bare recurrence's FP32 intermediate, cast back to the working dtype. The RMS factor is detached in autograd. For ideal real arithmetic and \(\epsilon=0\), \(N_0(\alpha h)=N_0(h)\) for nonzero \(h\), \(\alpha>0\). With epsilon positive, the actual operation is
\[
N_\epsilon(\alpha h)=h/\sqrt{\|h\|^2/m+\epsilon/\alpha^2}.
\]
It is only approximately zero-homogeneous away from the epsilon floor. In particular, for \(h=(10^{-6},10^{-6})\), epsilon=1e-6, scaling by two changes the normalized state by almost a factor of two. The implementation's invariance test checks ordinary random states, not this regime.

For one token at nonzero \(h\), with \(r=r_\epsilon(h)\),
\[
DN_\epsilon(h)=r^{-1}I-(mr^3)^{-1}hh^\top,\quad
\lambda_{\rm radial}=\epsilon/r^3,\quad \lambda_{\rm tangent}=1/r.
\]
Thus \(\|D_h a\|_2\le r_\epsilon(x_0)\|W_h\|_2/r_\epsilon(h)\). For fixed \(x_0,E\) and smooth core map, the chain rule adds its Jacobian; across tokens use the maximum of the per-token anchor bounds and the operator norm of the full causal core. A bound below one on the anchor alone cannot certify contraction of the whole map. A global contraction on an invariant complete domain, with all carried state included, is sufficient for Banach convergence; a sampled spectral norm is only local evidence.

The ideal projective state \([h]\in(\mathbb R^m\setminus\{0\})/\mathbb R_{>0}\) captures what a pure normalized anchor reads. Do not quotient out magnitude in the finite-epsilon model or in a coda observer that reads unnormalized states. The upstream Cayley options parameterize \(W_h\) as an orthogonal map with scalar or column-wise bounded gains. This controls the anchor factor, not the entire recurrence. Distinguish stop-gradient Jacobians used for optimization from forward intervention derivatives when varying evidence.

## 3. Measure-balanced banks

For query position \(i\), let \(J_i=\{j:j\le i,\ i-j<W,\ j\text{ active and valid}\}\) for positive W. For W<=0 drop the window bound. The evidence bank keeps all valid causal positions. The live bank exposes \(J_i\). With normal score \(s^b_{ij}\) (including positional bias), define positive mass \(m^E_{ij}=1/2\) on \(J_i\), 1 elsewhere; \(m^B_{ij}=1/2\) on \(J_i\). Then
\[
\mathrm{Attn}_i=\frac{\sum_{b,j} m^b_{ij}e^{s^b_{ij}}v^b_j}{\sum_{b,j}m^b_{ij}e^{s^b_{ij}}}.
\]
Equivalently add \(-\ln2\) to both members of an overlap. At identical key scores and values, the two halves sum to the original numerator and denominator. Equal half-weights are unique among symmetric fixed weights giving this equivalence. Asymmetric positive weights summing to one also conserve the measure. When values or keys diverge the outputs can differ; the identity concerns duplication, not general equivalence of the dynamic recurrence. An inactive token remains represented by its first-pass evidence, with unit prior weight; it does not retain an arbitrary last-live state in this bank. Validate masks with mixed lengths, padding, and original positions.

## 4. Resource ledger: a critical execution distinction

Follow the separate ledger \(\mathcal R=(B_\theta,B_s,B_e,F_{\rm train},F_{\rm infer},L,E)\). Record unique weights, persistent state, ephemeral allocations, arithmetic, latency and measured allocator peaks separately, with definitions/units. Let \(b=2n_{kv}d_h b_{\rm dtype}\) bytes per token per layer (keys and values). For uniform layer widths, the upstream analytical estimator for the dual-bank layout is
\[
B_{\rm abstract}=b[(p+c+d)L+c\min(L,W)\mathbf1_{R>1}]
\]
for W>0, per sequence. At 125M, b=1024, p=2,c=6,d=2, L=2048,W=256: 20 MiB at R=1, 21.5 MiB at R>=2. Dense prefill creates full-length live K/V and concatenates them with evidence; masks limit participation, not the physical tensors. Full-sequence recurrent execution can discard earlier live tensors at inference, but training activations and optional multi-depth output captures have their own costs.

**Source-level discrepancy:** the shipped incremental decoder keeps a DIFFERENT sliding bank for every extra recurrent pass. In scripts/kv_decode.py, b2_k_all / b2_v_all append each pass's W-length cache; st["b2_k"][s][idx] and st["b2_v"][s][idx] are read and overwritten separately on every generated token. The source also retains per-depth coda caches for adaptive decoding. For fixed R>1, batch one, uniform widths, filled W, and capacity L, the corresponding K/V-only allocation is approximately
\[
B_{\rm decode}=b[(p+c+d)L+c(R-1)W].
\]
With adaptive all-depth coda caching add \(bd(R-1)L\) for the extra codas. Actual buffers use max_tot and padded batch dimensions; masks, positions, convolution state, temporary tensors and allocator overhead are excluded. For L=2048, W=256, fixed R=64, this is 114.5 MiB; at R=1024, 1554.5 MiB; at R=32768, 49170.5 MiB (~48.02 GiB). These are calculated K/V payloads conditional on that allocation, not measured VRAM or a claim about all possible exact decoders. Do not run an extreme decode on a 4/16 GiB card. A depth-independent exact autoregressive algorithm would need proof or parity tests for recomputation, equivalence or another carry policy and must charge its compute.

[Decoder prefill and per-depth arrays](https://github.com/kongtou20070406/FERN-Looped-LM/blob/500a88e32f925c85bd1a7ac385f649c2764d6d6e/scripts/kv_decode.py#L425-L548), [per-depth decode writes](https://github.com/kongtou20070406/FERN-Looped-LM/blob/500a88e32f925c85bd1a7ac385f649c2764d6d6e/scripts/kv_decode.py#L608-L650), [analytical estimator](https://github.com/kongtou20070406/FERN-Looped-LM/blob/500a88e32f925c85bd1a7ac385f649c2764d6d6e/src/fern_v5_dualbank.py#L927-L945).

## 5. Clock observability and causal addresses

Use existing typed intervention addresses, refining them to
\[
\alpha=(b,t,i,\nu,j,S')
\]
with physical block b, recurrent visit t, token/query i, hook boundary \(\nu\), layer j if needed, and named register subset \(S'\). Distinguish the anchor input, anchor output, E-bank write, E-bank read, live-bank pre/post projection, core output and coda input. Match token positions and keep receiving evidence fixed for workspace-only swaps. State transport requires an explicit donor context and changes only declared registers; if E is swapped, keep a separate evidence intervention and account for all downstream recomputation.

For a fixed conditioning context \(e=(x_0,E,\text{masks})\), let \(q_j\) be a specified output observer and \(P_{t\to t+k}=D_h F_e^k(h_t)\). Use the finite local observability stack
\[
\mathcal O_{t,H}=[Dq_t;\ Dq_{t+1}P_{t\to t+1};\ldots;Dq_{t+H}P_{t\to t+H}],
\quad G_{t,H}=\mathcal O_{t,H}^{\top}\mathcal O_{t,H}.
\]
Specify which readouts, norm, tolerances and continuation set determine observational equivalence; this Jacobian is not global intervention equivalence. A natural test is whether a donor-semantic direction in the current readout kernel later affects verified task success. Measure clock decoding conditional on task semantic state and input family; a probe can mistake semantic progress for a clock. Conversely an autonomous, bounded, normalized map can encode a clock in direction (e.g. a four-state planar rotation). A chance-level finite probe cannot prove absence of all clocks. Separate explicit time-index injection, radial drift, multiplicity artifacts and directional phase. The first pass and controller budget remain distinguishable stages.

## 6. Source evidence and unresolved boundaries

- [50M JSON](https://github.com/kongtou20070406/FERN-Looped-LM/blob/500a88e32f925c85bd1a7ac385f649c2764d6d6e/results/50m_state_tracking/s42_scale3x_dense_and_bare.json): one logged training arm/seed comparison; S4 at length16 3.91% (R=4) to 55.47% (R=16), dense 1.56%; D4 length16 42.97% to 71.09%, dense 24.22%. Logged C0.1 under c01_d4_L12 is 97.66% clean, 55.47% swapped, 47/106 newly solved cases broken. The L12 runner calls eval_c01_d4_l12 with R=8 (R=4 in smoke), generator seed 85012 and a whole-batch workspace roll after the fourth completed pass for live-bank mode. The optional L16/R16 checkpoint-save extension is a separate test. See [L12 implementation](https://github.com/kongtou20070406/FERN-Looped-LM/blob/500a88e32f925c85bd1a7ac385f649c2764d6d6e/experiments/train_50m_dualbank_arena.py#L286-L325) and [call site](https://github.com/kongtou20070406/FERN-Looped-LM/blob/500a88e32f925c85bd1a7ac385f649c2764d6d6e/experiments/train_50m_manifold_isoflop.py#L1303-L1320). A mismatch donor can corrupt content or induce off-manifold dynamics; no semantic mediation claim from this alone. Iso-FLOP logs have different training token counts (164438016 dense vs 129458176 FERN) and optimizer step counts.
- [125M stress JSON](https://github.com/kongtou20070406/FERN-Looped-LM/blob/500a88e32f925c85bd1a7ac385f649c2764d6d6e/results/125m_fern_bare/stress_2n.json): R=4 NLL 3.79560, R=1024 3.79560 on eight blocks; released log ends at 1024, README claims 32768 separately. At L=32768, R=16, peak allocation 24.014 GiB vs analytical 321.5 MiB. Script accepts --depths/--lengths/--out-json, not the README's --max-depth/--max-len/--out. Depth NLL stability by itself permits early saturation; depth or length generalization and general language-model capability are separate outcomes.
- [125M trainer optimizer](https://github.com/kongtou20070406/FERN-Looped-LM/blob/500a88e32f925c85bd1a7ac385f649c2764d6d6e/scripts/02_train_fern.py#L135-L150) instantiates SemanticMuonV4 with wh_in_muon=False and explicitly routes W_h to mild AdamW. The alternative src/muon_opt.py exists; do not substitute it for the actual baseline. Compare DG prime and ATG damped polar on matched trunk parameter groups before experimenting on the anchor separately.
- Learned priced routing in FERNv5 forward (one active set selected after pass one) and the zero-parameter entropy/KL-based decode selector are distinct policies. Causal sparsity, exact decode parity, cost reduction and correct halting each need their own gate.

See [gauntlet handoff](GAUNTLET.md). Exact identities, counterexamples and byte calculations are covered by the standalone [check.js](check.js), with a reference receipt. No upstream tests, Lean, trained-model evaluation or GPU allocation occurred in this addendum.
