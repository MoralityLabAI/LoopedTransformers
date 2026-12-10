# BC02 proposal: teach the core to support a smaller coda

**Status: prospective design. No adapter training has run.**

Start at six retained coda blocks, then attempt five and three. The elementary
BC01 snapshot gives 64/64 with six blocks, while its four-step rollout gives
31/32 compared with 32/32 for the full decoder. On the harder snapshot,
six blocks score 21/64 and seven score 28/64. The last block repairs eleven
answers and corrupts four. These observations make six blocks a useful first
training target and require a separate test of feedback across diffusion
steps. Sources: [audit](AUDIT.md),
[elementary rollout](results/rollout_elementary/summary.json),
[rollout scope](results/rollout_elementary/manifest.json).

## Model contract and parameter budget

Write the retained decoder as

\[
D_k=H\circ N_\sigma\circ d_k\circ\cdots\circ d_1,
\qquad
h^S_{k,t}=d_{1:k}\!\left(C_{\theta+\Delta\theta}^{\,4}(P(u_t))\right).
\]

Here `H` is the original 65,536-token output head and `N_sigma` is the original
time-conditioned final normalization. The input packet `u_t` contains the
prompt, noisy block `x_t`, diffusion time, previous latent feedback, and
recorded random state. Preserve the original prelude, embeddings, retained
coda blocks, output head, and normalization in the first phase. Train rank-16
LoRA matrices in the five shared core blocks' fused QKV, attention output,
MLP up, and MLP down projections. Core base weights, biases and loop-write
parameters remain frozen.

The checkpoint tensor header verifies these parameter counts. A transformer
block has **51,931,136** parameters; final normalization has **530,432** and
the head has **134,217,728**. The full model has **1,000,251,648** parameters.
Its safetensors file also contains 32 rotary-frequency buffer entries, which
are excluded from the parameter count.

| Retained blocks k | Decoder including norm/head | Whole retained model | With unmerged core LoRA | Block calls per forward, r=4 |
| ---: | ---: | ---: | ---: | ---: |
| 7 | 498,266,112 | 1,000,251,648 | 1,002,873,088 | 29 |
| 6 | 446,334,976 | 948,320,512 | 950,941,952 | 28 |
| 5 | 394,403,840 | 896,389,376 | 899,010,816 | 27 |
| 3 | 290,541,568 | 792,527,104 | 795,148,544 | 25 |
| 2 | 238,610,432 | 740,595,968 | 743,217,408 | 24 |
| 1 | 186,679,296 | 688,664,832 | 691,286,272 | 23 |
| 0 | 134,748,160 | 636,733,696 | 639,355,136 | 22 |

For each core block, rank 16 adds
`16 * [(6144+2048)+(2048+2048)+(8192+2048)+(2048+8192)]`
= **524,288** parameters. Across five blocks that is **2,621,440**;
repeated execution shares these parameters. A merged adapter restores the
retained model's storage shape, while its 2,621,440 trained degrees of freedom
must still be reported. Optional normalization or feedback adapters require
their own parameter accounting.

The schedules `(r=4,k=7)` and `(r=5,k=2)` each execute 29 transformer blocks.
Five recurrent passes exceed the checkpoint's documented training range of
one through four. Keep that schedule as a separately trained exploration.
Equal block counts provide an accounting comparison; measured runtime also
depends on caching and attention. The current BC01 instrumentation executes
all coda blocks, so deployment timing requires an implementation that removes
the unused blocks and cache slots.

## Match present output and future feedback

The coda emits two signals. Current logits are `H(N_sigma(h_k))`; the next
denoising call adds `LoopholeNorm(h_k)` to its input embeddings. The learned
LoopholeNorm originally receives the full-coda state `h_7`. Shortening the
coda therefore changes a recurrent interface even when the current argmax
survives. BC01's one rollout loss with six blocks motivates measuring this
interface; its cause has not yet been isolated.

Use the original full model as a frozen teacher. At every recorded training
packet, give teacher and student the same prompt tokens, `x_t`, sigma, raw
previous latent, and core RNG seed. Each model constructs its own prompt KV
states; rebuild the student's states under the current adapter. Feed the
student its own previous latent and sampled tokens when collecting student
trajectories. Query the teacher on that same packet, with gradients stopped.
Mix these packets with gold-free teacher-generated trajectories. Oracle
answers enter the loss and verifier only.

A starting loss is

\[
\mathcal L=
\mathcal L_{\mathrm{gold}}
+\lambda_{\mathrm{KD}}m_tT^2
\mathrm{KL}\!\left(p^T_t(T)\,\Vert\,p^S_t(T)\right)
+\lambda_{\mathrm{fb}}m_t
\frac{\|L(h^S_{k,t})-\operatorname{stopgrad}L(h^T_{7,t})\|_F^2}{Bd},
\]

where `L=LoopholeNorm`, `B=32` positions and `d=2048`. Compute the feedback
loss across the whole generated block with FP32 loss accumulation. Use the
full vocabulary for logit matching. Gold cross-entropy covers every verified
target token, with complete reference responses added as the task pool grows.
`T` is the distillation temperature; freeze it and both loss weights using
training/development data before evaluation. Retain measurements of both
losses at every diffusion time.

Set the teacher-trust mask `m_t` using known training labels and a confidence
threshold selected on development data. A teacher prediction must be correct
before it supplies a distillation target. On teacher-wrong cases, keep gold
supervision and disable that teacher's KL and feedback targets. Preserve those
cases and their rejected targets in the receipts. The four known stress
overwrites remain exposed regression witnesses; the general correctness rule
applies throughout training without a case-specific exception list.

## Bounded training sequence and causal controls

Implement a separate autograd path: BC01's `trace()` uses inference mode and
detaches its captured states. Verify zero-initialized LoRA forward parity and
confirm that gradients reach only the declared adapter tensors before taking
an optimizer step.

An initial feasibility recipe can use microbatch one, gradient accumulation
eight, FP32 AdamW adapter states, learning rate `1e-4`, and a cap of 128
optimizer updates at k=6. Record the effective sequence length and measured
memory before extending that budget. These are proposed settings; runtime and
memory for training remain unmeasured. Save every checkpoint and failed run.

Compare frozen truncation, core LoRA with logit/gold losses, and core LoRA
with the added feedback loss. Include a full-coda core-LoRA control to measure
task learning that also benefits the original decoder. Use matched training
examples and update budgets, and report all arms. A decoder-only adaptation
control with the same trainable-parameter budget tests whether improving `C`
provides a distinct advantage. Preserve the full vocabulary head in every arm.

If k=6 meets the development retention criterion, warm-start k=5 and then k=3
from the preceding adapter while retaining the original full teacher. Keep
the frozen baseline at each depth. Record this adaptive curriculum and test
the selected endpoint against a cold-start adapter using the same total update
budget. At k=2,1,0 the table supplies future budget points; performance has
yet to be measured after training.

If feedback error persists, add a separate ablation that learns the final
normalization or a small adapter before LoopholeNorm. Report its contribution
and parameter cost separately. Diagnostic teacher-feedback rollouts can test
feedback sufficiency, while deployment evaluation uses the student's own
tokens, latent feedback and KV states at every step.

## Fresh evaluation and acceptance

Keep BC01 as exposed development. Before training, assign connected prompt
components to splits and exclude every calibration prompt. Canonicalize
equivalent arithmetic sources and reversed pairs before assignment. Include
new task families and templates, longer answers, carry operations and copying
controls so that an adapter cannot succeed solely through a ten-digit output
heuristic. The old fixed head and complete-vocabulary scoring make that
restriction explicit.

Generate a fresh evaluation pool after selecting the architecture and freeze
its hashes before opening outcomes. Exact string uniqueness is one audit;
source-family overlap and shared generation rules need their own grouping.
Additional noise samples remain repeated measurements of their task source.
Use separate fit seeds to assess training variation and retain the checkpoint
count in every generalization claim.

Score teacher-free rollouts under the official posterior sampler across
registered denoising schedules. Measure complete-answer correctness alongside
the original first-token diagnostic, and compare both assisted and unassisted
answer formatting. A proposed accuracy-retention margin is two percentage
points; independent-root planning and an interval contained within that margin
are required before making a retention claim. BC01's small exposed suites
cannot establish it. Re-run the causal patches at matched physical doses and
retain teacher-error cases, partial runs and every selected architecture.

The resulting target is a conditional frontier over distinct parameters,
rollout block calls, measured peak memory and verified answer quality:

\[
\min_{k,r,\Delta\theta}\;P(D_k)+P(\Delta\theta)
\quad\text{subject to}\quad
Q_{\mathrm{student}}\ge Q_{\mathrm{full}}-\varepsilon
\quad\text{on a frozen task distribution and rollout policy}.
\]

Its answer depends on the permitted core updates and evaluation distribution.
BC01 supplies instruments and finite failure witnesses. An achieved decoder
bound or compactification frontier awaits training and fresh evaluation.
