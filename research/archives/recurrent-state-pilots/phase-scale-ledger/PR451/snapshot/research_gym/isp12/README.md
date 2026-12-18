# ISP-12B: phase-scale accounting in a trained shared recurrence

Companion to [ISP-11's periodic balancing](https://github.com/patrickdugan/MathCan/pull/318)
and [ISP-12's sharpened convolution bound](https://github.com/patrickdugan/MathCan/pull/319).
This is a development-only synthetic RNN pilot using ISP's explicit carry
weight. It is neither a pretrained-transformer experiment nor an implementation
of the full ISP operator. The model has no cross-phase mixing.

## Exact scale identity and limits

In a moving source-channel index p=0,1,2, let w=(1/2,1/2,g), with
g=1/[2 m^3(1+90m^3)] and m=39. The physical recurrence is

    x_(t+1,p) = w_((p+t) mod 3) f_theta(x_(t,p)).
    f_theta(x) = x + 0.1 ReLU(x W1) W2.

The same W1 (4x8) and W2 (8x4) are used for every step and phase.
For positive scalar a, f_theta(a x)=a f_theta(x). Thus x_(t,p)=s_(t,p) z_(t,p)
with s the exact product of physical gains and z_(t+1,p)=f_theta(z_(t,p)).
The terminal decoder can consume the normalized units directly, provided
those units are the task contract; a physical-unit consumer must restore s.

All three arms start from the same physical input. Raw uses the stated
edge weights; global divides each by the geometric-mean weight lambda,
then applies one common endpoint factor to keep the strongest channel at
unit cumulative gain. Ledger factors every gain out of the latent and
retains the exact rational physical gain separately. It therefore has
the same normalized dynamics as an unweighted recurrence in this special
homogeneous separable setting. No extra representational capacity is
established by that equality. The decoder objectives have different
physical units, and a fixed physical norm budget cannot be bypassed.

When depth is divisible by three every phase has exactly the same
cumulative gain. The global and ledger arms then agree in exact
arithmetic. At partial cycles this equality fails. A scalar nonhomogeneous
counterexample in the tests explains why the identity does not extend
automatically to biases, LayerNorm, or general attention/cross-channel
mixing. Real nonlinear looped networks need an appropriate conjugated
transition and error/dose audit.

## Fixed CPU development pilot

The task is a binary nonlinear homogeneous label per moving channel,
sign(x0 + .9 |x1| - .8 |x2| + .2 x3). Every arm trains both shared
recurrent matrices and a common linear head with scalar bias (69 learned
parameters), using BCE, an explicit tied-weight gradient and Adam.
Training has eight roots with 48 samples each. Evaluation uses eight
different public generator seeds with 64 samples each (1536 labels).
Three initialization seeds reuse both sets of roots. All arms match
initial weights, batch sequence, depth and 200 update steps. All
18 fits are reported. No checkpoint download or model endpoint is used.
The primary contrast is ledger versus global at depth eight; the
other depth/arm comparisons are controls. These are development
settings, not a sealed statistical confirmation.

The frozen ledger model is also evaluated by replaying the physical
recurrence in FP64, restoring each exact terminal gain, and comparing
to its normalized output. A separate FP32 terminal-oracle control
uses the same gain information after physical propagation, which
cannot reconstruct a coordinate rounded to zero. The stress setting
m=1e6 uses the same trained weights. Reports distinguish task accuracy,
physical gains, restored-state error and underflow. At m=39 and depth
eight the exact phase gain ratio is about 2^-38.2.

The local pilot yielded mean accuracies at depth eight of 48.83% raw,
64.84% global, 97.87% ledger. At depth nine these were 48.83%,
97.96%, and 97.96%. The extreme-gain FP32 terminal replay lost all
physical coordinates, while FP64 scale-restored replay remained
consistent to roundoff. These results describe the constructed task
and its known scalar transport structure. They establish no advantage
on natural language, pretrained recurrent reasoning, or physical-unit
intervention efficacy.

The repository-required EvalMath mechanistic-power skill (blob
c1c60a502e0e512b77387056da4e1036c68b09dc) and FSI-01 gate (blob
1e5d5c6ce961ed2cc54f6f65818db6e5e1715501) were consulted. Eight public
evaluation roots cannot provide a calibrated 95/95 sham envelope,
and three seeds are repeated measures. No held-out ARG-03-N data is
opened, no causal claim or confirmation label is made, and the
receipt records the evidence-contract fields.

## Replay

    python -m pip install numpy==2.3.5 pytest
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m pytest tests/test_isp12_phase.py -q
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 25s python -m research_gym.isp12.phase_pilot --output /tmp/isp12-phase

The Linux runner sets 1 GiB address space and 20 CPU seconds.
Raw paired labels/logits, training losses, weights-only NPZ archives,
exact path products, source hash and artifact hashes are written
outside git. The independent tests cover finite-difference gradients,
complete-cycle equality, partial-cycle unequal gains, frozen replay,
nonhomogeneous failure and training updates. The generated weights are
tiny synthetic experimental outputs, not deployment artifacts.
