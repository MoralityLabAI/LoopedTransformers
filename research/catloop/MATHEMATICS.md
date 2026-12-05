# CATLOOP mathematical contract

The implementation studies finite, typed computations and their reverse maps.
Its executable claims are shape correctness, derivative agreement, replay
agreement, and resource counts under a stated storage model. The Lean file
certifies exact algebra that supports a subset of these claims.

## 1. Reverse maps and shared parameters

For a differentiable map `f : X -> Y` between finite-dimensional real spaces,
define

\[
R[f](x,\bar y)=J_f(x)^\top\bar y.
\]

The chain rule gives

\[
R[g\circ f](x,\bar z)
 =R[f]\bigl(x,R[g](f(x),\bar z)\bigr).
\]

The derivative of a copied value sends the cotangents of every copy back to
their sum. That rule also governs repeated uses of a parameter. The source
transform makes these operations explicit; local reverse rules provide the
derivatives of nonlinear primitives. [Sources S2, S3](SOURCES.md)

Consider a finite recurrent computation with a shared parameter:

\[
h_{t+1}=F_\theta(h_t,x),\quad t=0,\ldots,T-1,
\qquad \mathcal L=\ell(h_T).
\]

For a fixed input, fixed random choices, and an initial state independent of
`theta`, write

\[
A_t=\partial_h F_\theta(h_t,x),\qquad
B_t=\partial_\theta F_\theta(h_t,x).
\]

The tangent program satisfies

\[
\delta h_{t+1}=A_t\delta h_t+B_t\delta\theta.
\]

Let `lambda_T = grad ell(h_T)`. Reverse execution obeys

\[
\lambda_t=A_t^\top\lambda_{t+1},\qquad
g_\theta=\sum_{t=0}^{T-1}B_t^\top\lambda_{t+1}.
\]

Each visit contributes to one parameter gradient. A repeated parameter must
retain that identity through serialization, rewriting, and execution. Cloning
its storage and treating the clones as separate parameters changes the problem.

Additional dependencies require their own terms. A loss at each visit adds
`grad_h ell_t` to the adjoint recurrence; a parameter-dependent initial state
contributes its pullback. The finite-depth experiment here uses the stated
terminal-loss contract. Differentiating an equilibrium solution introduces
separate assumptions about the fixed point and the relevant inverse.

### Exact certificate

`Catloop.tangent_pullback_duality` proves the scalar algebra over `Int` for
every finite list of local coefficients `(a_t, b_t)`:

\[
\bar y\,\delta h_T
 =\delta h_0\,\lambda_0+\delta\theta\,g_\theta.
\]

`Catloop.shared_gradient_sum` proves that the parameter cotangent equals the
sum of the visit contributions. These statements concern the linear tangent
program after its coefficients have been supplied. The Python checks compare
the actual nonlinear primitive derivatives with independent references. This
division of evidence keeps the exact recurrence theorem and the numerical
calculus checks visible.

## 2. Replay and memory budgets

A checkpoint stores the complete state needed to restart a deterministic
transition. For a transition `step : S -> S`, exact replay requires

\[
\operatorname{run}(n+m,s)
 =\operatorname{run}(m,\operatorname{run}(n,s)).
\]

`Catloop.run_add` proves this identity. The state `S` must contain any mutable
optimizer state, relevant buffers, and random generator state used by the
transition. A dropout mask can instead be recorded per visit and supplied
again. Sampling another mask changes both the forward value and its derivative.

The implementation may recompute a value when every input needed for that
recomputation is available and every relevant effect can be reproduced. Shape
equality alone supplies too little information for this decision. Mutation of
the weights between the forward and reverse passes also invalidates the saved
computation unless the original parameter version is retained.

For `T` equal-cost visits and segment length `k`, a segment construction stores
on the order of `T/k + k` activation states. The first term counts saved segment
boundaries and the second accounts for the live segment during its backward
pass. Choosing `k` near `sqrt(T)` gives the familiar square-root scaling. [S6](SOURCES.md)

Every benchmark must state its accounting boundary. The tape count describes
saved activation data. Process RSS also includes the interpreter, imported
libraries, weights, gradients, allocator effects, and temporary workspace.
The schedule search claims optimality only over the enumerated schedule family
under its declared cost model. The measurements preserve both the memory
quantity and the extra forward work.

## 3. Stable attention recomputation

For scaled scores `S = Q K^T / sqrt(d)`, use the row quantities

\[
m_i=\max_j S_{ij},\qquad
l_i=\sum_j e^{S_{ij}-m_i},\qquad
P_{ij}=e^{S_{ij}-m_i}/l_i.
\]

The forward output is `O = P V`. Given `dO`, the reverse computation uses

\[
dV=P^\top dO,\qquad dP=dO\,V^\top,
\]
\[
D_i=\sum_j dP_{ij}P_{ij}=\langle dO_i,O_i\rangle,
\qquad dS_{ij}=P_{ij}(dP_{ij}-D_i),
\]
\[
dQ=dS\,K/\sqrt d,\qquad dK=dS^\top Q/\sqrt d.
\]

Reconstructing blocks of `P` from `Q`, `K`, and the saved row statistics permits
streaming these expressions. A dense reconstruction retains the same
quadratic workspace size as a dense score matrix. The small row statistics
and the actual tile size therefore appear explicitly in the benchmark's
memory model. The interpretation follows FlashAttention and the upstream
recomputation note. [S5 and pinned code](SOURCES.md)

## 4. A verified rewrite gym

An expression carries a type describing its input and output shape. A proposed
rewrite carries the target subterm, rule identifier, and evidence. The verifier
checks whether the rule applies, whether the replacement has the required
shape, and whether the resulting expression passes the rule's semantic checks.

The initial Lean-linked laws have these exact domains:

| Gym rule | Lean theorem | Scope |
|---|---|---|
| `add_zero_right` | `Catloop.matrix_add_zero_right` | Integer entries, pointwise matrix addition |
| `transpose_involution` | `Catloop.transpose_twice` | Arbitrary values indexed by two types |
| `compose_identity_right` | `Catloop.matrix_identity_right` | Finite integer matrices; explicit sum defines multiplication |
| `tied_parameter_sum` | `Catloop.shared_gradient_sum` | Scalar integer tangent coefficients with one shared perturbation |

The rule name alone supplies no certificate. The verified expression must fit
the theorem's types and operations. Integer evaluation in the gym uses exact
arithmetic. Applying the same rule to floating-point code requires its own
policy for NaNs, infinities, signed zero, overflow, and permitted rounding
error. Numerical parity is reported with its tolerance and test domain.

Proofs of lens associativity and identity establish the algebra of the
implemented forward/reverse pairing. The `Lens` structure deliberately carries
no assertion that an arbitrary reverse field is a derivative. Such an
assertion requires local derivative proofs or the independent derivative
checks described above.

An accepted trajectory preserves the original task, candidate, verifier output,
and split. Failing proposals can become repair examples when their status is
retained. A source puzzle or expression family defines the experimental unit;
several rewritten forms of one source share that unit. The repository's
mechanistic-power and FSI-01 guidance governs claims about trained-model
performance.

## 5. Evaluation-guided learning

Write the complete learning state as

\[
z_t=(\theta_t,s_t,B_t,r_t,c_t),
\]

where `s` contains optimizer state, `B` contains the training bank, `r` contains
the random state, and `c` records the remaining resource budget. An evaluation
policy selects a task family and a readout:

\[
e_t=\pi(z_t,H_t),\qquad
o_t=\operatorname{Evaluate}(\theta_t,e_t).
\]

The generator and verifier then form an update bank:

\[
D_t=\operatorname{Verify}(G(\theta_t,e_t,o_t)),\qquad
z_{t+1}=U(z_t,D_t).
\]

This is a state transition that can be composed, replayed, and audited. The
parametric-lens literature provides a language for its differentiable training
components. Choice of evaluation, data filtering, and stopping also involve
discrete decisions. [S4](SOURCES.md)

For a target task distribution `Q_goal`, the useful empirical quantity is the
change in loss or success rate after consuming the verified bank, measured on
independent source families. A study records its metric, training policy, task
budget, model version, and readout before comparing evaluation policies.
Development feedback can guide subsequent task choices. A sealed readout
provides evidence for the final claim; repeated access spends that separation.

The theory's substantive obligations concern whether the selected tasks expose
the goal-relevant errors, whether the accepted examples provide a useful
training signal, and how updates affect previously learned skills. These
obligations motivate the gym and its receipts. Composition laws establish how
the learning loop is represented. An observed improvement establishes an
empirical result at its sampled scope. General convergence would require an
additional theorem with assumptions on the goal loss and the update process.

## 6. Conditional progress bound for evaluation-guided updates

This section is a conditional design analysis. Its inequality follows directly
from the smoothness assumption below. It supplies a useful quantity to estimate
when choosing evaluations and training data.

Suppressing the bookkeeping state for a moment, the learning object has the
form

\[
(\theta_{t+1},s_{t+1})
 =U\bigl(\theta_t,s_t,
   G_\phi(\theta_t,\mathcal E_t)\bigr).
\]

The generator's output includes its verifier decisions. Expanding `U` exposes
the actual update direction `d_t` and step size `eta_t`:

\[
\theta_{t+1}=\theta_t-\eta_t d_t.
\]

This definition covers a stochastic gradient, a preconditioned gradient, or a
direction produced by an optimizer that carries momentum. The bound concerns
the direction the optimizer executes. Replacing it with a raw gradient would
require an explicit relationship between that gradient and the executed step.

### Assumptions and derivation

Let

\[
R(\theta)=\mathbb E_{z\sim Q_{\rm goal}}[\ell(\theta;z)]
\]

be a differentiable goal-risk surrogate. Assume its gradient is `L`-Lipschitz
along the entire proposed update segment and that the expectations below
exist. For any displacement `u`, the fundamental theorem of calculus gives

\[
\begin{aligned}
R(\theta+u)-R(\theta)
 &=\int_0^1\langle\nabla R(\theta+tu),u\rangle\,dt\\
 &\le\langle\nabla R(\theta),u\rangle
       +\int_0^1 Lt\|u\|^2\,dt\\
 &=\langle\nabla R(\theta),u\rangle+\frac L2\|u\|^2.
\end{aligned}
\]

Substituting `u = -eta d` yields

\[
R(\theta-\eta d)
 \le R(\theta)-\eta\langle\nabla R(\theta),d\rangle
       +\frac{L\eta^2}{2}\|d\|^2.
\]

Let `H_t` denote the complete observed history before the fresh training sample
is drawn. It includes previous evaluations, policy choices, optimizer state,
and the current parameters. Assume `eta_t` is fixed given this history. For an
evaluation/data policy `e`, define

\[
A_e=\mathbb E[\langle\nabla R(\theta_t),d_t\rangle\mid H_t,e],
\qquad
B_e=\mathbb E[\|d_t\|^2\mid H_t,e].
\]

The conditional expected decrease is at least

\[
\boxed{
R(\theta_t)-\mathbb E[R(\theta_{t+1})\mid H_t,e]
 \ge\eta_t A_e-\frac{L\eta_t^2}{2}B_e.
}
\]

A positive right-hand side is a sufficient condition for expected progress on
this surrogate. It rewards alignment with the goal gradient and charges for
the second moment of the update. Writing `mu_e = E[d_t | H_t,e]` gives
`B_e = ||mu_e||^2 + tr Cov(d_t | H_t,e)`, so variation in the generated training
gradient enters the same bound explicitly.

This derivation applies to a differentiable surrogate. A discrete verifier
success rate has its own empirical readout. Establishing a relationship
between surrogate improvement and task success is a further scientific claim.

### How evaluation choice can estimate alignment

A fresh goal sample can estimate `grad R(theta_t)`. If that estimate is
conditionally unbiased and independent of the candidate training direction
given the history and candidate policy, their inner product estimates `A_e` without the
correlation introduced by reusing one sample for both roles. A second route
uses paired goal losses at `theta` and `theta - epsilon d`. Under the same
smoothness assumption, the directional finite difference has deterministic
approximation error bounded by `L epsilon ||d||^2 / 2`, before sample error.

Candidate policies can then compare a lower bound `a_e` on alignment with an
upper bound `b_e` on the update second moment. The expression
`eta a_e - L eta^2 b_e / 2` supplies a conservative progress score when those
bounds hold simultaneously for the policies under consideration. Estimating
`L`, constructing valid bounds, and accounting for adaptive selection all
remain explicit obligations. Loss on a difficult task family is a useful
acquisition heuristic; its magnitude alone does not determine alignment with
the chosen goal.

### Retention and resource constraints

For an earlier task risk `R_j` with smoothness constant `L_j`, a sufficient
condition for a tolerated expected regression `epsilon_j` is

\[
-\eta_t A_{j,e}+\frac{L_j\eta_t^2}{2}B_e\le\epsilon_j,
\qquad
A_{j,e}=\mathbb E[\langle\nabla R_j(\theta_t),d_t\rangle\mid H_t,e].
\]

A policy search can therefore choose `e` to maximize the estimated goal
progress subject to these retention bounds and

\[
\mathbb E[C_{\rm eval}+C_{\rm generate}+C_{\rm verify}+C_{\rm update}
 \mid H_t,e]\le c_t.
\]

The cost can track time, tokens, or measured compute, provided one consistent
unit is used within a constraint. This expectation bounds average cost; a hard
budget also requires `C_total <= c_t` for every permitted execution, with the
runner enforcing a stop before it spends the remaining budget. Memory supplies
an additional peak-capacity constraint. Feasibility depends on the task risks and available directions;
the equations alone provide no existence result for a useful feasible update.

### Feedback and the final readout

Any readout used to choose a policy, edit a prompt, repair a generator, or stop
a run becomes part of the adaptive history. Reusing it for confirmation changes
the inferential problem. A fresh reserved sample, a valid simultaneous bound,
or a justified sequential inference procedure must carry the final statistical
claim. Correlated variants of one source task remain grouped throughout this
process.

The checked lens and replay laws establish composition and exact execution
under their stated types. The smoothness argument above establishes a
conditional risk inequality. A claim about convergence of the complete
evaluation-guided process would additionally need to control its sequence of
directions, errors, resource limits, and retention constraints.

## 7. What the included CPU pilot measures

`continual.py` fits a small linear softmax policy that selects one of five task
families. A deterministic executor searches for the selected rewrite or
computes the selected arithmetic/schedule action. The score therefore measures
family routing with that executor attached.

The paired arms start from the same initialization and receive equal numbers
of training examples and parameter updates. The development-guided arm chooses
the family with the highest development cross-entropy. The fixed arm cycles
through families. This heuristic exercises the state-transition design; the
pilot does not estimate `L`, `A_e`, or the bound from Section 6.

The public fixtures have disjoint wrapper-depth ranges across train,
development, and test. Their core task families and deterministic construction
rules recur across those partitions. A final test score is excluded from the
acquisition rule. Its public generator and the pre-update test diagnostic make
the whole run a development pilot. Unique fixture identifiers describe custody;
statistical independence requires an independently sampled unit specified by
the study.

The receipt's independent units are student initialization seeds conditional
on this shared fixture corpus. Comparing the arms across those seeds describes
this router experiment. Evidence for a trained language model, general
research skill, or transfer to Baby Goblin requires the corresponding model
fit and a separate readout.
