# BD-COMPACT-01: Mathematical Proofs & Scope Boundaries

## 1. Pinned Upstream Context (Honest Scope Separation)

- **Astra KdV-07 & `FixedKP.lean`:** `MoralityLabAI/RSITopology @ b2bc6bfff489c2cb32d8029b6f3cef705a17e407`
  (`research/kdv-holonomy-01/fixed/README.md`, `research/kdv-holonomy-01/FixedKP.lean`, Lean `4.35.0`).
  `FixedKP.lean` proves exact critical-sheet parametrization, coefficient recurrence, normalized jet identities,
  chart limits, simple bridge roots, and the limiting Newton-edge depth ratio $H / B_{\min} = 2L / (L + 3) \to 2$
  for a **fixed** rational transverse KP field $f = p^2 + 2y(Ap - D^2) - A^2 y^2 + 24 y^3$ and wave $\psi = (D + 6y)/f$.
  **Scope note:** `FixedKP.lean` does *not* prove matrix Darboux compression or neural-network equivalence.
  We pin it as the integrable-systems motivation: factoring a linear operator as $L = BA + \lambda I$ and swapping
  to $\tilde L = AB + \lambda I$ intertwines states away from $\lambda$, while singular/boundary structure (here
  pole-sheet geometry in KdV-07; null modes, nonnormality, readout mismatch, and nonlinearity in recurrent networks)
  governs finite-horizon resolution.
- **`Lean-CGRT-SOAK-02`:** `MoralityLabAI/LoopedTransformers @ 4ae41fdca531cf54483dea8d97f31a11efe2c77e`
  (`research/cgrt/studies/lean-cgrt-soak-02/RESULTS.md`).
  SOAK-02 empirically observed that extrapolating recurrent depth (`T = 8 -> 16 -> 32`) degraded `loop`/`hrm`
  accuracy sharply (`test_mirror_deep b4`: `0.931 -> 0.819 -> 0.497`), even under `--random-depth [4, 12]`.
  This motivates testing unseen intermediate and extrapolated depths plus non-spectral stability diagnostics.

Machine-checked counterpart: [`DarbouxIdentity.lean`](DarbouxIdentity.lean) (standalone Lean `4.35.0`,
zero external dependencies, `79` theorems, `25/25` key theorems axiom-audited strictly within
`[propext, Quot.sound]`, zero `sorry`/`admit`/`unsafe`/`native_decide`; receipt in
[`receipts/lean_audit.txt`](receipts/lean_audit.txt)).

---

## 2. Rectangular Darboux Factor Identity (Arbitrary Finite Dimensions)

**Theorem 1 (`intertwine_factor`, `intertwine_factor_dual`).**
Let $R$ be any commutative ring (in fact any semiring where $\lambda$ is central), let $m, n \in \mathbb{N}$ be
arbitrary finite dimensions (including compression $m < n$, square swap $m = n$, and lifting $m > n$), and let
$A \in R^{m \times n}$, $B \in R^{n \times m}$, $\lambda \in R$. Define
$$
L := BA + \lambda I_n \in R^{n \times n}, \qquad \tilde L := AB + \lambda I_m \in R^{m \times m}.
$$
Then
$$
A(BA + \lambda I_n) = (AB + \lambda I_m)A, \qquad B(AB + \lambda I_m) = (BA + \lambda I_n)B.
$$

*Proof.* By distributivity, associativity of rectangular matrix multiplication, and linearity of scalar
multiplication:
$$
A(BA + \lambda I_n) = A(BA) + A(\lambda I_n) = (AB)A + \lambda A = (AB + \lambda I_m)A.
$$
The dual identity follows by swapping $(A, B)$ and $(m, n)$. $\square$

**Corollary 2 (`intertwine_pow`, `intertwine_matVec_pow`, `intertwine_poly`).**
For every rollout horizon $t \in \mathbb{N}$, every vector $x \in R^n$, and every polynomial $p \in R[X]$:
$$
A L^t = \tilde L^t A, \qquad A(L^t x) = \tilde L^t (Ax), \qquad A\, p(L) = p(\tilde L)\, A.
$$

*Proof.* Induction on $t$: for $t=0$, $A I_n = A = I_m A$; for $t+1$,
$A L^{t+1} = (AL) L^t = (\tilde L A) L^t = \tilde L (A L^t) = \tilde L (\tilde L^t A) = \tilde L^{t+1} A$.
Polynomial intertwining follows by induction on the coefficient list. $\square$

**Corollary 3 (`intertwine_readout` — exact linear function preservation condition).**
For any readout $C_s \in R^{p \times m}$, if the teacher readout factors as $C_t = C_s A$, then for every
$t \in \mathbb{N}$ and $x \in R^n$:
$$
C_t L^t x = C_s \tilde L^t (Ax).
$$
Equivalently, for an affine-linear recurrent cell $h_{t+1} = L h_t + U u_t + b$, setting $\tilde U = AU$,
$\tilde b = Ab$, and $\tilde h_0 = A h_0$ yields $\tilde h_t = A h_t$ for all $t \ge 0$; output equivalence holds
for all trajectories iff $\ker A \subseteq \ker(C_t - C_s A)$ (i.e., $C_t$ factors through $A$).

---

## 3. Common Nonzero Spectrum — Exact Generalized Eigenspace Isomorphism

**Theorem 4 (`nonzero_eigenvector_transfer`, `shifted_eigenvector_transfer`).**
Over any field $K$, for any $A \in K^{m\times n}$, $B \in K^{n\times m}$, and any $\mu \in K \setminus \{0\}$:
if $(BA) v = \mu v$ with $v \neq 0$, then $Av \neq 0$ and $(AB)(Av) = \mu (Av)$.
Symmetrically, if $(AB) w = \mu w$ with $w \neq 0$, then $Bw \neq 0$ and $(BA)(Bw) = \mu (Bw)$.
For the shifted pair $L = BA + \lambda I_n$ and $\tilde L = AB + \lambda I_m$, the same bijection holds for every
$\mu \neq \lambda$.

*Proof.* If $Av = 0$, then $\mu v = B(Av) = 0$; since $\mu \neq 0$ in a field, $v = 0$, contradiction.
Also $(AB)(Av) = A((BA)v) = A(\mu v) = \mu(Av)$. Shift $\mu \mapsto \mu - \lambda$ yields the second claim. $\square$

**Theorem 5 (`gen_eig_bijection` — Jordan structure away from $0$ / $\lambda$).**
Over any field $K$, for every $\mu \in K \setminus \{0\}$ and every $k \in \mathbb{N}$, the linear map
$v \mapsto Av$ restricts to a **bijection** (hence linear isomorphism)
$$
\ker\!\big((BA - \mu I_n)^k\big) \xrightarrow{\;\sim\;} \ker\!\big((AB - \mu I_m)^k\big).
$$
Consequently, $BA$ and $AB$ share identical nonzero eigenvalues, identical geometric multiplicities,
identical algebraic multiplicities, and identical Jordan block sizes for every $\mu \neq 0$; equivalently,
$BA + \lambda I_n$ and $AB + \lambda I_m$ share identical spectral and Jordan structure for every $\mu \neq \lambda$.

*Proof.*
1. **Maps into:** By Corollary 2 applied to $-\mu$, $(AB - \mu I_m)^k (Av) = A(BA - \mu I_n)^k v = 0$.
2. **Injectivity** (induction on $k$): Base $k=0$ gives $v = 0$. For $k+1$, let $w = (BA - \mu I_n)v$.
   Then $(BA - \mu I_n)^k w = 0$ and $Aw = (AB - \mu I_m)(Av) = 0$, so by IH $w = 0$. Thus
   $0 = B(Av) - \mu v = -\mu v$; since $\mu \neq 0$, $v = 0$.
3. **Surjectivity** (explicit finite Neumann inverse): Let $N' = AB - \mu I_m$ and define
   $$
   Q_k := \sum_{j=0}^{k-1} \mu^{-(j+1)} (-N')^j.
   $$
   A telescoping induction (`neumann_telescoping`) shows $(\mu I_m + N') Q_k = I_m - (-\mu^{-1} N')^k$.
   For any $w \in \ker((N')^k)$, set $v := B Q_k w \in K^n$. Then:
   - $Av = (AB) Q_k w = (\mu I_m + N') Q_k w = w - (-\mu^{-1} N')^k w = w$, and
   - $(BA - \mu I_n)^k v = B (N')^k Q_k w = B Q_k (N')^k w = 0$. $\square$

---

## 4. What Common Nonzero Spectrum Does **Not** Imply (6 Machine-Checked Separations)

All six separations are proved in [`DarbouxIdentity.lean`](DarbouxIdentity.lean) over `Int` / arbitrary rings:

1. **Zero-mode / nilpotent index asymmetry (`zero_mode_BA_eq_zero`, `zero_mode_AB_ne_zero`, `zero_mode_AB_sq_eq_zero`).**
   For $A_z = \begin{bmatrix}1\\0\end{bmatrix}$ and $B_z = \begin{bmatrix}0 & 1\end{bmatrix}$, $\sigma(B_z A_z)\setminus\{0\} = \sigma(A_z B_z)\setminus\{0\} = \emptyset$,
   yet $B_z A_z = [0]$ (index 1) while $A_z B_z = \begin{bmatrix}0&1\\0&0\end{bmatrix} \neq 0$ (index 2).
2. **Shifted blind spot at $\mu = \lambda$ (`shifted_blind_spot_at_lambda`).**
   For every $\lambda$, $L = B_z A_z + \lambda I_1$ and $\tilde L = A_z B_z + \lambda I_2$ intertwine via $A_z$,
   yet $L - \lambda I_1 = 0$ while $\tilde L - \lambda I_2 \neq 0$ (nilpotent of index 2). By rank-nullity,
   $\dim\ker(\tilde L - \lambda I_m) - \dim\ker(L - \lambda I_n) = m - n$ whenever the products have equal rank,
   and nilpotent Jordan blocks at $\lambda$ need not match.
3. **Unbounded nonnormal transient amplification (`rect_intertwine_witness`, `rect_AB_diag`, `rect_BA_norm_unbounded`, `rect_transient_spike_c100`).**
   For any $c \in \mathbb{Z}$, take $A_c = \begin{bmatrix}1&0&c\\0&1&0\end{bmatrix}$, $B_c = \begin{bmatrix}2&0\\0&1\\0&0\end{bmatrix}$
   (scaled by $4$ from $\mathrm{diag}(1/2, 1/4)$). Then $A_c(B_c A_c) = (A_c B_c)A_c$ and $A_c B_c = \mathrm{diag}(2, 1)$
   is normal and independent of $c$, yet $\|(B_c A_c) e_3\|_2^2 = 4c^2$ (`40,000` at $c = 100$) grows without bound.
   Likewise, conjugating a student operator by an ill-conditioned gauge $G \in GL(m)$ via $(A, B) \mapsto (GA, BG^{-1})$
   preserves the entire spectrum identically while amplifying finite-horizon norms, sensitivity to perturbations, and
   floating-point drift. **Spectrum alone does not control finite-horizon stability.**
4. **Readout / kernel blind spot (`readout_blind_spot`).**
   With $A_c$ above and readout $C_t = [0, 0, 1]$, states $x_A = [1, 0, 0]^\top$ and $x_B = [1 - c, 0, 1]^\top$
   satisfy $A_c x_A = A_c x_B$, so *every* compressed model depending only on $A_c x$ outputs the same prediction,
   yet $C_t x_A = 0 \neq 1 = C_t x_B$.
5. **Non-commutation of pointwise nonlinearities (`relu_noncommute_witness`).**
   For $A = [1, -1]$ and $x = [1, 2]^\top$, $\mathrm{ReLU}(Ax) = \mathrm{ReLU}(-1) = 0 \neq -1 = A\,\mathrm{ReLU}(x)$.
   Pointwise activations ($\tanh$, ReLU, SiLU) do not commute with general intertwining maps $A$.
6. **Local Jacobian match $\not\Rightarrow$ nonlinear trajectory equivalence (`nonlinear_local_jacobian_divergence`).**
   Maps $f_1(x) = x/2$ (or $\tanh(x/2)$) and $f_2(x) = x/2 + x^2$ have identical Jacobian $f_1'(0) = f_2'(0) = 1/2$
   at the origin, yet $f_1(1) = 1/2 < 1$ contracts globally while $f_2(x) \ge \frac{3}{2} x$ diverges for all $x \ge 1$.

---

## 5. Summary of What Can (and Cannot) Be Claimed for Darboux Loop Compression

- **Valid claim:** Given an exact linear operator $L = BA + \lambda I_n$, swapping factors to $\tilde L = AB + \lambda I_m$
  produces an exact intertwining map $A L^t = \tilde L^t A$ for all $t \ge 0$ and preserves all eigenvalues,
  multiplicities, and Jordan blocks away from $\lambda$.
- **Invalid claim:** Fitting $(A, B, \lambda)$ to local Jacobians $J_k$ of a nonlinear or nonnormal recurrent
  model does *not* guarantee stability, readout equivalence, finite-horizon trajectory equivalence, or unseen-depth
  task preservation. Those properties must be measured empirically alongside spectral residuals.
