import TwinGoldFqt.LocalMeans

/-!
Actual residue fields for monic irreducible P, with cardinality
q^deg(P), and their one- and two-root quadratic character means.
This module does not assume a point count for the residue field.
-/
namespace TwinGoldFqt

noncomputable section

variable (K : Type*) [Field K] [Fintype K]

def residueEquiv (P : Polynomial K) (hm : P.Monic) :
    AdjoinRoot P ≃ (Fin P.natDegree → K) :=
  (AdjoinRoot.powerBasisAux' hm).equivFun.toEquiv

local instance residueFintype (P : Polynomial K) [Fact P.Monic] :
    Fintype (AdjoinRoot P) :=
  Fintype.ofEquiv (Fin P.natDegree → K) (residueEquiv K P Fact.out).symm

local instance residueDecidableEq (P : Polynomial K) :
    DecidableEq (AdjoinRoot P) := Classical.decEq _

theorem residue_card (P : Polynomial K) [Fact P.Monic] :
    Fintype.card (AdjoinRoot P) = Fintype.card K ^ P.natDegree := by
  calc
    _ = Fintype.card (Fin P.natDegree → K) :=
      Fintype.card_congr (residueEquiv K P Fact.out)
    _ = _ := by rw [Fintype.card_fun, Fintype.card_fin]

theorem residue_ringChar (P : Polynomial K) [Fact (Irreducible P)]
    (p : ℕ) [CharP K p] (hp : p.Prime) :
    ringChar (AdjoinRoot P) = p := by
  apply CharP.ringChar_of_prime_eq_zero hp
  have hz : (p : K) = 0 := CharP.cast_eq_zero K p
  have h := congrArg (algebraMap K (AdjoinRoot P)) hz
  simpa only [map_natCast, map_zero] using h

theorem residue_eq_zero_iff (P a : Polynomial K) :
    AdjoinRoot.mk P a = 0 ↔ P ∣ a := AdjoinRoot.mk_eq_zero

/-- The actual local root parameters are pth roots of r+a/B.
This existence theorem uses perfectness of the finite residue field. -/
theorem residue_pth_root (P : Polynomial K) [Fact P.Monic] [Fact (Irreducible P)]
    (p : ℕ) [CharP K p] (hp : p.Prime) (x : AdjoinRoot P) :
    ∃ y : AdjoinRoot P, y ^ p = x := by
  letI : Fact p.Prime := ⟨hp⟩
  have hchar := residue_ringChar K P p hp
  letI : CharP (AdjoinRoot P) p := hchar ▸ (ringChar.charP (AdjoinRoot P))
  exact ⟨(frobeniusEquiv (AdjoinRoot P) p).symm x,
    frobeniusEquiv_symm_pow_p (AdjoinRoot P) p x⟩

/-- The two affine forms have distinct roots in the residue field
whenever the prime divides none of Q, B, h. The relation is exactly
Q*v-B*u=h in equation (5). -/
theorem residue_distinct_affine (P Q B u v h : Polynomial K)
    [Fact (Irreducible P)] (hrel : Q*v-B*u=h)
    (hQ : ¬ P ∣ Q) (hB : ¬ P ∣ B) (hh : ¬ P ∣ h)
    (r : AdjoinRoot P) :
    r + AdjoinRoot.mk P u / AdjoinRoot.mk P Q ≠
      r + AdjoinRoot.mk P v / AdjoinRoot.mk P B := by
  let e := AdjoinRoot.mk P
  have hq : e Q ≠ 0 := fun hz => hQ (AdjoinRoot.mk_eq_zero.mp hz)
  have hb : e B ≠ 0 := fun hz => hB (AdjoinRoot.mk_eq_zero.mp hz)
  have hhn : e h ≠ 0 := fun hz => hh (AdjoinRoot.mk_eq_zero.mp hz)
  have he : e Q * e v - e B * e u = e h := by
    rw [← map_mul, ← map_mul, ← map_sub, hrel]
  intro heq
  have hf : e u / e Q = e v / e B := add_left_cancel heq
  have hm := (div_eq_div_iff hq hb).mp hf
  apply hhn
  rw [← he]
  calc
    e Q * e v - e B * e u = e v * e Q - e u * e B := by ring
    _ = 0 := sub_eq_zero.mpr hm.symm

theorem residue_distinct_pth_roots (P : Polynomial K) [Fact (Irreducible P)]
    (p : ℕ) (a b x y : AdjoinRoot P)
    (hab : a ≠ b) (hx : x ^ p = a) (hy : y ^ p = b) : x ≠ y := by
  intro h
  apply hab
  rw [← hx, ← hy, h]

section LocalShapes
variable (L : Type*) [Field L] [Fintype L] [DecidableEq L]

/-- Complete local function with an optional shift-excluded point.
Positive even exponents retain the zero at their root. Exponent
zero omits the entire factor, including its zero. -/
def localWeight (a b : L) (e f : ℕ) (extra : Option L) (x : L) : ℤ :=
  if extra = some x then 0 else
    quadraticChar L (x-a)^e * quadraticChar L (x-b)^f

def localMean (a b : L) (e f : ℕ) (extra : Option L) : ℝ :=
  (∑ x : L, (localWeight L a b e f extra x : ℝ)) / (Fintype.card L : ℝ)

theorem localWeight_abs (a b : L) (e f : ℕ) (extra : Option L) (x : L) :
    |localWeight L a b e f extra x| ≤ 1 := by
  unfold localWeight
  split_ifs
  · simp
  · rw [abs_mul, abs_pow, abs_pow]
    have h1 : |quadraticChar L (x-a)| ^ e ≤ 1 := by
      simpa only [one_pow] using pow_le_pow_left₀ (abs_nonneg _) (quadratic_abs_le_one L (x-a)) e
    have h2 : |quadraticChar L (x-b)| ^ f ≤ 1 := by
      simpa only [one_pow] using pow_le_pow_left₀ (abs_nonneg _) (quadratic_abs_le_one L (x-b)) f
    exact (mul_le_mul h1 h2 (pow_nonneg (abs_nonneg _) _) zero_le_one).trans (by norm_num)

theorem localMean_abs (a b : L) (e f : ℕ) (extra : Option L) :
    |localMean L a b e f extra| ≤ 1 := by
  have hp : 0 < (Fintype.card L : ℝ) := by exact_mod_cast Fintype.card_pos
  have hsum : |∑ x : L, (localWeight L a b e f extra x : ℝ)| ≤
      (Fintype.card L : ℝ) := by
    calc
      _ ≤ ∑ x : L, |(localWeight L a b e f extra x : ℝ)| := by
        simpa only [Real.norm_eq_abs] using norm_sum_le
          (Finset.univ : Finset L) (fun x => (localWeight L a b e f extra x : ℝ))
      _ ≤ ∑ _x : L, (1 : ℝ) := by
        apply Finset.sum_le_sum
        intro x _
        exact_mod_cast localWeight_abs L a b e f extra x
      _ = _ := by simp
  unfold localMean
  rw [abs_div,abs_of_pos hp]
  exact (div_le_iff₀ hp).mpr (by simpa using hsum)

theorem odd_single_power_sum (hL : ringChar L ≠ 2) (a : L)
    (e : ℕ) (he : e % 2 = 1) :
    (∑ x : L, quadraticChar L (x-a)^e) = 0 := by
  have he0 : 0 < e := by omega
  have hpoint : ∀ x : L, quadraticChar L (x-a)^e = quadraticChar L (x-a) := by
    intro x
    rw [character_positive_power L _ e he0, he]
    by_cases hx : x-a = 0
    · rw [if_pos hx, hx, quadraticChar_zero]
    · simp [hx]
  simp_rw [hpoint]
  exact single_character_sum L hL a

/-- At an ordinary odd prime (outside the shift/coefficient exception)
one has no extra puncture and two odd roots must be distinct. -/
theorem localMean_odd_bound (hL : ringChar L ≠ 2) (a b : L)
    (e f : ℕ) (he : e % 2 = 1) (hdist : f % 2 = 1 → a ≠ b) :
    |localMean L a b e f none| ≤ 1 / (Fintype.card L : ℝ) := by
  have hsum : |∑ x : L, localWeight L a b e f none x| ≤ 1 := by
    have hw : ∀ x : L, localWeight L a b e f none x =
        quadraticChar L (x-a)^e * quadraticChar L (x-b)^f := by
      intro x
      unfold localWeight
      exact if_neg (by simp)
    simp_rw [hw]
    by_cases hf : f = 0
    · rw [hf]
      simp only [pow_zero,mul_one,odd_single_power_sum L hL a e he]
      norm_num
    · by_cases hpar : f % 2 = 1
      · rw [odd_odd_local_sum L hL a b (hdist hpar) e f he hpar]
        norm_num
      · exact odd_even_local_sum L hL a b e f he (Nat.pos_of_ne_zero hf) (by omega)
  have h := normalized_complete_mean L (localWeight L a b e f none) hsum
  unfold localMean
  have heq : ((∑ x : L, localWeight L a b e f none x) : ℝ) =
      ∑ x : L, (localWeight L a b e f none x : ℝ) := by push_cast; rfl
  rw [← heq]
  exact h

end LocalShapes

/-- The inverse norm of an actual prime is exactly q^(-deg P). -/
theorem residue_inverse_card (P : Polynomial K) [Fact P.Monic] :
    1 / (Fintype.card (AdjoinRoot P) : ℝ) =
      qpow (fieldSize K) (-(P.natDegree : ℝ)) := by
  have hq : 0 ≤ fieldSize K := by unfold fieldSize; positivity
  rw [residue_card K P, Nat.cast_pow]
  change 1 / fieldSize K ^ P.natDegree = _
  change 1 / fieldSize K ^ P.natDegree = fieldSize K ^ (-(P.natDegree : ℝ))
  rw [Real.rpow_neg hq, Real.rpow_natCast, one_div]

/-- Realize the local normalized bound over K[T]/P, with no field-size
or character-sum hypothesis at this prime. The exponent and root
classification are supplied by the Wronskian/resultant step. -/
theorem residue_odd_mean_bound (P : Polynomial K) [Fact P.Monic] [Fact (Irreducible P)]
    (p : ℕ) [CharP K p] (hp : p.Prime) (hodd : p ≠ 2)
    (a b : AdjoinRoot P) (e f : ℕ) (he : e % 2 = 1)
    (hdist : f % 2 = 1 → a ≠ b) :
    |localMean (AdjoinRoot P) a b e f none| ≤
      qpow (fieldSize K) (-(P.natDegree : ℝ)) := by
  have hc : ringChar (AdjoinRoot P) ≠ 2 := by rw [residue_ringChar K P p hp]; exact hodd
  rw [← residue_inverse_card K P]
  exact localMean_odd_bound (AdjoinRoot P) hc a b e f he hdist


/-! Realization of the local shapes from the actual polynomial data.
The resultant step must identify the Möbius trace function with
these factors (up to a constant of absolute value at most one).
Here the roots, exponent parities, exceptional primes, and complete
product estimate are derived from explicit polynomial inputs. -/

theorem primeDivisor_mem_iff (P g : Polynomial K) (hg : g ≠ 0)
    (hp : P.Monic) (hi : Irreducible P) :
    P ∈ primeDivisors K g ↔ P ∣ g := by
  classical
  constructor
  · intro h
    exact (primeDivisor_properties K g P h).2.2
  · intro hd
    have hdeg := Polynomial.natDegree_le_of_dvd hd hg
    unfold primeDivisors
    exact Finset.mem_biUnion.mpr ⟨P.natDegree, Finset.mem_range.mpr (by omega),
      Finset.mem_filter.mpr ⟨(mem_monics_iff K _ _).mpr ⟨hp,rfl⟩,hi,hd⟩⟩

theorem multiplicity_positive_iff (D P : Polynomial K) (hD : D ≠ 0)
    (hp : P.Monic) (hi : Irreducible P) :
    0 < factorMultiplicity K D P ↔ P ∣ D := by
  classical
  have hs : 0 < factorMultiplicity K D P ↔ P ∈ factorSupport K D := by
    unfold factorMultiplicity factorSupport
    rw [Multiset.count_pos, Multiset.mem_toFinset]
  rw [hs, factorSupport_eq_primeDivisors K D hD]
  exact primeDivisor_mem_iff K P D hD hp hi

/-- A prime dividing the affine coefficient contributes a constant
rather than a variable character. A zero multiplicity omits a factor. -/
def localExponent (D A P : Polynomial K) : ℕ := by
  classical
  exact if P ∣ A then 0 else factorMultiplicity K D P

theorem localExponent_positive_iff (D A P : Polynomial K) (hD : D ≠ 0)
    (hp : P.Monic) (hi : Irreducible P) :
    0 < localExponent K D A P ↔ P ∣ D ∧ ¬ P ∣ A := by
  classical
  unfold localExponent
  by_cases ha : P ∣ A
  · simp [ha]
  · simp only [if_neg ha, ha, not_false_eq_true, and_true]
    exact multiplicity_positive_iff K D P hD hp hi

theorem ordinary_prime_data (Q h D P : Polynomial K)
    (hQ : Q ≠ 0) (hh : h ≠ 0)
    (hP : P ∈ ordinaryFactors K (Q*h) D) :
    P.Monic ∧ Irreducible P ∧ factorMultiplicity K D P % 2 = 1 ∧
      ¬ P ∣ Q ∧ ¬ P ∣ h := by
  classical
  have ho := Finset.mem_filter.mp hP
  have hs := Finset.mem_filter.mp ho.1
  have hp := factorSupport_monic_prime K D P hs.1
  have hd : ¬ P ∣ Q*h := fun hd =>
    ho.2 ((primeDivisor_mem_iff K P (Q*h) (mul_ne_zero hQ hh) hp.1
      hp.2.irreducible).mpr hd)
  exact ⟨hp.1,hp.2.irreducible,hs.2,
    fun h => hd (dvd_mul_of_dvd_left h _),
    fun h => hd (dvd_mul_of_dvd_right h _)⟩

/-- The shift root for r+u/A+s^p. We choose the pth root of r+u/A
and negate it, so the variable factor has the form chi(s-root).
When A vanishes the exponent is zero and this parameter is unused. -/
def residueShiftRoot (P A u r : Polynomial K)
    [Fact P.Monic] [Fact (Irreducible P)]
    (p : ℕ) [CharP K p] (hp : p.Prime) : AdjoinRoot P :=
  -Classical.choose (residue_pth_root K P p hp
    (AdjoinRoot.mk P r + AdjoinRoot.mk P u / AdjoinRoot.mk P A))

theorem residueShiftRoot_spec (P A u r : Polynomial K)
    [Fact P.Monic] [Fact (Irreducible P)]
    (p : ℕ) [CharP K p] (hp : p.Prime) :
    (-residueShiftRoot K P A u r p hp)^p =
      AdjoinRoot.mk P r + AdjoinRoot.mk P u / AdjoinRoot.mk P A := by
  unfold residueShiftRoot
  rw [neg_neg]
  exact Classical.choose_spec (residue_pth_root K P p hp _)

theorem residueShiftRoot_distinct (P Q B u v h r : Polynomial K)
    [Fact P.Monic] [Fact (Irreducible P)]
    (p : ℕ) [CharP K p] (hp : p.Prime) (hrel : Q*v-B*u=h)
    (hQ : ¬ P ∣ Q) (hB : ¬ P ∣ B) (hh : ¬ P ∣ h) :
    residueShiftRoot K P Q u r p hp ≠ residueShiftRoot K P B v r p hp := by
  intro he
  have hd := residue_distinct_affine K P Q B u v h hrel hQ hB hh (AdjoinRoot.mk P r)
  apply hd
  rw [← residueShiftRoot_spec K P Q u r p hp,
    ← residueShiftRoot_spec K P B v r p hp,he]

theorem residueShiftRoot_power (P A u r : Polynomial K)
    [Fact P.Monic] [Fact (Irreducible P)]
    (p : ℕ) [CharP K p] (hp : p.Prime) (s : AdjoinRoot P) :
    (s-residueShiftRoot K P A u r p hp)^p =
      s^p + (AdjoinRoot.mk P r + AdjoinRoot.mk P u / AdjoinRoot.mk P A) := by
  letI : Fact p.Prime := ⟨hp⟩
  have hchar := residue_ringChar K P p hp
  letI : CharP (AdjoinRoot P) p := hchar ▸ (ringChar.charP (AdjoinRoot P))
  rw [sub_eq_add_neg,add_pow_char,residueShiftRoot_spec K P A u r p hp]

/-- The actual affine form vanishes exactly at its shift root if the
coefficient is nonzero modulo P. -/
theorem residue_affine_zero_iff (P A u r : Polynomial K)
    [Fact P.Monic] [Fact (Irreducible P)]
    (p : ℕ) [CharP K p] (hp : p.Prime) (hA : ¬ P ∣ A) (s : AdjoinRoot P) :
    AdjoinRoot.mk P u + AdjoinRoot.mk P A * (AdjoinRoot.mk P r + s^p) = 0
      ↔ s = residueShiftRoot K P A u r p hp := by
  have ha : AdjoinRoot.mk P A ≠ 0 := fun hz => hA (AdjoinRoot.mk_eq_zero.mp hz)
  have he : AdjoinRoot.mk P u + AdjoinRoot.mk P A * (AdjoinRoot.mk P r + s^p) =
      AdjoinRoot.mk P A * (s-residueShiftRoot K P A u r p hp)^p := by
    rw [residueShiftRoot_power K P A u r p hp]
    field_simp
    <;> ring
  rw [he,mul_eq_zero]
  simp [ha,pow_eq_zero_iff hp.ne_zero,sub_eq_zero]

/-- At a coefficient prime the affine value is a nonzero constant.
The coprimality assumption supplies nonvanishing of the intercept. -/
theorem residue_affine_constant (P A u r : Polynomial K) [Fact (Irreducible P)]
    (hc : IsCoprime A u) (hA : P ∣ A) (x : AdjoinRoot P) :
    AdjoinRoot.mk P u + AdjoinRoot.mk P A*(AdjoinRoot.mk P r+x) = AdjoinRoot.mk P u
      ∧ AdjoinRoot.mk P u ≠ 0 := by
  have ha : AdjoinRoot.mk P A = 0 := AdjoinRoot.mk_eq_zero.mpr hA
  refine ⟨by rw [ha,zero_mul,add_zero],?_⟩
  intro hu
  obtain ⟨a,b,hab⟩ := hc
  have he := congrArg (AdjoinRoot.mk P) hab
  simp only [map_add,map_mul,map_one,ha,hu,mul_zero,add_zero] at he
  exact zero_ne_one he

/-- The local weight on the residue field with actual roots, the
multiplicities of the two derivative numerators, and the shift
exclusion at primes dividing h. -/
def familyLocalMean (P Q B u v h r D1 D2 : Polynomial K)
    [Fact P.Monic] [Fact (Irreducible P)]
    (p : ℕ) [CharP K p] (hp : p.Prime) : ℝ := by
  classical
  let a := residueShiftRoot K P Q u r p hp
  let b := residueShiftRoot K P B v r p hp
  exact localMean (AdjoinRoot P) a b
    (localExponent K D1 Q P) (localExponent K D2 B P)
    (if P ∣ h then some a else none)

theorem godelProbe (P Q B u v h r D1 D2 : Polynomial K)
    [Fact P.Monic] [Fact (Irreducible P)]
    (p : ℕ) [CharP K p] (hp : p.Prime) :
    |familyLocalMean K P Q B u v h r D1 D2 p hp| ≤ 1 := by
  unfold familyLocalMean
  apply localMean_abs
#print axioms godelProbe
