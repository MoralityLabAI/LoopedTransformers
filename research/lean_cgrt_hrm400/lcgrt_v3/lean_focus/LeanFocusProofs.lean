import Mathlib

/-!
# Goal-directed Lean proofs

The first two results are composed stability bounds. The remaining sixteen
are the distinct targets solved by the union of the five development policies.
The archive preserves the original statements, proof scripts and transcripts.
This edition gives each statement a name and simplifies the closing tactics.
-/

namespace LeanFocus

/-! ## Two separate stability examples

The composition is f after g after h. The contraction factor is a * (b * c).
Both statements assume the Lipschitz bounds. Neither assumes the existence of
a fixed point for every system. The first takes the two fixed points as inputs. -/

theorem threeStage_fixedPoint_perturbation {X : Type*} [MetricSpace X] (f g h T : X → X)
    (a b c : NNReal) (hf : LipschitzWith a f) (hg : LipschitzWith b g) (hh : LipschitzWith c h)
    (r : a * (b * c) < 1) (x y : X) (hx : Function.IsFixedPt (f ∘ g ∘ h) x)
    (hy : Function.IsFixedPt T y) (e : ℝ) (δ : ∀ w, dist ((f ∘ g ∘ h) w) (T w) ≤ e) : dist x y ≤ e /
    (1 - (↑(a * (b * c)) : ℝ)) := by
  apply ContractingWith.dist_fixedPoint_fixedPoint_of_dist_le' <;> try assumption
  apply And.intro <;> try assumption
  apply LipschitzWith.comp <;> try assumption
  apply LipschitzWith.comp <;> assumption

#print axioms threeStage_fixedPoint_perturbation

theorem threeStage_two_residual_bound {X : Type*} [MetricSpace X] (f g h : X → X) (a b c : NNReal)
    (hf : LipschitzWith a f) (hg : LipschitzWith b g) (hh : LipschitzWith c h) (r : a * (b * c) < 1)
    (x y : X) : dist x y ≤ (dist x ((f ∘ g ∘ h) x) + dist y ((f ∘ g ∘ h) y)) / (1 - (↑(a *
    (b * c)) : ℝ)) := by
  apply ContractingWith.dist_inequality
  apply And.intro <;> try assumption
  apply LipschitzWith.comp <;> try assumption
  apply LipschitzWith.comp <;> assumption

#print axioms threeStage_two_residual_bound

/-! ## Compactness, closed sets and connectedness -/

theorem isClosed_image_compact_union {X Y : Type*} [TopologicalSpace X] [TopologicalSpace Y]
    [T2Space Y] (s t : Set X) (f : X → Y) (hs : IsCompact s) (ht : IsCompact t)
    (hf : Continuous f) : IsClosed (f '' (s ∪ t)) := by
  apply IsCompact.isClosed
  apply IsCompact.image <;> try assumption
  apply IsCompact.union <;> assumption

#print axioms isClosed_image_compact_union

theorem isCompact_inter_closed_union {X : Type*} [TopologicalSpace X] [T2Space X] (s t u : Set X)
    (hs : IsCompact s) (ht : IsClosed t) (hu : IsClosed u) : IsCompact (s ∩ (t ∪ u)) := by
  apply IsCompact.inter_right <;> try assumption
  apply IsClosed.union <;> assumption

#print axioms isCompact_inter_closed_union

theorem isOpen_preimage_compl_inter {X Y : Type*} [TopologicalSpace X] [TopologicalSpace Y]
    (s t : Set Y) (f : X → Y) (hf : Continuous f) (hs : IsClosed s) (ht : IsOpen t) : IsOpen (f ⁻¹'
    (sᶜ ∩ t)) := by
  apply IsOpen.preimage <;> try assumption
  apply IsOpen.inter <;> try assumption
  apply IsClosed.isOpen_compl

#print axioms isOpen_preimage_compl_inter

theorem isClosed_compl_inter_closure {X : Type*} [TopologicalSpace X] (s t : Set X) (hs : IsOpen s)
    (_ht : IsClosed t) : IsClosed (sᶜ ∩ closure (t ∪ s)) := by
  apply IsClosed.inter
  apply IsOpen.isClosed_compl
  assumption
  apply isClosed_closure

#print axioms isClosed_compl_inter_closure

theorem isClosed_compact_image_union {X Y : Type*} [TopologicalSpace X] [TopologicalSpace Y]
    [T2Space Y] (f : X → Y) (s : Set X) (t : Set Y) (hs : IsCompact s) (ht : IsClosed t)
    (hf : Continuous f) : IsClosed ((f '' s) ∪ t) := by
  apply IsClosed.union <;> try assumption
  apply IsCompact.isClosed
  apply IsCompact.image <;> assumption

#print axioms isClosed_compact_image_union

theorem isConnected_closure_image {X Y : Type*} [TopologicalSpace X] [TopologicalSpace Y]
    (s : Set X) (f : X → Y) (hs : IsConnected s) (hf : Continuous f) : IsConnected (closure
    (f '' s)) := by
  apply IsConnected.closure
  apply IsConnected.image <;> try assumption
  apply Continuous.continuousOn
  assumption

#print axioms isConnected_closure_image

theorem isPreconnected_closure_prod {X Y : Type*} [TopologicalSpace X] [TopologicalSpace Y]
    (s : Set X) (t : Set Y) (hs : IsPreconnected s) (ht : IsPreconnected t) : IsPreconnected
    (closure (s ×ˢ t)) := by
  apply IsPreconnected.closure
  apply IsPreconnected.prod <;> assumption

#print axioms isPreconnected_closure_prod

/-! ## Continuity -/

theorem continuous_paired_input {X Y : Type*} [TopologicalSpace X] [TopologicalSpace Y]
    (f g : X → Y) (h : Y × Y → X) (hf : Continuous f) (hg : Continuous g)
    (hh : Continuous h) : Continuous (h ∘ fun x => (f x, g x)) := by
  apply Continuous.comp <;> try assumption
  apply Continuous.prodMk <;> assumption

#print axioms continuous_paired_input

theorem continuous_three_stages {X : Type*} [TopologicalSpace X] (f g h : X → X) (hf : Continuous f)
    (hg : Continuous g) (hh : Continuous h) : Continuous ((h ∘ f) ∘ g) := by
  apply Continuous.comp <;> try assumption
  apply Continuous.comp <;> assumption

#print axioms continuous_three_stages

theorem continuousOn_uniform_pair {X : Type*} [MetricSpace X] (f g : X → X)
    (hf : UniformContinuous f) (hg : UniformContinuous g) (s : Set X) : ContinuousOn (g ∘ f) s := by
  apply UniformContinuousOn.continuousOn
  apply UniformContinuous.comp_uniformContinuousOn <;> try assumption
  apply UniformContinuous.uniformContinuousOn
  assumption

#print axioms continuousOn_uniform_pair

/-! ## Finite and nonempty sets -/

theorem finite_image_union {X Y : Type*} (s t : Set X) (f : X → Y) (hs : s.Finite) (ht : t.Finite) :
    (f '' (s ∪ t)).Finite := by
  apply Set.Finite.image
  apply Set.Finite.union <;> assumption

#print axioms finite_image_union

theorem nonempty_image_prod {X Y : Type*} (s _t : Set X) (f : X → Y) (u : Set Y) (hs : s.Nonempty)
    (hu : u.Nonempty) : ((f '' s) ×ˢ u).Nonempty := by
  apply Set.Nonempty.prod <;> try assumption
  apply Set.Nonempty.image
  assumption

#print axioms nonempty_image_prod

theorem nonempty_image_of_prod {X Y : Type*} (s t : Set X) (f : X → Y) (hs : s.Nonempty)
    (ht : t.Nonempty) : ((fun x : X × X => f x.1) '' (s ×ˢ t)).Nonempty := by
  apply Set.Nonempty.image
  apply Set.Nonempty.prod <;> assumption

#print axioms nonempty_image_of_prod

/-! ## Order and bounds -/

theorem monotone_after_two_antitone {X : Type*} [Preorder X] (f g h : X → X) (hf : Antitone f)
    (hg : Antitone g) (hh : Monotone h) : Monotone (h ∘ (g ∘ f)) := by
  apply Monotone.comp <;> try assumption
  apply Antitone.comp <;> assumption

#print axioms monotone_after_two_antitone

theorem strictMono_three_stages {X : Type*} [Preorder X] (f g h : X → X) (hf : StrictMono f)
    (hg : StrictMono g) (hh : StrictMono h) : StrictMono ((h ∘ g) ∘ f) := by
  apply StrictMono.comp <;> try assumption
  apply StrictMono.comp <;> assumption

#print axioms strictMono_three_stages

theorem bddAbove_insert_union {X : Type*} [LinearOrder X] (s t : Set X) (x : X) (hs : BddAbove s)
    (ht : BddAbove t) : BddAbove (insert x (s ∪ t)) := by
  apply BddAbove.insert
  apply BddAbove.union <;> assumption

#print axioms bddAbove_insert_union

end LeanFocus
