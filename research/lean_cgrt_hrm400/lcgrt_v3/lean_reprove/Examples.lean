import Tactics

/-- Preimage under a continuous composite. -/
def ClosedPullback : Prop :=
  ∀ {X Y Z : Type} [TopologicalSpace X] [TopologicalSpace Y] [TopologicalSpace Z]
    (f : X → Y) (g : Y → Z) (s : Set Z), Continuous f → Continuous g →
    IsClosed s → IsClosed ((g ∘ f) ⁻¹' s)

/-- Two changes of variance and a final order-preserving map. -/
def OrderChain : Prop :=
  ∀ {α : Type} [Preorder α] (f g h : α → α),
    Antitone f → Antitone g → Monotone h → Monotone (h ∘ (g ∘ f))

/-- Three independent finite images, without a finiteness assumption on the codomain. -/
def FiniteImages : Prop :=
  ∀ {X Y : Type} (s t : Set X) (u : Set Y) (f : X → Y),
    s.Finite → t.Finite → u.Finite → ((f '' (s ∪ t)) ∪ u).Finite

def OpenPullback : Prop :=
  ∀ {X Y : Type} [TopologicalSpace X] [TopologicalSpace Y] (f : X → Y)
    (s t : Set Y), Continuous f → IsOpen s → IsOpen t → IsOpen (f ⁻¹' (s ∩ t))

def MapUnion : Prop :=
  ∀ {X Y : Type} (f : X → Y) (s t u : Set X),
    f '' ((s ∪ t) ∪ u) = (f '' s ∪ f '' t) ∪ f '' u

#capture_goal ClosedPullback
#capture_goal OrderChain
#capture_goal FiniteImages
#capture_goal OpenPullback
#capture_goal MapUnion
