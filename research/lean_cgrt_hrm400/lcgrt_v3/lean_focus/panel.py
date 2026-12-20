"""Constructed mathematics problems. No target proof, list of solution rules or title features."""

from hashlib import sha256

# The family labels are only used for grouping and for a different-family control.
SPACES = "{X Y : Type*} [TopologicalSpace X] [TopologicalSpace Y]"
SELF = "{X : Type*} [TopologicalSpace X]"
SETS = "{X Y : Type*} (s t : Set X) (f : X → Y)"
GROUPS = "{G : Type*} [Group G]"
POINT = "{X : Type*} [MetricSpace X] (f g : X → X)"
CASES = {
    "compact": [
        SPACES
        + " [T2Space Y] (s t : Set X) (f : X → Y) (hs : IsCompact s) (ht : IsCompact t) (hf : Continuous f) : IsClosed (f '' (s ∪ t))",
        SELF
        + " [T2Space X] (s t u : Set X) (hs : IsCompact s) (ht : IsClosed t) (hu : IsClosed u) : IsCompact (s ∩ (t ∪ u))",
    ],
    "open": [
        SPACES
        + " (s t : Set Y) (f : X → Y) (hf : Continuous f) (hs : IsClosed s) (ht : IsOpen t) : IsOpen (f ⁻¹' (sᶜ ∩ t))",
        SELF + " (s t : Set X) (hs : IsOpen s) (ht : IsClosed t) : IsClosed (sᶜ ∩ closure (t ∪ s))",
    ],
    "continuous": [
        SPACES
        + " (f g : X → Y) (h : Y × Y → X) (hf : Continuous f) (hg : Continuous g) (hh : Continuous h) : Continuous (h ∘ fun x => (f x, g x))",
        SELF
        + " (f g h : X → X) (hf : Continuous f) (hg : Continuous g) (hh : Continuous h) : Continuous ((h ∘ f) ∘ g)",
    ],
    "finite": [
        SETS + " (hs : s.Finite) (ht : t.Finite) : (f '' (s ∪ t)).Finite",
        SETS + " (u : Set Y) (hs : s.Finite) (hu : u.Finite) : ((s ∩ t) ×ˢ u).Finite",
    ],
    "nonempty": [
        SETS + " (u : Set Y) (hs : s.Nonempty) (hu : u.Nonempty) : ((f '' s) ×ˢ u).Nonempty",
        SETS + " (hs : s.Nonempty) (ht : t.Nonempty) : ((fun x : X × X => f x.1) '' (s ×ˢ t)).Nonempty",
    ],
    "connected": [
        SPACES
        + " (s : Set X) (f : X → Y) (hs : IsConnected s) (hf : Continuous f) : IsConnected (closure (f '' s))",
        SPACES
        + " (s : Set X) (t : Set Y) (hs : IsPreconnected s) (ht : IsPreconnected t) : IsPreconnected (closure (s ×ˢ t))",
    ],
    "order": [
        "{X : Type*} [Preorder X] (f g h : X → X) (hf : Antitone f) (hg : Antitone g) (hh : Monotone h) : Monotone (h ∘ (g ∘ f))",
        "{X : Type*} [Preorder X] (f g h : X → X) (hf : StrictMono f) (hg : StrictMono g) (hh : StrictMono h) : StrictMono ((h ∘ g) ∘ f)",
    ],
    "uniform": [
        POINT
        + " (a b : NNReal) (ha : LipschitzWith a f) (hb : LipschitzWith b g) : UniformContinuous (g ∘ f)",
        POINT + " (hf : UniformContinuous f) (hg : UniformContinuous g) (s : Set X) : ContinuousOn (g ∘ f) s",
    ],
    "subgroup": [
        GROUPS + " (H : Subgroup G) (x y z : G) (hx : x ∈ H) (hy : y ∈ H) (hz : z ∈ H) : x * (y * z) ∈ H",
        GROUPS + " (H : Subgroup G) (x y : G) (hx : x ∈ H) (hy : y ∈ H) : (x * y⁻¹)⁻¹ ∈ H",
    ],
    "subspace": [
        "{K V : Type*} [Field K] [AddCommGroup V] [Module K V] (A : Submodule K V) (c : K) (v w : V) (hv : v ∈ A) (hw : w ∈ A) : c • (v + w) ∈ A",
        "{K V : Type*} [Field K] [AddCommGroup V] [Module K V] (A : Submodule K V) (v w : V) (hv : v ∈ A) (hw : w ∈ A) : -(v - w) ∈ A",
    ],
    "bounded": [
        "{X : Type*} [LinearOrder X] (s t : Set X) (x : X) (hs : BddAbove s) (ht : BddAbove t) : BddAbove (insert x (s ∪ t))",
        "{X : Type*} [LinearOrder X] (s t : Set X) (hs : s.Finite) (ht : t.Finite) : BddBelow (s ∪ t)",
    ],
    "closed_image": [
        SPACES
        + " [T2Space Y] (f : X → Y) (s : Set X) (t : Set Y) (hs : IsCompact s) (ht : IsClosed t) (hf : Continuous f) : IsClosed ((f '' s) ∪ t)",
        SPACES
        + " [T2Space Y] (f : X → Y) (s : Set X) (hs : IsCompact s) (hf : Continuous f) : IsOpen (f '' s)ᶜ",
    ],
}


def panel():
    items = []
    for family, examples in CASES.items():
        for header in examples:
            key = sha256(header.encode()).hexdigest()[:12]
            items.append({"key": key, "family": family, "header": header})
    if len({x["key"] for x in items}) != len(items):
        raise ValueError("Overlapping targets")
    return items
