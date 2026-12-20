"""Handwritten development goals. No teacher search or random generation."""

from .library import Goal


def examples():
    top = """{X : Type*} [TopologicalSpace X] (s t u v w p q r : Set X)"""
    lat = """{X : Type*} [Lattice X] (a b s t u v w p q r : X)"""
    op = """{X : Type*} [PartialOrder X] (c : ClosureOperator X) (i : ClosureOperator Xᵒᵈ)
    (s t u v w p q r : X)"""
    gc = """{X Y Z : Type*} [PartialOrder X] [Preorder Y] [Preorder Z]
    {l : X → Y} {d : Y → X} {a : Z → X} {b : X → Z}
    (g : GaloisConnection l d) (j : GaloisConnection a b) (s t u v w p q r : X)"""
    rows = []

    def add(name, ctx, view, h, goal):
        rows.append(Goal(name, ctx + "\n    " + h, view, goal))

    add(
        "regularHull",
        top,
        "spaces X",
        """(hp : closure s ⊆ p) (hq : p ⊆ q) (hr : r ⊆ w)
    (hs : s ⊆ interior t) (ht : t ⊆ closure u) (hu : u ⊆ v)
    (hv : closure v ⊆ w) (hw : IsOpen w)""",
        "interior (closure s) ⊆ interior w",
    )
    add(
        "sandwich",
        top,
        "spaces X",
        """(hp : s ⊆ p) (hq : q ⊆ w) (ha : p ⊆ r) (hb : v ⊆ q)
    (hs : closure s ⊆ t) (ht : t ⊆ u) (hu : closure u ⊆ v) (hw : IsClosed w)""",
        "closure s ⊆ w",
    )
    add(
        "overlap",
        top,
        "spaces X",
        """(hp : s ⊆ p) (hq : q ⊆ w) (hr : t ⊆ r)
    (hs : s ⊆ closure u) (ht : t ⊆ interior u) (hu : u ⊆ v) (hv : v ⊆ w)""",
        "closure (s ∩ t) ⊆ closure w ∩ closure v",
    )
    add(
        "openCover",
        top,
        "spaces X",
        """(hp : s ⊆ p) (hq : q ⊆ w) (hr : v ⊆ r) (hb : u ⊆ p)
    (hs : s ⊆ interior u) (ht : t ⊆ interior v) (hu : u ⊆ w) (hv : v ⊆ w)""",
        "s ∪ t ⊆ interior w",
    )

    add(
        "threshold",
        lat,
        "bounds a b",
        """(hp : s ≤ p) (hq : q ≤ w) (hr : r ≤ q)
    (hs : s ≤ a ⊔ t) (ht : t ≤ u) (hu : a ⊔ u ≤ v) (hv : v ≤ w)""",
        "b ⊓ (a ⊔ s) ≤ b ⊓ w",
    )
    add(
        "cut",
        lat,
        "bounds a b",
        """(hp : s ≤ p) (hq : q ≤ w) (hr : s ≤ r) (hm : p ≤ u)
    (hs : b ⊓ s ≤ t) (ht : b ⊓ t ≤ v) (hv : v ≤ q)""",
        "b ⊓ s ≤ b ⊓ w",
    )
    add(
        "twoBounds",
        lat,
        "bounds a b",
        """(hp : p ≤ w) (hs : s ≤ b ⊓ t) (ht : t ≤ u)
    (hq : s ≤ q) (hr : r ≤ v) (hv : u ≤ v) (hw : v ≤ w)""",
        "s ≤ b ⊓ w",
    )

    add(
        "exchange",
        op,
        "operators c i",
        """(hp : s ≤ p) (hq : q ≤ w) (hr : r ≤ w) (ha : p ≤ c q)
    (hs : s ≤ t) (ht : c t ≤ u) (hu : u ≤ v) (hv : c v ≤ w)""",
        "OrderDual.ofDual (i (c s)) ≤ OrderDual.ofDual (i w)",
    )
    add(
        "fixedPoint",
        op,
        "operators c i",
        """(hp : s ≤ p) (hq : q ≤ v) (hr : p ≤ r) (hs : s ≤ t)
    (ht : t ≤ c u) (hu : u ≤ v) (hv : v ≤ w) (hw : c w = w)""",
        "c s ≤ w",
    )
    add(
        "dual",
        op,
        "operators c i",
        """(hp : t ≤ p) (hq : q ≤ w) (hr : p ≤ r)
    (hs : s = i s) (ht : s ≤ t) (hu : OrderDual.ofDual (i t) ≤ u) (hv : u ≤ v) (hw : OrderDual.ofDual (i v) ≤ w)""",
        "s ≤ i w",
    )

    add(
        "unit",
        gc,
        "adjoints g j",
        """(hp : s ≤ p) (hq : q ≤ w) (hr : r ≤ w) (ha : p ≤ q)
    (hs : s ≤ t) (ht : d (l t) ≤ u) (hu : u ≤ v) (hv : d (l v) ≤ w)""",
        "d (l s) ≤ w",
    )
    add(
        "counit",
        gc,
        "adjoints g j",
        """(hp : s ≤ p) (hq : q ≤ w) (hr : r ≤ w) (hrp : p ≤ r)
    (hs : s ≤ t) (ht : a (b t) ≤ u) (hu : u ≤ v) (hv : a (b v) ≤ w)""",
        "a (b s) ≤ a (b w)",
    )
    add(
        "both",
        gc,
        "adjoints g j",
        """(hp : s ≤ p) (hq : q ≤ w) (hr : u ≤ r) (hpq : p ≤ d (l q))
    (hs : s ≤ a (b t)) (ht : t ≤ u) (hu : a (b u) ≤ v) (hv : v ≤ w)""",
        "d (l s) ≤ d (l (a (b w)))",
    )
    return rows


def controls():
    t = "{X : Type*} [TopologicalSpace X] (s t : Set X)"
    return [
        Goal("reversed", t + " (h : s ⊆ t)", "spaces X", "closure t ⊆ closure s"),
        Goal("unrelated", t, "spaces X", "interior s ⊆ closure t"),
        Goal("tooStrong", t + " (h : s ⊆ t)", "spaces X", "closure s ⊆ interior t"),
        Goal("wrongLattice", "{X : Type*} [Lattice X] (a b x : X)", "bounds a b", "a ⊔ x ≤ b ⊓ x"),
    ]
