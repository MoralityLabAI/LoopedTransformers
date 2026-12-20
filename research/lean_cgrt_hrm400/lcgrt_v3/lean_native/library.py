"""Pinned Mathlib statements with explicit binders, checked by #mesh_check."""

from typing import NamedTuple


class Goal(NamedTuple):
    name: str
    binders: str
    system: str
    conclusion: str
    levels: int = 1


def library():
    cases = []
    top = "{X : Type*} [TopologicalSpace X]"
    st = top + " {s t : Set X}"
    for name, ctx, goal in [
        ("closure_inter_subset", st, "closure (s ∩ t) ⊆ closure s ∩ closure t"),
        ("subset_interior_union", st, "interior s ∪ interior t ⊆ interior (s ∪ t)"),
        ("closure_minimal", st + " (h : s ⊆ t) (k : IsClosed t)", "closure s ⊆ t"),
        ("interior_maximal", st + " (h : t ⊆ s) (k : IsOpen t)", "t ⊆ interior s"),
        ("closure_union", st, "closure (s ∪ t) = closure s ∪ closure t"),
        ("interior_inter", st, "interior (s ∩ t) = interior s ∩ interior t"),
        ("closure_univ", top, "closure (Set.univ : Set X) = Set.univ"),
        ("interior_empty", top, "interior (∅ : Set X) = ∅"),
        (
            "interior_union_inter_interior_compl_left_subset",
            st,
            "interior (s ∪ t) ∩ interior sᶜ ⊆ interior t",
        ),
    ]:
        cases.append(Goal(name, ctx, "spaces X", goal))

    for name, cls, goal in [
        ("closure_inf_le", "SemilatticeInf", "c (x ⊓ y) ≤ c x ⊓ c y"),
        ("closure_sup_closure_le", "SemilatticeSup", "c x ⊔ c y ≤ c (x ⊔ y)"),
        ("closure_sup_closure_left", "SemilatticeSup", "c (c x ⊔ y) = c (x ⊔ y)"),
        ("closure_sup_closure_right", "SemilatticeSup", "c (x ⊔ c y) = c (x ⊔ y)"),
        ("closure_sup_closure", "SemilatticeSup", "c (c x ⊔ c y) = c (x ⊔ y)"),
        ("closure_top", "PartialOrder", "c ⊤ = ⊤"),
    ]:
        ctx = f"{{X : Type*}} [{cls} X]"
        ctx += (
            " [OrderTop X] (c : ClosureOperator X)"
            if name == "closure_top"
            else " (c : ClosureOperator X) (x y : X)"
        )
        cases.append(Goal("ClosureOperator." + name, ctx, "closing c", goal))

    lattice = "{X : Type*} [Lattice X]"
    dist = "{X : Type*} [DistribLattice X] {a b c : X}"
    for name, ctx, goal in [
        ("sup_inf_le", lattice + " {a b c : X}", "a ⊔ (b ⊓ c) ≤ (a ⊔ b) ⊓ (a ⊔ c)"),
        ("inf_sup_self", lattice + " {a b : X}", "a ⊓ (a ⊔ b) = a"),
        ("sup_inf_self", lattice + " {a b : X}", "a ⊔ a ⊓ b = a"),
        ("inf_sup_le", dist, "a ⊓ (b ⊔ c) ≤ (a ⊓ b) ⊔ (a ⊓ c)"),
        ("le_sup_inf", dist, "(a ⊔ b) ⊓ (a ⊔ c) ≤ a ⊔ b ⊓ c"),
        (
            "sup_le_sup",
            "{X : Type*} [SemilatticeSup X] {a b c d : X} (h : a ≤ b) (k : c ≤ d)",
            "a ⊔ c ≤ b ⊔ d",
        ),
        (
            "inf_le_inf",
            "{X : Type*} [SemilatticeInf X] {a b c d : X} (h : b ≤ a) (k : d ≤ c)",
            "b ⊓ d ≤ a ⊓ c",
        ),
    ]:
        cases.append(Goal(name, ctx, "plain X", goal))
    return cases
