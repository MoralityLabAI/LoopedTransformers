import NativeSystems

/-! Context filtering preserves every bounded derivation. Labels need only
    satisfy local inequalities and can be truncated. No BFS trusted. -/
namespace Race.Native
open Race
def slice (H : Facts) (l r : ℕ → ℕ) (B : ℕ) : Facts :=
  fun a b => H a b ∧ l a.2 + 1 + r b.2 ≤ B

/-- A path is counted by its uses of facts. Lifting words need not be prefixes. -/
inductive PathOf (H : Facts) : ℕ → Term → Term → Prop
  | stop {x : ℕ} {p q : Word} (ok : Below p q) : PathOf H 0 (p,x) (q,x)
  | step {k x y : ℕ} {p c u v : Word} {t : Term}
      (fact : H (u,x) (v,y)) (ok : Below p (c ++ u))
      (next : PathOf H k (c ++ v,y) t) : PathOf H (k + 1) (p,x) t

variable {H : Facts} {s t : Term} {k B : ℕ} {l r : ℕ → ℕ}

theorem path_bound (right : ∀ a b, H a b → r a.2 ≤ r b.2 + 1)
    (p : PathOf H k s t) : r s.2 ≤ k + r t.2 := by
  induction p with
  | stop _ => simp
  | step h _ _ ih =>
    have a := right _ _ h
    simp only at a ih ⊢
    omega

theorem preserve (left : ∀ a b, H a b → l b.2 ≤ l a.2 + 1)
    (right : ∀ a b, H a b → r a.2 ≤ r b.2 + 1)
    (p : PathOf H k s t) (budget : l s.2 + k + r t.2 ≤ B) :
    PathOf (slice H l r B) k s t := by
  induction p with
  | stop h => exact .stop h
  | step h ok tail ih =>
    have a := left _ _ h
    have b := path_bound right tail
    refine .step ⟨h, ?_⟩ ok (ih ?_)
    · simp only at b budget ⊢
      omega
    · simp only at a budget ⊢
      omega

abbrev Arc := ℕ × ℕ

def test (arcs : List Arc) (L R : List ℕ) (s t B : ℕ) (keep : List Bool) : Bool :=
  let l := fun x : ℕ => L[x]?.getD (B+1)
  let r := fun x : ℕ => R[x]?.getD (B+1)
  l s == 0 && r t == 0 &&
    arcs.all (fun (x,y) => decide (l y ≤ l x + 1 ∧ r x ≤ r y + 1)) &&
    (arcs.map (fun (x,y) => decide (l x + 1 + r y ≤ B))) == keep

theorem checked (arcs : List Arc) (L R : List ℕ) (keep : List Bool)
    (matchesGraph : ∀ a b, H a b → (a.2,b.2) ∈ arcs)
    (h : test arcs L R s.2 t.2 B keep = true)
    (p : PathOf H k s t) (budget : k ≤ B) :
    PathOf (slice H (fun i => L[i]?.getD (B+1)) (fun i => R[i]?.getD (B+1)) B) k s t := by
  simp only [test, Bool.and_eq_true, List.all_eq_true, beq_iff_eq] at h
  have step := fun a b (e : H a b) => of_decide_eq_true (h.1.2 (a.2,b.2) (matchesGraph a b e))
  exact preserve (fun _ _ e => (step _ _ e).1) (fun _ _ e => (step _ _ e).2) p
    (by simpa [h.1.1.1,h.1.1.2] using budget)

private theorem mark (f : Arc → Bool) (xs : List Arc) {a : Arc}
    (ha : a ∈ xs) (ok : f a = true) : (a,true) ∈ xs.zip (xs.map f) := by
  induction xs with
  | nil => simp at ha
  | cons x xs ih =>
    simp only [List.map_cons, List.zip_cons_cons, List.mem_cons]
    rcases List.mem_cons.mp ha with e | e
    · subst x; exact .inl (by simp [ok])
    · exact .inr (ih e)

theorem PathOf.mono {G : Facts} (sub : ∀ a b, H a b → G a b)
    (p : PathOf H k s t) : PathOf G k s t := by
  induction p with
  | stop h => exact .stop h
  | step h ok _ ih => exact .step (sub _ _ h) ok ih

/-- The Boolean mask shipped with the proof tasks keeps all edges needed
    for every path within the budget, including parallel edges. -/
theorem certified_mask (arcs : List Arc) (L R : List ℕ) (keep : List Bool)
    (matchesGraph : ∀ a b, H a b → (a.2,b.2) ∈ arcs)
    (h : test arcs L R s.2 t.2 B keep = true)
    (p : PathOf H k s t) (budget : k ≤ B) :
    PathOf (fun a b => H a b ∧ ((a.2,b.2),true) ∈ arcs.zip keep) k s t := by
  have short := checked arcs L R keep matchesGraph h p budget
  apply short.mono
  rintro a b ⟨hab,le⟩
  simp only [test, Bool.and_eq_true, beq_iff_eq] at h
  rw [← h.2]
  exact ⟨hab, mark _ _ (matchesGraph _ _ hab) (decide_eq_true le)⟩

#print axioms certified_mask
#print axioms preserve
#print axioms checked
end Race.Native
