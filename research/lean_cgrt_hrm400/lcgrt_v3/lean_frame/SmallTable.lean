import Reply

/-! A compressed finite model certificate, independent of the universal construction.
Rows store the first positive level at which a point becomes accessible. -/
namespace Race.Table
open Frame Block
variable {m : ℕ}
abbrev Matrix (m : ℕ) := Fin m → Fin m → ℕ
abbrev Values (m : ℕ) := ℕ → Fin m → Bool

def Law (d : Matrix m) : Prop :=
  ∀ p q r, d p r ≤ max (d p q) (d q r)

instance (d : Matrix m) : Decidable (Law d) := by unfold Law; infer_instance

def edge (d : Matrix m) (k : ℕ) (p q : Fin m) := p = q ∨ 0 < k ∧ d p q ≤ k

instance (d : Matrix m) (k : ℕ) (p q : Fin m) : Decidable (edge d k p q) := by
  unfold edge; infer_instance

theorem trans {d : Matrix m} (h : Law d) {k : ℕ} {p q r : Fin m}
    (a : edge d k p q) (b : edge d k q r) : edge d k p r := by
  rcases a with rfl|⟨g,u⟩
  · exact b
  rcases b with rfl|⟨_,v⟩
  · exact .inr ⟨g,u⟩
  exact .inr ⟨g,(h p q r).trans (max_le u v)⟩

@[instance_reducible] def top (d : Matrix m) (k : ℕ) : TopologicalSpace (Fin m) where
  IsOpen s := ∀ p ∈ s, ∀ q, edge d k p q → q ∈ s
  isOpen_univ := fun _ _ _ _ => Set.mem_univ _
  isOpen_inter := fun _ _ ha hb i hi j hj => ⟨ha i hi.1 j hj,hb i hi.2 j hj⟩
  isOpen_sUnion := by
    intro family hf i hi j hj
    obtain ⟨u,hu,hiu⟩ := Set.mem_sUnion.mp hi
    exact Set.mem_sUnion.mpr ⟨u,hu,hf u hu i hiu j hj⟩

def space (d : Matrix m) : Chain (Fin m) where
  top := top d
  disc := by
    rintro s p h q (rfl|⟨e,_⟩)
    · exact h
    · omega
  nested := by
    rintro i j h s o p hp q (rfl | ⟨a,b⟩)
    · exact hp
    · exact o p hp q (.inr ⟨a.trans_le h,b.trans h⟩)

theorem atC {d : Matrix m} (h : Law d) (k : ℕ) (s : Set (Fin m)) (p : Fin m) :
    p ∈ (space d).C k s ↔ ∃ q, edge d k p q ∧ q ∈ s := by
  rw [Chain.C, @mem_closure_iff _ ((space d).top k)]
  constructor
  · exact fun a => a {q | edge d k p q} (fun _ e _ b => trans h e b) (.inl rfl)
  · rintro ⟨q,e,t⟩ u o b
    exact ⟨q,o p b q e,t⟩

theorem atI {d : Matrix m} (h : Law d) (k : ℕ) (s : Set (Fin m)) (p : Fin m) :
    p ∈ (space d).I k s ↔ ∀ q, edge d k p q → q ∈ s := by
  have f := atC h k sᶜ p
  unfold Chain.C at f
  rw [@closure_compl _ ((space d).top k)] at f
  change p ∈ @interior _ ((space d).top k) s ↔ _
  simpa [not_or] using not_congr f

def bits (d : Matrix m) (v : Fin m → Bool) : Word → Fin m → Bool
  | [], p => v p
  | (true,k)::w, p => decide (∃ q, edge d k p q ∧ bits d v w q = true)
  | (false,k)::w, p => decide (∀ q, edge d k p q → bits d v w q = true)

def sets (v : Values m) := fun i => {p | v i p = true}

theorem correct {d : Matrix m} (h : Law d) (v : Values m) (i : ℕ) (w : Word) (p : Fin m) :
    p ∈ (space d).run w (sets v i) ↔ bits d (v i) w p = true := by
  induction w generalizing p with
  | nil => rfl
  | cons a w ih =>
    rcases a with ⟨_ | _,k⟩
    · rw [Chain.interior_cons,atI h,bits,decide_eq_true_iff]
      simp only [ih]
    · rw [Chain.closure_cons,atC h,bits,decide_eq_true_iff]
      simp only [ih]

def sub (d : Matrix m) (v : Values m) (x y : Term) : Bool :=
  decide (∀ p, bits d (v x.2) x.1 p = true → bits d (v y.2) y.1 p = true)

theorem subset {d : Matrix m} (h : Law d) (v : Values m) (x y : Term) :
    sub d v x y = true ↔ eval (space d).sys (sets v) x ⊆ eval (space d).sys (sets v) y := by
  simp only [sub,decide_eq_true_iff]
  constructor
  · intro e p m
    exact (correct h _ _ _ _).mpr (e p ((correct h _ _ _ _).mp m))
  · intro e p m
    exact (correct h _ _ _ _).mp (e ((correct h _ _ _ _).mpr m))

theorem refute (d : Matrix m) (v : Values m) (rs : Rules) (a b : Term)
    (h : Law d) (ok : rs.all (fun (x,y) => sub d v x y) && !(sub d v a b)) :
    Witness (space d) (sets v) (facts rs) a b := by
  simp only [List.all_eq_true,Bool.and_eq_true,Bool.not_eq_true'] at ok
  exact ⟨fun x y e => (subset h v x y).mp (ok.1 (x,y) e),fun g => Bool.false_ne_true (ok.2.symm.trans ((subset h v a b).mpr g))⟩

def matrix (m : ℕ) (rows : List (List ℕ)) : Matrix m :=
  fun p q => ((rows[p.val]?).getD [])[q.val]?.getD 0

def values (m : ℕ) (masks : List ℕ) : Values m :=
  fun i p => (masks[i]?.getD 0).testBit p.val

#print axioms refute
end Race.Table
