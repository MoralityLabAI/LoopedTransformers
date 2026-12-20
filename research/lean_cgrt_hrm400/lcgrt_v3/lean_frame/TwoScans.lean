import Scans
namespace Race.Frame
noncomputable section

variable {i j : ℕ} {u v : Word}

theorem probe_keep (t : ℕ) (h : peak true v ≤ peak true u) :
    probe (t+1) (u ++ v) = probe (t+1) u := by
  by_cases e : t+1 ≤ peak false u
  · exact probe_block u v e (Nat.succ_pos _)
  · have a := probe_pre (t+1) u v
    have b := probe_small (t+1) (u ++ v)
    rw [peak_append] at b
    rw [probe_open u (by omega : peak false u < t+1)] at a ⊢
    omega

theorem probe_increases (w : Word) {l k : ℕ} (e : l ≤ k) :
    probe l w ≤ probe k w := by
  induction w with
  | nil => exact le_rfl
  | cons a w ih =>
    rcases a with ⟨_ | _,t⟩
    · simp only [probe]; split <;> split <;> omega
    · simp only [probe]; omega

def FitsScan (i j : ℕ) (f : Scan i j) (w : Word) :=
  peak false w = i ∧ peak true w = j ∧ ∀ t, probe (t+1) w = f.get t

theorem scanExists (i j : ℕ) (f : Scan i j) : ∃ w, FitsScan i j f w := by
  induction i generalizing j with
  | zero =>
    refine ⟨[(true,j)],by simp [peak],by simp [peak],fun t => ?_⟩
    simp [probe,f.tail t (Nat.zero_le _)]
  | succ i ih =>
    induction j with
    | zero =>
      refine ⟨[(false,i+1)],by simp [peak],by simp [peak],fun t => ?_⟩
      simp [probe,Nat.eq_zero_of_le_zero (f.le t)]
    | succ j prev =>
      rcases Scan.choice f with ⟨p,rfl⟩ | ⟨p,rfl⟩
      · obtain ⟨w,a,b,d⟩ := ih _ p
        refine ⟨w ++ [(false,i+1)],by simp [peak,a],by simp [peak,b],fun t => ?_⟩
        rw [probe_keep t (by simp [peak]),d]
        rfl
      · obtain ⟨w,a,b,d⟩ := prev p
        refine ⟨w ++ [(true,j+1)],by simp [peak,a],by simp [peak,b],fun t => ?_⟩
        simp only [Scan.lastC]
        split
        · next ht => rw [probe_block _ _ (by omega : t+1 ≤ peak false w) (Nat.succ_pos _),d]
        · next ht =>
          rw [probe_open _ (by simp [peak,a]; omega : peak false (w ++ [(true,j+1)]) < t+1)]
          simp [peak,b]

def build {i j : ℕ} (f g : Scan i j) : Word :=
  (scanExists i j f).choose ++ (scanExists i j g).choose.reverse

theorem build_left (f g : Scan i j) : FitsScan i j f (build f g) := by
  obtain ⟨a,b,h⟩ := (scanExists i j f).choose_spec
  obtain ⟨c,d,_⟩ := (scanExists i j g).choose_spec
  refine ⟨by simp [build,a,c],by simp [build,b,d],?_⟩
  intro t
  exact (probe_keep t (by simp [b,d] :
    peak true (scanExists i j g).choose.reverse ≤ peak true (scanExists i j f).choose)).trans (h _)

theorem build_right (f g : Scan i j) : FitsScan i j g (build f g).reverse := by
  rw [show (build f g).reverse = build g f by simp [build]]
  exact build_left _ _

theorem from_word (w : Word) (a : peak false w = i) (b : peak true w = j) :
    ∃ f : Scan i j, FitsScan i j f w :=
  ⟨⟨fun t => probe (t+1) w,fun _ _ h => probe_increases w (Nat.succ_le_succ h),
    fun t ht => (probe_open w (by omega : peak false w < t+1)).trans b⟩,a,b,fun _ => rfl⟩

theorem sameFront {f : Scan i j} (p : FitsScan i j f u) (q : FitsScan i j f v)
    (l k : ℕ) (hl : 0 < l) (hk : 0 < k) :
    front false l k u ↔ front false l k v := by
  obtain ⟨l,rfl⟩ := Nat.exists_eq_succ_of_ne_zero hl.ne'
  rw [probe_spec _ _ _ hk,probe_spec _ _ _ hk,p.2.2,q.2.2]

theorem recover {f g : Scan i j} (p : FitsScan i j f u) (q : FitsScan i j g v)
    (e : ∀ l k, 0 < l → 0 < k → (front false l k u ↔ front false l k v)) : f = g := by
  ext t
  have r (k : ℕ) (h : 0 < k) : k ≤ f.get t ↔ k ≤ g.get t := by
    rw [← p.2.2,← q.2.2,← probe_spec _ _ _ h,← probe_spec _ _ _ h]
    exact e _ _ (Nat.succ_pos _) h
  have := r (f.get t)
  have := r (g.get t)
  omega

end
end Race.Frame
