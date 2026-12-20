import LeanProfile

/-! Correctness of compiling segmented instructions. The choice of reading for
    an English phrase is outside the theorem. -/
namespace Race.Reader

inductive Form where
  | close | core | flip | keep | exterior | outside | hull | gap | regOpen | regClosed
  deriving Repr, DecidableEq

abbrev Step := Form × ℕ

def code : Step → Script
  | (.close, k) => [some (true,k)]
  | (.core, k) => [some (false,k)]
  | (.flip, _) => [none]
  | (.keep, _) => []
  | (.exterior, k) => [some (false,k),none]
  | (.outside, k) => [none,some (true,k)]
  | (.hull, k) => [some (true,k),none]
  | (.gap, k) => [none,some (false,k)]
  | (.regOpen, k) => [some (false,k),some (true,k)]
  | (.regClosed, k) => [some (true,k),some (false,k)]

variable {X : Type*} (D : Chain X)

def denote : Step → Set X → Set X
  | (.close, k), s => D.C k s
  | (.core, k), s => D.I k s
  | (.flip, _), s => sᶜ
  | (.keep, _), s => s
  | (.exterior, k), s => D.I k sᶜ
  | (.outside, k), s => (D.C k s)ᶜ
  | (.hull, k), s => D.C k sᶜ
  | (.gap, k), s => (D.I k s)ᶜ
  | (.regOpen, k), s => D.I k (D.C k s)
  | (.regClosed, k), s => D.C k (D.I k s)

theorem one (t : Step) (s : Set X) : D.act s (code t) = denote D t s := by
  rcases t with ⟨f,k⟩
  cases f <;> rfl

theorem join (s : Set X) (u v : Script) :
    D.act s (u ++ v) = D.act (D.act s v) u := by
  induction u with
  | nil => rfl
  | cons h _ ih => cases h <;> simp only [List.cons_append, Chain.act, ih]

/-- A temporal reading reverses the list of chunks, never the letters within a chunk. -/
def compile (temporal : Bool) (ts : List Step) : Script :=
  (if temporal then ts.reverse else ts).flatMap code

def read (temporal : Bool) (ts : List Step) (s : Set X) : Set X :=
  if temporal then ts.foldl (fun a t => denote D t a) s else ts.foldr (denote D) s

theorem correct (temporal : Bool) (ts : List Step) (s : Set X) :
    D.act s (compile temporal ts) = read D temporal ts s := by
  cases temporal <;> simp [compile, read] <;> induction ts generalizing s with
  | nil => rfl
  | cons t ts ih =>
    simp only [List.reverse_cons, List.flatMap_append, List.flatMap_cons, List.flatMap_nil,
      List.append_nil, List.foldl_cons, List.foldr_cons, join, one, ih]

-- Canonical definition cards exported for the classifier's class vocabulary.
def cards : List Form :=
  [.close,.core,.flip,.keep,.exterior,.outside,.hull,.gap,.regOpen,.regClosed]

def render : Option Letter → String
  | none => "0"
  | some (b,_) => if b then "k" else "-k"

#eval cards.map fun f => (toString (repr f), (code (f,1)).map render)
#print axioms correct
end Race.Reader
