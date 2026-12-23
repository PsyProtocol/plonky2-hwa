import Std

/-! Relative correctness of the CPU Merkle optimization. No cryptographic
    hardness assumptions are discharged here. See README.md for the boundary. -/
namespace CpuMerkle

abbrev Word := Fin (2^64)
abbrev State := Fin 12 → Word
abbrev Digest := Fin 4 → Word
abbrev Perm := State → State
def p : Nat := 18446744069414584321
def threshold : Nat := 2^64 - p

-- One subtraction suffices for any raw Goldilocks word.
def canon (x : Word) : Nat := if x.val < p then x.val else x.val - p

theorem canon_mod (x : Word) : canon x = x.val % p := by
  unfold canon p
  split <;> omega

theorem unique_word (x y : Word) (eq : canon x = canon y)
    (hi : threshold ≤ canon x) : x = y := by
  apply Fin.ext
  by_cases hx : x.val < p <;> by_cases hy : y.val < p <;>
    simp [canon, hx, hy] at eq hi <;>
    unfold threshold at hi <;> unfold p at * <;> omega

-- digest_from_values returns the entire scalar digest on any ambiguous limb.
def finish (packed scalar : Digest) : Digest :=
  if ∀ i, threshold ≤ canon (packed i) then
    fun i => ⟨canon (packed i), by
      have h := (packed i).isLt
      unfold canon
      split <;> omega⟩
  else scalar

theorem finish_exact (a b : Digest) (eq : ∀ i, canon (a i) = canon (b i)) :
    finish a b = b := by
  unfold finish
  split
  · rename_i hi
    funext i
    have e := unique_word _ _ (eq i) (hi i)
    have h := hi i
    apply Fin.ext
    change canon (a i) = (b i).val
    rw [← e]
    by_cases hx : (a i).val < p
    · exact if_pos hx
    · rw [canon, if_neg hx] at h
      unfold threshold at h
      unfold p at *
      omega
  · rfl

def Same (a b : State) : Prop := ∀ i, canon (a i) = canon (b i)
-- The outstanding hardware obligation applies to a single projected lane,
-- including noncanonical inputs arising after earlier permutations.
def LaneLaw (fast ref : Perm) : Prop :=
  ∀ a b, Same a b → Same (fast a) (ref b)

-- Each chunk overwrites the first n rate words, leaving the rest untouched.
structure Chunk where
  n : Fin 9
  data : Fin 8 → Word

def overwrite (s : State) (c : Chunk) : State :=
  fun i => if h : i.val < c.n.val then c.data ⟨i.val, by omega⟩ else s i

def absorb (f : Perm) : State → List Chunk → State
  | s, [] => s
  | s, c :: cs => absorb f (f (overwrite s c)) cs

theorem absorb_same {fast ref : Perm} (law : LaneLaw fast ref)
    (cs : List Chunk) (a b : State) (h : Same a b) :
    Same (absorb fast a cs) (absorb ref b cs) := by
  induction cs generalizing a b with
  | nil => exact h
  | cons c cs ih =>
    apply ih
    apply law
    intro i
    unfold overwrite
    split
    · rfl
    · exact h i

def squeeze (s : State) : Digest := fun i => s ⟨i.val, by omega⟩
def sponge (f : Perm) (cs : List Chunk) := squeeze (absorb f (fun _ => 0) cs)

theorem sponge_exact {fast ref : Perm} (law : LaneLaw fast ref) (cs : List Chunk) :
    finish (sponge fast cs) (sponge ref cs) = sponge ref cs := by
  apply finish_exact
  intro i
  exact absorb_same law cs (fun _ => 0) (fun _ => 0) (fun _ => rfl) ⟨i.val, by omega⟩

-- Full parent block [left, right] with zero capacity.
def pair (l r : Digest) : Chunk :=
  ⟨8, fun i => if h : i.val < 4 then l ⟨i.val, h⟩ else r ⟨i.val - 4, by omega⟩⟩

-- Short leaves already have their scalar hash_or_noop result.
abbrev Row := Sum Digest (List Chunk)
def leaf (hash : List Chunk → Digest) : Row → Digest
  | .inl d => d
  | .inr cs => hash cs

def parents (hash : List Chunk → Digest) : List Digest → List Digest
  | l :: r :: ds => hash [pair l r] :: parents hash ds
  | _ => []

-- Store every level, including the cap. Valid trees stop before an odd level.
def levels (hash : List Chunk → Digest) : Nat → List Digest → List (List Digest)
  | 0, ds => [ds]
  | n+1, ds => ds :: levels hash n (parents hash ds)

abbrev Oracle := Nat → List Row → List (List Digest)
def tree (hash : List Chunk → Digest) : Oracle :=
  fun depth rows => levels hash depth (rows.map (leaf hash))

-- usePacked can choose the scalar fallback for any input.
def cpu (fast ref : Perm) (usePacked : List Chunk → Bool) : Oracle :=
  tree (fun cs => if usePacked cs then finish (sponge fast cs) (sponge ref cs)
                  else sponge ref cs)

theorem tree_exact {fast ref : Perm} (law : LaneLaw fast ref) (pick : List Chunk → Bool) :
    cpu fast ref pick = tree (sponge ref) := by
  unfold cpu
  congr 1
  funext cs
  simp [sponge_exact law]

variable {Statement Witness Coins Proof : Type}

-- The prover continuation may query the tree oracle adaptively.
theorem prover_exact {fast ref : Perm} (law : LaneLaw fast ref) (pick : List Chunk → Bool)
    (prove : Oracle → Statement → Witness → Coins → Proof) :
    prove (cpu fast ref pick) = prove (tree (sponge ref)) :=
  congrArg prove (tree_exact law pick)

theorem completeness {fast ref : Perm} (law : LaneLaw fast ref) (pick : List Chunk → Bool)
    (prove : Oracle → Statement → Witness → Coins → Proof)
    (verify : Statement → Proof → Prop) (valid : Statement → Witness → Prop)
    (base : ∀ x w c, valid x w → verify x (prove (tree (sponge ref)) x w c)) :
    ∀ x w c, valid x w → verify x (prove (cpu fast ref pick) x w c) := by
  rw [prover_exact law pick prove]
  exact base

-- Soundness concerns arbitrary proofs. For fixed verifier data the verifier
-- does not consume the prover's tree oracle. Preserve the entire bad event,
-- including any verifier coins, without assuming perfect soundness.
def falseAccept (verify : Statement → Proof → Coins → Prop)
    (trueStatement : Statement → Prop) (x : Statement) (pr : Proof) (c : Coins) :=
  ¬ trueStatement x ∧ verify x pr c

theorem fixed_verifier_soundness (old new : Statement → Proof → Coins → Prop)
    (unchanged : ∀ x pr c, new x pr c ↔ old x pr c)
    (trueStatement : Statement → Prop) :
    falseAccept new trueStatement = falseAccept old trueStatement := by
  funext x pr c
  exact propext (and_congr_right fun _ => unchanged x pr c)

-- Also allow verifier data to be derived by preprocessing with the tree oracle.
-- No restriction on the supplied proof or on how it was generated.
theorem soundness {Data : Type} {fast ref : Perm} (law : LaneLaw fast ref)
    (pick : List Chunk → Bool) (preprocess : Oracle → Data)
    (verify : Data → Statement → Proof → Coins → Prop) (truth : Statement → Prop) :
    falseAccept (verify (preprocess (cpu fast ref pick))) truth =
      falseAccept (verify (preprocess (tree (sponge ref)))) truth := by
  rw [tree_exact law pick]

#print axioms fixed_verifier_soundness
#print axioms canon_mod
#print axioms completeness
#print axioms soundness
end CpuMerkle
