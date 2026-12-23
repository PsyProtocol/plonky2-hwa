import CpuTables
import CpuRounds
import CpuMerkle
/-! Run with check_sparse.py. The generated module contains only numeric tables.
    Expressions use natural representatives. Reduce modulo p at each S-box
    input and at the output, since all intervening maps are affine. -/
namespace CpuSparse
abbrev p : Nat := 18446744069414584321
abbrev Env := List Nat
abbrev Form := Nat × List Nat
abbrev I := Fin 12
abbrev State (α : Type) := I → α

def dot : Env → List Nat → Nat
  | x::xs, a::as => x*a + dot xs as
  | _, _ => 0

def eval (e : Env) (a : Form) := a.1 + dot e a.2

def plus : List Nat → List Nat → List Nat
  | [], b => b
  | a, [] => a
  | a::as, b::bs => (a+b)::plus as bs

theorem dot_plus (e a b : List Nat) : dot e (plus a b) = dot e a + dot e b := by
  induction e generalizing a b with
  | nil => simp [dot]
  | cons x xs ih =>
    cases a <;> cases b <;> simp [dot, plus, ih, Nat.mul_add]
    omega

theorem dot_scale (e a : List Nat) (k : Nat) :
    dot e (a.map (k * ·)) = k * dot e a := by
  induction e generalizing a with
  | nil => simp [dot]
  | cons x xs ih =>
    cases a <;> simp [dot, ih, Nat.mul_add, Nat.mul_left_comm]

def norm (a : Form) : Form := (a.1 % p, a.2.map (· % p))

theorem dot_norm (e a : List Nat) :
    dot e (a.map (· % p)) % p = dot e a % p := by
  induction e generalizing a with
  | nil => rfl
  | cons x xs ih =>
    cases a with
    | nil => rfl
    | cons y ys =>
      simp only [List.map_cons, dot]
      rw [Nat.add_mod, ih, Nat.mul_mod x (y%p), Nat.mod_mod, ← Nat.mul_mod, ← Nat.add_mod]

theorem equal_mod (e : Env) {a b : Form} (h : norm a = norm b) :
    eval e a % p = eval e b % p := by
  have aux (f : Form) : eval e (norm f) % p = eval e f % p := by
    simp only [eval, norm]
    rw [Nat.add_mod, Nat.mod_mod, dot_norm, ← Nat.add_mod]
  rw [← aux a, ← aux b, h]

-- A shared description of the linear maps for concrete and symbolic execution.
class Ops (α : Type) where
  lit : Nat → α
  add : α → α → α
  mul : Nat → α → α
open Ops
instance : Ops Nat := ⟨id, Nat.add, Nat.mul⟩
instance : Ops Form where
  lit c := (c, [])
  add a b := (a.1+b.1, plus a.2 b.2)
  mul k a := (k*a.1, a.2.map (k * ·))

@[simp] theorem eval_lit (e : Env) (c : Nat) : eval e (lit c) = (lit c : Nat) := by
  change c + dot e [] = c
  cases e <;> simp [dot]

@[simp] theorem eval_add (e : Env) (a b : Form) :
    eval e (add a b) = add (eval e a) (eval e b) := by
  change a.1 + b.1 + dot e (plus a.2 b.2) = eval e a + eval e b
  rw [dot_plus]
  unfold eval
  omega

@[simp] theorem eval_mul (e : Env) (k : Nat) (a : Form) :
    eval e (mul k a) = mul k (eval e a) := by
  change k*a.1 + dot e (a.2.map (k * ·)) = k * eval e a
  rw [dot_scale, ← Nat.mul_add]
  rfl

def sum {α} [Ops α] (f : I → α) := (List.finRange 12).foldr (fun i t => add (f i) t) (lit 0)

theorem eval_sum (e : Env) (f : I → Form) :
    eval e (sum f) = sum (fun i => eval e (f i)) := by
  unfold sum
  generalize List.finRange 12 = is
  induction is with
  | nil => exact eval_lit e 0
  | cons i is ih => simp only [List.foldr_cons, eval_add, ih]

-- Force row evaluation once per step when checking the closed tables.
def tab (s : State Form) : Array Form := Array.ofFn s
def read (a : Array Form) : State Form := fun i => a[i.val]!

theorem read_tab (s : State Form) : read (tab s) = s := by
  funext i
  simp [read, tab, getElem!_pos, i.isLt]

variable {α : Type} [Ops α]

def dense (s : State α) : State α := fun i =>
  add (sum fun j => mul circ[(j.val+12-i.val)%12]! (s j)) (mul diag[i.val]! (s i))

def init (s : State α) : State α :=
  let a := fun i : I => add (s i) (lit firstK[i.val]!)
  fun i => if i = 0 then a 0 else
    sum fun j => if j = 0 then lit 0 else mul initial[(j.val-1)*11+i.val-1]! (a j)

def sparse (r : Nat) (s : State α) : State α :=
  let a := add (s 0) (lit partialK[r]!)
  fun i => if i = 0 then
    add (mul (circ[0]! + diag[0]!) a)
      (sum fun j => if j = 0 then lit 0 else mul hats[r*11+j.val-1]! (s j))
  else add (s i) (mul vs[r*11+i.val-1]! a)

def constants (r : Nat) (s : State α) : State α :=
  fun i => add (s i) (lit roundK[(4+r)*12+i.val]!)

def value (e : Env) (s : State Form) : State Nat := fun i => eval e (s i)

theorem eval_init (e : Env) (s : State Form) : value e (init s) = init (value e s) := by
  funext i
  simp [value, init, apply_ite (eval e), eval_sum]

theorem eval_dense (e : Env) (s : State Form) : value e (dense s) = dense (value e s) := by
  funext i
  simp [value, dense, eval_sum]

theorem eval_sparse (e : Env) (s : State Form) (r : Nat) :
    value e (sparse r s) = sparse r (value e s) := by
  funext i
  simp [value, sparse, apply_ite (eval e), eval_sum]

theorem eval_constants (e : Env) (s : State Form) (r : Nat) :
    value e (constants r s) = constants r (value e s) := by
  funext i
  simp [value, constants]

-- A new leading variable holds the shared S-box output. Older variables
-- move one position to the right without changing their evaluated values.
def fresh (s : State Form) : State Form := fun i =>
  if i = 0 then (0,[1]) else ((s i).1, 0::(s i).2)

def replace0 (s : State Nat) (z : Nat) : State Nat := fun i => if i = 0 then z else s i

theorem eval_fresh (e : Env) (s : State Form) (z : Nat) :
    value (z::e) (fresh s) = replace0 (value e s) z := by
  funext i
  by_cases h : i = 0
  · cases e <;> simp [value, fresh, eval, dot, replace0, h]
  · simp [value, fresh, eval, dot, replace0, h]

def residues (s : State Nat) : State Nat := fun i => s i % p

def standard (box : Nat → Nat) : List Nat → State Nat → State Nat
  | [], s => residues s
  | r::rs, s =>
    let a := constants r s
    standard box rs (dense (replace0 a (box (a 0 % p))))

def optimized (box : Nat → Nat) : List Nat → State Nat → State Nat
  | [], s => residues s
  | r::rs, s => optimized box rs (sparse r (replace0 s (box (s 0 % p))))

def check : List Nat → Array Form → Array Form → Bool
  | [], a, b => decide (∀ i, norm (read a i) = norm (read b i))
  | r::rs, a, b =>
    let t := constants r (read a)
    decide (norm (t 0) = norm (read b 0)) &&
      check rs (tab (dense (fresh t))) (tab (sparse r (fresh (read b))))

theorem check_sound (box : Nat → Nat) (rs : List Nat) (a b : State Form)
    (e : Env) (ok : check rs (tab a) (tab b) = true) :
    standard box rs (value e a) = optimized box rs (value e b) := by
  induction rs generalizing a b e with
  | nil =>
    simp only [check, read_tab, decide_eq_true_eq] at ok
    funext i
    exact equal_mod e (ok i)
  | cons r rs ih =>
    simp only [check, Bool.and_eq_true, decide_eq_true_eq, read_tab] at ok
    have same : value e (constants r a) 0 % p = value e b 0 % p := equal_mod e ok.1
    rw [eval_constants] at same
    have next := ih _ _ (box (value e b 0 % p)::e) ok.2
    rw [eval_dense, eval_sparse, eval_fresh, eval_fresh, eval_constants] at next
    rw [standard, optimized, same]
    exact next

def vars : State Form := fun i => (0, List.replicate i.val 0 ++ [1])

theorem dot_unit (e : Env) (n : Nat) :
    dot e (List.replicate n 0 ++ [1]) = e[n]?.getD 0 := by
  induction n generalizing e with
  | zero =>
    cases e with
    | nil => rfl
    | cons x xs => cases xs <;> simp [dot]
  | succ n ih =>
    cases e <;> simp [List.replicate_succ, dot, ih]

theorem eval_vars (s : State Nat) : value (List.ofFn s) vars = s := by
  funext i
  simp only [value, vars, eval, dot_unit, Nat.zero_add]
  rw [List.getElem?_eq_getElem (by simp [i.isLt]), List.getElem_ofFn]
  rfl

theorem tables_ok : check (List.range 22) (tab vars) (tab (init vars)) = true := by
  native_decide

theorem partial_rounds (box : Nat → Nat) (s : State Nat) :
    standard box (List.range 22) s = optimized box (List.range 22) (init s) := by
  have eq := check_sound box _ _ _ (List.ofFn s) tables_ok
  rw [eval_init, eval_vars] at eq
  exact eq

-- Relate delayed modular reduction to the folded schedule of CpuRounds.
def sbox (x : Nat) := x^7 % p
def fieldMds (s : State Nat) := residues (dense s)

theorem scale_mod (k x : Nat) : (k * (x % p)) % p = k * x % p := by
  rw [Nat.mul_mod k (x%p), Nat.mod_mod, ← Nat.mul_mod]

theorem sum_mod (a b : State Nat) (eq : ∀ i, a i % p = b i % p) :
    sum a % p = sum b % p := by
  unfold sum
  generalize List.finRange 12 = is
  induction is with
  | nil => rfl
  | cons i is ih =>
    simp only [List.foldr_cons]
    change (a i + _) % p = (b i + _) % p
    rw [Nat.add_mod, eq i, ih, ← Nat.add_mod]

theorem dense_mod (s : State Nat) : fieldMds (residues s) = fieldMds s := by
  funext i
  unfold fieldMds residues dense
  change (sum _ + _ * (s i % p)) % p = (sum _ + _ * s i) % p
  rw [Nat.add_mod, scale_mod, Nat.add_mod (sum _) (_ * s i)]
  congr 2
  exact sum_mod _ _ (fun _ => scale_mod _ _)

def round (full : Bool) (r : Nat) : CpuRounds.Round :=
  ⟨full, fun i => roundK[r*12+i.val]!⟩
def partialRound (r : Nat) := round false (4+r)

theorem body_eq (r : Nat) (s : State Nat) :
    let a := constants r s
    fieldMds (replace0 a (sbox (a 0 % p))) =
    CpuRounds.body fieldMds false (CpuRounds.add (residues s) (partialRound r).constants) := by
  dsimp only
  rw [← dense_mod (replace0 _ _)]
  apply congrArg fieldMds
  have h : CpuRounds.add (residues s) (partialRound r).constants =
      residues (constants r s) := by
    funext j
    simp only [CpuRounds.add, residues, partialRound, round, constants]
    generalize roundK[(4+r)*12+j.val]! = k
    change (s j % p + k) % p = (s j + k) % p
    rw [Nat.add_mod (s j % p), Nat.mod_mod, ← Nat.add_mod]
  rw [h]
  funext i
  by_cases hi : i = 0
  · subst i
    simp [residues, replace0, CpuRounds.box_exact, sbox, p, CpuRounds.P]
  · have hn : i.val ≠ 0 := fun e => hi (Fin.ext e)
    simp [residues, replace0, hi, hn]

theorem standard_eq (rs : List Nat) (s : State Nat) :
    standard sbox rs s = CpuRounds.ordinary fieldMds (rs.map partialRound) (residues s) := by
  induction rs generalizing s with
  | nil => rfl
  | cons r rs ih =>
    rw [standard, ih, List.map_cons, CpuRounds.ordinary]
    exact congrArg (CpuRounds.ordinary fieldMds (rs.map partialRound)) (body_eq r s)

def full (start : Nat) := (List.range 4).map fun i => round true (start+i)
def allRounds := full 0 ++ ((List.range 22).map partialRound ++ full 26)

theorem append_rounds (xs ys : List CpuRounds.Round) (s : State Nat) :
    CpuRounds.ordinary fieldMds (xs ++ ys) s =
    CpuRounds.ordinary fieldMds ys (CpuRounds.ordinary fieldMds xs s) := by
  induction xs generalizing s with
  | nil => rfl
  | cons r rs ih => rw [List.cons_append, CpuRounds.ordinary, CpuRounds.ordinary, ih]

theorem normalized (rs : List CpuRounds.Round) (s : State Nat) (h : residues s = s) :
    residues (CpuRounds.ordinary fieldMds rs s) = CpuRounds.ordinary fieldMds rs s := by
  induction rs generalizing s with
  | nil => exact h
  | cons r rs ih =>
    rw [CpuRounds.ordinary]
    apply ih
    funext i
    exact Nat.mod_mod _ _

def densePerm (s : State Nat) := CpuRounds.ordinary fieldMds allRounds (residues s)
def sparsePerm (s : State Nat) :=
  let a := CpuRounds.ordinary fieldMds (full 0) (residues s)
  CpuRounds.ordinary fieldMds (full 26) (optimized sbox (List.range 22) (init a))

theorem poseidon_equivalent (s : State Nat) : densePerm s = sparsePerm s := by
  have h : residues (residues s) = residues s := funext fun _ => Nat.mod_mod _ _
  simp only [densePerm, sparsePerm, allRounds]
  rw [append_rounds, append_rounds, ← partial_rounds, standard_eq, normalized _ _ h]

theorem packed_equivalent {w : Nat} (s : CpuRounds.Batch w) (j : Fin w) :
    CpuRounds.lane (CpuRounds.packed fieldMds allRounds (fun i k => s i k % p)) j =
    sparsePerm (CpuRounds.lane s j) := by
  rw [CpuRounds.schedule]
  exact poseidon_equivalent (CpuRounds.lane s j)

#print axioms packed_equivalent

-- The two executable implementations may return different representatives.
-- Their individual refinement obligations are explicit hypotheses here.
def words (s : CpuMerkle.State) : State Nat := fun i => CpuMerkle.canon (s i)
def Implements (f : CpuMerkle.Perm) (model : State Nat → State Nat) :=
  ∀ x, words (f x) = model (words x)

theorem lane_law {fast ref : CpuMerkle.Perm}
    (hf : Implements fast densePerm) (hr : Implements ref sparsePerm) :
    CpuMerkle.LaneLaw fast ref := by
  intro a b same
  have eq : words a = words b := funext same
  have out : words (fast a) = words (ref b) := by
    rw [hf a, hr b, eq]
    exact poseidon_equivalent (words b)
  exact fun i => congrFun out i

theorem merkle_equivalent {fast ref : CpuMerkle.Perm}
    (hf : Implements fast densePerm) (hr : Implements ref sparsePerm)
    (pick : List CpuMerkle.Chunk → Bool) :
    CpuMerkle.cpu fast ref pick = CpuMerkle.tree (CpuMerkle.sponge ref) :=
  CpuMerkle.tree_exact (lane_law hf hr) pick

#print axioms merkle_equivalent
#print axioms poseidon_equivalent
#print axioms check_sound
#print axioms partial_rounds
end CpuSparse
