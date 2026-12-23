import Std

namespace CpuRounds

-- Flatten both input registers into indices 0..2*w-1. Equality of source
-- indices implies equality for arbitrary data, including repeated words.
def spec (w block side i : Nat) : Nat :=
  if block = w then side*w + i
  else (i / block % 2)*w + (i / (2*block))*(2*block) + side*block + i%block

def unpack (w side i : Nat) := i%2*w + (i/2)*2 + side

def avx2 (block side i : Nat) : Nat :=
  match block with
  | 1 => unpack 4 side i
  | 2 =>
    -- inserti128(x, low(y), 1) and permute2x128(x,y,0x31)
    let half := if side = 0 then (if i < 2 then 0 else 2)
                else (0x31 / 16^(i/2)) % 4
    half * 2 + i%2
  | _ => side*4+i

def avx512 (block side i : Nat) : Nat :=
  match block with
  | 1 => unpack 8 side i
  | 2 =>
    let a := #[0,1,8,9,4,5,12,13]
    let b := #[2,3,10,11,6,7,14,15]
    (if side = 0 then a else b)[i]?.getD 16
  | 4 =>
    let imm := if side = 0 then 0x44 else 0xee
    (i/4)*8 + ((imm / 4^(i/2)) % 4)*2 + i%2
  | _ => side*8+i

theorem interleave2 : ∀ b : Fin 3, ∀ side : Fin 2, ∀ i : Fin 4,
    avx2 (2^b.val) side.val i.val = spec 4 (2^b.val) side.val i.val := by decide

theorem interleave512 : ∀ b : Fin 4, ∀ side : Fin 2, ∀ i : Fin 8,
    avx512 (2^b.val) side.val i.val = spec 8 (2^b.val) side.val i.val := by decide

-- Recombination in mds_layer_lanes. Each half includes a circulant
-- row of weight 256, a diagonal coefficient at most 8 and one constant.
abbrev B : Nat := 4294967296
abbrev M : Nat := 18446744073709551616
abbrev P : Nat := 18446744069414584321

def combine (l h : Nat) :=
  let a := l + (h/B*B - h/B)
  let z := (a + h%B*B) % M
  z + (if z < a then B-1 else 0)

theorem combine_exact (l h : Nat) (hl : l ≤ 265*(B-1)) (hh : h ≤ 265*(B-1)) :
    l + (h/B*B - h/B) < 2^42 ∧ combine l h < M ∧
    combine l h % P = (l + h*B) % P := by
  unfold combine
  dsimp only
  unfold B P M at *
  have bound : h % 4294967296 * 4294967296 < 18446744073709551616 := by
    have h0 := Nat.mod_lt h (show 0 < 4294967296 by decide)
    omega
  split
  · refine ⟨by omega, by omega, ?_⟩
    refine Eq.trans (Nat.add_mul_mod_self_right _ (h / B + 1) P).symm ?_
    apply congrArg (fun n => n % P)
    unfold P B
    omega
  · refine ⟨by omega, by omega, ?_⟩
    refine Eq.trans (Nat.add_mul_mod_self_right _ (h / B) P).symm ?_
    apply congrArg (fun n => n % P)
    unfold P B
    omega

-- Fold the next round constant into the previous MDS output. Model
-- operations on residues. The last MDS adds zero (identity on residues).
abbrev State := Fin 12 → Nat
structure Round where
  full : Bool
  constants : State

def add (s k : State) : State := fun i => (s i + k i) % P
def box (x : Nat) : Nat :=
  let x2 := x*x % P
  let x4 := x2*x2 % P
  let x3 := x*x2 % P
  x3*x4 % P

theorem box_exact (x : Nat) : box x = x^7 % P := by
  unfold box
  dsimp only
  have h : x * (x*x % P) % P = x * (x*x) % P := by
    rw [Nat.mul_mod x (x*x % P) P, Nat.mod_mod, ← Nat.mul_mod]
  rw [h, ← Nat.mul_mod (x*x) (x*x) P, ← Nat.mul_mod]
  simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul, Nat.mul_assoc]

def body (mds : State → State) (full : Bool) (s : State) : State :=
  mds (fun i => if full || i.val == 0 then box (s i) else s i)

def ordinary (mds : State → State) : List Round → State → State
  | [], s => s
  | r::rs, s => ordinary mds rs (body mds r.full (add s r.constants))

abbrev Batch (w : Nat) := Fin 12 → Fin w → Nat
def lane {w : Nat} (s : Batch w) (j : Fin w) : State := fun i => s i j

def folded {w : Nat} (mds : State → State) : Bool → List Round → Batch w → Batch w
  | full, [], s => fun i j => body mds full (lane s j) i
  | full, r::rs, s => folded mds r.full rs
      (fun i j => add (body mds full (lane s j)) r.constants i)

theorem folded_lane {w : Nat} (mds : State → State) (rs : List Round)
    (s : Batch w) (full : Bool) (j : Fin w) :
    lane (folded mds full rs s) j = ordinary mds rs (body mds full (lane s j)) := by
  induction rs generalizing full s with
  | nil => rfl
  | cons r rs ih =>
    rw [folded, ordinary, ih]
    rfl

def rounds (constants : Nat → State) := (List.range 30).map fun i =>
  Round.mk (decide (i < 4 ∨ 26 ≤ i)) (constants i)

def packed {w : Nat} (mds : State → State) : List Round → Batch w → Batch w
  | [], s => s
  | r::rs, s => folded mds r.full rs (fun i j => add (lane s j) r.constants i)

theorem schedule {w : Nat} (mds : State → State) (rs : List Round)
    (s : Batch w) (j : Fin w) :
    lane (packed mds rs s) j = ordinary mds rs (lane s j) := by
  cases rs with
  | nil => rfl
  | cons r rs =>
    rw [packed, folded_lane, ordinary]
    rfl

theorem poseidon30 {w : Nat} (mds : State → State) (constants : Nat → State)
    (s : Batch w) (j : Fin w) :
    lane (packed mds (rounds constants) s) j =
      ordinary mds (rounds constants) (lane s j) :=
  schedule mds (rounds constants) s j

#print axioms box_exact
#print axioms poseidon30
#print axioms interleave2
#print axioms interleave512
#print axioms combine_exact
#print axioms schedule
end CpuRounds
