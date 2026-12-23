import Std

/-! Equivalence to the existing scalar radix-2 transform. All arithmetic
    equalities are on words, including noncanonical Goldilocks inputs. -/
namespace CpuFft
set_option maxHeartbeats 4000000
abbrev W := BitVec 64
def eps : W := 0xffffffff
def p : BitVec 65 := 0xffffffff00000001

-- Model the two overflowing_add / overflowing_sub operations in fft_pair.rs.
def rawAdd (x y : W) :=
  let s := x + y
  let a := s + (if s < x then eps else 0)
  a + (if a < s then eps else 0)

def rawSub (x y : W) :=
  let d := x - y
  let b := if x < y then eps else 0
  (d - b) - (if d < b then eps else 0)

-- Independent widened integer specification, preserving scalar representatives.
def down (x : BitVec 65) := if x ≥ 0x10000000000000000 then x - p else x
def up (x : BitVec 65) := if x.slt 0 then x + p else x
def scalarAdd (x y : W) := (down (down (x.zeroExtend 65 + y.zeroExtend 65))).truncate 64
def scalarSub (x y : W) := (up (up (x.zeroExtend 65 - y.zeroExtend 65))).truncate 64

theorem add_eq (x y : W) : rawAdd x y = scalarAdd x y := by
  unfold scalarAdd rawAdd down eps p
  bv_decide

theorem sub_eq (x y : W) : rawSub x y = scalarSub x y := by
  unfold scalarSub rawSub up eps p
  bv_decide

-- A read of the left input, right input, twiddle index, and output half.
abbrev Read := Nat × Nat × Nat × Bool
def scalar (h i : Nat) : Read :=
  let j := i % h
  let a := i / (2*h) * (2*h) + j
  (a, a+h, j, decide (i % (2*h) ≥ h))

-- Interleave two width-w registers by h-element chunks. The first
-- interleave gathers operands, the second scatters the two outputs.
def zipIndex (w h i : Nat) :=
  i / w * h + (i % w / h % 2) * w + i % w / (2*h) * (2*h) + i % h

def small (w h i : Nat) : Read :=
  let k := zipIndex w h i
  let j := k % w
  (zipIndex w h j, zipIndex w h (w+j), j % h, decide (k ≥ w))

def SmallSize (w h : Nat) : Prop :=
  (w = 4 ∧ (h = 1 ∨ h = 2)) ∨ (w = 8 ∧ (h = 1 ∨ h = 2 ∨ h = 4))

theorem small_eq (w h i : Nat) (s : SmallSize w h) (bound : i < 2*w) :
    small w h i = scalar h i := by
  suffices ∀ j : Fin (2*w), small w h j.val = scalar h j.val from this ⟨i, bound⟩
  rcases s with ⟨rfl, rfl | rfl⟩ | ⟨rfl, rfl | rfl | rfl⟩ <;> decide

-- Packed rows of k vectors per half. A vector at offset q uses the
-- corresponding twiddle vector, preserving the lane within that vector.
def wide (w k i : Nat) : Read :=
  let q := i / w
  let j := q % k * w + i % w
  (j, j + k*w, j, decide (q ≥ k))

theorem wide_eq (w k i : Nat) (s : w = 4 ∨ w = 8) (bound : i < 2*(k*w)) :
    wide w k i = scalar (k*w) i := by
  have q : i / w < 2*k := by rcases s with rfl | rfl <;> omega
  have hz : i / (2*(k*w)) = 0 := Nat.div_eq_of_lt bound
  have hi : i % (2*(k*w)) = i := Nat.mod_eq_of_lt bound
  simp only [wide, scalar, hz, hi, Nat.zero_mul, Nat.zero_add, Prod.mk.injEq, decide_eq_decide]
  by_cases hh : i / w < k
  · rw [Nat.mod_eq_of_lt hh, Nat.mod_eq_of_lt (show i < k*w by rcases s with rfl | rfl <;> omega)]
    rcases s with rfl | rfl <;> omega
  · rw [Nat.mod_eq_sub_mod (Nat.le_of_not_gt hh), Nat.mod_eq_of_lt (show i/w-k < k by omega),
        Nat.mod_eq_sub_mod (show k*w ≤ i by rcases s with rfl | rfl <;> omega),
        Nat.mod_eq_of_lt (show i-k*w < k*w by omega)]
    rcases s with rfl | rfl <;> omega

-- Each stage uses blocks of two registers or two rows of k registers.
-- The sequence may start after any number of skipped zero-factor stages.
abbrev Data := Nat → W
structure Stage where
  w : Nat
  h : Nat
  size : SmallSize w h ∨ ((w = 4 ∨ w = 8) ∧ ∃ k, k > 0 ∧ h = k*w)
  roots : Data

def block (s : Stage) := if s.h < s.w then 2*s.w else 2*s.h

def packed (s : Stage) (j : Nat) :=
  if s.h < s.w then small s.w s.h j else wide s.w (s.h / s.w) j

theorem index_eq (s : Stage) (i : Nat) :
    packed s (i % block s) = scalar s.h (i % block s) := by
  obtain ⟨w, h, size, roots⟩ := s
  simp only [packed, block]
  rcases size with sm | ⟨width, k, pos, rfl⟩
  · have lt : h < w := by unfold SmallSize at sm; omega
    rw [if_pos lt, if_pos lt]
    exact small_eq _ _ _ sm (Nat.mod_lt _ (by unfold SmallSize at sm; omega))
  · have le : w ≤ k*w := by rcases width with rfl | rfl <;> omega
    rw [if_neg (Nat.not_lt_of_le le), if_neg (Nat.not_lt_of_le le),
        Nat.mul_div_cancel _ (show 0 < w by omega)]
    exact wide_eq _ _ _ width (Nat.mod_lt _ (by omega))

-- In a fused group let m = 2^t and stride = 2^p₀. A row with bit t
-- clear has a = 2*q*m + b, b < m. The same offset j within either row
-- gives the low and high vector and the same twiddle b*stride+j.
theorem fused_offsets (q m b stride j : Nat) (hb : b < m) (hj : j < stride) :
    let a := 2*q*m + b
    let half := m*stride
    let x := a*stride+j
    let tw := b*stride+j
    x = 2*q*half + tw ∧ x + half = (a+m)*stride+j ∧
      tw < half ∧ x % half = tw := by
  dsimp
  have lt : b*stride+j < m*stride := by
    have step := Nat.mul_le_mul_right stride (show b+1 ≤ m by omega)
    rw [Nat.add_mul, Nat.one_mul] at step
    omega
  rw [Nat.add_mul (2*q*m) b, Nat.mul_assoc (2*q) m stride, Nat.add_assoc]
  refine ⟨rfl, ?_, lt, ?_⟩
  · rw [Nat.add_mul, Nat.add_mul, Nat.mul_assoc (2*q) m stride]
    omega
  · rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt lt]

-- Block-local zero expansion agrees with global expansion for a block
-- starting at an aligned multiple of the group length g = 2^r.
theorem fill_eq (base g i : Nat) (hg : g > 0) :
    (base*g+i)/g*g = base*g + i/g*g := by
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ hg, Nat.add_mul, Nat.add_comm]

-- Multiplication is a parameter. Instantiation requires lane-wise raw
-- multiplication equality (checked separately by CpuMul and check_kernels).
def layer (simd : Bool) (mul : W → W → W) (x : Data) (s : Stage) : Data := fun i =>
  let base := i / block s * block s
  let j := i % block s
  let (a,b,t,right) := if simd then packed s j else scalar s.h j
  let u := x (base+a)
  let v := mul (s.roots t) (x (base+b))
  if right then (if simd then rawSub else scalarSub) u v
  else (if simd then rawAdd else scalarAdd) u v

theorem layer_eq (mul : W → W → W) (x : Data) (s : Stage) :
    layer true mul x s = layer false mul x s := by
  funext i
  simp [layer, index_eq, add_eq, sub_eq]

theorem fft_eq (pmul smul : W → W → W) (law : ∀ a b, pmul a b = smul a b)
    (stages : List Stage) (x : Data) :
    stages.foldl (layer true pmul) x = stages.foldl (layer false smul) x := by
  have same : pmul = smul := funext fun a => funext (law a)
  subst pmul
  induction stages generalizing x with
  | nil => rfl
  | cons s ss ih => simp only [List.foldl_cons, layer_eq, ih]

def normalize (n : Nat) (scale : W → W) (x : Data) : Data :=
  fun i => scale (x ((n-i) % n))

theorem ifft_eq (pmul smul : W → W → W) (law : ∀ a b, pmul a b = smul a b)
    (stages : List Stage) (x : Data) (n : Nat) (scale : W → W) :
    normalize n scale (stages.foldl (layer true pmul) x) =
    normalize n scale (stages.foldl (layer false smul) x) := by
  rw [fft_eq pmul smul law]

#print axioms add_eq
#print axioms sub_eq
#print axioms small_eq
#print axioms wide_eq
#print axioms index_eq
#print axioms fused_offsets
#print axioms fill_eq
#print axioms layer_eq
#print axioms fft_eq
#print axioms ifft_eq
end CpuFft
