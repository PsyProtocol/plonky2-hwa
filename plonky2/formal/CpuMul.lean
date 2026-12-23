import Std

/-! Goldilocks single-lane multiplication and reduction. The two x86 backends
    use the same four partial products and carry schedule. -/
namespace CpuMul
set_option maxHeartbeats 4000000

abbrev W := BitVec 64
abbrev B : Nat := 4294967296
abbrev M : Nat := 18446744073709551616
abbrev P : Nat := 18446744069414584321

-- Model movehdup/mul_epu32 as extracting limbs and multiplying two
-- unsigned 32-bit values. Keep the intermediate additions unbounded and
-- prove below that every one fits in its destination register.
def mul64 (x y : Nat) : Nat × Nat :=
  let ll := (x % B) * (y % B)
  let hl := (x / B) * (y % B)
  let lh := (x % B) * (y / B)
  let hh := (x / B) * (y / B)
  let t0 := hl + ll / B
  let t1 := lh + t0 % B
  let t2 := hh + t0 / B
  (t2 + t1 / B, ll % B + B * (t1 % B))

theorem product_bound {a b : Nat} (ha : a < B) (hb : b < B) :
    a*b ≤ (B-1)*(B-1) := Nat.mul_le_mul (by omega) (by omega)

theorem carries (ll hl lh hh : Nat)
    (hll : ll ≤ (B-1)*(B-1)) (hhl : hl ≤ (B-1)*(B-1))
    (hlh : lh ≤ (B-1)*(B-1)) (hhh : hh ≤ (B-1)*(B-1)) :
    let t0 := hl + ll / B
    let t1 := lh + t0 % B
    let t2 := hh + t0 / B
    let hi := t2 + t1 / B
    let lo := ll % B + B * (t1 % B)
    t0 < M ∧ t1 < M ∧ t2 < M ∧ hi < M ∧ lo < M ∧
    hi * M + lo = ll + B * hl + B * lh + M * hh := by
  dsimp
  unfold B M at *
  omega

theorem mul64_exact (x y : Nat) (hx : x < M) (hy : y < M) :
    (mul64 x y).1 < M ∧ (mul64 x y).2 < M ∧
    (mul64 x y).1 * M + (mul64 x y).2 = x * y := by
  have x0 : x % B < B := Nat.mod_lt _ (by decide)
  have y0 : y % B < B := Nat.mod_lt _ (by decide)
  have x1 : x / B < B := by unfold B M at *; omega
  have y1 : y / B < B := by unfold B M at *; omega
  obtain ⟨_, _, _, hi, lo, eq⟩ := carries _ _ _ _
    (product_bound x0 y0) (product_bound x1 y0)
    (product_bound x0 y1) (product_bound x1 y1)
  refine ⟨hi, lo, eq.trans ?_⟩
  conv => rhs; rw [← Nat.mod_add_div x B, ← Nat.mod_add_div y B]
  rw [show M = B * B from rfl]
  simp only [Nat.add_mul, Nat.mul_add]
  ac_rfl

-- AVX-512 uses full unsigned comparisons and masked corrections.
def addSmall (x y : W) : W :=
  let z := x + y
  if z < y then z - BitVec.ofNat 64 P else z

def subSmall (x y : W) : W :=
  let z := x - y
  if x < y then z + BitVec.ofNat 64 P else z

-- AVX2 uses a shifted representation and compares only the signed high
-- dwords. The low comparison mask is discarded by the 32-bit right shift.
def shift (x : W) := x ^^^ 0x8000000000000000
def high (x : W) : BitVec 32 := (x >>> 32).truncate 32
def add2s (x y : W) :=
  let z := x + y
  z + (if (high z).slt (high x) then 0xffffffff else 0)
def sub2s (x y : W) :=
  let z := x - y
  z - (if (high x).slt (high z) then 0xffffffff else 0)

theorem add_shift (x y : W) (h : y < BitVec.ofNat 64 P) :
    add2s (shift x) y = shift (addSmall x y) := by
  unfold add2s high shift addSmall P at *
  bv_decide

theorem sub_shift (x y : W) (h : y < BitVec.ofNat 64 P) :
    sub2s (shift x) y = shift (subSmall x y) := by
  unfold sub2s high shift subSmall P at *
  bv_decide

theorem add_value (x y : W) (h : y.toNat < P) :
    (addSmall x y).toNat % P = (x.toNat + y.toNat) % P := by
  have hx := x.isLt
  unfold addSmall
  dsimp only
  split <;> simp only [BitVec.lt_def, BitVec.toNat_sub, BitVec.toNat_add,
    BitVec.toNat_ofNat, P] at * <;> omega

theorem sub_value (x y : W) (h : y.toNat < P) :
    (subSmall x y).toNat % P = (x.toNat + P - y.toNat) % P := by
  have hx := x.isLt
  unfold subSmall
  dsimp only
  split <;> simp only [BitVec.lt_def, BitVec.toNat_sub, BitVec.toNat_add,
    BitVec.toNat_ofNat, P] at * <;> omega

-- The second operand of each correction is strictly smaller than P.
def top (hi : Nat) := BitVec.ofNat 64 (hi / B)
def scaled (hi : Nat) := BitVec.ofNat 64 (hi % B * (B-1))

theorem bounds (hi : Nat) (h : hi < M) :
    (top hi).toNat = hi / B ∧ (top hi).toNat < P ∧
    (scaled hi).toNat = hi % B * (B-1) ∧ (scaled hi).toNat < P := by
  have hs : hi % B * (B-1) < P := by
    have hb := product_bound (a := hi % B) (b := B-1) (Nat.mod_lt _ (by decide)) (by decide)
    exact Nat.lt_of_le_of_lt hb (by decide)
  have ht : hi / B < P := by unfold B M P at *; omega
  have hp : P < 2^64 := by decide
  simp only [top, scaled, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (Nat.lt_trans hs hp),
    Nat.mod_eq_of_lt (Nat.lt_trans ht hp)]
  exact ⟨True.intro, ht, True.intro, hs⟩

def reduce512 (hi : Nat) (lo : W) := addSmall (subSmall lo (top hi)) (scaled hi)
def reduce2 (hi : Nat) (lo : W) :=
  shift (add2s (sub2s (shift lo) (top hi)) (scaled hi))

theorem reduce_eq (hi : Nat) (lo : W) (h : hi < M) :
    reduce2 hi lo = reduce512 hi lo := by
  obtain ⟨_, ht, _, hs⟩ := bounds hi h
  unfold reduce2 reduce512
  rw [sub_shift lo (top hi) ht, add_shift _ (scaled hi) hs]
  generalize addSmall _ _ = z
  unfold shift
  bv_decide

-- 2^64 ≡ B-1 and B * 2^64 ≡ -1 modulo P.
theorem fold_high (hi lo : Nat) (h : hi < M) :
    (lo + P - hi / B + hi % B * (B-1)) % P = (hi * M + lo) % P := by
  -- The natural subtraction requires the high half to be a word.
  unfold B M P at *
  omega

theorem reduce_exact (hi : Nat) (lo : W) (h : hi < M) :
    (reduce512 hi lo).toNat % P = (hi * M + lo.toNat) % P := by
  obtain ⟨ht, bt, hs, bs⟩ := bounds hi h
  unfold reduce512
  rw [add_value _ _ bs, Nat.add_mod, sub_value _ _ bt, ht, hs,
      ← Nat.add_mod, fold_high hi lo.toNat h]

theorem mul_exact (x y : W) :
    let z := mul64 x.toNat y.toNat
    let lo := BitVec.ofNat 64 z.2
    reduce2 z.1 lo = reduce512 z.1 lo ∧
    (reduce512 z.1 lo).toNat % P = (x.toNat * y.toNat) % P := by
  obtain ⟨hi, low, eq⟩ := mul64_exact _ _ x.isLt y.isLt
  dsimp only
  refine ⟨reduce_eq _ _ hi, ?_⟩
  rw [reduce_exact _ _ hi, BitVec.toNat_ofNat, Nat.mod_eq_of_lt low, eq]

-- square64 uses one cross term shifted by 33 bits. The final low-word
-- addition intentionally wraps, unlike t0 and the high-word addition.
def square64 (x : Nat) : Nat × Nat :=
  let ll := (x % B) * (x % B)
  let lh := (x % B) * (x / B)
  let hh := (x / B) * (x / B)
  let t0 := lh + ll / (2^33)
  (hh + t0 / (2^31), (ll + (lh * 2^33) % M) % M)

theorem square_carries (ll lh hh : Nat)
    (hll : ll ≤ (B-1)*(B-1)) (hlh : lh ≤ (B-1)*(B-1)) (hhh : hh ≤ (B-1)*(B-1)) :
    let t0 := lh + ll / (2^33)
    let hi := hh + t0 / (2^31)
    let lo := (ll + (lh * 2^33) % M) % M
    t0 < M ∧ hi < M ∧ lo < M ∧
    hi * M + lo = ll + B * lh + B * lh + M * hh := by
  dsimp
  unfold B M at *
  omega

theorem square64_exact (x : Nat) (hx : x < M) :
    (square64 x).1 < M ∧ (square64 x).2 < M ∧
    (square64 x).1 * M + (square64 x).2 = x * x := by
  have x0 : x % B < B := Nat.mod_lt _ (by decide)
  have x1 : x / B < B := by unfold B M at *; omega
  obtain ⟨_, hi, lo, eq⟩ := square_carries _ _ _
    (product_bound x0 x0) (product_bound x0 x1) (product_bound x1 x1)
  refine ⟨hi, lo, eq.trans ?_⟩
  conv => rhs; rw [← Nat.mod_add_div x B]
  rw [show M = B * B from rfl]
  simp only [Nat.add_mul, Nat.mul_add]
  ac_rfl

theorem square_exact (x : W) :
    let z := square64 x.toNat
    let lo := BitVec.ofNat 64 z.2
    reduce2 z.1 lo = reduce512 z.1 lo ∧
    (reduce512 z.1 lo).toNat % P = (x.toNat * x.toNat) % P := by
  obtain ⟨hi, low, eq⟩ := square64_exact _ x.isLt
  dsimp only
  refine ⟨reduce_eq _ _ hi, ?_⟩
  rw [reduce_exact _ _ hi, BitVec.toNat_ofNat, Nat.mod_eq_of_lt low, eq]

#print axioms reduce_exact
#print axioms mul_exact
#print axioms square_exact
end CpuMul
