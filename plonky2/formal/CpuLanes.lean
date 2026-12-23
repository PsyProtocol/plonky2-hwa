import Std

/-! Single-lane models of the Goldilocks AVX intrinsics in field/src/arch/x86_64.
    Arithmetic wraps modulo 2^64. Theorems compare raw outputs. -/
namespace CpuLanes
abbrev W := BitVec 64
def p : W := 0xffffffff00000001
def epsilon : W := 0xffffffff
def shift (x : W) := x ^^^ 0x8000000000000000
def maskGt (x y : W) : W := if y.slt x then -1 else 0

def canonical2s (x : W) :=
  x + (~~~(maskGt (shift p) x) &&& epsilon)
def add2 (x y : W) :=
  let b := canonical2s (shift y)
  let z := x + b
  shift (z + (maskGt b z >>> 32))
def sub2 (x y : W) :=
  let b := canonical2s (shift y)
  (shift x - b) - (maskGt b (shift x) >>> 32)

def canonical512 (x : W) := if x ≥ p then x - p else x
def add512 (x y : W) :=
  let b := canonical512 y
  let z := x + b
  if z < b then z - p else z
def sub512 (x y : W) :=
  let b := canonical512 y
  let z := x - b
  if x < b then z + p else z

set_option maxHeartbeats 4000000

theorem canonical_eq (x : W) : canonical2s (shift x) = shift (canonical512 x) := by
  unfold canonical2s canonical512 maskGt shift epsilon p
  bv_decide

theorem add_eq (x y : W) : add2 x y = add512 x y := by
  unfold add2 add512
  rw [canonical_eq]
  generalize canonical512 y = b
  unfold shift maskGt p
  bv_decide

theorem sub_eq (x y : W) : sub2 x y = sub512 x y := by
  unfold sub2 sub512
  rw [canonical_eq]
  generalize canonical512 y = b
  unfold shift maskGt p
  bv_decide

-- Independent reference using widened sums of reduced operands. One
-- subtraction suffices since the sum lies in [0, 2*p).
def reduce65 (z : BitVec 65) : W :=
  let q := p.zeroExtend 65
  (if z ≥ q then z - q else z).truncate 64

def wide (x : W) := (canonical512 x).zeroExtend 65

theorem add_spec (x y : W) :
    canonical512 (add512 x y) = reduce65 (wide x + wide y) := by
  unfold add512 wide reduce65 canonical512 p
  bv_decide

theorem sub_spec (x y : W) :
    canonical512 (sub512 x y) = reduce65 (wide x + p.zeroExtend 65 - wide y) := by
  unfold sub512 wide reduce65 canonical512 p
  bv_decide

#print axioms add_spec
#print axioms sub_spec
#print axioms canonical_eq
#print axioms add_eq
#print axioms sub_eq
end CpuLanes
