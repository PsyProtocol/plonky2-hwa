import Std

/-! Per-lane model for no-lookup quotient evaluation. Values denote field
    elements, so these statements do not require unique u64 representatives. -/
namespace CpuQuotient

structure Ops (A : Type) where
  zero : A
  one : A
  add : A → A → A
  sub : A → A → A
  mul : A → A → A

variable {P F : Type} (v : Ops P) (s : Ops F) (lane : P → F)

structure LaneLaw : Prop where
  zero : lane v.zero = s.zero
  one : lane v.one = s.one
  add : ∀ a b, lane (v.add a b) = s.add (lane a) (lane b)
  sub : ∀ a b, lane (v.sub a b) = s.sub (lane a) (lane b)
  mul : ∀ a b, lane (v.mul a b) = s.mul (lane a) (lane b)

variable (law : LaneLaw v s lane)
include law

def product (o : Ops P) (xs : List P) := xs.foldl o.mul o.one

theorem product_eq (xs : List P) :
    lane (product v xs) = product s (xs.map lane) := by
  have aux (a : P) : lane (xs.foldl v.mul a) = (xs.map lane).foldl s.mul (lane a) := by
    induction xs generalizing a with
    | nil => rfl
    | cons x xs ih => simp only [List.map_cons, List.foldl_cons, ih, law.mul]
  unfold product
  rw [aux, law.one]

-- The x86 iterator starts with the first factor for nonempty products.
def packedProduct (o : Ops P) : List P → P
  | [] => o.one
  | x :: xs => xs.foldl o.mul x

theorem packed_product_eq (unit : ∀ x, v.mul v.one x = x) (xs : List P) :
    lane (packedProduct v xs) = product s (xs.map lane) := by
  rw [← product_eq v s lane law]
  cases xs <;> simp only [packedProduct, product, List.foldl_cons, List.foldl_nil, unit]

-- The factors contain all other rows in the group and, when present,
-- the unused selector. The gate supplies an already evaluated constraint.
def accumulate (o : Ops P) (factors : List P) (sel acc c : P) :=
  o.add acc (o.mul c (product o (factors.map fun i => o.sub i sel)))

theorem accumulate_eq (xs : List P) (sel acc c : P) :
    lane (accumulate v xs sel acc c) =
    accumulate s (xs.map lane) (lane sel) (lane acc) (lane c) := by
  simp [accumulate, law.add, law.mul, product_eq v s lane law, List.map_map,
    Function.comp_def, law.sub]

def factor (o : Ops P) (wire id beta gamma : P) :=
  o.add (o.add wire (o.mul id beta)) gamma

theorem factor_eq (wire id beta gamma : P) :
    lane (factor v wire id beta gamma) =
    factor s (lane wire) (lane id) (lane beta) (lane gamma) := by
  simp only [factor, law.add, law.mul]

theorem boundary_eq (l z : P) :
    lane (v.mul l (v.sub z v.one)) = s.mul (lane l) (s.sub (lane z) s.one) := by
  rw [law.mul, law.sub, law.one]

def partialTerm (o : Ops P) (prev next : P) (nums dens : List P) :=
  o.sub (o.mul prev (product o nums)) (o.mul next (product o dens))

theorem partial_eq (prev next : P) (nums dens : List P) :
    lane (partialTerm v prev next nums dens) =
    partialTerm s (lane prev) (lane next) (nums.map lane) (dens.map lane) := by
  simp only [partialTerm, law.sub, law.mul, product_eq v s lane law]

-- Starting with gate constraints in reverse order, continue with the
-- reversed permutation terms. This is one Horner fold over their concatenation.
def step (o : Ops P) (alpha acc t : P) := o.add (o.mul acc alpha) t

theorem quotient_eq (alpha : P) (terms gates : List P) :
    lane (terms.reverse.foldl (step v alpha)
          (gates.reverse.foldl (step v alpha) v.zero)) =
    ((terms ++ gates).map lane).reverse.foldl (step s (lane alpha)) s.zero := by
  have aux (xs : List P) (a : P) :
      lane (xs.foldl (step v alpha) a) =
      (xs.map lane).foldl (step s (lane alpha)) (lane a) := by
    induction xs generalizing a with
    | nil => rfl
    | cons x xs ih => simp only [List.map_cons, List.foldl_cons, ih, step, law.add, law.mul]
  rw [aux, aux, law.zero, List.map_append, List.reverse_append,
      List.foldl_append, List.map_reverse, List.map_reverse]

#print axioms packed_product_eq
#print axioms product_eq
#print axioms boundary_eq
#print axioms accumulate_eq
#print axioms factor_eq
#print axioms partial_eq
#print axioms quotient_eq
end CpuQuotient
