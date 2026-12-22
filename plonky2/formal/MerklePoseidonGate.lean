import Std

/-! Relative equivalence of the D=2 packed row to ordinary Poseidon
    with eight inputs and four zero capacity words, plus two operations.
    The original Poseidon round functions are parameters. -/
namespace MerklePoseidonGate

structure Ops (F : Type) where
  zero : F
  one : F
  add : F → F → F
  sub : F → F → F
  mul : F → F → F

variable {F : Type} (o : Ops F)

structure Laws : Prop where
  mul_comm : ∀ x y, o.mul x y = o.mul y x
  mul_zero : ∀ x y, o.mul x y = o.zero ↔ x = o.zero ∨ y = o.zero
  sub_zero : ∀ x y, o.sub x y = o.zero ↔ x = y
  zero_mul : ∀ x, o.mul o.zero x = o.zero
  one_mul : ∀ x, o.mul o.one x = x
  add_zero : ∀ x, o.add x o.zero = x
  minus_zero : ∀ x, o.sub x o.zero = x
  add_diff : ∀ x y, o.add x (o.sub y x) = y
  sub_diff : ∀ x y, o.sub y (o.sub y x) = x
  rebase : ∀ x y z, o.add (o.sub x y) (o.sub y z) = o.sub x z

-- The boolean restriction is a constraint on witnesses only.
theorem swap_bit (h : Laws o) (b : F) :
    o.mul b (o.sub b o.one) = o.zero ↔ b = o.zero ∨ b = o.one := by
  rw [h.mul_zero, h.sub_zero]

theorem swap_lane (h : Laws o) (b x y d : F)
    (bit : o.mul b (o.sub b o.one) = o.zero)
    (delta : d = o.mul b (o.sub y x)) :
    (b = o.zero ∧ o.add x d = x ∧ o.sub y d = y) ∨
    (b = o.one ∧ o.add x d = y ∧ o.sub y d = x) := by
  rcases (swap_bit o h b).mp bit with hb | hb
  · left
    rw [delta, hb, h.zero_mul, h.add_zero, h.minus_zero]
    exact ⟨rfl, rfl, rfl⟩
  · right
    rw [delta, hb, h.one_mul, h.add_diff, h.sub_diff]
    exact ⟨rfl, rfl, rfl⟩

abbrev State (A : Type) := Fin 12 → A
abbrev Trace (A : Type) := Fin 106 → A
abbrev Row (A : Type) := Fin 135 → A

-- The first twelve S-box wires reset the whole state. From there the
-- remaining 94 S-box residuals and final state depend only on the trace.
structure Rounds (A : Type) where
  first : State A → State A
  middle : Trace A → Fin 94 → A
  finish : Trace A → State A

variable (r : Rounds F) (w : Row F)

def trace : Trace F := fun i => w ⟨29+i.val, by omega⟩
def input : State F := fun i =>
  if hi : i.val < 4 then o.add (w ⟨12+i.val, by omega⟩) (w ⟨25+i.val, by omega⟩)
  else if hj : i.val < 8 then o.sub (w ⟨12+i.val, by omega⟩) (w ⟨21+i.val, by omega⟩)
  else o.zero

def coreValid : Prop :=
  o.mul (w 24) (o.sub (w 24) o.one) = o.zero ∧
  (∀ i : Fin 4, w ⟨25+i.val, by omega⟩ =
    o.mul (w 24) (o.sub (w ⟨16+i.val, by omega⟩) (w ⟨12+i.val, by omega⟩))) ∧
  (∀ i : Fin 12, r.first (input o w) i = trace w ⟨i.val, by omega⟩) ∧
  (∀ i, r.middle (trace w) i = o.zero)

-- All four lanes obey the same selector. The remaining four inputs
-- are zero regardless of the arithmetic operands in columns 8..11.
theorem ordered_inputs (h : Laws o) (ok : coreValid o r w) (i : Fin 4) :
    let x := w ⟨12+i.val, by omega⟩
    let y := w ⟨16+i.val, by omega⟩
    let a := input o w ⟨i.val, by omega⟩
    let b := input o w ⟨4+i.val, by omega⟩
    (w 24 = o.zero ∧ a = x ∧ b = y) ∨ (w 24 = o.one ∧ a = y ∧ b = x) := by
  have step := swap_lane o h (w 24) (w ⟨12+i.val, by omega⟩)
    (w ⟨16+i.val, by omega⟩) (w ⟨25+i.val, by omega⟩) ok.1 (ok.2.1 i)
  simp only [input, dif_pos i.isLt, dif_neg (show ¬ 4+i.val < 4 by omega),
    dif_pos (show 4+i.val < 8 by omega),
    show 12+(4+i.val) = 16+i.val by omega,
    show 21+(4+i.val) = 25+i.val by omega]
  exact step

theorem capacity_zero (i : Fin 4) :
    input o w ⟨8+i.val, by omega⟩ = o.zero := by
  simp [input, show ¬ 8+i.val < 4 by omega, show ¬ 8+i.val < 8 by omega]

-- One weighted operation in F[u]/(u²-nr) and one unweighted base operation.
-- For Goldilocks D=2, nr = 7. Neither slot reads any hash wire.
def arithmetic (nr c₀ c₁ : F) : Prop :=
  w 6 = o.add (o.mul c₀ (o.add (o.mul (w 0) (w 2))
    (o.mul nr (o.mul (w 1) (w 3))))) (o.mul c₁ (w 4)) ∧
  w 7 = o.add (o.mul c₀ (o.add (o.mul (w 0) (w 3))
    (o.mul (w 1) (w 2)))) (o.mul c₁ (w 5)) ∧
  w 11 = o.add (o.mul (w 8) (w 9)) (w 10)

def digestEq (outputs : State F) : Prop :=
  ∀ i : Fin 4, outputs ⟨i.val, by omega⟩ = w ⟨20+i.val, by omega⟩

variable (nr c₀ c₁ : F)

def packed : Prop :=
  coreValid o r w ∧ digestEq w (r.finish (trace w)) ∧ arithmetic o w nr c₀ c₁

-- Ordinary Poseidon has inputs 0..11 and outputs 12..23. Its swap,
-- deltas and round witnesses occupy the original columns 24..134.
def unpack (outputs : State F) : Row F := fun i =>
  if hi : i.val < 8 then w ⟨12+i.val, by omega⟩
  else if i.val < 12 then o.zero
  else if hi : i.val < 24 then outputs ⟨i.val-12, by omega⟩
  else w i

def standardInput (v : Row F) : State F := fun i =>
  if i.val < 4 then o.add (v ⟨i.val, by omega⟩) (v ⟨25+i.val, by omega⟩)
  else if i.val < 8 then o.sub (v ⟨i.val, by omega⟩) (v ⟨21+i.val, by omega⟩)
  else v ⟨i.val, by omega⟩

def standardPoseidon (v : Row F) : Prop :=
  let t : Trace F := fun i => v ⟨29+i.val, by omega⟩
  o.mul (v 24) (o.sub (v 24) o.one) = o.zero ∧
  (∀ i : Fin 4, o.sub
    (o.mul (v 24) (o.sub (v ⟨4+i.val, by omega⟩) (v ⟨i.val, by omega⟩)))
    (v ⟨25+i.val, by omega⟩) = o.zero) ∧
  (∀ i : Fin 12, o.sub (r.first (standardInput o v) i)
    (v ⟨29+i.val, by omega⟩) = o.zero) ∧
  (∀ i, r.middle t i = o.zero) ∧
  (∀ i : Fin 12, o.sub (r.finish t i) (v ⟨12+i.val, by omega⟩) = o.zero)

-- Standalone extension arithmetic operates on pairs. Scale on the right
-- as in ArithmeticExtensionGate, then compare both output coordinates.
def product (x y : F × F) : F × F :=
  (o.add (o.mul x.1 y.1) (o.mul (o.mul x.2 y.2) nr),
   o.add (o.mul x.1 y.2) (o.mul x.2 y.1))

def scale (x : F × F) (c : F) : F × F := (o.mul x.1 c, o.mul x.2 c)

def standardArithmetic (e : Fin 8 → F) (b : Fin 4 → F) : Prop :=
  let m := scale o (product o nr (e 0, e 1) (e 2, e 3)) c₀
  let a := scale o (e 4, e 5) c₁
  o.sub (e 6) (o.add m.1 a.1) = o.zero ∧
  o.sub (e 7) (o.add m.2 a.2) = o.zero ∧
  o.sub (b 3) (o.add (o.mul (o.mul (b 0) (b 1)) o.one) (o.mul (b 2) o.one)) = o.zero

def separate : Prop :=
  (∃ y : State F, standardPoseidon o r (unpack o w y) ∧
    ∀ i : Fin 4, y ⟨i.val, by omega⟩ = w ⟨20+i.val, by omega⟩) ∧
  standardArithmetic o nr c₀ c₁ (fun i => w ⟨i.val, by omega⟩)
    (fun i => w ⟨8+i.val, by omega⟩)

theorem input_eq (y : State F) :
    standardInput o (unpack o w y) = input o w := by
  funext i
  by_cases a : i.val < 4
  · simp +arith [standardInput, input, unpack, a, show i.val < 8 by omega]
  by_cases b : i.val < 8
  · simp +arith [standardInput, input, unpack, a, b, show ¬ 21+i.val < 24 by omega]
  · simp +arith [standardInput, input, unpack, a, b, i.isLt]

theorem standard_eq (h : Laws o) (y : State F) :
    standardPoseidon o r (unpack o w y) ↔
      coreValid o r w ∧ r.finish (trace w) = y := by
  have tail : ∀ i : Fin 106, unpack o w y ⟨29+i.val, by omega⟩ =
      w ⟨29+i.val, by omega⟩ := by intro i; simp +arith [unpack]
  have child : ∀ i : Fin 4, unpack o w y ⟨i.val, by omega⟩ =
      w ⟨12+i.val, by omega⟩ := by
    intro i
    simp +arith [unpack, show i.val < 8 by omega]
  have sibling : ∀ i : Fin 4, unpack o w y ⟨4+i.val, by omega⟩ =
      w ⟨16+i.val, by omega⟩ := by
    intro i
    simp +arith [unpack, show 4+i.val < 8 by omega, show 12+(4+i.val) = 16+i.val by omega]
  have output : ∀ i : Fin 12, unpack o w y ⟨12+i.val, by omega⟩ = y i := by
    intro i
    simp +arith [unpack, show 12+i.val < 24 by omega, show 12+i.val-12 = i.val by omega]
  have delta : ∀ i : Fin 4, unpack o w y ⟨25+i.val, by omega⟩ =
      w ⟨25+i.val, by omega⟩ := by intro i; simp +arith [unpack]
  have first : ∀ i : Fin 12, unpack o w y ⟨29+i.val, by omega⟩ =
      w ⟨29+i.val, by omega⟩ := by intro i; simp +arith [unpack]
  have bit : unpack o w y 24 = w 24 := by rfl
  simp only [standardPoseidon, input_eq, bit, child, sibling, delta, first, tail,
    output, h.sub_zero, coreValid, trace, and_assoc]
  constructor
  · rintro ⟨s, d, f, m, e⟩
    exact ⟨s, fun i => (d i).symm, f, m, funext e⟩
  · rintro ⟨s, d, f, m, e⟩
    exact ⟨s, fun i => (d i).symm, f, m, congrFun e⟩

theorem arithmetic_eq (h : Laws o) :
    standardArithmetic o nr c₀ c₁ (fun i => w ⟨i.val, by omega⟩)
      (fun i => w ⟨8+i.val, by omega⟩) ↔ arithmetic o w nr c₀ c₁ := by
  have right : ∀ x, o.mul x o.one = x := fun x => (h.mul_comm _ _).trans (h.one_mul x)
  simp only [standardArithmetic, product, scale, h.sub_zero, right, arithmetic,
    show ∀ x, o.mul x nr = o.mul nr x from fun _ => h.mul_comm _ _,
    show ∀ x, o.mul x c₀ = o.mul c₀ x from fun _ => h.mul_comm _ _,
    show ∀ x, o.mul x c₁ = o.mul c₁ x from fun _ => h.mul_comm _ _]
  <;> rfl

theorem soundness (h : Laws o) (ok : packed o r w nr c₀ c₁) :
    separate o r w nr c₀ c₁ := by
  obtain ⟨core, digest, arith⟩ := ok
  exact ⟨⟨r.finish (trace w), (standard_eq o r w h _).mpr ⟨core, rfl⟩, digest⟩,
    (arithmetic_eq o w nr c₀ c₁ h).mpr arith⟩

theorem completeness (h : Laws o) (ok : separate o r w nr c₀ c₁) :
    packed o r w nr c₀ c₁ := by
  obtain ⟨⟨y, valid, digest⟩, arith⟩ := ok
  obtain ⟨core, e⟩ := (standard_eq o r w h y).mp valid
  exact ⟨core, e.symm ▸ digest, (arithmetic_eq o w nr c₀ c₁ h).mp arith⟩

-- Off-domain residual reuse. The old and new prefixes can be unrelated,
-- even for nonboolean swap values. Model only entries actually read.
def ordinary (old : Fin 17 → F) (i : Fin 118) : F :=
  if h : i.val < 17 then old ⟨i.val, h⟩
  else if k : i.val < 111 then r.middle (trace w) ⟨i.val-17, by omega⟩
  else o.sub (r.finish (trace w) ⟨i.val-111, by omega⟩) (w ⟨12+(i.val-111), by omega⟩)

def direct (fresh : Fin 17 → F) (arith : Fin 3 → F) (i : Fin 118) : F :=
  if h : i.val < 17 then fresh ⟨i.val, h⟩
  else if k : i.val < 111 then r.middle (trace w) ⟨i.val-17, by omega⟩
  else if j : i.val < 115 then
    o.sub (r.finish (trace w) ⟨i.val-111, by omega⟩) (w ⟨20+(i.val-111), by omega⟩)
  else arith ⟨i.val-115, by omega⟩

def cached (old fresh : Fin 17 → F) (arith : Fin 3 → F) (i : Fin 118) : F :=
  if h : i.val < 17 then fresh ⟨i.val, h⟩
  else if i.val < 111 then ordinary o r w old i
  else if i.val < 115 then o.add (ordinary o r w old i)
    (o.sub (w ⟨12+(i.val-111), by omega⟩) (w ⟨20+(i.val-111), by omega⟩))
  else arith ⟨i.val-115, by omega⟩

theorem cached_eq (h : Laws o) (old fresh : Fin 17 → F) (arith : Fin 3 → F) :
    cached o r w old fresh arith = direct o r w fresh arith := by
  funext i
  by_cases a : i.val < 17
  · simp [cached, direct, a]
  by_cases b : i.val < 111
  · simp [cached, direct, ordinary, a, b]
  by_cases c : i.val < 115 <;> simp [cached, direct, ordinary, a, b, c, h.rebase]

#print axioms swap_bit
#print axioms swap_lane
#print axioms ordered_inputs
#print axioms capacity_zero
#print axioms input_eq
#print axioms standard_eq
#print axioms arithmetic_eq
#print axioms soundness
#print axioms completeness
#print axioms cached_eq
end MerklePoseidonGate
