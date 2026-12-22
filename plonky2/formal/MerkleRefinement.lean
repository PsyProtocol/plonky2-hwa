-- Appended to MerklePoseidonGate by check_merkle_gate.py together with
-- the routing table and the four base columns from symbolic execution.
variable {F : Type} (o : Ops F) (r : Rounds F) (w : Row F) (nr c₀ c₁ : F)

def source (i : Fin 135) := route[i.val]?.getD 136

set_option maxRecDepth 4096 in
set_option maxHeartbeats 2000000 in
theorem routing : ∀ i : Fin 135, source i =
    if i.val < 8 then 12+i.val else if i.val < 12 then 135
    else if i.val < 16 then 8+i.val else if i.val < 24 then 135 else i.val := by
  decide

def readWire (i : Fin 135) : F :=
  if h : source i < 135 then w ⟨source i, h⟩ else o.zero

-- The four-output Poseidon contract existentially completes the unused
-- outputs. No other caller may observe them.
def completeRow (y : State F) : Row F := fun i =>
  if h : 12 ≤ i.val ∧ i.val < 24 then y ⟨i.val-12, by omega⟩ else readWire o w i

theorem complete_eq (y : State F) : completeRow o w y = unpack o w y := by
  funext i
  simp only [completeRow, readWire, routing, unpack]
  by_cases a : i.val < 8
  · simp [a, show ¬ 12 ≤ i.val by omega, show 12+i.val < 135 by omega]
  by_cases b : i.val < 12
  · simp [a, b, show ¬ 12 ≤ i.val by omega]
  by_cases c : i.val < 24
  · simp [a, b, c, show 12 ≤ i.val by omega]
  · simp [a, b, c, show ¬ i.val < 16 by omega, i.isLt]

theorem digest_wire (i : Fin 4) :
    readWire o w ⟨12+i.val, by omega⟩ = w ⟨20+i.val, by omega⟩ := by
  simp only [readWire, routing]
  simp [show ¬ 12+i.val < 8 by omega, show ¬ 12+i.val < 12 by omega,
    show 12+i.val < 16 by omega, show 8+(12+i.val) = 20+i.val by omega,
    show 20+i.val < 135 by omega]

def rustValid : Prop :=
  (∃ y : State F, standardPoseidon o r (completeRow o w y) ∧
    ∀ i : Fin 4, y ⟨i.val, by omega⟩ = readWire o w ⟨12+i.val, by omega⟩) ∧
  (let m := scale o (product o nr (w 0, w 1) (w 2, w 3)) c₀
   let a := scale o (w 4, w 5) c₁
   o.sub (w 6) (o.add m.1 a.1) = o.zero ∧
   o.sub (w 7) (o.add m.2 a.2) = o.zero ∧
   o.sub (w outCol) (o.add (o.mul (w xCol) (w yCol)) (w zCol)) = o.zero)

theorem rust_separate (h : Laws o) :
    rustValid o r w nr c₀ c₁ ↔ separate o r w nr c₀ c₁ := by
  have right : ∀ x, o.mul x o.one = x := fun x => (h.mul_comm _ _).trans (h.one_mul x)
  simp only [rustValid, complete_eq, digest_wire, separate, standardArithmetic, right]
  <;> rfl

theorem rust_packed (h : Laws o) :
    rustValid o r w nr c₀ c₁ ↔ packed o r w nr c₀ c₁ :=
  (rust_separate o r w nr c₀ c₁ h).trans
    ⟨completeness o r w nr c₀ c₁ h, soundness o r w nr c₀ c₁ h⟩

#print axioms routing
#print axioms rust_packed
end MerklePoseidonGate

namespace MerklePoseidonGate
-- Statement-level composition. All rows see the same witness. The context
-- includes public inputs, copy constraints and all unmodified gates.
structure Circuit (F X W : Type) (n : Nat) where
  context : X → W → Prop
  wires : W → Fin n → Row F
  c₀ : Fin n → F
  c₁ : Fin n → F

variable {F X W : Type} {n : Nat} (o : Ops F) (r : Rounds F) (nr : F)
  (c : Circuit F X W n)

def satisfies (gate : Row F → F → F → Prop) (x : X) (w : W) : Prop :=
  c.context x w ∧ ∀ i, gate (c.wires w i) (c.c₀ i) (c.c₁ i)

def original := satisfies c (fun v => separate o r v nr)
def optimized := satisfies c (fun v => rustValid o r v nr)

theorem circuit_eq (h : Laws o) : optimized o r nr c = original o r nr c := by
  funext x w
  apply propext
  simp only [optimized, original, satisfies, rust_separate o r _ nr _ _ h]

-- Runs may include prover and verifier randomness and the adversary's
-- statement and proof choice. Compare the *same* runs of the packed
-- backend against the two relations, without identifying their proofs.
variable {Run : Type} (statement : Run → X) (accept : Run → Prop)

def falseAcceptance (rel : X → W → Prop) (u : Run) : Prop :=
  accept u ∧ ¬ ∃ w, rel (statement u) w

def honestRejection (rel : X → W → Prop) (witness : Run → W) (u : Run) : Prop :=
  rel (statement u) (witness u) ∧ ¬ accept u

-- An event functional can be instantiated with the probability measure
-- of a protocol experiment. The equality requires no distributional assumptions.
theorem soundness_transfer (h : Laws o) {B : Type} (measure : (Run → Prop) → B) :
    measure (falseAcceptance statement accept (original o r nr c)) =
    measure (falseAcceptance statement accept (optimized o r nr c)) := by
  rw [circuit_eq o r nr c h]

theorem completeness_transfer (h : Laws o) {B : Type} (measure : (Run → Prop) → B)
    (witness : Run → W) :
    measure (honestRejection statement accept (original o r nr c) witness) =
    measure (honestRejection statement accept (optimized o r nr c) witness) := by
  rw [circuit_eq o r nr c h]

#print axioms circuit_eq
#print axioms soundness_transfer
#print axioms completeness_transfer
end MerklePoseidonGate
