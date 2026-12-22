-- Appended after MerkleRefinement by check_merkle_gate.py.
namespace MerklePoseidonGate

variable {F : Type} (o : Ops F) (r : Rounds F) (nr c₀ c₁ : F)

-- Inputs are the values connected by the builder. No output or trace
-- value from the incoming row is assumed correct.
def stage (w : Row F) (swap : Bool) : Row F := fun i =>
  if i.val = 24 then (if swap then o.one else o.zero)
  else if hi : 25 ≤ i.val ∧ i.val < 29 then
    if swap then o.sub (w ⟨i.val-9, by omega⟩) (w ⟨i.val-13, by omega⟩) else o.zero
  else w i

-- The original round generator supplies a trace for any input state.
structure RoundGenerator (o : Ops F) (r : Rounds F) where
  run : State F → Trace F
  first : ∀ s (i : Fin 12), r.first s i = run s ⟨i.val, by omega⟩
  middle : ∀ s i, r.middle (run s) i = o.zero

def writeOutputs (v : Row F) (t : Trace F) : Row F := fun i =>
  if hi : 29 ≤ i.val then t ⟨i.val-29, by omega⟩
  else if hd : 20 ≤ i.val ∧ i.val < 24 then r.finish t ⟨i.val-20, by omega⟩
  else if i.val = 6 then o.add (o.mul c₀ (o.add (o.mul (v 0) (v 2))
    (o.mul nr (o.mul (v 1) (v 3))))) (o.mul c₁ (v 4))
  else if i.val = 7 then o.add (o.mul c₀ (o.add (o.mul (v 0) (v 3))
    (o.mul (v 1) (v 2)))) (o.mul c₁ (v 5))
  else if i.val = 11 then o.add (o.mul (v 8) (v 9)) (v 10)
  else v i

variable (g : RoundGenerator o r) (w : Row F) (swap : Bool)

def generate : Row F :=
  let v := stage o w swap
  writeOutputs o r nr c₀ c₁ v (g.run (input o v))

theorem preserved (i : Fin 135)
    (hi : i.val < 6 ∨ (8 ≤ i.val ∧ i.val < 11) ∨ (12 ≤ i.val ∧ i.val < 20)) :
    generate o r nr c₀ c₁ g w swap i = w i := by
  simp only [generate, writeOutputs, stage, dif_neg (show ¬ 29 ≤ i.val by omega),
    dif_neg (show ¬ (20 ≤ i.val ∧ i.val < 24) by omega),
    if_neg (show i.val ≠ 6 by omega), if_neg (show i.val ≠ 7 by omega),
    if_neg (show i.val ≠ 11 by omega), if_neg (show i.val ≠ 24 by omega),
    dif_neg (show ¬ (25 ≤ i.val ∧ i.val < 29) by omega)]

theorem generator_correct (h : Laws o) :
    rustValid o r (generate o r nr c₀ c₁ g w swap) nr c₀ c₁ := by
  apply (rust_packed _ _ _ _ _ _ h).mpr
  let v := stage o w swap
  let t := g.run (input o v)
  let u := writeOutputs o r nr c₀ c₁ v t
  change packed o r u nr c₀ c₁
  have same (i : Fin 135) (hi : (12 ≤ i.val ∧ i.val < 20) ∨ (24 ≤ i.val ∧ i.val < 29)) :
      u i = v i := by
    simp only [u, writeOutputs, dif_neg (show ¬ 29 ≤ i.val by omega),
      dif_neg (show ¬ (20 ≤ i.val ∧ i.val < 24) by omega),
      if_neg (show i.val ≠ 6 by omega), if_neg (show i.val ≠ 7 by omega),
      if_neg (show i.val ≠ 11 by omega)]
  have ordered : input o u = input o v := by
    funext i
    unfold input
    split
    · rw [same _ (by simp; omega), same _ (by simp; omega)]
    · split
      · rw [same _ (by simp; omega), same _ (by simp; omega)]
      · rfl
  have tr : trace u = t := by
    funext i
    simp +arith [trace, u, writeOutputs, show 29+i.val-29 = i.val by omega]
  refine ⟨⟨?_, ?_, ?_, ?_⟩, ?_, ?_⟩
  · apply (swap_bit o h _).mpr
    cases swap
    · exact Or.inl rfl
    · exact Or.inr rfl
  · intro i
    rw [same _ (by simp; omega), same 24 (by decide), same _ (by simp; omega),
      same _ (by simp; omega)]
    cases swap <;> simp +arith [v, stage, h.one_mul, h.zero_mul, show (24 : Fin 135).val = 24 by rfl,
      show 25+i.val-9 = 16+i.val by omega, show 25+i.val-13 = 12+i.val by omega,
      show i.val < 4 by omega, show 25+i.val < 29 by omega,
      show 16+i.val ≠ 24 by omega, show 12+i.val ≠ 24 by omega,
      show ¬ 25 ≤ 16+i.val by omega, show ¬ 25 ≤ 12+i.val by omega]
  · rw [ordered, tr]
    exact g.first _
  · rw [tr]
    exact g.middle _
  · rw [tr]
    intro i
    simp only [u, writeOutputs, dif_neg (show ¬29 ≤ 20+i.val by omega),
      dif_pos (show 20 ≤ 20+i.val ∧ 20+i.val < 24 by omega),
      show 20+i.val-20 = i.val by omega]
  · exact ⟨rfl, rfl, rfl⟩

theorem base_slot (h : Laws o) (x y z : F) (add : Bool) :
    o.add (o.mul x y) (if add then z else o.zero) =
    o.add (o.mul x y) (o.mul (if add then o.one else o.zero) z) := by
  cases add <;> simp [h.zero_mul, h.one_mul]

-- The copy edges recorded by the symbolic builder connect 8 child words
-- and one bit. The four digest targets are read directly from this row.
variable (left right digest : Fin 4 → F) (bit : F)

def wired : Prop :=
  w 24 = bit ∧
  (∀ i : Fin 4, w ⟨12+i.val, by omega⟩ = left i) ∧
  (∀ i : Fin 4, w ⟨16+i.val, by omega⟩ = right i) ∧
  (∀ i : Fin 4, w ⟨20+i.val, by omega⟩ = digest i)

theorem builder_sound (h : Laws o) (ok : rustValid o r w nr c₀ c₁)
    (edges : wired w left right digest bit) (i : Fin 4) :
    let a := input o w ⟨i.val, by omega⟩
    let b := input o w ⟨4+i.val, by omega⟩
    ((bit = o.zero ∧ a = left i ∧ b = right i) ∨
     (bit = o.one ∧ a = right i ∧ b = left i)) ∧
    r.finish (trace w) ⟨i.val, by omega⟩ = digest i := by
  obtain ⟨core, out, _⟩ := (rust_packed _ _ _ _ _ _ h).mp ok
  obtain ⟨s, l, p, d⟩ := edges
  exact ⟨by simpa only [s, l i, p i] using ordered_inputs o r w h core i,
    (out i).trans (d i)⟩

theorem builder_complete (h : Laws o)
    (l : ∀ i : Fin 4, w ⟨12+i.val, by omega⟩ = left i)
    (p : ∀ i : Fin 4, w ⟨16+i.val, by omega⟩ = right i) :
    let u := generate o r nr c₀ c₁ g w swap
    rustValid o r u nr c₀ c₁ ∧ wired u left right
      (fun i => r.finish (trace u) ⟨i.val, by omega⟩) (if swap then o.one else o.zero) := by
  have ok := generator_correct o r nr c₀ c₁ g w swap h
  have out := ((rust_packed _ _ _ _ _ _ h).mp ok).2.1
  refine ⟨ok, rfl, ?_, ?_, fun i => (out i).symm⟩
  · intro i
    exact (preserved o r nr c₀ c₁ g w swap _ (by simp; omega)).trans (l i)
  · intro i
    exact (preserved o r nr c₀ c₁ g w swap _ (by simp; omega)).trans (p i)

#print axioms builder_sound
#print axioms builder_complete
#print axioms preserved
#print axioms generator_correct
#print axioms base_slot
end MerklePoseidonGate
