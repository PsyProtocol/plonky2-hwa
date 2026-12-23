import Std

/-! Integer linear map in poseidon12_mds_lanes::mds_multiply_freq.
    Addition, subtraction and multiplication by integer constants commute
    with reduction modulo 2^64, including for negative intermediates. -/
namespace CpuMds
abbrev Input := Nat → Int
abbrev C := Int × Int
abbrev Spectrum := Int × C × Int

def fft (x : Input) (j : Nat) : Spectrum :=
  let a := x j + x (j+6)
  let b := x (j+3) + x (j+9)
  (a+b, (x j - x (j+6), x (j+9) - x (j+3)), a-b)

def cmul (x : C) (a b : Int) : C :=
  let m := x.1*a
  let n := x.2*b
  (m-n, (x.1+x.2)*(a+b)-m-n)

def rotate (x : C) : C := (x.2, -x.1)
def sum3 (x y z : C) : C := (x.1+y.1+z.1, x.2+y.2+z.2)

def blocks (x y z : Spectrum) (j : Nat) : Spectrum :=
  let (a,u,d) := x
  let (b,v,e) := y
  let (c,w,f) := z
  if j = 0 then
    (a*16+b*16+c*32,
     sum3 (cmul u 2 (-1)) (rotate (cmul v 16 1)) (rotate (cmul w (-4) 1)),
     d*(-1)-e*2-f*(-8))
  else if j = 1 then
    (a*32+b*16+c*16,
     sum3 (cmul u (-4) 1) (cmul v 2 (-1)) (rotate (cmul w 16 1)),
     d*(-8)+e*(-1)-f*2)
  else
    (a*16+b*32+c*16,
     sum3 (cmul u 16 1) (cmul v (-4) 1) (cmul w 2 (-1)),
     d*2+e*(-8)+f*(-1))

def frequency (x : Input) (r : Nat) : Int :=
  let (a, z, b) := blocks (fft x 0) (fft x 1) (fft x 2) (r%3)
  match r/3 with
  | 0 => a+b+z.1
  | 1 => a-b-z.2
  | 2 => a+b-z.1
  | _ => a-b+z.2

def direct (x : Input) (r : Nat) : Int :=
  let s := fun i => x ((r+i)%12)
  17*s 0 + 15*s 1 + 41*s 2 + 16*s 3 + 2*s 4 + 28*s 5 +
  13*s 6 + 13*s 7 + 39*s 8 + 18*s 9 + 34*s 10 + 20*s 11

set_option maxHeartbeats 4000000
theorem frequency_exact (x : Input) (r : Nat) (hr : r < 12) :
    frequency x r = direct x r := by
  have rows : r=0 ∨ r=1 ∨ r=2 ∨ r=3 ∨ r=4 ∨ r=5 ∨ r=6 ∨ r=7 ∨ r=8 ∨
      r=9 ∨ r=10 ∨ r=11 := by omega
  rcases rows with h|h|h|h|h|h|h|h|h|h|h|h <;> subst r <;>
    simp [frequency, direct, blocks, fft, sum3, cmul, rotate] <;> omega

-- The diagonal and folded constant are added separately on each half.
theorem half_bound (x : Input) (hx : ∀ i, 0 ≤ x i ∧ x i < 2^32)
    (r : Nat) (hr : r < 12) (k : Int) (hk : 0 ≤ k ∧ k < 2^32) :
    let v := frequency x r + (if r = 0 then 8*x r else 0) + k
    0 ≤ v ∧ v ≤ 265*(2^32-1) := by
  rw [frequency_exact x r hr]
  have h0 := hx ((r+0)%12)
  have h1 := hx ((r+1)%12)
  have h2 := hx ((r+2)%12)
  have h3 := hx ((r+3)%12)
  have h4 := hx ((r+4)%12)
  have h5 := hx ((r+5)%12)
  have h6 := hx ((r+6)%12)
  have h7 := hx ((r+7)%12)
  have h8 := hx ((r+8)%12)
  have h9 := hx ((r+9)%12)
  have h10 := hx ((r+10)%12)
  have h11 := hx ((r+11)%12)
  have hd := hx r
  unfold direct
  dsimp only
  split <;> omega

#print axioms frequency_exact
#print axioms half_bound
end CpuMds
