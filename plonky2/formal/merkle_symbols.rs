// Compiled only by check_merkle_gate.py. The two delegated gates are
// contracts. Record their arguments and reject unexpected operations.
use std::marker::PhantomData;
use std::ops::{Add, Mul, Range, Sub};
use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Sym {
    Zero,
    Wire(usize),
    Constant(usize),
    Hash(usize),
    Ext(usize),
    Product(usize, usize),
    Sum(usize, usize, usize),
    Base(usize, usize, usize, usize),
}
use Sym::*;

impl Sym {
    const ZERO: Self = Zero;
    fn index(self) -> usize {
        match self {
            Wire(i) => i,
            _ => panic!("expected a wire, got {self:?}"),
        }
    }
}
impl Mul for Sym {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Product(self.index(), rhs.index())
    }
}
impl Add for Sym {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        let Product(x, y) = self else { panic!() };
        Sum(x, y, rhs.index())
    }
}
impl Sub for Sym {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        let Sum(x, y, z) = rhs else { panic!() };
        Base(self.index(), x, y, z)
    }
}

#[derive(Clone, Copy)]
struct Gold;
trait Field: Copy {
    type Extension: Copy;
}
impl Field for Gold {
    type Extension = Sym;
}
#[derive(Clone, Copy)]
struct EvaluationVars<'a, F: Field, const D: usize> {
    local_wires: &'a [F::Extension],
    local_constants: &'a [F::Extension],
}

struct PoseidonGate<F, const D: usize>(PhantomData<F>);
static ROUTING: OnceLock<Vec<Sym>> = OnceLock::new();
impl<F: Field<Extension = Sym>, const D: usize> PoseidonGate<F, D> {
    fn new() -> Self {
        Self(PhantomData)
    }
    fn eval_unfiltered_outputs<const N: usize>(&self, vars: EvaluationVars<F, D>) -> Vec<Sym> {
        assert_eq!((D, N), (2, 4));
        ROUTING.set(vars.local_wires.to_vec()).unwrap();
        (0..115).map(Hash).collect()
    }
}

struct ArithmeticExtensionGate<const D: usize> {
    num_ops: usize,
}
impl<const D: usize> ArithmeticExtensionGate<D> {
    fn eval_unfiltered<F: Field<Extension = Sym>>(&self, vars: EvaluationVars<F, D>) -> Vec<Sym> {
        assert_eq!((D, self.num_ops), (2, 1));
        assert_eq!(vars.local_constants, [Constant(0), Constant(1)]);
        assert!(vars.local_wires[..8].iter().copied().eq((0..8).map(Wire)));
        vec![Ext(0), Ext(1)]
    }
}
struct ArithmeticGate;
struct MerklePoseidonGate;
trait Gate<F: Field, const D: usize> {
    fn eval_unfiltered(&self, vars: EvaluationVars<F, D>) -> Vec<F::Extension>;
    fn eval_unfiltered_circuit(
        &self,
        builder: &mut CircuitBuilder<F, D>,
        vars: EvaluationTargets<D>,
    ) -> Vec<ExtensionTarget<D>>;
}
include!("extracted.rs");

type ExtensionTarget<const D: usize> = Sym;
#[derive(Clone, Copy)]
struct EvaluationTargets<'a, const D: usize> {
    local_wires: &'a [Sym],
    local_constants: &'a [Sym],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Target {
    Input(usize),
    Cell(usize, usize),
}
impl Target {
    fn wire(row: usize, col: usize) -> Self {
        Self::Cell(row, col)
    }
}
struct HashOutTarget {
    elements: [Target; 4],
}
struct BoolTarget {
    target: Target,
}
struct Slots {
    hash: Range<usize>,
}
struct CircuitBuilder<F, const D: usize> {
    merkle_poseidon_rows: Slots,
    copies: Vec<(Target, Target)>,
    field: PhantomData<F>,
}
impl<F, const D: usize> CircuitBuilder<F, D> {
    fn connect(&mut self, a: Target, b: Target) {
        self.copies.push((a, b));
    }
    fn zero_extension(&self) -> Sym {
        Zero
    }
    fn mul_add_extension(&self, x: Sym, y: Sym, z: Sym) -> Sym {
        x * y + z
    }
    fn sub_extension(&self, a: Sym, b: Sym) -> Sym {
        a - b
    }
}

impl<F, const D: usize> PoseidonGate<F, D> {
    fn eval_unfiltered_circuit_outputs<const N: usize>(
        &self,
        _: &mut CircuitBuilder<F, D>,
        vars: EvaluationTargets<D>,
    ) -> Vec<Sym> {
        assert_eq!((D, N), (2, 4));
        assert_eq!(vars.local_wires, ROUTING.get().unwrap());
        (0..115).map(Hash).collect()
    }
}
impl<const D: usize> ArithmeticExtensionGate<D> {
    fn eval_unfiltered_circuit<F: Field<Extension = Sym>>(
        &self,
        _: &mut CircuitBuilder<F, D>,
        vars: EvaluationTargets<D>,
    ) -> Vec<Sym> {
        self.eval_unfiltered(EvaluationVars::<F, D> {
            local_wires: vars.local_wires,
            local_constants: vars.local_constants,
        })
    }
}

fn check_builder(builder: &mut CircuitBuilder<Gold, 2>) {
    let child = |start| HashOutTarget {
        elements: std::array::from_fn(|i| Target::Input(start + i)),
    };
    for row in 7..9 {
        let digest = builder.merkle_poseidon(
            child(0),
            child(4),
            BoolTarget {
                target: Target::Input(8),
            },
        );
        assert_eq!(builder.merkle_poseidon_rows.hash, row + 1..9);
        let expected: Vec<_> = (12..20)
            .chain([24])
            .enumerate()
            .map(|(i, col)| (Target::Input(i), Target::Cell(row, col)))
            .collect();
        assert_eq!(std::mem::take(&mut builder.copies), expected);
        assert_eq!(
            digest.elements,
            std::array::from_fn(|i| Target::Cell(row, 20 + i))
        );
    }
}

mod merkle_generator_symbols;
fn main() {
    merkle_generator_symbols::check();
    assert_eq!((HASH_CONSTRAINTS, ARITH_CONSTRAINTS), (115, 3));
    let wires: Vec<_> = (0..135).map(Wire).collect();
    let vars = EvaluationVars::<Gold, 2> {
        local_wires: &wires,
        local_constants: &[Constant(0), Constant(1)],
    };
    let result = MerklePoseidonGate.eval_unfiltered(vars);
    let mut builder = CircuitBuilder::<Gold, 2> {
        merkle_poseidon_rows: Slots { hash: 7..9 },
        copies: vec![],
        field: PhantomData,
    };
    check_builder(&mut builder);
    let recursive = MerklePoseidonGate.eval_unfiltered_circuit(
        &mut builder,
        EvaluationTargets {
            local_wires: &wires,
            local_constants: vars.local_constants,
        },
    );
    assert_eq!(recursive, result);
    assert!(builder.copies.is_empty());
    assert_eq!(result.len(), 118);
    assert!(result[..115].iter().copied().eq((0..115).map(Hash)));
    assert_eq!(result[115..117], [Ext(0), Ext(1)]);
    let Base(out, x, y, z) = result[117] else {
        panic!()
    };
    let route = ROUTING.get().unwrap();
    assert_eq!(route.len(), 135);
    for &s in route {
        println!("{}", if s == Zero { 135 } else { s.index() });
    }
    println!("{out}\n{x}\n{y}\n{z}");
}
