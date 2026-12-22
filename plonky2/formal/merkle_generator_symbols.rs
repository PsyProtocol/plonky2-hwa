// Run both specializations of the production generator with named inputs.
// Each abstract round call consumes symbolic words and yields fresh names.
// Equality of the call logs justifies comparing output names by position.
use super::{poseidon, PoseidonGate, Target, CHILDREN, DIGEST, SPONGE_WIDTH};
use std::cell::RefCell;
use std::ops::{AddAssign, Mul, Sub};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum F {
    Bit(bool),
    Child(usize),
    Delta(usize, usize),
    Result(usize, usize),
    Constant(u64),
}

type State = [F; 12];
type Event = (&'static str, usize, Vec<F>);
thread_local! {
    static LOG: RefCell<Vec<Event>> = const { RefCell::new(Vec::new()) };
}
fn call(op: &'static str, i: usize, args: &[F]) -> State {
    LOG.with(|log| {
        let mut log = log.borrow_mut();
        log.push((op, i, args.to_vec()));
        std::array::from_fn(|j| F::Result(log.len(), j))
    })
}

impl F {
    const ZERO: Self = Self::Bit(false);
    const ONE: Self = Self::Bit(true);
    fn from_canonical_u64(v: u64) -> Self {
        Self::Constant(v)
    }
}
impl Sub for F {
    type Output = F;
    fn sub(self, rhs: F) -> Self {
        let (F::Child(a), F::Child(b)) = (self, rhs) else {
            panic!()
        };
        F::Delta(a, b)
    }
}
impl Mul for F {
    type Output = F;
    fn mul(self, _: F) -> Self {
        panic!("non-boolean swap path")
    }
}
impl AddAssign for F {
    fn add_assign(&mut self, rhs: F) {
        *self = call("add", 0, &[*self, rhs])[0];
    }
}

// Stand-in for the shared round primitive API. Round constants have
// distinct symbolic names, independent of their actual field values.
trait Poseidon: Sized {
    const FAST_PARTIAL_ROUND_CONSTANTS: [u64; 22] = {
        let mut a = [0; 22];
        let mut i = 0;
        while i < 22 {
            a[i] = i as u64;
            i += 1;
        }
        a
    };
    fn constant_layer(s: &mut State, i: usize) {
        *s = call("constants", i, s);
    }
    fn sbox_layer(s: &mut State) {
        *s = call("sbox", 0, s);
    }
    fn mds_layer(s: &State) -> State {
        call("mds", 0, s)
    }
    fn partial_first_constant_layer(s: &mut State) {
        *s = call("partial", 0, s);
    }
    fn mds_partial_layer_init(s: &State) -> State {
        call("init", 0, s)
    }
    fn sbox_monomial(x: F) -> F {
        call("mono", 0, &[x])[0]
    }
    fn mds_partial_layer_fast(s: &State, i: usize) -> State {
        call("fast", i, s)
    }
}
impl Poseidon for F {}

const ROW: usize = 7;
struct Wire {
    row: usize,
    column: usize,
}
struct PartitionWitness<T>([Option<T>; 135]);
struct GeneratedValues<T>([Option<T>; 135]);
type Result<T> = std::result::Result<T, ()>;
impl PartitionWitness<F> {
    fn get_wire(&self, w: Wire) -> F {
        assert_eq!(w.row, ROW);
        self.0[w.column].expect("read outside declared inputs")
    }
}
impl GeneratedValues<F> {
    fn set_wire(&mut self, w: Wire, v: F) -> Result<()> {
        assert_eq!(w.row, ROW);
        assert!(self.0[w.column].replace(v).is_none(), "duplicate write");
        Ok(())
    }
}
struct Generator<const MERKLE: bool> {
    row: usize,
}
const D: usize = 2;
include!("generator.rs");

fn execute<const PACKED: bool>(swap: bool) -> (Vec<Event>, [Option<F>; 135]) {
    let g = Generator::<PACKED> { row: ROW };
    let mut inputs = PartitionWitness([None; 135]);
    for i in 0..8 {
        inputs.0[if PACKED { 12 + i } else { i }] = Some(F::Child(i));
    }
    if !PACKED {
        inputs.0[8..12].fill(Some(F::ZERO));
    }
    inputs.0[24] = Some(F::Bit(swap));
    let deps: Vec<_> = (0..135)
        .filter(|&i| inputs.0[i].is_some())
        .map(|i| Target::wire(ROW, i))
        .collect();
    assert_eq!(g.dependencies(), deps);
    let mut out = GeneratedValues([None; 135]);
    g.run_once(&inputs, &mut out).unwrap();
    let events = LOG.with(|log| log.take());
    (events, out.0)
}

pub(super) fn check() {
    for swap in [false, true] {
        let (calls, packed) = execute::<true>(swap);
        let (reference, ordinary) = execute::<false>(swap);
        assert_eq!(calls, reference);
        let state: State = std::array::from_fn(|i| {
            if i >= 8 {
                F::ZERO
            } else {
                F::Child(if swap { i ^ 4 } else { i })
            }
        });
        assert_eq!(calls[0], ("constants", 0, state.to_vec()));
        for i in 0..135 {
            let expected = match i {
                20..24 => Some(ordinary[i - 8].unwrap()),
                24 => None, // The swap bit is an input.
                25..29 => Some(if swap {
                    F::Delta(i - 21, i - 25)
                } else {
                    F::ZERO
                }),
                29..135 => Some(ordinary[i].unwrap()),
                _ => None,
            };
            assert_eq!(packed[i], expected, "column {i}, swap={swap}");
        }
    }
}
