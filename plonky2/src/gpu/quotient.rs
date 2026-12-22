//! Quotient polynomial evaluation on the GPU (lab, `PLONKY2_GPU_QUOTIENT=1`).
//!
//! The kernel (`cuda/quotient.cu`) evaluates, at every point of the quotient domain, the same
//! terms as `eval_vanishing_poly_base_batch` and returns the same field values: the inputs are
//! the coset LDEs of the constants/sigmas, wires and Z/partial-product polynomials, computed on
//! the device from the prover's coefficients. Circuits are eligible when every gate has a device
//! implementation (looked up by downcasting), there are no lookups, no zero knowledge, two
//! challenges, and the quotient domain equals the LDE domain (`rate_bits` = quotient degree bits).
//! Anything else stays on the CPU.
//!
//! `PLONKY2_GPU_QUOTIENT_CHECK=1` (and every test build) also computes the CPU result and compares
//! them; on a mismatch the CPU result is used and the first mismatching point is diagnosed gate by
//! gate.

use std::collections::HashMap;
use std::sync::atomic::AtomicU32;
use std::sync::Arc;

use super::*;
use crate::field::extension::Extendable;
use crate::field::zero_poly_coset::ZeroPolyOnCoset;
use crate::fri::oracle::PolynomialBatch;
use crate::gates::arithmetic_base::ArithmeticGate;
use crate::gates::arithmetic_extension::ArithmeticExtensionGate;
use crate::gates::base_sum::BaseSumGate;
use crate::gates::constant::ConstantGate;
use crate::gates::coset_interpolation::CosetInterpolationGate;
use crate::gates::exponentiation::ExponentiationGate;
use crate::gates::multiplication_extension::MulExtensionGate;
use crate::gates::noop::NoopGate;
use crate::gates::merkle_poseidon::MerklePoseidonGate;
use crate::gates::poseidon::PoseidonGate;
use crate::gates::poseidon_mds::PoseidonMdsGate;
use crate::gates::public_input::PublicInputGate;
use crate::gates::random_access::RandomAccessGate;
use crate::gates::reducing::ReducingGate;
use crate::gates::reducing_extension::ReducingExtensionGate;
use crate::hash::poseidon::{Poseidon, ALL_ROUND_CONSTANTS, N_ROUNDS, SPONGE_WIDTH};
use crate::plonk::circuit_data::{CommonCircuitData, ProverOnlyCircuitData};
use crate::plonk::config::GenericConfig;
use crate::plonk::vars::EvaluationVarsBaseBatch;
use crate::util::log2_ceil;

/// Gate kinds; must match `GateKind` in `cuda/quotient.cu`.
mod kind {
    pub const NOOP: u32 = 0;
    pub const CONSTANT: u32 = 1;
    pub const PUBLIC_INPUT: u32 = 2;
    pub const ARITHMETIC: u32 = 3;
    pub const BASE_SUM: u32 = 4;
    pub const ARITH_EXT: u32 = 5;
    pub const MUL_EXT: u32 = 6;
    pub const REDUCING: u32 = 7;
    pub const REDUCING_EXT: u32 = 8;
    pub const RANDOM_ACCESS: u32 = 9;
    pub const POSEIDON_MDS: u32 = 10;
    pub const POSEIDON: u32 = 11;
    pub const COSET_INTERP: u32 = 12;
    pub const EXPONENTIATION: u32 = 13;
    pub const COMPARISON: u32 = 14;
    pub const U32_ADD_MANY: u32 = 15;
    pub const U32_ARITHMETIC: u32 = 16;
    pub const U32_SUBTRACTION: u32 = 17;
    pub const U32_INTERLEAVE: u32 = 18;
    pub const UNINTERLEAVE_B32: u32 = 19;
    pub const UNINTERLEAVE_U32: u32 = 20;
    pub const U32_RANGE_CHECK: u32 = 21;
    pub const MERKLE_POSEIDON: u32 = 22;
}

/// Number of challenges the kernel is compiled for (`NC` in the kernel).
const NC: usize = 2;
const MAX_RA_BITS: usize = 5;
const MAX_CI_BITS: usize = 4;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct GateDesc {
    kind: u32,
    row: u32,
    selector: u32,
    group_lo: u32,
    group_hi: u32,
    p0: u32,
    p1: u32,
    p2: u32,
    data_off: u32,
    num_constraints: u32,
}

/// Mirrors `QuotientArgs` in `cuda/quotient.cu`.
#[repr(C)]
struct QuotientArgs {
    cs: *const u64,
    wires: *const u64,
    zs: *const u64,
    aux: *const u64,
    gates: *const GateDesc,
    out: *mut u64,
    debug: *mut u64,
    coset_shift: u64,
    omega: u64,
    n_field: u64,
    zh_evals: [u64; 8],
    zh_invs: [u64; 8],
    pih: [u64; 4],
    lg_lde: u32,
    rate_mask: u32,
    next_step: u32,
    num_constants: u32,
    const_prefix: u32,
    many_selectors: u32,
    num_routed: u32,
    num_wires: u32,
    num_prods: u32,
    max_degree: u32,
    off_kis: u32,
    off_betas: u32,
    off_gammas: u32,
    off_alpha: u32,
    num_terms: u32,
    off_gate_data: u32,
    num_gates: u32,
    debug_stride: u32,
    leaf_order: u32,
    debug_point: i32,
}

extern "C" {
    fn plonky2_quotient_init(poseidon_constants: *const u64, len: u32) -> i32;
    fn plonky2_quotient_poseidon_constants_len() -> u32;
    fn plonky2_quotient_launch(args: *const QuotientArgs, stream: *mut c_void) -> i32;
    fn plonky2_coset_intt(dst: *mut u64, src: *const u64, lg_n: u32, cols: u32, omega_n: u64, shift_inv: u64, stream: *mut c_void) -> i32;
}

/// Device buffers of the quotient evaluation (only touched under the GPU lock).
pub(super) struct QuotientBufs {
    input: Pinned,
    out: Pinned,
    d_in: DevBuf,
    d_cs: DevBuf,
    d_wires: DevBuf,
    d_zs: DevBuf,
    d_aux: DevBuf,
    d_gates: DevBuf,
    d_out: DevBuf,
    d_debug: DevBuf,
    d_coef: DevBuf,
}

impl QuotientBufs {
    pub(super) const fn new() -> Self {
        Self {
            input: Pinned::empty(),
            out: Pinned::empty(),
            d_in: DevBuf::empty(),
            d_cs: DevBuf::empty(),
            d_wires: DevBuf::empty(),
            d_zs: DevBuf::empty(),
            d_aux: DevBuf::empty(),
            d_gates: DevBuf::empty(),
            d_out: DevBuf::empty(),
            d_debug: DevBuf::empty(),
            d_coef: DevBuf::empty(),
        }
    }
}

static Q_GPU: AtomicU64 = AtomicU64::new(0);
static Q_CPU: AtomicU64 = AtomicU64::new(0);
static Q_MISMATCH: AtomicU64 = AtomicU64::new(0);
static Q_EXEC_NS: AtomicU64 = AtomicU64::new(0);
static Q_LOCK_WAIT_NS: AtomicU64 = AtomicU64::new(0);
static Q_FAILED: AtomicBool = AtomicBool::new(false);
static Q_OOM: AtomicU64 = AtomicU64::new(0);
static Q_UNLOCKED: AtomicU64 = AtomicU64::new(0);

/// (GPU evaluations, CPU fallbacks, check mismatches, device ns, lock wait ns).
pub fn quotient_stats() -> (u64, u64, u64, u64, u64) {
    (
        Q_GPU.load(Ordering::Relaxed),
        Q_CPU.load(Ordering::Relaxed),
        Q_MISMATCH.load(Ordering::Relaxed),
        Q_EXEC_NS.load(Ordering::Relaxed),
        Q_LOCK_WAIT_NS.load(Ordering::Relaxed),
    )
}

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| super::stage_enabled("PLONKY2_GPU_QUOTIENT"))
}

/// `PLONKY2_GPU_QUOTIENT_CHECK=1`: compare every GPU quotient with the CPU one (lab).
pub(crate) fn check_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    cfg!(test) || *ON.get_or_init(|| std::env::var("PLONKY2_GPU_QUOTIENT_CHECK").ok().as_deref() == Some("1"))
}

/// Largest LDE (all columns) evaluated on the device; larger circuits stay on the CPU.
fn max_lde_bytes() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("PLONKY2_GPU_QUOTIENT_MAX_BYTES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(if super::full_pipeline_enabled() { 4 << 30 } else { 1 << 30 })
    })
}

pub(crate) fn record_cpu() {
    Q_CPU.fetch_add(1, Ordering::Relaxed);
}

pub(crate) fn record_mismatch() {
    Q_MISMATCH.fetch_add(1, Ordering::Relaxed);
}

fn poseidon_constants() -> Vec<u64> {
    type G = GoldilocksField;
    let mut v = Vec::new();
    v.extend_from_slice(&ALL_ROUND_CONSTANTS[..SPONGE_WIDTH * N_ROUNDS]);
    v.extend_from_slice(&<G as Poseidon>::MDS_MATRIX_CIRC);
    v.extend_from_slice(&<G as Poseidon>::MDS_MATRIX_DIAG);
    v.extend_from_slice(&<G as Poseidon>::FAST_PARTIAL_FIRST_ROUND_CONSTANT);
    v.extend_from_slice(&<G as Poseidon>::FAST_PARTIAL_ROUND_CONSTANTS);
    for row in <G as Poseidon>::FAST_PARTIAL_ROUND_VS {
        v.extend_from_slice(&row);
    }
    for row in <G as Poseidon>::FAST_PARTIAL_ROUND_W_HATS {
        v.extend_from_slice(&row);
    }
    for row in <G as Poseidon>::FAST_PARTIAL_ROUND_INITIAL_MATRIX {
        v.extend_from_slice(&row);
    }
    v
}

/// Uploads the Poseidon constants once (call under the GPU lock).
pub(super) fn init_once() -> GpuResult<()> {
    static INIT: OnceLock<Result<(), String>> = OnceLock::new();
    INIT.get_or_init(|| {
        let c = poseidon_constants();
        let expected = unsafe { plonky2_quotient_poseidon_constants_len() } as usize;
        if c.len() != expected {
            return Err(format!("Poseidon constants: {} values, kernel expects {expected}", c.len()));
        }
        cuda(unsafe { plonky2_quotient_init(c.as_ptr(), c.len() as u32) }, "quotient constants")
    })
    .clone()
}

/// A circuit's gates as kernel descriptors, plus per-gate constant data.
struct Plan {
    gates: Vec<GateDesc>,
    data: Vec<u64>,
    max_constraints: usize,
    /// Some gates were recognised by id rather than by type.
    by_id: bool,
    /// Quotients still to be compared with the CPU before the plan is trusted.
    probation: AtomicU32,
    /// Set after a mismatch: the circuit stays on the CPU.
    disabled: AtomicBool,
}

fn plan<F: RichField + Extendable<D>, const D: usize>(common: &CommonCircuitData<F, D>) -> Result<Plan, String> {
    let mut gates = Vec::with_capacity(common.gates.len());
    let mut data: Vec<u64> = Vec::new();
    let mut max_constraints = 0;
    let mut by_id = false;
    for (i, g) in common.gates.iter().enumerate() {
        let any = g.0.as_any();
        let selector = common.selectors_info.selector_indices[i];
        let group = common.selectors_info.groups[selector].clone();
        let mut d = GateDesc {
            row: i as u32,
            selector: selector as u32,
            group_lo: group.start as u32,
            group_hi: group.end as u32,
            num_constraints: g.0.num_constraints() as u32,
            ..GateDesc::default()
        };
        max_constraints = max_constraints.max(g.0.num_constraints());
        if any.is::<NoopGate>() {
            d.kind = kind::NOOP;
        } else if let Some(x) = any.downcast_ref::<ConstantGate>() {
            d.kind = kind::CONSTANT;
            d.p0 = x.num_consts as u32;
        } else if any.is::<PublicInputGate>() {
            d.kind = kind::PUBLIC_INPUT;
        } else if let Some(x) = any.downcast_ref::<ArithmeticGate>() {
            d.kind = kind::ARITHMETIC;
            d.p0 = x.num_ops as u32;
        } else if let Some((limbs, base)) = base_sum_gate(any) {
            d.kind = kind::BASE_SUM;
            d.p0 = limbs as u32;
            d.p1 = base as u32;
        } else if let Some(x) = any.downcast_ref::<ArithmeticExtensionGate<D>>() {
            d.kind = kind::ARITH_EXT;
            d.p0 = x.num_ops as u32;
        } else if let Some(x) = any.downcast_ref::<MulExtensionGate<D>>() {
            d.kind = kind::MUL_EXT;
            d.p0 = x.num_ops as u32;
        } else if let Some(x) = any.downcast_ref::<ReducingGate<D>>() {
            d.kind = kind::REDUCING;
            d.p0 = x.num_coeffs as u32;
        } else if let Some(x) = any.downcast_ref::<ReducingExtensionGate<D>>() {
            d.kind = kind::REDUCING_EXT;
            d.p0 = x.num_coeffs as u32;
        } else if let Some(x) = any.downcast_ref::<RandomAccessGate<F, D>>() {
            if x.bits > MAX_RA_BITS {
                return Err(format!("RandomAccessGate with {} bits", x.bits));
            }
            d.kind = kind::RANDOM_ACCESS;
            d.p0 = x.bits as u32;
            d.p1 = x.num_copies as u32;
            d.p2 = x.num_extra_constants as u32;
        } else if any.is::<PoseidonMdsGate<F, D>>() {
            d.kind = kind::POSEIDON_MDS;
        } else if any.is::<PoseidonGate<F, D>>() {
            d.kind = kind::POSEIDON;
        } else if D == 2 && any.is::<MerklePoseidonGate>() {
            d.kind = kind::MERKLE_POSEIDON;
        } else if let Some(x) = any.downcast_ref::<CosetInterpolationGate<F, D>>() {
            if x.subgroup_bits > MAX_CI_BITS || x.degree < 2 {
                return Err(format!("CosetInterpolationGate with {} subgroup bits", x.subgroup_bits));
            }
            d.kind = kind::COSET_INTERP;
            d.p0 = x.subgroup_bits as u32;
            d.p1 = x.degree as u32;
            d.data_off = data.len() as u32;
            data.extend(F::two_adic_subgroup(x.subgroup_bits).iter().map(|v| v.to_canonical_u64()));
            data.extend(x.barycentric_weights.iter().map(|v| v.to_canonical_u64()));
        } else if let Some(x) = any.downcast_ref::<ExponentiationGate<F, D>>() {
            d.kind = kind::EXPONENTIATION;
            d.p0 = x.num_power_bits as u32;
        } else if let Some((k, p0, p1, p2)) = psy_u32_gate(&g.0.id(), g.0.num_constraints()) {
            // Gates defined outside plonky2 are recognised by id; the plan is then on probation
            // (its first quotient is compared with the CPU's).
            d.kind = k;
            d.p0 = p0;
            d.p1 = p1;
            d.p2 = p2;
            by_id = true;
        } else {
            return Err(format!("no device implementation for {}", g.0.id()));
        }
        gates.push(d);
    }
    Ok(Plan { gates, data, max_constraints, by_id, probation: AtomicU32::new(probation()), disabled: AtomicBool::new(false) })
}

/// `BaseSumGate<B>` for the bases plonky2 circuits use: (number of limbs, base).
fn base_sum_gate(any: &dyn core::any::Any) -> Option<(usize, usize)> {
    macro_rules! try_base {
        ($($b:literal),*) => {
            $(if let Some(x) = any.downcast_ref::<BaseSumGate<$b>>() {
                return Some((x.num_limbs, $b));
            })*
        };
    }
    try_base!(2, 3, 4, 8, 16);
    None
}

/// Parses `name { key: value, ... }` gate ids of the psy u32 gates (both crates define the same
/// constraints). The constraint count must match the layout the kernel assumes.
fn psy_u32_gate(id: &str, num_constraints: usize) -> Option<(u32, u32, u32, u32)> {
    let name = id.split([' ', '{', '(', '<']).next()?;
    let param = |key: &str| -> Option<u32> {
        let rest = &id[id.find(&format!("{key}: "))? + key.len() + 2..];
        rest.split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()
    };
    let n = num_constraints as u32;
    match name {
        "ComparisonGate" => {
            let (bits, chunks) = (param("num_bits")?, param("num_chunks")?);
            let chunk_bits = bits.div_ceil(chunks);
            (chunks > 0 && chunk_bits <= 8 && n == 2 + 5 * chunks + 1 + (chunk_bits + 1) + 2)
                .then_some((kind::COMPARISON, bits, chunks, 0))
        }
        "U32AddManyGate" => {
            let (addends, ops) = (param("num_addends")?, param("num_ops")?);
            (ops > 0 && n % ops == 0 && n / ops >= 3 + 16).then_some((kind::U32_ADD_MANY, addends, ops, n / ops - 3))
        }
        "U32ArithmeticGate" => {
            let ops = param("num_ops")?;
            (n == 36 * ops).then_some((kind::U32_ARITHMETIC, ops, 0, 0))
        }
        "U32SubtractionGate" => {
            let ops = param("num_ops")?;
            (n == 19 * ops).then_some((kind::U32_SUBTRACTION, ops, 0, 0))
        }
        "U32InterleaveGate" => {
            let ops = param("num_ops")?;
            (n == 34 * ops).then_some((kind::U32_INTERLEAVE, ops, 0, 0))
        }
        "UninterleaveToB32Gate" => {
            let ops = param("num_ops")?;
            (n == 67 * ops).then_some((kind::UNINTERLEAVE_B32, ops, 0, 0))
        }
        "UninterleaveToU32Gate" => {
            let ops = param("num_ops")?;
            (n == 67 * ops).then_some((kind::UNINTERLEAVE_U32, ops, 0, 0))
        }
        "U32RangeCheckGate" => {
            let limbs = param("num_input_limbs")?;
            (n == 17 * limbs).then_some((kind::U32_RANGE_CHECK, limbs, 0, 0))
        }
        _ => None,
    }
}

/// `PLONKY2_GPU_QUOTIENT_PROBATION` (default 1): how many quotients of each circuit are compared
/// with the CPU's before the GPU result is trusted. Any mismatch moves the circuit to the CPU.
fn probation() -> u32 {
    static V: OnceLock<u32> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("PLONKY2_GPU_QUOTIENT_PROBATION").ok().and_then(|v| v.parse().ok()).unwrap_or(1)
    })
}

fn cached_plan<F: RichField + Extendable<D>, const D: usize>(
    common: &CommonCircuitData<F, D>,
    key: CircuitCacheKey,
) -> Arc<Result<Plan, String>> {
    static PLANS: OnceLock<Mutex<HashMap<CircuitCacheKey, Arc<Result<Plan, String>>>>> = OnceLock::new();
    let plans = PLANS.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(p) = plans.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return p.clone();
    }
    let p = Arc::new(plan(common));
    if let Err(e) = p.as_ref() {
        log::info!("plonky2 GPU quotient: circuit {:016x} stays on the CPU: {e}", key.circuit_digest[0]);
    }
    plans.lock().unwrap_or_else(|e| e.into_inner()).insert(key, p.clone());
    p
}

/// At the start of a proof: when its quotient will run on the GPU, keep the LDEs of the wires and
/// Z commitments on the device for it.
/// The openings, FRI or device-resident leaves read the proof's LDEs on the device: keep the
/// quotient commitment's too, and all of them until the proof ends.
fn keep_all() -> bool {
    super::fri::enabled() || super::open::enabled() || super::device_leaves_enabled()
}

pub(crate) fn begin_proof<F: RichField + Extendable<D>, C: GenericConfig<D, F = F>, const D: usize>(
    common: &CommonCircuitData<F, D>,
    prover_data: &ProverOnlyCircuitData<F, C, D>,
) {
    COEFFS.with(|c| c.borrow_mut().take());
    DEVICE_COEFFS.with(|c| c.set(false));
    if !enabled() || Q_FAILED.load(Ordering::Relaxed) || FAILED.load(Ordering::Relaxed) {
        return;
    }
    let config = &common.config;
    if TypeId::of::<F>() != TypeId::of::<GoldilocksField>()
        || D != 2
        || config.num_challenges != NC
        || common.num_lookup_polys != 0
        || log2_ceil(common.quotient_degree_factor) != config.fri_config.rate_bits
    {
        return;
    }
    let key = super::circuit_cache_key(common, prover_data);
    let plan = cached_plan(common, key);
    if matches!(plan.as_ref(), Ok(p) if !p.disabled.load(Ordering::Relaxed)) {
        super::begin_capture(if keep_all() { 3 } else { 2 });
    }
}

/// Evaluates the quotient on the GPU. `Err` gives the reason it stayed on the CPU.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_compute<F: RichField + Extendable<D>, C: GenericConfig<D, F = F>, const D: usize>(
    common: &CommonCircuitData<F, D>,
    prover_data: &ProverOnlyCircuitData<F, C, D>,
    public_inputs_hash: &[F],
    wires: &PolynomialBatch<F, C, D>,
    zs: &PolynomialBatch<F, C, D>,
    betas: &[F],
    gammas: &[F],
    alphas: &[F],
) -> Result<GpuQuotient<F>, String> {
    let (out, n_points, coeffs_only, device_coeffs, plan) =
        run(common, prover_data, public_inputs_hash, wires, zs, betas, gammas, alphas, None)?;
    Ok(GpuQuotient { out, n_points, coeffs_only, device_coeffs, plan, _f: core::marker::PhantomData })
}

/// A GPU quotient (values per challenge, then optionally its coefficients; or coefficients alone
/// when `coeffs_only`, or device-resident coefficients when `device_coeffs`) and the circuit plan
/// that produced it.
pub(crate) struct GpuQuotient<F> {
    out: Vec<u64>,
    n_points: usize,
    coeffs_only: bool,
    device_coeffs: bool,
    plan: Arc<Result<Plan, String>>,
    _f: core::marker::PhantomData<F>,
}

impl<F: RichField> GpuQuotient<F> {
    /// The values as `compute_quotient_polys` returns them: per point, one per challenge.
    pub fn values(&self) -> Vec<Vec<F>> {
        debug_assert!(!self.coeffs_only && !self.device_coeffs, "values requested on coeffs-only GPU quotient");
        let n = self.n_points;
        (0..n).map(|i| (0..NC).map(|c| F::from_canonical_u64(self.out[c * n + i])).collect()).collect()
    }

    /// Leaves the coefficients (when computed) for this proof's quotient commitment; true if so.
    pub fn stash_coeffs(&mut self) -> bool {
        if self.device_coeffs {
            DEVICE_COEFFS.with(|c| c.set(true));
            return true;
        }
        let n = self.n_points;
        if self.coeffs_only && self.out.len() == NC * n {
            let raw = core::mem::take(&mut self.out);
            COEFFS.with(|c| *c.borrow_mut() = Some((raw, n)));
            return true;
        }
        if self.out.len() != 2 * NC * n {
            return false;
        }
        COEFFS.with(|c| *c.borrow_mut() = Some((self.out[NC * n..].to_vec(), n)));
        true
    }
}

impl<F> GpuQuotient<F> {
    fn plan(&self) -> &Plan {
        self.plan.as_ref().as_ref().expect("only successful plans produce results")
    }

    /// The result must be compared with the CPU's before use: check mode, or the circuit is
    /// still on probation.
    pub fn needs_check(&self) -> bool {
        check_enabled() || self.plan().probation.load(Ordering::Relaxed) > 0
    }

    /// The comparison matched.
    pub fn passed(&self) {
        let _ = self.plan().probation.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_sub(1));
    }

    /// The comparison failed: the circuit stays on the CPU from now on.
    pub fn failed(&self) {
        self.plan().disabled.store(true, Ordering::Relaxed);
        log::error!(
            "plonky2 GPU quotient: circuit moved to the CPU after a mismatch (gates recognised by id: {})",
            self.plan().by_id
        );
    }
}

/// Runs the evaluation; with `debug_point`, returns instead every gate's unfiltered constraints
/// at that point (`[gate][max constraints]`).
#[allow(clippy::too_many_arguments)]
fn run<F: RichField + Extendable<D>, C: GenericConfig<D, F = F>, const D: usize>(
    common: &CommonCircuitData<F, D>,
    prover_data: &ProverOnlyCircuitData<F, C, D>,
    public_inputs_hash: &[F],
    wires: &PolynomialBatch<F, C, D>,
    zs: &PolynomialBatch<F, C, D>,
    betas: &[F],
    gammas: &[F],
    alphas: &[F],
    debug_point: Option<usize>,
) -> Result<(Vec<u64>, usize, bool, bool, Arc<Result<Plan, String>>), String> {
    if !enabled() {
        return Err("disabled".into());
    }
    if Q_FAILED.load(Ordering::Relaxed) || FAILED.load(Ordering::Relaxed) {
        return Err("gpu_failed_earlier".into());
    }
    if TypeId::of::<F>() != TypeId::of::<GoldilocksField>() || D != 2 {
        return Err("unsupported field".into());
    }
    let b = backend().ok_or("gpu_disabled")?;
    let config = &common.config;
    let nc = config.num_challenges;
    let quotient_degree_bits = log2_ceil(common.quotient_degree_factor);
    let rate_bits = config.fri_config.rate_bits;
    if nc != NC {
        return Err(format!("{nc} challenges"));
    }
    if common.num_lookup_polys != 0 {
        return Err("lookups".into());
    }
    if quotient_degree_bits != rate_bits || quotient_degree_bits > 3 {
        return Err(format!("quotient degree bits {quotient_degree_bits}, rate bits {rate_bits}"));
    }
    let lg_n = common.degree_bits();
    let lg_lde = lg_n + rate_bits;
    // Layout of every LDE this quotient reads (kept, cached or uploaded now).
    let leaf_order = super::own_lde(lg_n, rate_bits);
    if lg_lde < 7 || lg_lde > MAX_LG {
        return Err(format!("LDE size 2^{lg_lde}"));
    }
    let n = 1usize << lg_n;
    let big_n = 1usize << lg_lde;
    let num_routed = config.num_routed_wires;
    let num_prods = common.num_partial_products;
    let max_degree = common.quotient_degree_factor;
    if num_routed.div_ceil(max_degree) != num_prods + 1 {
        return Err("partial product layout".into());
    }
    let cs_polys = &prover_data.constants_sigmas_commitment.polynomials;
    let wires_cols = if !wires.polynomials.is_empty() {
        wires.polynomials.len()
    } else {
        super::kept_by_role(super::ROLE_WIRES, lg_lde).map_or(0, |r| r.cols)
    };
    let zs_cols = if !zs.polynomials.is_empty() {
        zs.polynomials.len()
    } else {
        super::kept_by_role(super::ROLE_ZS, lg_lde).map_or(0, |r| r.cols)
    };
    let cols = [cs_polys.len(), wires_cols, zs_cols];
    if cols[0] != common.num_constants + num_routed || cols[1] != config.num_wires || cols[2] != nc * (1 + num_prods) {
        return Err(format!("column counts {cols:?}"));
    }
    let total_cols: usize = cols.iter().sum();
    if total_cols * big_n * 8 > max_lde_bytes() {
        return Err(format!("LDE of {} bytes", total_cols * big_n * 8));
    }
    if wires.degree_log != lg_n
        || zs.degree_log != lg_n
        || cs_polys.iter().chain(&wires.polynomials).chain(&zs.polynomials).any(|p| p.len() != n)
    {
        return Err("polynomial lengths".into());
    }
    let key = super::circuit_cache_key(common, prover_data);
    let plan_ref = cached_plan(common, key);
    let plan = plan_ref.as_ref().as_ref().map_err(|e| e.clone())?;
    if plan.disabled.load(Ordering::Relaxed) {
        return Err("disabled after a mismatch".into());
    }

    // Auxiliary data: k_is | betas | gammas | alpha powers [NC][num_terms] | gate data.
    let num_chunks = num_prods + 1;
    let num_terms = nc + nc * num_chunks + common.num_gate_constraints;
    let canon = |v: &F| v.to_canonical_u64();
    let mut aux: Vec<u64> = Vec::new();
    let off_kis = aux.len();
    aux.extend(common.k_is.iter().map(canon));
    let off_betas = aux.len();
    aux.extend(betas.iter().map(canon));
    let off_gammas = aux.len();
    aux.extend(gammas.iter().map(canon));
    let off_alpha = aux.len();
    for &alpha in alphas {
        let mut p = F::ONE;
        for _ in 0..num_terms {
            aux.push(p.to_canonical_u64());
            p *= alpha;
        }
    }
    let off_gate_data = aux.len();
    aux.extend_from_slice(&plan.data);

    let z_h = ZeroPolyOnCoset::<F>::new(lg_n, quotient_degree_bits);
    let rate = 1usize << quotient_degree_bits;
    let mut zh_evals = [0u64; 8];
    let mut zh_invs = [0u64; 8];
    for r in 0..rate {
        zh_evals[r] = z_h.eval(r).to_canonical_u64();
        zh_invs[r] = z_h.eval_inverse(r).to_canonical_u64();
    }
    let mut pih = [0u64; 4];
    for (d, s) in pih.iter_mut().zip(public_inputs_hash) {
        *d = s.to_canonical_u64();
    }
    let mut args = QuotientArgs {
        cs: core::ptr::null(),
        wires: core::ptr::null(),
        zs: core::ptr::null(),
        aux: core::ptr::null(),
        gates: core::ptr::null(),
        out: core::ptr::null_mut(),
        debug: core::ptr::null_mut(),
        coset_shift: F::coset_shift().to_canonical_u64(),
        omega: F::primitive_root_of_unity(lg_lde).to_canonical_u64(),
        n_field: F::from_canonical_usize(n).to_canonical_u64(),
        zh_evals,
        zh_invs,
        pih,
        lg_lde: lg_lde as u32,
        rate_mask: (rate - 1) as u32,
        next_step: rate as u32,
        num_constants: common.num_constants as u32,
        const_prefix: (common.selectors_info.num_selectors() + common.num_lookup_selectors) as u32,
        many_selectors: (common.selectors_info.num_selectors() > 1) as u32,
        num_routed: num_routed as u32,
        num_wires: config.num_wires as u32,
        num_prods: num_prods as u32,
        max_degree: max_degree as u32,
        off_kis: off_kis as u32,
        off_betas: off_betas as u32,
        off_gammas: off_gammas as u32,
        off_alpha: off_alpha as u32,
        num_terms: num_terms as u32,
        off_gate_data: off_gate_data as u32,
        num_gates: plan.gates.len() as u32,
        debug_stride: plan.max_constraints.max(1) as u32,
        leaf_order: leaf_order as u32,
        debug_point: debug_point.map_or(-1, |p| p as i32),
    };

    let coeffs_only = debug_point.is_none()
        && coeffs_wanted(lg_lde)
        && !check_enabled()
        && plan.probation.load(Ordering::Relaxed) == 0
        && !cfg!(test);
    let keep_device_coeffs = coeffs_only
        && common.quotient_degree() == big_n
        && super::defer_host_coeffs_enabled()
        && super::own_lde(lg_n, rate_bits);
    let q_chunk_cols = NC * (big_n / n);

    let total = Instant::now();
    // Fast path: the kept wires and Z LDEs and a cached constants LDE are all on the device, so
    // nothing needs the GPU lock; the kernel runs on a pooled stream alongside the commitments.
    if debug_point.is_none() {
        let kept_lde = |role: u8, c: usize| super::kept(role, c, lg_lde, leaf_order).map(|r| r.ptr as *const u64);
        if let (Some(w), Some(z)) = (kept_lde(super::ROLE_WIRES, cols[1]), kept_lde(super::ROLE_ZS, cols[2])) {
            let const_key = ConstKey { circuit: key, cols: cs_polys.len() };
            if let Some(pin) = ConstPin::get(const_key) {
                let exec = Instant::now();
                args.cs = pin.ptr;
                args.wires = w;
                args.zs = z;
                Q_RESIDENT_USED.fetch_add(1, Ordering::Relaxed);
                let result = range("gpu:quotient_unlocked", || {
                    run_unlocked(&mut args, &aux, &plan.gates, big_n, lg_n, q_chunk_cols, coeffs_only, keep_device_coeffs)
                });
                drop(pin);
                if !keep_all() {
                    super::release_resident();
                }
                return match result {
                    Ok((out, dev_coeffs)) => {
                        Q_GPU.fetch_add(1, Ordering::Relaxed);
                        Q_UNLOCKED.fetch_add(1, Ordering::Relaxed);
                        Q_EXEC_NS.fetch_add(exec.elapsed().as_nanos() as u64, Ordering::Relaxed);
                        stage_log::quotient_event("gpu", "", exec.elapsed().as_secs_f64(), total.elapsed().as_secs_f64());
                        Ok((out, big_n, coeffs_only, dev_coeffs, plan_ref.clone()))
                    }
                    Err(e) if e.contains("out of memory") => {
                        unsafe { ffi::cudaGetLastError() };
                        Q_OOM.fetch_add(1, Ordering::Relaxed);
                        Err("gpu_oom".into())
                    }
                    Err(e) => {
                        Q_FAILED.store(true, Ordering::Relaxed);
                        log::error!("plonky2 GPU quotient failed, using the CPU from now on: {e}");
                        Err("gpu_error".into())
                    }
                };
            }
        }
    }
    let wait = Instant::now();
    let mut state = range("gpu:quotient_lock_wait", || b.state.lock().unwrap_or_else(|e| e.into_inner()));
    Q_LOCK_WAIT_NS.fetch_add(wait.elapsed().as_nanos() as u64, Ordering::Relaxed);
    let exec = Instant::now();
    // The wires and Z LDEs kept by this proof's commitments, when their shapes match.
    let kept_lde = |role: u8, c: usize| super::kept(role, c, lg_lde, leaf_order).map(|r| r.ptr as *const u64);
    let wires_lde = kept_lde(super::ROLE_WIRES, cols[1]).map_or(Lde::Upload(&wires.polynomials), Lde::Device);
    let zs_lde = kept_lde(super::ROLE_ZS, cols[2]).map_or(Lde::Upload(&zs.polynomials), Lde::Device);
    if matches!((&wires_lde, &zs_lde), (Lde::Device(_), Lde::Device(_))) && debug_point.is_none() {
        Q_RESIDENT_USED.fetch_add(1, Ordering::Relaxed);
    }
    let mut result = range("gpu:quotient", || {
        device_run(
            &mut state.q,
            &mut args,
            ConstKey { circuit: key, cols: cs_polys.len() },
            cs_polys,
            wires_lde,
            zs_lde,
            n,
            big_n,
            lg_n,
            rate_bits,
            &aux,
            &plan.gates,
            q_chunk_cols,
            coeffs_only,
            keep_device_coeffs,
        )
    });
    // Running out of device memory is not a device fault: drop the caches and use the CPU for
    // this quotient.
    let oom = matches!(&result, Err(e) if e.contains("out of memory"));
    if oom {
        release_device_caches(&mut state.q);
        Q_OOM.fetch_add(1, Ordering::Relaxed);
        result = Err("oom".into());
    }
    drop(state);
    if debug_point.is_none() && !keep_all() {
        // The commitments' LDEs are not needed after the quotient (openings and FRI read them
        // otherwise).
        super::release_resident();
    }
    match result {
        Ok((out, dev_coeffs)) => {
            if debug_point.is_none() {
                Q_GPU.fetch_add(1, Ordering::Relaxed);
                Q_EXEC_NS.fetch_add(exec.elapsed().as_nanos() as u64, Ordering::Relaxed);
                stage_log::quotient_event("gpu", "", exec.elapsed().as_secs_f64(), total.elapsed().as_secs_f64());
            }
            Ok((out, big_n, coeffs_only, dev_coeffs, plan_ref.clone()))
        }
        Err(e) if e == "oom" => {
            log::warn!("plonky2 GPU quotient: out of device memory, caches dropped, this quotient on the CPU");
            Err("gpu_oom".into())
        }
        Err(e) => {
            Q_FAILED.store(true, Ordering::Relaxed);
            log::error!("plonky2 GPU quotient failed, using the CPU from now on: {e}");
            Err("gpu_error".into())
        }
    }
}

/// A batch's LDE: already on the device, or to be uploaded and extended.
enum Lde<'a, F: RichField> {
    Device(*const u64),
    Upload(&'a [PolynomialCoeffs<F>]),
}

/// Packs `polys` (canonical, column after column), uploads them and extends them into `dst`.
#[allow(clippy::too_many_arguments)]
fn upload_lde<F: RichField>(
    input: &mut Pinned,
    d_in: &mut DevBuf,
    polys: &[PolynomialCoeffs<F>],
    n: usize,
    lg_n: usize,
    rate_bits: usize,
    dst: *mut c_void,
    lap: &mut impl FnMut(&'static str),
) -> GpuResult<()> {
    let cols = polys.len();
    let host = input.ensure(cols * n)?;
    range("gpu:quotient_pack", || {
        host.par_chunks_mut(n).zip(polys.par_iter()).for_each(|(dst, p)| {
            if super::own_lde(lg_n, rate_bits) && TypeId::of::<F>() == TypeId::of::<GoldilocksField>() {
                // The own LDE canonicalises on load. SAFETY: F == GoldilocksField (repr(transparent) u64).
                dst.copy_from_slice(unsafe { core::slice::from_raw_parts(p.coeffs.as_ptr() as *const u64, p.coeffs.len()) });
            } else {
                for (d, c) in dst.iter_mut().zip(&p.coeffs) {
                    *d = c.to_canonical_u64();
                }
            }
        })
    });
    lap("q_pack");
    let d_in = d_in.ensure(cols * n)?;
    cuda(unsafe { ffi::cudaMemcpy(d_in, host.as_ptr() as *const c_void, cols * n * 8, ffi::H2D) }, "quotient H2D")?;
    lap("q_h2d");
    range("gpu:quotient_lde", || super::coset_lde(dst, d_in, lg_n, rate_bits, cols))?;
    lap("q_lde");
    Ok(())
}

/// Cache key binding a constants/sigmas LDE to full circuit digest, layout, and column count.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ConstKey {
    circuit: CircuitCacheKey,
    cols: usize,
}

/// Per-circuit constants/sigmas LDEs kept on the device (least recently used evicted), at most
/// `PLONKY2_GPU_CONST_CACHE_BYTES` (default 2 GiB). Only used under the GPU lock.
struct ConstCache {
    entries: HashMap<ConstKey, (usize, usize, u64, u32)>, // key -> (ptr, bytes, last use, pins)
    bytes: usize,
    tick: u64,
}

/// A cached constants LDE held by a quotient running outside the GPU lock: it cannot be evicted
/// until dropped.
struct ConstPin {
    key: ConstKey,
    ptr: *const u64,
}

impl ConstPin {
    fn get(key: ConstKey) -> Option<Self> {
        let mut c = CONST_CACHE.get()?.lock().unwrap_or_else(|e| e.into_inner());
        c.tick += 1;
        let tick = c.tick;
        let e = c.entries.get_mut(&key)?;
        e.2 = tick;
        e.3 += 1;
        Q_CONST_HITS.fetch_add(1, Ordering::Relaxed);
        Some(Self { key, ptr: e.0 as *const u64 })
    }
}

impl Drop for ConstPin {
    fn drop(&mut self) {
        if let Some(cache) = CONST_CACHE.get() {
            if let Some(e) = cache.lock().unwrap_or_else(|e| e.into_inner()).entries.get_mut(&self.key) {
                e.3 -= 1;
            }
        }
    }
}

fn const_budget() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("PLONKY2_GPU_CONST_CACHE_BYTES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(if super::high_vram_pipeline() { 8 << 30 } else { 2 << 30 })
    })
}

static CONST_CACHE: OnceLock<Mutex<ConstCache>> = OnceLock::new();
static Q_CONST_HITS: AtomicU64 = AtomicU64::new(0);
/// Constants LDEs that did not fit in the cache (extended into scratch instead).
static Q_CONST_NO_ROOM: AtomicU64 = AtomicU64::new(0);
static Q_RESIDENT_USED: AtomicU64 = AtomicU64::new(0);

/// (constants cache hits, wires+Z LDEs taken from the commitments, quotients run outside the GPU
/// lock).
pub fn reuse_stats() -> (u64, u64, u64) {
    (Q_CONST_HITS.load(Ordering::Relaxed), Q_RESIDENT_USED.load(Ordering::Relaxed), Q_UNLOCKED.load(Ordering::Relaxed))
}

/// The constants/sigmas LDE of circuit `key`: cached, or extended now (into the cache when it
/// fits, else into `fallback`).
#[allow(clippy::too_many_arguments)]
fn constants_lde<F: RichField>(
    q: &mut QuotientBufs,
    key: ConstKey,
    polys: &[PolynomialCoeffs<F>],
    n: usize,
    big_n: usize,
    lg_n: usize,
    rate_bits: usize,
    lap: &mut impl FnMut(&'static str),
) -> GpuResult<*const u64> {
    let cache = CONST_CACHE.get_or_init(|| Mutex::new(ConstCache { entries: HashMap::new(), bytes: 0, tick: 0 }));
    let mut c = cache.lock().unwrap_or_else(|e| e.into_inner());
    c.tick += 1;
    let tick = c.tick;
    if let Some(e) = c.entries.get_mut(&key) {
        e.2 = tick;
        Q_CONST_HITS.fetch_add(1, Ordering::Relaxed);
        return Ok(e.0 as *const u64);
    }
    let bytes = polys.len() * big_n * 8;
    while c.bytes + bytes <= const_budget() && !super::device_room(bytes) && evict_lru(&mut c) {}
    if !super::device_room(bytes) {
        // Idle kept-LDE buffers count against the device's free memory too.
        super::trim_resident_pool();
    }
    while c.bytes + bytes > const_budget() && evict_lru(&mut c) {}
    if c.bytes + bytes > const_budget() || !super::device_room(bytes) {
        Q_CONST_NO_ROOM.fetch_add(1, Ordering::Relaxed);
        let dst = q.d_cs.ensure(polys.len() * big_n)?;
        upload_lde(&mut q.input, &mut q.d_in, polys, n, lg_n, rate_bits, dst, lap)?;
        return Ok(dst as *const u64);
    }
    let mut p = core::ptr::null_mut();
    cuda(unsafe { ffi::cudaMalloc(&mut p, bytes) }, "cudaMalloc (constants cache)")?;
    if let Err(e) = upload_lde(&mut q.input, &mut q.d_in, polys, n, lg_n, rate_bits, p, lap) {
        unsafe { ffi::cudaFree(p) };
        return Err(e);
    }
    c.entries.insert(key, (p as usize, bytes, tick, 0));
    c.bytes += bytes;
    Ok(p as *const u64)
}

/// Runs `f` with circuit `key`'s constants/sigmas LDE on the device (layout as `own_lde`): a
/// pinned cache entry, without the GPU lock; otherwise under the lock, extended now if needed (into
/// the cache, or the quotient's scratch buffer, which the lock keeps ours until `f` returns).
pub(super) fn with_constants<F: RichField, R>(
    circuit_key: CircuitCacheKey,
    polys: &[PolynomialCoeffs<F>],
    lg_n: usize,
    rate_bits: usize,
    f: impl FnOnce(*const u64) -> GpuResult<R>,
) -> GpuResult<R> {
    let key = ConstKey { circuit: circuit_key, cols: polys.len() };
    if let Some(pin) = ConstPin::get(key) {
        let r = f(pin.ptr);
        drop(pin);
        return r;
    }
    let b = backend().ok_or("GPU backend unavailable")?;
    let mut state = range("gpu:fri_lock_wait", || b.state.lock().unwrap_or_else(|e| e.into_inner()));
    let n = 1usize << lg_n;
    let ptr = constants_lde(&mut state.q, key, polys, n, n << rate_bits, lg_n, rate_bits, &mut |_| {})?;
    f(ptr)
}

/// Frees the least recently used constants LDE that no quotient is reading; false when none can
/// be evicted.
fn evict_lru(c: &mut ConstCache) -> bool {
    let Some((&old, &(ptr, b, _, _))) = c.entries.iter().filter(|(_, e)| e.3 == 0).min_by_key(|(_, e)| e.2) else {
        return false;
    };
    unsafe { ffi::cudaFree(ptr as *mut c_void) };
    c.entries.remove(&old);
    c.bytes -= b;
    true
}

/// After running out of device memory: frees every cache the quotient keeps (call under the GPU
/// lock) and clears the error.
pub(super) fn release_device_caches(q: &mut QuotientBufs) {
    if let Some(cache) = CONST_CACHE.get() {
        let mut c = cache.lock().unwrap_or_else(|e| e.into_inner());
        while evict_lru(&mut c) {}
    }
    for b in [&mut q.d_in, &mut q.d_cs, &mut q.d_wires, &mut q.d_zs] {
        b.release();
    }
    super::trim_resident_pool();
    unsafe { ffi::cudaGetLastError() };
}

#[allow(clippy::too_many_arguments)]
fn device_run<F: RichField>(
    q: &mut QuotientBufs,
    args: &mut QuotientArgs,
    key: ConstKey,
    cs: &[PolynomialCoeffs<F>],
    wires: Lde<F>,
    zs: Lde<F>,
    n: usize,
    big_n: usize,
    lg_n: usize,
    rate_bits: usize,
    aux: &[u64],
    gates: &[GateDesc],
    q_chunk_cols: usize,
    coeffs_only: bool,
    keep_device_coeffs: bool,
) -> GpuResult<(Vec<u64>, bool)> {
    init_once()?;
    let mut t = Instant::now();
    let mut lap = |name: &'static str| {
        stage_log::detail(name, t.elapsed().as_secs_f64());
        t = Instant::now();
    };
    args.cs = constants_lde(q, key, cs, n, big_n, lg_n, rate_bits, &mut lap)?;
    args.wires = match wires {
        Lde::Device(p) => p,
        Lde::Upload(polys) => {
            let dst = q.d_wires.ensure(polys.len() * big_n)?;
            upload_lde(&mut q.input, &mut q.d_in, polys, n, lg_n, rate_bits, dst, &mut lap)?;
            dst as *const u64
        }
    };
    args.zs = match zs {
        Lde::Device(p) => p,
        Lde::Upload(polys) => {
            let dst = q.d_zs.ensure(polys.len() * big_n)?;
            upload_lde(&mut q.input, &mut q.d_in, polys, n, lg_n, rate_bits, dst, &mut lap)?;
            dst as *const u64
        }
    };

    let d_aux = q.d_aux.ensure(aux.len())?;
    cuda(unsafe { ffi::cudaMemcpy(d_aux, aux.as_ptr() as *const c_void, aux.len() * 8, ffi::H2D) }, "quotient aux")?;
    let gate_bytes = core::mem::size_of_val(gates);
    let d_gates = q.d_gates.ensure(gate_bytes.div_ceil(8))?;
    cuda(unsafe { ffi::cudaMemcpy(d_gates, gates.as_ptr() as *const c_void, gate_bytes, ffi::H2D) }, "quotient gates")?;
    let d_out = q.d_out.ensure(NC * big_n)?;
    let want_coeffs = args.debug_point < 0 && coeffs_wanted(args.lg_lde as usize);
    let debug_len = gates.len() * args.debug_stride as usize;
    let d_debug = if args.debug_point >= 0 { q.d_debug.ensure(debug_len)? } else { core::ptr::null_mut() };
    args.aux = d_aux as *const u64;
    args.gates = d_gates as *const GateDesc;
    args.out = d_out as *mut u64;
    args.debug = d_debug as *mut u64;
    range("gpu:quotient_kernel", || -> GpuResult<()> {
        let mut kernel_guard = super::StreamGuard::new(core::ptr::null_mut());
        super::ktime::start(core::ptr::null_mut());
        cuda(unsafe { plonky2_quotient_launch(args, core::ptr::null_mut()) }, "quotient kernel launch")?;
        super::ktime::lap(core::ptr::null_mut(), "qL.kernel");
        sync("quotient kernel")?;
        kernel_guard.disarm();
        super::ktime::collect();
        Ok(())
    })?;
    lap("q_kernel");
    let (src, len) = if args.debug_point >= 0 { (d_debug, debug_len) } else { (d_out, NC * big_n) };
    let mut dev_coeffs = false;
    let out = if coeffs_only {
        if keep_device_coeffs {
            if let Some(d_coef) = super::RESIDENT_POOL.take(len * 8) {
                let mut stream_guard = super::StreamGuard::new(core::ptr::null_mut());
                let coef_slot = stream_guard.track(Some((d_coef as usize, len * 8)));
                coset_coeffs(d_coef, d_out, args.lg_lde as usize, core::ptr::null_mut())?;
                sync("quotient coset intt")?;
                stream_guard.disarm();
                let (p, b) = stream_guard.take(coef_slot).expect("guarded");
                super::record_resident_buf(p, b, q_chunk_cols, lg_n, false, super::ROLE_QUOTIENT_COEFFS);
                dev_coeffs = true;
                Vec::new()
            } else {
                let d_coef = q.d_coef.ensure(NC * big_n)?;
                coset_coeffs(d_coef, d_out, args.lg_lde as usize, core::ptr::null_mut())?;
                let host = q.out.ensure(len)?;
                cuda(unsafe { ffi::cudaMemcpy(host.as_mut_ptr() as *mut c_void, d_coef, len * 8, ffi::D2H) }, "quotient coefficients D2H")?;
                host[..len].to_vec()
            }
        } else {
            let d_coef = q.d_coef.ensure(NC * big_n)?;
            coset_coeffs(d_coef, d_out, args.lg_lde as usize, core::ptr::null_mut())?;
            let host = q.out.ensure(len)?;
            cuda(unsafe { ffi::cudaMemcpy(host.as_mut_ptr() as *mut c_void, d_coef, len * 8, ffi::D2H) }, "quotient coefficients D2H")?;
            host[..len].to_vec()
        }
    } else {
        let host = q.out.ensure(len * if want_coeffs { 2 } else { 1 })?;
        cuda(unsafe { ffi::cudaMemcpy(host.as_mut_ptr() as *mut c_void, src, len * 8, ffi::D2H) }, "quotient D2H")?;
        if want_coeffs {
            let d_coef = q.d_coef.ensure(NC * big_n)?;
            coset_coeffs(d_coef, d_out, args.lg_lde as usize, core::ptr::null_mut())?;
            cuda(unsafe { ffi::cudaMemcpy(host[len..].as_mut_ptr() as *mut c_void, d_coef, len * 8, ffi::D2H) }, "quotient coefficients D2H")?;
        }
        host[..len * if want_coeffs { 2 } else { 1 }].to_vec()
    };
    lap("q_d2h");
    // Large LDEs (secp) leave scratch of a gigabyte or more: free it rather than hold it between
    // quotients, where it would starve the kept LDEs and caches of room.
    let scratch_keep = if super::high_vram_pipeline() { 512 << 20 } else { QUOTIENT_SCRATCH_KEEP };
    for b in [&mut q.d_in, &mut q.d_cs, &mut q.d_wires, &mut q.d_zs, &mut q.d_out, &mut q.d_coef] {
        if b.cap_u64 * 8 > scratch_keep {
            b.release();
        }
    }
    Ok((out, dev_coeffs))
}

/// Quotient scratch buffers above this size are freed after use.
const QUOTIENT_SCRATCH_KEEP: usize = 256 << 20;

/// `PLONKY2_GPU_QIFFT=1`: the quotient's coefficients come from a coset inverse NTT on the device
/// (downloaded with the values) and go straight to the quotient commitment, instead of a
/// transpose and a coset IFFT per challenge on the CPU. Up to 2^MAX_LG points.
pub(crate) fn coeffs_wanted(lg_lde: usize) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| super::stage_enabled("PLONKY2_GPU_QIFFT")) && lg_lde <= MAX_LG
}

/// The quotient's coefficients (per challenge, natural order) from its values on the LDE coset.
fn coset_coeffs(dst: *mut c_void, src: *const c_void, lg_lde: usize, stream: *mut c_void) -> GpuResult<()> {
    use plonky2_field::types::{Field, PrimeField64};
    let omega = GoldilocksField::primitive_root_of_unity(lg_lde).to_canonical_u64();
    let shift_inv = GoldilocksField::coset_shift().inverse().to_canonical_u64();
    cuda(
        unsafe { plonky2_coset_intt(dst as *mut u64, src as *const u64, lg_lde as u32, NC as u32, omega, shift_inv, stream) },
        "quotient coset intt",
    )
}

std::thread_local! {
    /// The current proof's quotient coefficients ([challenge][point], raw) and their length.
    static COEFFS: core::cell::RefCell<Option<(Vec<u64>, usize)>> = const { core::cell::RefCell::new(None) };
    /// True when the current proof's quotient chunk coefficients are already resident in VRAM
    /// (`ROLE_QUOTIENT_COEFFS`), skipping D2H + host chunking + H2D.
    static DEVICE_COEFFS: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

pub(super) fn take_tls_state() -> (Option<(Vec<u64>, usize)>, bool) {
    (
        COEFFS.with(|c| c.borrow_mut().take()),
        DEVICE_COEFFS.with(|c| c.replace(false)),
    )
}

pub(super) fn restore_tls_state(coeffs: Option<(Vec<u64>, usize)>, device_coeffs: bool) {
    COEFFS.with(|c| *c.borrow_mut() = coeffs);
    DEVICE_COEFFS.with(|c| c.set(device_coeffs));
}

/// Takes the device-resident quotient chunk coefficients `(ptr, cols)` if ready for this proof.
pub(crate) fn take_device_coeffs(lg_n: usize) -> Option<(*const c_void, usize)> {
    if !DEVICE_COEFFS.with(|c| c.replace(false)) {
        return None;
    }
    let res = super::kept_by_role(super::ROLE_QUOTIENT_COEFFS, lg_n)?;
    Some((res.ptr as *const c_void, res.cols))
}

/// Takes the quotient coefficients the GPU left for this proof's quotient commitment.
pub(crate) fn take_coeffs<F: RichField>() -> Option<Vec<PolynomialCoeffs<F>>> {
    let (raw, n) = COEFFS.with(|c| c.borrow_mut().take())?;
    Some(
        raw.par_chunks_exact(n)
            .map(|c| PolynomialCoeffs::new(c.iter().map(|&x| F::from_canonical_u64(x)).collect()))
            .collect(),
    )
}

/// Device buffers and a non-blocking stream for one quotient running outside the GPU lock.
struct QCtx {
    stream: usize,
    staging: Pinned,
    out: Pinned,
    d_aux: DevBuf,
    d_gates: DevBuf,
    d_out: DevBuf,
    d_coef: DevBuf,
}

impl Drop for QCtx {
    fn drop(&mut self) {
        if self.stream == 0 {
            return;
        }
        let s = self.stream as *mut c_void;
        if unsafe { ffi::cudaStreamSynchronize(s) } == 0 {
            self.staging.release();
            self.out.release();
            self.d_aux.release();
            self.d_gates.release();
            self.d_out.release();
            self.d_coef.release();
            unsafe { ffi::cudaStreamDestroy(s) };
        } else {
            super::mark_proof_sync_failed();
            super::QUARANTINED.fetch_add(1, Ordering::Relaxed);
            log::error!("plonky2 GPU quotient: could not confirm stream idle on drop; quarantining context buffers");
        }
    }
}

// The raw pointers are only used by the thread that took the context from the pool.
unsafe impl Send for QCtx {}

static Q_CTXS: Mutex<Vec<QCtx>> = Mutex::new(Vec::new());

/// Runs the kernel with `args.cs`, `args.wires` and `args.zs` already pointing at device data.
#[allow(clippy::too_many_arguments)]
fn run_unlocked(
    args: &mut QuotientArgs,
    aux: &[u64],
    gates: &[GateDesc],
    big_n: usize,
    lg_n: usize,
    q_chunk_cols: usize,
    coeffs_only: bool,
    keep_device_coeffs: bool,
) -> GpuResult<(Vec<u64>, bool)> {
    init_once()?;
    let mut ctx = match Q_CTXS.lock().unwrap_or_else(|e| e.into_inner()).pop() {
        Some(c) => c,
        None => {
            let mut stream = core::ptr::null_mut();
            cuda(unsafe { ffi::cudaStreamCreateWithFlags(&mut stream, 1) }, "quotient stream")?;
            QCtx {
                stream: stream as usize,
                staging: Pinned::empty(),
                out: Pinned::empty(),
                d_aux: DevBuf::empty(),
                d_gates: DevBuf::empty(),
                d_out: DevBuf::empty(),
                d_coef: DevBuf::empty(),
            }
        }
    };
    let result = ctx_run(&mut ctx, args, aux, gates, big_n, lg_n, q_chunk_cols, coeffs_only, keep_device_coeffs);
    if result.is_ok() {
        // After an error the stream may still be busy; such a context is dropped.
        Q_CTXS.lock().unwrap_or_else(|e| e.into_inner()).push(ctx);
    }
    result
}

#[allow(clippy::too_many_arguments)]
fn ctx_run(
    ctx: &mut QCtx,
    args: &mut QuotientArgs,
    aux: &[u64],
    gates: &[GateDesc],
    big_n: usize,
    lg_n: usize,
    q_chunk_cols: usize,
    coeffs_only: bool,
    keep_device_coeffs: bool,
) -> GpuResult<(Vec<u64>, bool)> {
    let stream = ctx.stream as *mut c_void;
    let gate_bytes = core::mem::size_of_val(gates);
    let gate_u64 = gate_bytes.div_ceil(8);
    // Aux data and gate descriptors go up from pinned staging, asynchronously on this stream.
    let host = ctx.staging.ensure(aux.len() + gate_u64)?;
    host[..aux.len()].copy_from_slice(aux);
    unsafe {
        core::ptr::copy_nonoverlapping(gates.as_ptr() as *const u8, host[aux.len()..].as_mut_ptr() as *mut u8, gate_bytes)
    };
    let d_aux = ctx.d_aux.ensure(aux.len())?;
    let d_gates = ctx.d_gates.ensure(gate_u64)?;
    let d_out = ctx.d_out.ensure(NC * big_n)?;
    cuda(unsafe { ffi::cudaMemcpyAsync(d_aux, host.as_ptr() as *const c_void, aux.len() * 8, ffi::H2D, stream) }, "quotient aux")?;
    cuda(
        unsafe { ffi::cudaMemcpyAsync(d_gates, host[aux.len()..].as_ptr() as *const c_void, gate_bytes, ffi::H2D, stream) },
        "quotient gates",
    )?;
    args.aux = d_aux as *const u64;
    args.gates = d_gates as *const GateDesc;
    args.out = d_out as *mut u64;
    args.debug = core::ptr::null_mut();
    let big = args.lg_lde >= 18;
    let ph = |small: &'static str, large: &'static str| if big { large } else { small };
    super::ktime::start(stream);
    cuda(unsafe { plonky2_quotient_launch(args, stream) }, "quotient kernel launch")?;
    super::ktime::lap(stream, ph("q.kernel", "q.kernel.L"));
    let want_coeffs = coeffs_wanted(args.lg_lde as usize);
    let len = NC * big_n;
    if coeffs_only && keep_device_coeffs {
        if let Some(d_coef) = super::RESIDENT_POOL.take(len * 8) {
            let mut stream_guard = super::StreamGuard::new(stream);
            let coef_slot = stream_guard.track(Some((d_coef as usize, len * 8)));
            coset_coeffs(d_coef, d_out, args.lg_lde as usize, stream)?;
            super::ktime::lap(stream, ph("q.coset_intt", "q.coset_intt.L"));
            cuda(unsafe { ffi::cudaStreamSynchronize(stream) }, "quotient sync")?;
            stream_guard.disarm();
            super::ktime::collect();
            let (p, b) = stream_guard.take(coef_slot).expect("guarded");
            super::record_resident_buf(p, b, q_chunk_cols, lg_n, false, super::ROLE_QUOTIENT_COEFFS);
            return Ok((Vec::new(), true));
        }
    }
    let total_out = if coeffs_only { len } else { len * if want_coeffs { 2 } else { 1 } };
    let out = ctx.out.ensure(total_out)?;
    if coeffs_only {
        let d_coef = ctx.d_coef.ensure(len)?;
        coset_coeffs(d_coef, d_out, args.lg_lde as usize, stream)?;
        super::ktime::lap(stream, ph("q.coset_intt", "q.coset_intt.L"));
        cuda(unsafe { ffi::cudaMemcpyAsync(out.as_mut_ptr() as *mut c_void, d_coef, len * 8, ffi::D2H, stream) }, "quotient coefficients D2H")?;
        super::ktime::lap(stream, ph("q.d2h_coef", "q.d2h_coef.L"));
    } else {
        cuda(unsafe { ffi::cudaMemcpyAsync(out.as_mut_ptr() as *mut c_void, d_out, len * 8, ffi::D2H, stream) }, "quotient D2H")?;
        super::ktime::lap(stream, ph("q.d2h", "q.d2h.L"));
        if want_coeffs {
            let d_coef = ctx.d_coef.ensure(len)?;
            coset_coeffs(d_coef, d_out, args.lg_lde as usize, stream)?;
            super::ktime::lap(stream, ph("q.coset_intt", "q.coset_intt.L"));
            cuda(unsafe { ffi::cudaMemcpyAsync(out[len..].as_mut_ptr() as *mut c_void, d_coef, len * 8, ffi::D2H, stream) }, "quotient coefficients D2H")?;
            super::ktime::lap(stream, ph("q.d2h_coef", "q.d2h_coef.L"));
        }
    }
    cuda(unsafe { ffi::cudaStreamSynchronize(stream) }, "quotient sync")?;
    super::ktime::collect();
    Ok((out[..total_out].to_vec(), false))
}

/// At LDE point `k`, compares every gate's unfiltered constraints computed by the kernel with the
/// CPU's and describes the differences (for check-mode mismatches).
#[allow(clippy::too_many_arguments)]
pub(crate) fn diagnose<F: RichField + Extendable<D>, C: GenericConfig<D, F = F>, const D: usize>(
    common: &CommonCircuitData<F, D>,
    prover_data: &ProverOnlyCircuitData<F, C, D>,
    public_inputs_hash: &[F],
    wires: &PolynomialBatch<F, C, D>,
    zs: &PolynomialBatch<F, C, D>,
    betas: &[F],
    gammas: &[F],
    alphas: &[F],
    k: usize,
) -> String {
    let dbg = match run(common, prover_data, public_inputs_hash, wires, zs, betas, gammas, alphas, Some(k)) {
        Ok((v, _, _, _, _)) => v,
        Err(e) => return format!("debug run failed: {e}"),
    };
    let stride = common.gates.iter().map(|g| g.0.num_constraints()).max().unwrap_or(1).max(1);
    let cs_row = match prover_data.constants_sigmas_commitment.try_get_lde_values(k, 1) {
        Ok(r) => r,
        Err(e) => return format!("debug run failed reading constants leaf at point {k}: {e}"),
    };
    let wire_row = match wires.try_get_lde_values(k, 1) {
        Ok(r) => r,
        Err(e) => return format!("debug run failed reading wire leaf at point {k}: {e}"),
    };
    let prefix = common.selectors_info.num_selectors() + common.num_lookup_selectors;
    let pih = HashOut::<F>::from_partial(public_inputs_hash);
    let vars = EvaluationVarsBaseBatch::new(1, &cs_row[prefix..common.num_constants], wire_row, &pih);
    let mut report = Vec::new();
    for (gi, g) in common.gates.iter().enumerate() {
        let cpu = g.0.eval_unfiltered_base_batch(vars);
        let gpu = &dbg[gi * stride..gi * stride + cpu.len()];
        let bad: Vec<usize> = (0..cpu.len()).filter(|&c| cpu[c].to_canonical_u64() != gpu[c]).collect();
        if !bad.is_empty() {
            report.push(format!(
                "{}: {} of {} constraints differ, first #{} cpu {} gpu {}",
                g.0.id().chars().take(60).collect::<String>(),
                bad.len(),
                cpu.len(),
                bad[0],
                cpu[bad[0]].to_canonical_u64(),
                gpu[bad[0]]
            ));
        }
    }
    let _ = zs;
    if report.is_empty() {
        format!("point {k}: every gate's constraints match; the difference is in the vanishing terms")
    } else {
        format!("point {k}: {}", report.join("; "))
    }
}

#[cfg(test)]
mod tests {
    use anyhow::Result;

    use super::*;
    use crate::field::types::Field;
    use crate::gates::noop::NoopGate;
    use crate::iop::witness::{PartialWitness, WitnessWrite};
    use crate::plonk::circuit_builder::CircuitBuilder;
    use crate::plonk::circuit_data::CircuitConfig;
    use crate::plonk::config::PoseidonGoldilocksConfig;

    // GPU counters are process-wide. Run only the selected test in a fresh
    // process so concurrent proofs cannot satisfy its path assertions.
    fn isolated_quotient_test(name: &str, run: fn() -> Result<()>) -> Result<()> {
        const CHILD: &str = "PLONKY2_QUOTIENT_TEST_CHILD";
        const DONE: &str = "PLONKY2_QUOTIENT_TEST_FINISHED";
        if std::env::var(CHILD).as_deref() == Ok(name) {
            if enabled() {
                run()?;
            } else {
                anyhow::ensure!(!require_gpu(), "GPU quotient required but unavailable or disabled");
                eprintln!("skipped: GPU quotient disabled or GPU unavailable");
            }
            println!("{DONE}");
            return Ok(());
        }

        let (_, module) = module_path!().split_once("::").unwrap();
        let output = std::process::Command::new(std::env::current_exe()?)
            .env(CHILD, name)
            .args(["--exact", &format!("{module}::{name}"), "--nocapture"])
            .output()?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        eprint!("{}", String::from_utf8_lossy(&output.stderr));
        // libtest also exits successfully if --exact matches zero tests.
        anyhow::ensure!(
            output.status.success() && stdout.contains(DONE),
            "{name} child failed or did not run ({}): {stdout}",
            output.status
        );
        Ok(())
    }

    fn require_gpu() -> bool {
        std::env::var("PSY_REQUIRE_GPU").as_deref() == Ok("1")
    }

    /// A recursive verifier circuit uses every standard recursion gate; proving it with
    /// `PLONKY2_GPU=1 PLONKY2_GPU_QUOTIENT=1` runs the kernel, and the test build compares every
    /// GPU quotient with the CPU's (a mismatch panics with a per-gate diagnosis).
    #[test]
    fn recursive_circuit_quotient_on_gpu() -> Result<()> {
        isolated_quotient_test("recursive_circuit_quotient_on_gpu", || check_recursive_quotient(false))
    }

    #[test]
    fn merkle_poseidon_quotient_on_gpu() -> Result<()> {
        isolated_quotient_test("merkle_poseidon_quotient_on_gpu", || check_recursive_quotient(true))
    }

    fn check_recursive_quotient(packed: bool) -> Result<()> {
        const D: usize = 2;
        type C = PoseidonGoldilocksConfig;
        type F = GoldilocksField;
        let config = CircuitConfig::standard_recursion_config();

        let mut builder = CircuitBuilder::<F, D>::new(config.clone());
        for _ in 0..4_000 {
            builder.add_gate(NoopGate, vec![]);
        }
        let inner = builder.build::<C>();
        let inner_proof = inner.prove(PartialWitness::new())?;

        let mut builder = CircuitBuilder::<F, D>::new(config);
        let mut pw = PartialWitness::new();
        let pt = builder.add_virtual_proof_with_pis(&inner.common);
        if packed {
            builder.reserve_merkle_poseidon_rows(pt.proof.opening_proof.num_merkle_compressions());
        }
        pw.set_proof_with_pis_target(&pt, &inner_proof)?;
        let vd = builder.add_virtual_verifier_data(inner.common.config.fri_config.cap_height);
        pw.set_cap_target(&vd.constants_sigmas_cap, &inner.verifier_only.constants_sigmas_cap)?;
        pw.set_hash_target(vd.circuit_digest, inner.verifier_only.circuit_digest)?;
        builder.verify_proof::<C>(&pt, &vd, &inner.common);
        let outer = builder.build::<C>();
        let gpu_plan = plan(&outer.common).map_err(anyhow::Error::msg)?;
        assert_eq!(gpu_plan.gates.iter().any(|g| g.kind == kind::MERKLE_POSEIDON), packed);

        // Device memory shortages (other processes on a shared card) send paths to the CPU by
        // design; the assertions that a path ran are skipped when one happened.
        let shortages = || {
            super::resident_stats().1
                + super::perm::no_room_count()
                + super::stats().oom_fallbacks
                + Q_OOM.load(Ordering::Relaxed)
                + Q_CONST_NO_ROOM.load(Ordering::Relaxed)
        };
        let shortages_before = shortages();
        let before = Q_GPU.load(Ordering::Relaxed);
        let reused_before = Q_RESIDENT_USED.load(Ordering::Relaxed);
        let intt_before = super::stats().intt_commits;
        let pp_before = super::perm::pp_count();
        let pp_kept_before = super::perm::kept_values_count();
        let open_before = super::open::open_count();
        let leaves_before = super::device_leaf_commits();
        let proof = outer.prove(pw.clone())?;
        outer.verify(proof)?;
        if shortages() != shortages_before && !require_gpu() {
            eprintln!("device memory was short during the test: path assertions skipped");
            return Ok(());
        }
        if super::device_leaves_enabled() && backend().is_some_and(|b| b.min_lde_rows <= 1 << 10) {
            // The proof verified with its leaves read from the kept LDEs.
            assert!(super::device_leaf_commits() >= leaves_before + 2, "commitments did not keep their leaves on the device");
        }
        if super::open::enabled() && backend().is_some_and(|b| b.min_lde_rows <= 1 << 10) {
            // Compared with OpeningSet::new in prove() under cfg(test).
            assert!(super::open::open_count() > open_before, "openings did not run on the GPU");
        }
        if super::perm::enabled() {
            // Compared with the CPU in prove() under cfg(test).
            assert!(super::perm::pp_count() > pp_before, "partial products did not run on the GPU");
            if super::intt_enabled() && backend().is_some_and(|b| b.min_lde_rows <= 1 << 10) {
                assert!(super::perm::kept_values_count() > pp_kept_before, "partial products re-uploaded the wire values");
            }
        }
        if super::intt_enabled() && backend().is_some_and(|b| b.min_lde_rows <= 1 << 10) {
            // Wires and Z come from values: both interpolated on the device.
            assert!(super::stats().intt_commits >= intt_before + 2, "values commitments did not use the device interpolation");
        }
        assert!(Q_GPU.load(Ordering::Relaxed) > before, "the outer proof's quotient did not run on the GPU");
        // With every commitment on the GPU, the quotient reads the commitments' kept LDEs; the
        // second proof also finds the constants cached and runs outside the GPU lock.
        if backend().is_some_and(|b| b.min_lde_rows <= 1 << 10) {
            assert!(Q_RESIDENT_USED.load(Ordering::Relaxed) > reused_before, "kept LDEs were not used");
            let unlocked_before = Q_UNLOCKED.load(Ordering::Relaxed);
            let (fri_before, _, _, _) = super::super::fri::fri_stats();
            let proof = outer.prove(pw)?;
            outer.verify(proof)?;
            if shortages() != shortages_before && !require_gpu() {
                eprintln!("device memory was short during the test: path assertions skipped");
                return Ok(());
            }
            assert!(Q_UNLOCKED.load(Ordering::Relaxed) > unlocked_before, "the second quotient took the locked path");
            // With PLONKY2_GPU_FRI=1 the final polynomial comes from the kept LDEs, and (in tests)
            // equals the CPU's.
            let (fri, _, fri_mismatch, _) = super::super::fri::fri_stats();
            if super::super::fri::enabled() {
                assert!(fri > fri_before, "the FRI final polynomial did not run on the GPU");
            }
            assert_eq!(fri_mismatch, 0, "GPU FRI final polynomial differs from the CPU");
        }
        Ok(())
    }

    /// ExponentiationGate (with Arithmetic, Constant and PublicInput gates).
    #[test]
    fn exponentiation_quotient_on_gpu() -> Result<()> {
        isolated_quotient_test("exponentiation_quotient_on_gpu", check_exponentiation_quotient)
    }

    fn check_exponentiation_quotient() -> Result<()> {
        const D: usize = 2;
        type C = PoseidonGoldilocksConfig;
        type F = GoldilocksField;
        let mut builder = CircuitBuilder::<F, D>::new(CircuitConfig::standard_recursion_config());
        let mut pw = PartialWitness::new();
        for k in 0..40u64 {
            let base = builder.add_virtual_target();
            pw.set_target(base, F::from_canonical_u64(3 + k))?;
            let power = builder.exp_u64(base, 0x1234_5678_9abc + k);
            let sum = builder.add(power, base);
            builder.register_public_input(sum);
        }
        let data = builder.build::<C>();
        assert!(data.common.gates.iter().any(|g| g.0.as_any().is::<ExponentiationGate<F, D>>()));
        plan(&data.common).map_err(anyhow::Error::msg)?;
        let before = Q_GPU.load(Ordering::Relaxed);
        let proof = data.prove(pw)?;
        data.verify(proof)?;
        assert!(Q_GPU.load(Ordering::Relaxed) > before, "the quotient did not run on the GPU");
        Ok(())
    }

    /// Writes the device Poseidon constants to `$PLONKY2_DUMP_POSEIDON` (for the gpu-lab benches).
    #[test]
    #[ignore]
    fn dump_poseidon_constants() {
        let path = std::env::var("PLONKY2_DUMP_POSEIDON").expect("set PLONKY2_DUMP_POSEIDON");
        let bytes: Vec<u8> = poseidon_constants().iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn psy_u32_gate_ids_parse() {
        let cmp = "ComparisonGate { num_bits: 32, num_chunks: 16, _phantom: PhantomData<plonky2_field::goldilocks_field::GoldilocksField> }<D=2>";
        assert_eq!(psy_u32_gate(cmp, 88), Some((kind::COMPARISON, 32, 16, 0)));
        assert_eq!(psy_u32_gate(cmp, 87), None);
        let add = "U32AddManyGate { num_addends: 3, num_ops: 5, _phantom: PhantomData<plonky2_field::goldilocks_field::GoldilocksField> }";
        assert_eq!(psy_u32_gate(add, 105), Some((kind::U32_ADD_MANY, 3, 5, 18)));
        assert_eq!(psy_u32_gate("U32InterleaveGate { num_ops: 4 }", 136), Some((kind::U32_INTERLEAVE, 4, 0, 0)));
        assert_eq!(psy_u32_gate("UninterleaveToU32Gate { num_ops: 2 }", 134), Some((kind::UNINTERLEAVE_U32, 2, 0, 0)));
        assert_eq!(psy_u32_gate("U32RangeCheckGate { num_input_limbs: 8, _phantom: PhantomData<F> }", 136), Some((kind::U32_RANGE_CHECK, 8, 0, 0)));
        assert_eq!(psy_u32_gate("U32RangeCheckGate { num_input_limbs: 8 }", 135), None);
        assert_eq!(psy_u32_gate("SomeOtherGate { num_ops: 4 }", 136), None);
    }

    #[test]
    fn circuit_cache_keys_distinguish_digest_words_and_layout() {
        let mut builder1 = CircuitBuilder::<GoldilocksField, 2>::new(CircuitConfig::standard_recursion_config());
        let a = builder1.add_virtual_target();
        let b = builder1.add_virtual_target();
        let c = builder1.mul_add(a, b, a);
        builder1.register_public_input(c);
        let d1 = builder1.build::<PoseidonGoldilocksConfig>();

        let k1 = super::super::circuit_cache_key(&d1.common, &d1.prover_only);
        // Same first digest word, different upper digest words -> distinct key.
        let mut k2 = k1;
        k2.circuit_digest[1] ^= 1;
        assert_ne!(k1, k2);
        // Same full digest, different layout parameters -> distinct key.
        let mut k3 = k1;
        k3.degree_bits += 1;
        assert_ne!(k1, k3);
        let mut k4 = k1;
        k4.num_gates += 1;
        assert_ne!(k1, k4);
        assert_ne!(
            ConstKey { circuit: k1, cols: 10 },
            ConstKey { circuit: k1, cols: 11 }
        );
        // Different circuit -> distinct plan cache entry.
        let mut builder2 = CircuitBuilder::<GoldilocksField, 2>::new(CircuitConfig::standard_recursion_config());
        let x = builder2.add_virtual_target();
        let y = builder2.add(x, x);
        builder2.register_public_input(y);
        let d2 = builder2.build::<PoseidonGoldilocksConfig>();
        let k_d2 = super::super::circuit_cache_key(&d2.common, &d2.prover_only);
        assert_ne!(k1, k_d2);
        let p1 = cached_plan(&d1.common, k1);
        let p2 = cached_plan(&d2.common, k_d2);
        assert!(!Arc::ptr_eq(&p1, &p2), "distinct circuits must not share plan cache entries");
    }
}
