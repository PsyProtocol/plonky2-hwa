//! Optional CUDA backend for polynomial commitments (coset LDE -> transpose + bit reversal ->
//! Poseidon Merkle tree), built on the zeknox kernels (feature `cuda`).
//!
//! Runtime control:
//! - Only `PLONKY2_GPU=1` or `PLONKY2_GPU=full` requests CUDA. If device discovery or
//!   initialization fails, the process warns once and stays on the CPU.
//! - `PLONKY2_GPU_MIN_LDE_ROWS` (default 2^20): a commitment goes to the GPU only if its LDE
//!   (extended) row count `2^(degree_bits + rate_bits)` is at least this many rows.
//! - Device selection is `CUDA_VISIBLE_DEVICES`; the backend always uses device 0 of what is
//!   visible.
//!
//! Correctness contract (tests in the GPU lab): outputs are bit-identical to the CPU path. Inputs
//! are canonicalised on the CPU before upload because zeknox's NTT mis-reduces values >= p.
//!
//! Concurrency: a commitment first claims an exclusive output buffer set (pinned leaves + digests)
//! from a bounded pool (`PLONKY2_GPU_OUTPUT_BUFFERS`, default 2), then takes the process-wide GPU
//! lock for upload, kernels and the synchronous download into its own set. The lock is released
//! once the device work is complete; the plonky2 `MerkleTree` is rebuilt outside the lock from the
//! claimed set, which returns to the pool only after the rebuild (a guard also returns it on
//! panic). Later commitments therefore never overwrite data still being rebuilt. Returned sets keep
//! at most `PLONKY2_GPU_OUTPUT_BUFFER_BYTES` (default 4 GiB) of pinned memory in total, and a
//! refused leaf lease never leaves its leaf buffer behind. The lock does not coordinate with
//! other processes (another proxy, or the Go Groth16 backend) sharing the same GPU.

use std::string::String;
use std::vec::Vec;
use core::any::TypeId;
use core::ffi::{c_char, c_void, CStr};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Instant;

use plonky2_field::goldilocks_field::GoldilocksField;
use plonky2_field::polynomial::{PolynomialCoeffs, PolynomialValues};
use plonky2_maybe_rayon::*;

use crate::gpu_probe::{self, Mode};
use crate::hash::hash_types::{HashOut, RichField};
use crate::hash::merkle_tree::{MerkleCap, MerkleTree};
use crate::hash::poseidon::PoseidonHash;
use crate::plonk::config::Hasher;
use crate::util::stage_log;

pub(crate) mod fri;
pub(crate) mod ktime;
mod leaf_pool;
pub(crate) mod open;
pub(crate) mod perm;
pub(crate) mod pow;
pub(crate) mod quotient;

const P: u64 = 0xffff_ffff_0000_0001;
const HASH_U64: usize = 4;
const SALT_SIZE: usize = crate::fri::oracle::SALT_SIZE;
/// Domain tag for per-leaf blinding salt derivation ("PSYSALT1" < P); matches `quotient.cu`.
const SALT_DOMAIN_TAG: u64 = 0x5053_5953_414C_5431;
/// Twiddles are precomputed up to this NTT size; larger commitments stay on the CPU.
const MAX_LG: usize = 21;

/// Fresh per-commitment 256-bit blinding key (4 canonical Goldilocks field elements).
fn fresh_salt_seed() -> [u64; 4] {
    use plonky2_field::types::{PrimeField64, Sample};
    core::array::from_fn(|_| GoldilocksField::rand().to_canonical_u64())
}

/// Derives the 4 blinding salt elements for leaf `row` (matches `derive_leaf_salt` in `quotient.cu`).
fn derive_leaf_salt(seed: [u64; 4], row: usize) -> [u64; 4] {
    use crate::hash::poseidon::Poseidon;
    use plonky2_field::types::{Field, PrimeField64};
    let mut state = [GoldilocksField::ZERO; 12];
    state[0] = GoldilocksField::from_canonical_u64(row as u64);
    state[1] = GoldilocksField::from_canonical_u64(SALT_DOMAIN_TAG);
    for k in 0..4 {
        state[8 + k] = GoldilocksField::from_canonical_u64(seed[k]);
    }
    let out = GoldilocksField::poseidon(state);
    core::array::from_fn(|k| (out[k] + GoldilocksField::from_canonical_u64(seed[k])).to_canonical_u64())
}

mod ffi {
    use super::*;

    #[repr(C)]
    pub struct RustError {
        pub code: i32,
        pub message: *mut c_char,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    #[allow(dead_code)]
    pub enum Order {
        NN = 0,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    #[allow(dead_code)]
    pub enum Direction {
        Forward = 0,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    #[allow(dead_code)]
    pub enum NttType {
        Standard = 0,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct NttConfig {
        pub batches: u32,
        pub order: Order,
        pub ntt_type: NttType,
        pub extension_rate_bits: u32,
        pub are_inputs_on_device: bool,
        pub are_outputs_on_device: bool,
        pub with_coset: bool,
        pub is_multi_gpu: bool,
        pub salt_size: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct TransposeConfig {
        pub batches: u32,
        pub are_inputs_on_device: bool,
        pub are_outputs_on_device: bool,
    }

    extern "C" {
        pub fn init_twiddle_factors(device_id: usize, lg_n: usize) -> RustError;
        pub fn init_coset(device_id: usize, lg_n: usize, coset_gen: u64) -> RustError;
        pub fn compute_batched_lde(
            device_id: usize,
            output: *mut c_void,
            input: *mut c_void,
            lg_domain_size: u32,
            direction: Direction,
            cfg: NttConfig,
        ) -> RustError;
        pub fn compute_transpose_rev(
            device_id: usize,
            output: *mut c_void,
            input: *mut c_void,
            lg_n: u32,
            cfg: TransposeConfig,
        ) -> RustError;
        pub fn fill_digests_buf_linear_gpu_with_gpu_ptr(
            digests_buf_gpu_ptr: *mut c_void,
            cap_buf_gpu_ptr: *mut c_void,
            leaves_buf_gpu_ptr: *mut c_void,
            digests_buf_size: u64,
            cap_buf_size: u64,
            leaves_buf_size: u64,
            leaf_size: u64,
            cap_height: u64,
            hash_type: u64,
            gpu_id: u64,
        );

        pub fn cudaGetDeviceCount(count: *mut i32) -> i32;
        pub fn cudaSetDevice(device: i32) -> i32;
        pub fn cudaMalloc(ptr: *mut *mut c_void, size: usize) -> i32;
        pub fn cudaFree(ptr: *mut c_void) -> i32;
        pub fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
        pub fn cudaMemcpy2D(dst: *mut c_void, dpitch: usize, src: *const c_void, spitch: usize, width: usize, height: usize, kind: i32) -> i32;
        pub fn cudaDeviceSynchronize() -> i32;
        pub fn cudaGetLastError() -> i32;
        pub fn cudaGetErrorString(err: i32) -> *const c_char;
        pub fn cudaMallocHost(ptr: *mut *mut c_void, size: usize) -> i32;
        pub fn cudaStreamCreateWithFlags(stream: *mut *mut c_void, flags: u32) -> i32;
        pub fn cudaStreamDestroy(stream: *mut c_void) -> i32;
        pub fn cudaMemcpyAsync(dst: *mut c_void, src: *const c_void, count: usize, kind: i32, stream: *mut c_void) -> i32;
        pub fn cudaFreeHost(ptr: *mut c_void) -> i32;
        pub fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
        pub fn cudaSetDeviceFlags(flags: u32) -> i32;
        pub fn cudaStreamSynchronize(stream: *mut c_void) -> i32;
        pub fn cudaEventCreateWithFlags(event: *mut *mut c_void, flags: u32) -> i32;
        pub fn cudaEventDestroy(event: *mut c_void) -> i32;
        pub fn cudaEventRecord(event: *mut c_void, stream: *mut c_void) -> i32;
        pub fn cudaStreamWaitEvent(stream: *mut c_void, event: *mut c_void, flags: u32) -> i32;
    }

    pub const H2D: i32 = 1;
    pub const D2H: i32 = 2;
}

pub(crate) const CUDA_ERROR_MEMORY_ALLOCATION: i32 = 2;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GpuError {
    is_oom: bool,
    message: String,
}

impl GpuError {
    pub(crate) fn from_cuda_code(code: i32, message: String) -> Self {
        Self {
            is_oom: code == CUDA_ERROR_MEMORY_ALLOCATION,
            message,
        }
    }

    pub(crate) fn from_zeknox_code(code: i32, message: String) -> Self {
        // zeknox `CUDA_OK(expr)` throws `cuda_error{-code, str}` while direct
        // `RustError{cudaErrorMemoryAllocation}` returns `+code`.
        Self {
            is_oom: code == CUDA_ERROR_MEMORY_ALLOCATION || code == -CUDA_ERROR_MEMORY_ALLOCATION,
            message,
        }
    }

    pub(crate) fn fatal(message: impl Into<String>) -> Self {
        Self {
            is_oom: false,
            message: message.into(),
        }
    }

    pub(crate) fn is_oom(&self) -> bool {
        self.is_oom
    }

    pub(crate) fn message(&self) -> &str {
        &self.message
    }
}

impl core::fmt::Display for GpuError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.message)
    }
}

impl From<String> for GpuError {
    fn from(message: String) -> Self {
        Self::fatal(message)
    }
}

impl From<&str> for GpuError {
    fn from(message: &str) -> Self {
        Self::fatal(message)
    }
}

impl From<GpuError> for String {
    fn from(error: GpuError) -> Self {
        error.message
    }
}

type GpuResult<T> = Result<T, GpuError>;

/// `PLONKY2_GPU_MERKLE=zeknox`: build commitment Merkle trees with zeknox's kernels (heap layout,
/// reordered afterwards) instead of `plonky2_merkle` (about 1.9x faster, same digests).
fn zeknox_merkle() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("PLONKY2_GPU_MERKLE").ok().as_deref() == Some("zeknox"))
}

/// Coset LDEs with `plonky2_coset_lde` (column-major, in leaf order; with the transpose 3.5-4x
/// faster than zeknox's LDE plus `compute_transpose_rev`) for `lg_n <= 18`, unless
/// `PLONKY2_GPU_LDE=zeknox`. Larger LDEs, and all with the switch, use zeknox (column-major,
/// natural order). Every LDE of a circuit has the same `lg_n`, so a quotient's inputs all share
/// one layout.
pub(crate) fn own_lde(lg_n: usize, rate_bits: usize) -> bool {
    static ZEKNOX: OnceLock<bool> = OnceLock::new();
    let zeknox = *ZEKNOX.get_or_init(|| std::env::var("PLONKY2_GPU_LDE").ok().as_deref() == Some("zeknox"));
    !zeknox && (1..=18).contains(&lg_n) && rate_bits <= 4
}

/// Extends `cols` canonical coefficient columns (column-major, `2^lg_n` each, on the device) into
/// `dst` with the layout `own_lde` selects. Synchronous.
pub(crate) fn coset_lde(dst: *mut c_void, src: *mut c_void, lg_n: usize, rate_bits: usize, cols: usize) -> GpuResult<()> {
    coset_lde_on(dst, src, lg_n, rate_bits, cols, core::ptr::null_mut())?;
    sync("coset lde")
}

/// `coset_lde` queued on `stream` (ours), or synchronous after `stream` (zeknox's, which runs on
/// the legacy stream).
fn coset_lde_on(dst: *mut c_void, src: *mut c_void, lg_n: usize, rate_bits: usize, cols: usize, stream: *mut c_void) -> GpuResult<()> {
    use plonky2_field::types::{Field, PrimeField64};
    if own_lde(lg_n, rate_bits) {
        let omega = GoldilocksField::primitive_root_of_unity(lg_n + rate_bits).to_canonical_u64();
        let shift = GoldilocksField::coset_shift().to_canonical_u64();
        return cuda(
            unsafe { plonky2_coset_lde(dst as *mut u64, src as *const u64, lg_n as u32, rate_bits as u32, cols as u32, omega, shift, stream) },
            "coset lde",
        );
    }
    stream_sync(stream, "before lde")?;
    let cfg = ffi::NttConfig {
        batches: cols as u32,
        order: ffi::Order::NN,
        ntt_type: ffi::NttType::Standard,
        extension_rate_bits: rate_bits as u32,
        are_inputs_on_device: true,
        are_outputs_on_device: true,
        with_coset: true,
        is_multi_gpu: false,
        salt_size: 0,
    };
    // zeknox's LDE synchronises internally.
    zeknox(unsafe { ffi::compute_batched_lde(0, dst, src, lg_n as u32, ffi::Direction::Forward, cfg) }, "lde")?;
    sync("lde")
}

extern "C" {
    fn plonky2_merkle(digests: *mut u64, cap: *mut u64, leaves: *const u64, lg_rows: u32, cols: u32, cap_height: u32, stream: *mut c_void) -> i32;
    fn plonky2_merkle_cols(digests: *mut u64, cap: *mut u64, leaves: *const u64, lg_rows: u32, cols: u32, cap_height: u32, stream: *mut c_void) -> i32;
    fn plonky2_merkle_cols_salted(
        digests: *mut u64,
        cap: *mut u64,
        leaves: *const u64,
        lg_rows: u32,
        cols: u32,
        cap_height: u32,
        s0: u64,
        s1: u64,
        s2: u64,
        s3: u64,
        stream: *mut c_void,
    ) -> i32;
    fn plonky2_digest_layout(dst: *mut u64, src: *const u64, per_subtree: u32, lg_leaves: u32, num_subtrees: u32) -> i32;
    fn plonky2_gather_merkle_proof(
        out: *mut u64,
        digests: *const u64,
        leaf_index: u32,
        lg_rows: u32,
        cap_height: u32,
        stream: *mut c_void,
    ) -> i32;
    fn plonky2_gather_merkle_proofs_batch(
        out: *mut u64,
        digests: *const u64,
        indices: *const u32,
        num_queries: u32,
        lg_rows: u32,
        cap_height: u32,
        stream: *mut c_void,
    ) -> i32;
    fn plonky2_gather_leaves_batch(
        out: *mut u64,
        src: *const u64,
        indices: *const u32,
        num_queries: u32,
        rows: u32,
        cols: u32,
        col_major: u32,
        stream: *mut c_void,
    ) -> i32;
    fn plonky2_deinterleave_bitrev_coset0(
        dst_ab: *mut u64,
        src_leaf_ext: *const u64,
        lg_n: u32,
        stream: *mut c_void,
    ) -> i32;
    fn plonky2_gather_witness(
        dst: *mut u64,
        unique_vals: *const u64,
        wire_to_compact: *const u32,
        total: usize,
        stream: *mut c_void,
    ) -> i32;
    fn plonky2_coset_lde(dst: *mut u64, src: *const u64, lg_n: u32, rate_bits: u32, cols: u32, omega: u64, shift: u64, stream: *mut c_void) -> i32;
    fn plonky2_transpose(dst: *mut u64, src: *const u64, rows: u32, cols: u32, stream: *mut c_void) -> i32;
    fn plonky2_transpose_salted(
        dst: *mut u64,
        src: *const u64,
        rows: u32,
        cols: u32,
        s0: u64,
        s1: u64,
        s2: u64,
        s3: u64,
        stream: *mut c_void,
    ) -> i32;
    fn plonky2_intt(dst: *mut u64, src: *const u64, lg_n: u32, cols: u32, omega_n: u64, stream: *mut c_void) -> i32;
}

/// Independent of BACKEND: its construction consults stage toggles and VRAM budgets.
/// Neither the probe nor init_device may call back into those helpers.
fn gpu_mode() -> Option<Mode> {
    static MODE: std::sync::LazyLock<Option<Mode>> = std::sync::LazyLock::new(|| {
        let mode = gpu_probe::requested(
            std::env::var("PLONKY2_GPU").ok().as_deref(),
            std::env::var("PLONKY2_GPU_FULL").ok().as_deref(),
        )?;
        if let Err(e) = init_device() {
            log::warn!("plonky2 GPU requested but unavailable ({e}); falling back to CPU");
            return None;
        }
        Some(mode)
    });
    *MODE
}

pub(crate) fn gpu_available() -> bool {
    gpu_mode().is_some()
}

/// `PLONKY2_GPU=full`, or `PLONKY2_GPU=1` with `PLONKY2_GPU_FULL=1`.
pub(crate) fn full_pipeline_enabled() -> bool {
    gpu_mode() == Some(Mode::Full)
}

/// Resolves a per-stage GPU toggle: explicit `"1"` enables, any other explicit value disables;
/// when unset, inherits `full_pipeline_enabled()`.
pub(crate) fn stage_enabled(var: &str) -> bool {
    if !gpu_available() {
        return false;
    }
    match std::env::var(var).ok().as_deref() {
        Some("1") => true,
        Some(_) => false,
        None => full_pipeline_enabled(),
    }
}

/// `PLONKY2_GPU_INTT=1`: commitments from values (wires, Z and partial products) upload the
/// values and interpolate them on the device (`plonky2_intt`), instead of an IFFT per column on
/// the CPU; the coefficients come back with the tree.
static INTT_COMMITS: AtomicU64 = AtomicU64::new(0);
static DEVICE_LEAF_COMMITS: AtomicU64 = AtomicU64::new(0);

/// `PLONKY2_GPU_DEVICE_LEAVES=1`: a commitment whose LDE is kept on the device for the proof
/// leaves its Merkle leaves there too. The tree hashes the column-major LDE directly (no
/// transpose), nothing is downloaded, and the leaves are rows of the kept LDE copied out when
/// read (the FRI queries read a few dozen; a CPU fallback reading many copies them all once).
pub(crate) fn device_leaves_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| stage_enabled("PLONKY2_GPU_DEVICE_LEAVES"))
}

/// `PLONKY2_GPU_DEVICE_DIGESTS=1` (on by default with `PLONKY2_GPU=full`): keeps Merkle tree
/// digests in VRAM for the duration of a proof and fetches only the queried sibling path (~15 KB
/// instead of 134 MB per `2^18` commitment).
pub(crate) fn device_digests_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| stage_enabled("PLONKY2_GPU_DEVICE_DIGESTS"))
}

pub(crate) fn intt_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| stage_enabled("PLONKY2_GPU_INTT"))
}

/// Whether interpolated/quotient polynomial coefficients stay in VRAM during proofs instead of
/// being copied back to `PolynomialBatch.polynomials` eagerly (downloaded lazily only if a later
/// stage falls back to CPU).
pub(crate) fn defer_host_coeffs_enabled() -> bool {
    device_leaves_enabled()
        && device_digests_enabled()
        && open::enabled()
        && fri::enabled()
        && !fri::check_enabled()
        && !cfg!(test)
}

/// Total VRAM of device 0 in bytes (0 if unavailable). Cached once after device init.
pub(crate) fn device_total_bytes() -> usize {
    if !gpu_available() {
        return 0;
    }
    static TOTAL: OnceLock<usize> = OnceLock::new();
    *TOTAL.get_or_init(|| {
        let (mut free, mut total) = (0usize, 0usize);
        if unsafe { ffi::cudaMemGetInfo(&mut free, &mut total) } == 0 {
            total
        } else {
            0
        }
    })
}

/// True when `PLONKY2_GPU=full` (or `PLONKY2_GPU_FULL=1`) is running on a >= 16 GiB GPU (e.g.
/// RTX 3090 24 GB), enabling higher VRAM cache/resident/workspace budgets.
pub(crate) fn high_vram_pipeline() -> bool {
    full_pipeline_enabled() && device_total_bytes() >= (16 << 30)
}

extern "C" {
    fn plonky2_nvtx_push(name: *const c_char);
    fn plonky2_nvtx_pop();
}

/// `PLONKY2_NVTX=1`: emit NVTX ranges (for Nsight Systems) around prover stages and GPU steps.
pub fn nvtx_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("PLONKY2_NVTX").ok().as_deref() == Some("1") && gpu_available())
}

/// Runs `f` inside an NVTX range named `name` when NVTX is enabled.
pub fn range<R>(name: &'static str, f: impl FnOnce() -> R) -> R {
    if !nvtx_enabled() {
        return f();
    }
    std::thread_local! {
        static NAMES: core::cell::RefCell<std::collections::HashMap<&'static str, std::ffi::CString>> =
            core::cell::RefCell::new(std::collections::HashMap::new());
    }
    NAMES.with(|n| {
        let mut n = n.borrow_mut();
        let c = n.entry(name).or_insert_with(|| std::ffi::CString::new(name).unwrap());
        unsafe { plonky2_nvtx_push(c.as_ptr()) };
    });
    let r = f();
    unsafe { plonky2_nvtx_pop() };
    r
}

fn cuda(code: i32, what: &str) -> GpuResult<()> {
    if code == 0 {
        return Ok(());
    }
    let msg = unsafe { CStr::from_ptr(ffi::cudaGetErrorString(code)) }.to_string_lossy();
    Err(GpuError::from_cuda_code(code, format!("{what}: CUDA error {code}: {msg}")))
}

fn zeknox(err: ffi::RustError, what: &str) -> GpuResult<()> {
    if err.code == 0 {
        return Ok(());
    }
    let msg = if err.message.is_null() {
        String::new()
    } else {
        let m = unsafe { CStr::from_ptr(err.message) }.to_string_lossy().into_owned();
        unsafe { libc_free(err.message as *mut c_void) };
        m
    };
    Err(GpuError::from_zeknox_code(err.code, format!("{what}: zeknox error {}: {msg}", err.code)))
}

extern "C" {
    #[link_name = "free"]
    fn libc_free(p: *mut c_void);
}

/// Lab-only fault injection (feature `gpu-fault-injection`): `PLONKY2_GPU_FAULT` selects
/// `run_error`, `d2h_inflight_error`, `d2h_inflight_sync_fail`, `d2h_inflight_panic`, `rebuild_panic`, or
/// `oom_after_d2h_coeffs`. Setting `PLONKY2_GPU_FAULT_RESTAGE_FAIL=1` alongside
/// `oom_after_d2h_coeffs` also injects an OOM error during the retry input re-stage
/// (`oom_restage_error_hits`).
/// `PLONKY2_GPU_FAULT_COUNT` (default 1) limits how many times `inject()` fires.
#[cfg(feature = "gpu-fault-injection")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FaultInjectionStats {
    pub run_error_hits: u64,
    pub d2h_inflight_error_hits: u64,
    pub d2h_inflight_sync_fail_hits: u64,
    pub sync_fail_confirm_hits: u64,
    pub rebuild_panic_hits: u64,
    pub oom_after_d2h_coeffs_hits: u64,
    pub oom_after_d2h_coeffs_device_leaves_hits: u64,
    pub oom_restage_error_hits: u64,
    pub pool_wait_hits: u64,
    pub quarantined_output_sets: u64,
    pub quarantined_lanes: u64,
    pub resident_pool_free: u64,
    pub extra_lanes_free: u64,
    pub main_lane_retired: bool,
    pub pool_closed: bool,
    pub extra_lanes_closed: bool,
    pub backend_failed: bool,
}

#[cfg(feature = "gpu-fault-injection")]
mod fault_injection {
    use super::*;

    pub static RUN_ERROR_HITS: AtomicU64 = AtomicU64::new(0);
    pub static D2H_INFLIGHT_ERROR_HITS: AtomicU64 = AtomicU64::new(0);
    pub static D2H_INFLIGHT_SYNC_FAIL_HITS: AtomicU64 = AtomicU64::new(0);
    pub static SYNC_FAIL_CONFIRM_HITS: AtomicU64 = AtomicU64::new(0);
    pub static REBUILD_PANIC_HITS: AtomicU64 = AtomicU64::new(0);
    pub static OOM_AFTER_D2H_COEFFS_HITS: AtomicU64 = AtomicU64::new(0);
    pub static OOM_AFTER_D2H_COEFFS_DEVICE_LEAVES_HITS: AtomicU64 = AtomicU64::new(0);
    pub static OOM_RESTAGE_ERROR_HITS: AtomicU64 = AtomicU64::new(0);
    pub static POOL_WAIT_HITS: AtomicU64 = AtomicU64::new(0);
    pub static QUARANTINED_OUTPUT_SETS: AtomicU64 = AtomicU64::new(0);
    pub static QUARANTINED_LANES: AtomicU64 = AtomicU64::new(0);

    static RENDEZVOUS_LOCK: Mutex<bool> = Mutex::new(false);
    static RENDEZVOUS_CV: Condvar = Condvar::new();
    static FAULT_ARMED: OnceLock<AtomicBool> = OnceLock::new();

    pub fn is_armed() -> bool {
        FAULT_ARMED
            .get_or_init(|| {
                let defer = std::env::var("PLONKY2_GPU_FAULT_DEFER_ARM").ok().as_deref() == Some("1");
                AtomicBool::new(!defer)
            })
            .load(Ordering::SeqCst)
    }

    pub fn arm() {
        FAULT_ARMED
            .get_or_init(|| AtomicBool::new(true))
            .store(true, Ordering::SeqCst);
    }

    pub fn record_hit(kind: &str) {
        match kind {
            "run_error" => {
                RUN_ERROR_HITS.fetch_add(1, Ordering::SeqCst);
            }
            "d2h_inflight_error" => {
                D2H_INFLIGHT_ERROR_HITS.fetch_add(1, Ordering::SeqCst);
            }
            "d2h_inflight_sync_fail" => {
                D2H_INFLIGHT_SYNC_FAIL_HITS.fetch_add(1, Ordering::SeqCst);
            }
            "rebuild_panic" => {
                REBUILD_PANIC_HITS.fetch_add(1, Ordering::SeqCst);
            }
            "oom_after_d2h_coeffs" => {
                OOM_AFTER_D2H_COEFFS_HITS.fetch_add(1, Ordering::SeqCst);
            }
            "oom_restage_error" => {
                OOM_RESTAGE_ERROR_HITS.fetch_add(1, Ordering::SeqCst);
            }
            _ => {}
        }
    }

    pub fn notify_pool_waiter_entered() {
        let _g = RENDEZVOUS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        POOL_WAIT_HITS.fetch_add(1, Ordering::SeqCst);
        RENDEZVOUS_CV.notify_all();
    }

    pub fn arm_and_wait_for_pool_waiter() {
        let mut armed = RENDEZVOUS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        *armed = true;
        RENDEZVOUS_CV.notify_all();
        if std::env::var("PLONKY2_GPU_FAULT_WAIT_WAITER").ok().as_deref() != Some("1") {
            return;
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
        while POOL_WAIT_HITS.load(Ordering::SeqCst) == 0 {
            let rem = deadline.saturating_duration_since(std::time::Instant::now());
            if rem.is_zero() {
                panic!("timed out waiting for concurrent Pool::acquire waiter before injecting fault");
            }
            let (next, _) = RENDEZVOUS_CV.wait_timeout(armed, rem).unwrap_or_else(|e| e.into_inner());
            armed = next;
        }
    }

    pub fn wait_until_d2h_armed() {
        let mut armed = RENDEZVOUS_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while !*armed {
            let rem = deadline.saturating_duration_since(std::time::Instant::now());
            assert!(!rem.is_zero(), "timed out waiting for holder thread to reach d2h_inflight fault point");
            let (next, _) = RENDEZVOUS_CV.wait_timeout(armed, rem).unwrap_or_else(|e| e.into_inner());
            armed = next;
        }
    }
}

/// Snapshot of fault-injection branch hits and pool/lane quarantine state (lab only).
#[cfg(feature = "gpu-fault-injection")]
pub fn fault_injection_stats() -> FaultInjectionStats {
    let backend = BACKEND.get().and_then(|b| b.as_ref());
    let main_lane_retired = backend.is_some_and(|b| b.state.lock().unwrap_or_else(|e| e.into_inner()).retired);
    let pool_closed = backend.is_some_and(|b| b.pool.state.lock().unwrap_or_else(|e| e.into_inner()).closed);
    let (extra_lanes_free, extra_lanes_closed) = {
        let extra = EXTRA_LANES.state.lock().unwrap_or_else(|e| e.into_inner());
        (extra.free.len() as u64, extra.closed)
    };
    let resident_pool_free = RESIDENT_POOL.free.lock().unwrap_or_else(|e| e.into_inner()).len() as u64;
    FaultInjectionStats {
        run_error_hits: fault_injection::RUN_ERROR_HITS.load(Ordering::SeqCst),
        d2h_inflight_error_hits: fault_injection::D2H_INFLIGHT_ERROR_HITS.load(Ordering::SeqCst),
        d2h_inflight_sync_fail_hits: fault_injection::D2H_INFLIGHT_SYNC_FAIL_HITS.load(Ordering::SeqCst),
        sync_fail_confirm_hits: fault_injection::SYNC_FAIL_CONFIRM_HITS.load(Ordering::SeqCst),
        rebuild_panic_hits: fault_injection::REBUILD_PANIC_HITS.load(Ordering::SeqCst),
        oom_after_d2h_coeffs_hits: fault_injection::OOM_AFTER_D2H_COEFFS_HITS.load(Ordering::SeqCst),
        oom_after_d2h_coeffs_device_leaves_hits: fault_injection::OOM_AFTER_D2H_COEFFS_DEVICE_LEAVES_HITS.load(Ordering::SeqCst),
        oom_restage_error_hits: fault_injection::OOM_RESTAGE_ERROR_HITS.load(Ordering::SeqCst),
        pool_wait_hits: fault_injection::POOL_WAIT_HITS.load(Ordering::SeqCst),
        quarantined_output_sets: fault_injection::QUARANTINED_OUTPUT_SETS.load(Ordering::SeqCst),
        quarantined_lanes: fault_injection::QUARANTINED_LANES.load(Ordering::SeqCst),
        resident_pool_free,
        extra_lanes_free,
        main_lane_retired,
        pool_closed,
        extra_lanes_closed,
        backend_failed: FAILED.load(Ordering::SeqCst),
    }
}

/// Arms deferred fault injection after preprocessing/circuit setup completes (lab only).
#[cfg(feature = "gpu-fault-injection")]
pub fn arm_fault_injection() {
    fault_injection::arm();
}

/// Blocks until the holder thread reaches the in-flight D2H fault injection point (lab only).
#[cfg(feature = "gpu-fault-injection")]
pub fn wait_for_d2h_inflight_fault_armed() {
    fault_injection::wait_until_d2h_armed();
}

#[cfg(feature = "gpu-fault-injection")]
fn inject(kind: &str) -> bool {
    static LEFT: OnceLock<std::sync::atomic::AtomicI64> = OnceLock::new();
    if !fault_injection::is_armed() || std::env::var("PLONKY2_GPU_FAULT").ok().as_deref() != Some(kind) {
        return false;
    }
    let left = LEFT.get_or_init(|| {
        std::sync::atomic::AtomicI64::new(std::env::var("PLONKY2_GPU_FAULT_COUNT").ok().and_then(|v| v.parse().ok()).unwrap_or(1))
    });
    let hit = left.fetch_sub(1, Ordering::SeqCst) > 0;
    if hit {
        fault_injection::record_hit(kind);
    }
    hit
}

fn sync(what: &str) -> GpuResult<()> {
    cuda(unsafe { ffi::cudaDeviceSynchronize() }, what)?;
    cuda(unsafe { ffi::cudaGetLastError() }, what)
}

fn stream_sync(stream: *mut c_void, what: &str) -> GpuResult<()> {
    cuda(unsafe { ffi::cudaStreamSynchronize(stream) }, what)?;
    cuda(unsafe { ffi::cudaGetLastError() }, what)
}

struct DeviceBuffer {
    ptr: *mut c_void,
}

impl DeviceBuffer {
    fn alloc(len_u64: usize) -> GpuResult<Self> {
        let mut ptr = core::ptr::null_mut();
        cuda(unsafe { ffi::cudaMalloc(&mut ptr, len_u64.max(1) * 8) }, "cudaMalloc")?;
        Ok(Self { ptr })
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        unsafe { ffi::cudaFree(self.ptr) };
    }
}

/// Why a page-locked buffer is allocated or freed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PinnedCause {
    /// First allocation, growth to a larger size, or teardown.
    Growth,
    /// The returned output sets were over their byte budget.
    OverBudget,
    /// The leaf lease was refused.
    LeaseRefused,
}

/// `cudaMallocHost` or `cudaFreeHost` calls: how many, their bytes and their wall time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PinnedCalls {
    pub count: u64,
    pub bytes: u64,
    pub ns: u64,
}

/// [`PinnedCalls`] by cause; an allocation takes the cause of the free it replaces.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PinnedCallsByCause {
    pub growth: PinnedCalls,
    pub over_budget: PinnedCalls,
    pub lease_refused: PinnedCalls,
}

struct PinnedCounters {
    count: AtomicU64,
    bytes: AtomicU64,
    ns: AtomicU64,
}

impl PinnedCounters {
    const fn new() -> Self {
        Self { count: AtomicU64::new(0), bytes: AtomicU64::new(0), ns: AtomicU64::new(0) }
    }

    fn load(&self) -> PinnedCalls {
        PinnedCalls {
            count: self.count.load(Ordering::Relaxed),
            bytes: self.bytes.load(Ordering::Relaxed),
            ns: self.ns.load(Ordering::Relaxed),
        }
    }
}

/// Indexed by [`PinnedCause`].
static PINNED_ALLOCS: [PinnedCounters; 3] = [const { PinnedCounters::new() }; 3];
static PINNED_FREES: [PinnedCounters; 3] = [const { PinnedCounters::new() }; 3];

/// Calls on buffers at least this large are also logged one by one.
const PINNED_LOG_BYTES: usize = 256 << 20;

fn record_pinned_call(call: &str, counters: &[PinnedCounters; 3], cause: PinnedCause, bytes: usize, started: Instant) {
    let elapsed = started.elapsed();
    let counter = &counters[cause as usize];
    counter.count.fetch_add(1, Ordering::Relaxed);
    counter.bytes.fetch_add(bytes as u64, Ordering::Relaxed);
    counter.ns.fetch_add(elapsed.as_nanos() as u64, Ordering::Relaxed);
    if bytes >= PINNED_LOG_BYTES {
        log::info!(
            "plonky2 GPU {call}: bytes={bytes} elapsed_ms={:.1} cause={cause:?} pinned_bytes={}",
            elapsed.as_secs_f64() * 1e3,
            PINNED_BYTES.load(Ordering::Relaxed)
        );
    }
}

fn pinned_calls_by_cause(counters: &[PinnedCounters; 3]) -> PinnedCallsByCause {
    PinnedCallsByCause {
        growth: counters[PinnedCause::Growth as usize].load(),
        over_budget: counters[PinnedCause::OverBudget as usize].load(),
        lease_refused: counters[PinnedCause::LeaseRefused as usize].load(),
    }
}

/// Growable page-locked host buffer.
struct Pinned {
    ptr: *mut u64,
    len: usize,
    /// Why this buffer was last given up; charged to its free and to the next allocation.
    cause: PinnedCause,
}

// Only touched while holding the backend lock.
unsafe impl Send for Pinned {}

impl Pinned {
    const fn empty() -> Self {
        Self { ptr: core::ptr::null_mut(), len: 0, cause: PinnedCause::Growth }
    }

    /// Moves the allocation out for release, leaving an empty buffer that remembers `cause`.
    fn give_up(&mut self, cause: PinnedCause) -> Self {
        if self.ptr.is_null() {
            return Self::empty();
        }
        self.cause = cause;
        core::mem::replace(self, Self { cause, ..Self::empty() })
    }

    fn as_slice(&self) -> &[u64] {
        if self.ptr.is_null() {
            &[]
        } else {
            unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    fn ensure(&mut self, len: usize) -> GpuResult<&mut [u64]> {
        if self.len < len {
            self.release();
            if !self.ptr.is_null() {
                return Err(GpuError::fatal("a pinned buffer that could not be freed cannot grow"));
            }
            let mut p = core::ptr::null_mut();
            let started = Instant::now();
            cuda(unsafe { ffi::cudaMallocHost(&mut p, len * 8) }, "cudaMallocHost")?;
            self.ptr = p as *mut u64;
            self.len = len;
            let now = PINNED_BYTES.fetch_add(len as u64 * 8, Ordering::Relaxed) + len as u64 * 8;
            PINNED_PEAK.fetch_max(now, Ordering::Relaxed);
            record_pinned_call("cudaMallocHost", &PINNED_ALLOCS, self.cause, len * 8, started);
            self.cause = PinnedCause::Growth;
        }
        Ok(unsafe { core::slice::from_raw_parts_mut(self.ptr, len) })
    }

    fn release(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        let started = Instant::now();
        let code = unsafe { ffi::cudaFreeHost(self.ptr as *mut c_void) };
        if code != 0 {
            log::error!("plonky2 GPU: cudaFreeHost failed with {code}; keeping {} pinned bytes", self.len * 8);
            return;
        }
        self.clear_freed(started);
    }

    /// Empties the buffer before logging, so a panic cannot leave the freed pointer behind.
    fn clear_freed(&mut self, started: Instant) {
        let bytes = self.len * 8;
        self.ptr = core::ptr::null_mut();
        self.len = 0;
        PINNED_BYTES.fetch_sub(bytes as u64, Ordering::Relaxed);
        record_pinned_call("cudaFreeHost", &PINNED_FREES, self.cause, bytes, started);
    }
}

/// What the GPU lock guards: lane 0 and the quotient's device buffers.
struct State {
    /// Lane 0: large commitments, and every commitment with one lane.
    lane: Lane,
    /// Set permanently if a sync failure could not confirm lane 0 idle.
    retired: bool,
    q: quotient::QuotientBufs,
}

/// What one commitment needs on the device at a time: a non-blocking stream for its kernels and
/// copies, a second one for the overlapped leaf download (ordered by `event`), pinned staging and
/// a device workspace. `PLONKY2_GPU_COMMIT_LANES=n` runs up to n commitments at once.
struct Lane {
    stream: usize,
    copy_stream: usize,
    event: usize,
    input: Pinned,
    ws: Workspace,
}

// The raw pointers are only used by the thread holding the lane.
unsafe impl Send for Lane {}

impl Lane {
    const fn empty() -> Self {
        Self { stream: 0, copy_stream: 0, event: 0, input: Pinned::empty(), ws: Workspace::new() }
    }

    /// Creates the streams and the event on first use.
    fn ready(&mut self) -> GpuResult<()> {
        if self.stream == 0 {
            let (mut s, mut c, mut e) = (core::ptr::null_mut(), core::ptr::null_mut(), core::ptr::null_mut());
            cuda(unsafe { ffi::cudaStreamCreateWithFlags(&mut s, 1) }, "lane stream")?;
            cuda(unsafe { ffi::cudaStreamCreateWithFlags(&mut c, 1) }, "lane copy stream")?;
            cuda(unsafe { ffi::cudaEventCreateWithFlags(&mut e, 2) }, "lane event")?; // cudaEventDisableTiming
            (self.stream, self.copy_stream, self.event) = (s as usize, c as usize, e as usize);
        }
        Ok(())
    }

    fn sync_streams_if_any(&self) -> bool {
        let s_ok = self.stream == 0 || unsafe { ffi::cudaStreamSynchronize(self.stream as *mut c_void) } == 0;
        let c_ok = self.copy_stream == 0 || unsafe { ffi::cudaStreamSynchronize(self.copy_stream as *mut c_void) } == 0;
        s_ok && c_ok
    }

    /// Frees this lane's CUDA/pinned resources once its streams are confirmed idle.
    fn release_idle(mut self) {
        self.input.release();
        for b in &mut self.ws.bufs {
            b.release();
        }
        if self.event != 0 {
            if unsafe { ffi::cudaEventDestroy(self.event as *mut c_void) } != 0 {
                unsafe { ffi::cudaGetLastError() };
            }
            self.event = 0;
        }
        if self.copy_stream != 0 {
            if unsafe { ffi::cudaStreamDestroy(self.copy_stream as *mut c_void) } != 0 {
                unsafe { ffi::cudaGetLastError() };
            }
            self.copy_stream = 0;
        }
        if self.stream != 0 {
            if unsafe { ffi::cudaStreamDestroy(self.stream as *mut c_void) } != 0 {
                unsafe { ffi::cudaGetLastError() };
            }
            self.stream = 0;
        }
    }
}

/// `PLONKY2_GPU_COMMIT_LANES` (default 4 on >= 16 GiB GPUs with `PLONKY2_GPU=full`, else 1):
/// commitments on the device at once.
fn commit_lanes() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("PLONKY2_GPU_COMMIT_LANES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(if high_vram_pipeline() { 4 } else { 1 })
            .max(1)
    })
}

/// Commitments with an LDE above this size (secp) run on lane 0 only, so the other lanes' device
/// workspaces stay small.
const LANE_BIG_BYTES: usize = 256 << 20;

/// Maximum per-lane reusable workspace allocation bytes (`1 GiB` on >= 16 GiB GPUs with full
/// pipeline, so `2^18` commitments reuse `d_in` without per-call `cudaMalloc`/`cudaFree`).
fn workspace_limit() -> usize {
    if high_vram_pipeline() {
        1 << 30
    } else {
        LANE_BIG_BYTES
    }
}

/// Lanes 1.. (created on demand, at most `commit_lanes() - 1`), idle ones in `free`.
struct ExtraLanesState {
    free: Vec<Lane>,
    created: usize,
    closed: bool,
}

struct ExtraLanePool {
    state: Mutex<ExtraLanesState>,
    freed: Condvar,
}

impl ExtraLanePool {
    const fn new() -> Self {
        Self {
            state: Mutex::new(ExtraLanesState {
                free: Vec::new(),
                created: 0,
                closed: false,
            }),
            freed: Condvar::new(),
        }
    }

    fn close(&self) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.closed = true;
        drop(s);
        self.freed.notify_all();
    }
}

static EXTRA_LANES: ExtraLanePool = ExtraLanePool::new();
static EXTRA_LANE_COMMITS: AtomicU64 = AtomicU64::new(0);

/// A lane held by one commitment. Callers must invoke [`HeldLane::release`] (when idle is
/// confirmed) or [`HeldLane::quarantine`] (when idle cannot be confirmed). `Drop` guards against
/// panic unwinds by checking stream synchronization before releasing.
enum HeldLane {
    Main {
        guard: Option<std::sync::MutexGuard<'static, State>>,
    },
    Extra {
        lane: Option<Lane>,
        pool: &'static ExtraLanePool,
    },
}

impl HeldLane {
    fn lane(&mut self) -> &mut Lane {
        match self {
            Self::Main { guard } => &mut guard.as_mut().expect("held").lane,
            Self::Extra { lane, .. } => lane.as_mut().expect("held"),
        }
    }

    /// Releases a lane whose work completed or was confirmed idle.
    fn release(mut self) {
        match &mut self {
            Self::Main { guard } => {
                drop(guard.take());
            }
            Self::Extra { lane, pool } => {
                if let Some(l) = lane.take() {
                    let mut s = pool.state.lock().unwrap_or_else(|e| e.into_inner());
                    if s.closed {
                        drop(s);
                        l.release_idle();
                    } else {
                        s.free.push(l);
                        drop(s);
                        pool.freed.notify_one();
                    }
                }
            }
        }
    }

    /// Permanently retires/quarantines a lane whose streams could not be confirmed idle.
    /// Does NOT return the lane to the free queue and does NOT notify it as available.
    fn quarantine(mut self) {
        match &mut self {
            Self::Main { guard } => {
                if let Some(mut g) = guard.take() {
                    g.retired = true;
                    let old = core::mem::replace(&mut g.lane, Lane::empty());
                    core::mem::forget(old);
                    #[cfg(feature = "gpu-fault-injection")]
                    fault_injection::QUARANTINED_LANES.fetch_add(1, Ordering::SeqCst);
                }
            }
            Self::Extra { lane, .. } => {
                if let Some(l) = lane.take() {
                    core::mem::forget(l);
                    #[cfg(feature = "gpu-fault-injection")]
                    fault_injection::QUARANTINED_LANES.fetch_add(1, Ordering::SeqCst);
                }
            }
        }
    }
}

impl Drop for HeldLane {
    fn drop(&mut self) {
        match self {
            Self::Main { guard } => {
                if let Some(mut g) = guard.take() {
                    if !g.lane.sync_streams_if_any() {
                        g.retired = true;
                        let old = core::mem::replace(&mut g.lane, Lane::empty());
                        core::mem::forget(old);
                        mark_proof_sync_failed();
                        FAILED.store(true, Ordering::SeqCst);
                        QUARANTINED.fetch_add(1, Ordering::Relaxed);
                        #[cfg(feature = "gpu-fault-injection")]
                        fault_injection::QUARANTINED_LANES.fetch_add(1, Ordering::SeqCst);
                        log::error!("plonky2 GPU: main lane dropped without sync confirmation; retiring lane");
                    }
                }
            }
            Self::Extra { lane, pool } => {
                if let Some(l) = lane.take() {
                    if l.sync_streams_if_any() {
                        let mut s = pool.state.lock().unwrap_or_else(|e| e.into_inner());
                        if s.closed {
                            drop(s);
                            l.release_idle();
                        } else {
                            s.free.push(l);
                            drop(s);
                            pool.freed.notify_one();
                        }
                    } else {
                        mark_proof_sync_failed();
                        FAILED.store(true, Ordering::SeqCst);
                        QUARANTINED.fetch_add(1, Ordering::Relaxed);
                        #[cfg(feature = "gpu-fault-injection")]
                        fault_injection::QUARANTINED_LANES.fetch_add(1, Ordering::SeqCst);
                        log::error!("plonky2 GPU: extra lane dropped without sync confirmation; quarantining lane");
                        core::mem::forget(l);
                    }
                }
            }
        }
    }
}

/// Lane 0 for large commitments (or with one lane); otherwise any free lane, lane 0 included.
/// Returns `None` once the backend/pool has failed or the target lane was retired.
fn acquire_lane(b: &'static Backend, large: bool) -> Option<HeldLane> {
    acquire_lane_from(&b.state, &EXTRA_LANES, &FAILED, commit_lanes(), large)
}

fn acquire_lane_from(
    main_state: &'static Mutex<State>,
    extra: &'static ExtraLanePool,
    failed: &AtomicBool,
    lanes: usize,
    large: bool,
) -> Option<HeldLane> {
    if lanes <= 1 || large {
        let guard = main_state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.retired || failed.load(Ordering::Acquire) {
            return None;
        }
        return Some(HeldLane::Main { guard: Some(guard) });
    }
    loop {
        {
            let mut x = extra.state.lock().unwrap_or_else(|e| e.into_inner());
            if x.closed || failed.load(Ordering::Acquire) {
                return None;
            }
            let lane = match x.free.pop() {
                Some(l) => Some(l),
                None if x.created < lanes - 1 => {
                    x.created += 1;
                    Some(Lane::empty())
                }
                None => None,
            };
            if let Some(l) = lane {
                EXTRA_LANE_COMMITS.fetch_add(1, Ordering::Relaxed);
                return Some(HeldLane::Extra { lane: Some(l), pool: extra });
            }
        }
        match main_state.try_lock() {
            Ok(g) => {
                if !g.retired && !failed.load(Ordering::Acquire) {
                    return Some(HeldLane::Main { guard: Some(g) });
                }
            }
            Err(std::sync::TryLockError::Poisoned(e)) => {
                let g = e.into_inner();
                if !g.retired && !failed.load(Ordering::Acquire) {
                    return Some(HeldLane::Main { guard: Some(g) });
                }
            }
            Err(std::sync::TryLockError::WouldBlock) => {}
        }
        let x = extra.state.lock().unwrap_or_else(|e| e.into_inner());
        if x.closed || failed.load(Ordering::Acquire) {
            return None;
        }
        if !x.free.is_empty() || x.created < lanes - 1 {
            continue;
        }
        // Lane 0 frees without a notification: poll it every few hundred microseconds.
        let _ = extra.freed.wait_timeout(x, std::time::Duration::from_micros(300));
    }
}

/// Growable device buffers reused across commitments (only touched by the lane's holder).
struct Workspace {
    bufs: [DevBuf; 8],
}

impl Workspace {
    const fn new() -> Self {
        Self {
            bufs: [
                DevBuf::empty(),
                DevBuf::empty(),
                DevBuf::empty(),
                DevBuf::empty(),
                DevBuf::empty(),
                DevBuf::empty(),
                DevBuf::empty(),
                DevBuf::empty(),
            ],
        }
    }
}

const WS_IN: usize = 0;
const WS_LDE: usize = 1;
const WS_LEAVES: usize = 2;
const WS_DIGESTS: usize = 3;
const WS_CAP: usize = 4;
const WS_DIGESTS_PLONKY2: usize = 5;
/// Values uploaded for an inverse NTT (commitments from values).
const WS_VALUES: usize = 6;
/// Unique partition-witness values uploaded for `plonky2_gather_witness`.
const WS_UNIQUE: usize = 7;

struct DevBuf {
    ptr: *mut c_void,
    cap_u64: usize,
}

impl DevBuf {
    const fn empty() -> Self {
        Self { ptr: core::ptr::null_mut(), cap_u64: 0 }
    }

    /// Frees the buffer (call under the GPU lock).
    fn release(&mut self) {
        if !self.ptr.is_null() {
            unsafe { ffi::cudaFree(self.ptr) };
            DEVICE_WS_BYTES.fetch_sub(self.cap_u64 as u64 * 8, Ordering::Relaxed);
            self.ptr = core::ptr::null_mut();
            self.cap_u64 = 0;
        }
    }

    fn ensure(&mut self, len_u64: usize) -> GpuResult<*mut c_void> {
        if self.cap_u64 < len_u64.max(1) {
            if !self.ptr.is_null() {
                range("gpu:ws_free", || unsafe { ffi::cudaFree(self.ptr) });
                DEVICE_WS_BYTES.fetch_sub(self.cap_u64 as u64 * 8, Ordering::Relaxed);
                self.ptr = core::ptr::null_mut();
                self.cap_u64 = 0;
            }
            let mut p = core::ptr::null_mut();
            range("gpu:ws_alloc", || cuda(unsafe { ffi::cudaMalloc(&mut p, len_u64.max(1) * 8) }, "cudaMalloc (workspace)"))?;
            self.ptr = p;
            self.cap_u64 = len_u64.max(1);
            DEVICE_WS_ALLOCS.fetch_add(1, Ordering::Relaxed);
            let now = DEVICE_WS_BYTES.fetch_add(self.cap_u64 as u64 * 8, Ordering::Relaxed) + self.cap_u64 as u64 * 8;
            DEVICE_WS_PEAK.fetch_max(now, Ordering::Relaxed);
        }
        Ok(self.ptr)
    }
}

// The raw stream handle is only used while holding the backend lock.
unsafe impl Send for State {}

/// One commitment's pinned output: row-major leaves and (digests || cap).
struct OutputSet {
    leaves: Pinned,
    digests: Pinned,
    /// Canonicalised coefficients when canonicalising outside the GPU lock.
    input: Pinned,
}

impl OutputSet {
    fn pinned_bytes(&self) -> usize {
        (self.leaves.len + self.digests.len + self.input.len) * 8
    }

    /// Takes the largest buffers out of the set until it holds at most `max_bytes`.
    fn take_buffers_over(&mut self, max_bytes: usize) -> Vec<Pinned> {
        let mut taken = Vec::new();
        while self.pinned_bytes() > max_bytes {
            let Some(largest) = [&mut self.leaves, &mut self.digests, &mut self.input].into_iter().max_by_key(|b| b.len)
            else {
                break;
            };
            taken.push(largest.give_up(PinnedCause::OverBudget));
        }
        taken
    }
}

struct PoolState {
    free: Vec<OutputSet>,
    closed: bool,
}

/// Bounded pool of output sets; a claimed set is owned by one commitment until it is rebuilt.
struct Pool {
    size: usize,
    /// Most pinned bytes the returned sets keep (`PLONKY2_GPU_OUTPUT_BUFFER_BYTES`).
    byte_budget: usize,
    state: Mutex<PoolState>,
    returned: Condvar,
}

struct OutputGuard {
    set: Option<OutputSet>,
    pool: &'static Pool,
    /// A commitment whose leaf lease was refused must not keep the leaf buffer it grew.
    is_lease_refused: bool,
}

impl Pool {
    fn new(size: usize, byte_budget: usize) -> Self {
        Self {
            size,
            byte_budget,
            state: Mutex::new(PoolState {
                free: (0..size)
                    .map(|_| OutputSet { leaves: Pinned::empty(), digests: Pinned::empty(), input: Pinned::empty() })
                    .collect(),
                closed: false,
            }),
            returned: Condvar::new(),
        }
    }

    /// Claims an output set, or returns `None` immediately once the pool is closed.
    fn acquire(&'static self) -> Option<OutputGuard> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if state.closed {
                return None;
            }
            if let Some(set) = state.free.pop() {
                return Some(OutputGuard { set: Some(set), pool: self, is_lease_refused: false });
            }
            #[cfg(feature = "gpu-fault-injection")]
            fault_injection::notify_pool_waiter_entered();
            state = self.returned.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Permanently closes the pool and wakes all blocked waiters so they fall back to CPU.
    fn close(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.closed = true;
        drop(state);
        self.returned.notify_all();
    }
}

impl OutputGuard {
    /// Quarantines (leaks) this set permanently so it can never be re-acquired from the pool.
    fn quarantine(mut self) {
        if let Some(set) = self.set.take() {
            core::mem::forget(set);
            #[cfg(feature = "gpu-fault-injection")]
            fault_injection::QUARANTINED_OUTPUT_SETS.fetch_add(1, Ordering::SeqCst);
        }
    }
}

impl Drop for OutputGuard {
    fn drop(&mut self) {
        if let Some(mut set) = self.set.take() {
            let mut excess = Vec::new();
            if self.is_lease_refused {
                excess.push(set.leaves.give_up(PinnedCause::LeaseRefused));
            }
            let mut state = self.pool.state.lock().unwrap_or_else(|e| e.into_inner());
            let idle: usize = state.free.iter().map(OutputSet::pinned_bytes).sum();
            excess.extend(set.take_buffers_over(self.pool.byte_budget.saturating_sub(idle)));
            state.free.push(set);
            drop(state);
            self.pool.returned.notify_one();
            excess.iter_mut().for_each(Pinned::release);
        }
    }
}

const DEFAULT_OUTPUT_BUFFER_BYTES: usize = 4 << 30;

struct Backend {
    min_lde_rows: usize,
    state: Mutex<State>,
    pool: Pool,
    /// `PLONKY2_GPU_LEAF_LEASE=1`: leaves are downloaded into leased pinned buffers that the tree
    /// keeps (no copy); budget `PLONKY2_GPU_LEAF_POOL_BYTES` (default 4 GiB, at most 32 GiB).
    leaf_pool: Option<std::sync::Arc<leaf_pool::LeafPool>>,
}

std::thread_local! {
    /// Depth of `prove_with_partition_witness` calls on this thread.
    static IN_PROOF: core::cell::Cell<u32> = const { core::cell::Cell::new(0) };
}

struct SavedCaptureFrame {
    capture_roles: u8,
    commit_seq: u8,
    resident: Vec<Resident>,
    leaf_views: Vec<std::sync::Arc<AtomicBool>>,
    sync_failed: Option<std::sync::Arc<AtomicBool>>,
    q_coeffs: Option<(Vec<u64>, usize)>,
    q_device_coeffs: bool,
    fri_ctx: Option<(CircuitCacheKey, Vec<Vec<[u64; 2]>>)>,
}

impl core::fmt::Debug for SavedCaptureFrame {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SavedCaptureFrame")
            .field("capture_roles", &self.capture_roles)
            .field("commit_seq", &self.commit_seq)
            .field("resident_len", &self.resident.len())
            .finish()
    }
}

/// Marks the current thread as proving until dropped (`!Send + !Sync`). Leaf leases are only
/// granted inside a proof: their lifetime is bounded by the proof's `PolynomialBatch` values.
/// Nested scopes save and restore outer capture state so inner proofs never clobber outer
/// resident objects, capture sequences, or sync-failure flags.
#[derive(Debug)]
pub struct ProofScope {
    saved: Option<SavedCaptureFrame>,
    _not_send: core::marker::PhantomData<*const ()>,
}

pub fn proof_scope() -> ProofScope {
    let prev = IN_PROOF.with(|d| {
        let p = d.get();
        d.set(p + 1);
        p
    });
    let saved = if prev > 0 {
        let (q_coeffs, q_device_coeffs) = quotient::take_tls_state();
        let fri_ctx = fri::take_tls_state();
        Some(SavedCaptureFrame {
            capture_roles: CAPTURE_ROLES.with(|c| c.replace(0)),
            commit_seq: COMMIT_SEQ.with(|c| c.replace(0)),
            resident: RESIDENT.with(|r| core::mem::take(&mut *r.borrow_mut())),
            leaf_views: LEAF_VIEWS.with(|v| core::mem::take(&mut *v.borrow_mut())),
            sync_failed: PROOF_SYNC_FAILED
                .with(|f| f.borrow_mut().replace(std::sync::Arc::new(AtomicBool::new(false)))),
            q_coeffs,
            q_device_coeffs,
            fri_ctx,
        })
    } else {
        CAPTURE_ROLES.with(|c| c.set(0));
        COMMIT_SEQ.with(|c| c.set(0));
        PROOF_SYNC_FAILED.with(|f| *f.borrow_mut() = Some(std::sync::Arc::new(AtomicBool::new(false))));
        let _ = quotient::take_tls_state();
        let _ = fri::take_tls_state();
        None
    };
    ProofScope {
        saved,
        _not_send: core::marker::PhantomData,
    }
}

impl Drop for ProofScope {
    fn drop(&mut self) {
        let depth = IN_PROOF.with(|d| {
            let v = d.get().saturating_sub(1);
            d.set(v);
            v
        });
        CAPTURE_ROLES.with(|c| c.set(0));
        COMMIT_SEQ.with(|c| c.set(0));
        let _ = quotient::take_tls_state();
        let _ = fri::take_tls_state();
        release_resident();
        if let Some(saved) = self.saved.take() {
            if depth > 0 {
                CAPTURE_ROLES.with(|c| c.set(saved.capture_roles));
                COMMIT_SEQ.with(|c| c.set(saved.commit_seq));
                RESIDENT.with(|r| *r.borrow_mut() = saved.resident);
                LEAF_VIEWS.with(|v| *v.borrow_mut() = saved.leaf_views);
                PROOF_SYNC_FAILED.with(|f| *f.borrow_mut() = saved.sync_failed);
                quotient::restore_tls_state(saved.q_coeffs, saved.q_device_coeffs);
                fri::restore_tls_state(saved.fri_ctx);
            } else {
                for v in saved.leaf_views {
                    v.store(false, Ordering::SeqCst);
                }
                if saved.sync_failed.is_some_and(|flag| flag.load(Ordering::SeqCst)) {
                    if !saved.resident.is_empty() {
                        QUARANTINED.fetch_add(saved.resident.len() as u64, Ordering::Relaxed);
                    }
                } else {
                    for r in saved.resident {
                        RESIDENT_POOL.give(r.ptr, r.bytes);
                    }
                }
            }
        }
    }
}

std::thread_local! {
    /// How many of the current proof's commitments, counted from its first, keep their LDE on
    /// the device (0: none).
    static CAPTURE_ROLES: core::cell::Cell<u8> = const { core::cell::Cell::new(0) };
    /// Commitments the current proof has made so far (on the GPU or not).
    static COMMIT_SEQ: core::cell::Cell<u8> = const { core::cell::Cell::new(0) };
    /// LDEs kept on the device for the current proof.
    static RESIDENT: core::cell::RefCell<Vec<Resident>> = const { core::cell::RefCell::new(Vec::new()) };
    /// Validity of the device leaves backed by those LDEs, cleared when the LDEs are released.
    static LEAF_VIEWS: core::cell::RefCell<Vec<std::sync::Arc<AtomicBool>>> = const { core::cell::RefCell::new(Vec::new()) };
    /// Shared across threads for the current proof: set when any stream operating on this proof's
    /// resident buffers (including Rayon query workers) fails to synchronize, causing
    /// `release_resident` on the owning thread to quarantine all resident leases.
    static PROOF_SYNC_FAILED: core::cell::RefCell<Option<std::sync::Arc<AtomicBool>>> =
        const { core::cell::RefCell::new(None) };
}

pub(crate) fn current_proof_sync_flag() -> std::sync::Arc<AtomicBool> {
    PROOF_SYNC_FAILED.with(|f| {
        f.borrow_mut()
            .get_or_insert_with(|| std::sync::Arc::new(AtomicBool::new(false)))
            .clone()
    })
}

pub(crate) fn mark_proof_sync_failed() {
    PROOF_SYNC_FAILED.with(|f| {
        f.borrow_mut()
            .get_or_insert_with(|| std::sync::Arc::new(AtomicBool::new(false)))
            .store(true, Ordering::SeqCst);
    });
}

/// A proof's commitments in order (`prove`): wires, Z and partial products, quotient. A kept LDE
/// is tagged with its commitment's position, so one that stayed on the CPU cannot shift the
/// others into the wrong role.
pub(crate) const ROLE_WIRES: u8 = 0;
pub(crate) const ROLE_ZS: u8 = 1;
pub(crate) const ROLE_QUOTIENT: u8 = 2;
/// Not a commitment: the wires' subgroup values, kept by the wires commitment when it
/// interpolates them on the device, for the partial products.
pub(crate) const ROLE_WIRE_VALUES: u8 = 3;
/// Not an LDE: Merkle digests kept in VRAM for the duration of a proof (`DeviceDigests`).
const ROLE_DIGESTS: u8 = 4;
/// Subgroup values produced by GPU partial products, consumed directly by the Z commitment.
pub(crate) const ROLE_ZS_VALUES: u8 = 5;
/// Deferred polynomial coefficients kept in VRAM for lazy CPU fallback.
pub(crate) const ROLE_WIRES_COEFFS: u8 = 6;
pub(crate) const ROLE_ZS_COEFFS: u8 = 7;
pub(crate) const ROLE_QUOTIENT_COEFFS: u8 = 8;

/// Maps a commitment LDE role (`ROLE_WIRES`, `ROLE_ZS`, `ROLE_QUOTIENT`) to its coefficient role.
pub(crate) fn coeff_role_for(lde_role: u8) -> Option<u8> {
    match lde_role {
        ROLE_WIRES => Some(ROLE_WIRES_COEFFS),
        ROLE_ZS => Some(ROLE_ZS_COEFFS),
        ROLE_QUOTIENT => Some(ROLE_QUOTIENT_COEFFS),
        _ => None,
    }
}

/// A commitment's LDE (column-major; in leaf order when `leaf_order`, else natural order) kept on
/// the device for the quotient and FRI.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Resident {
    pub ptr: usize,
    pub bytes: usize,
    pub cols: usize,
    pub lg_rows: usize,
    pub leaf_order: bool,
    pub role: u8,
}

/// Keep the LDEs of this proof's first `roles` commitments on the device.
pub(crate) fn begin_capture(roles: u8) {
    if !in_proof() {
        return;
    }
    release_resident();
    if roles > 0 {
        PROOF_SYNC_FAILED.with(|f| *f.borrow_mut() = Some(std::sync::Arc::new(AtomicBool::new(false))));
    }
    CAPTURE_ROLES.with(|c| c.set(roles));
    COMMIT_SEQ.with(|c| c.set(0));
}

/// The role of the commitment starting now, if its LDE is to be kept.
fn next_capture_role() -> Option<u8> {
    if !in_proof() {
        return None;
    }
    let seq = COMMIT_SEQ.with(|c| {
        let v = c.get();
        c.set(v.saturating_add(1));
        v
    });
    (seq < CAPTURE_ROLES.with(|c| c.get())).then_some(seq)
}

/// The kept LDE of `role`, if it has the expected shape and layout.
pub(crate) fn kept(role: u8, cols: usize, lg_rows: usize, leaf_order: bool) -> Option<Resident> {
    RESIDENT.with(|r| {
        r.borrow().iter().copied().find(|k| k.role == role && k.cols == cols && k.lg_rows == lg_rows && k.leaf_order == leaf_order)
    })
}

/// The kept buffer of `role` with matching `lg_rows` (used when host `.polynomials` is deferred).
pub(crate) fn kept_by_role(role: u8, lg_rows: usize) -> Option<Resident> {
    RESIDENT.with(|r| r.borrow().iter().copied().find(|k| k.role == role && k.lg_rows == lg_rows))
}

/// Records an already-allocated `RESIDENT_POOL` buffer under `role` for the current proof.
pub(crate) fn record_resident_buf(ptr: usize, bytes: usize, cols: usize, lg_rows: usize, leaf_order: bool, role: u8) {
    RESIDENT.with(|r| r.borrow_mut().push(Resident { ptr, bytes, cols, lg_rows, leaf_order, role }));
}

/// Downloads deferred host polynomial coefficients kept in VRAM under `coeff_role`.
pub(crate) fn download_kept_coeffs<F: RichField>(coeff_role: u8, lg_n: usize) -> GpuResult<Vec<PolynomialCoeffs<F>>> {
    if TypeId::of::<F>() != TypeId::of::<GoldilocksField>() {
        return Err(GpuError::fatal(format!("unsupported field for deferred VRAM coeffs (role={coeff_role}, lg_n={lg_n})")));
    }
    let res = kept_by_role(coeff_role, lg_n)
        .ok_or_else(|| format!("missing deferred VRAM coeffs (role={coeff_role}, lg_n={lg_n})"))?;
    let n = 1usize << lg_n;
    let total = res.cols * n;
    let mut host = vec![0u64; total];
    cuda(
        unsafe { ffi::cudaMemcpy(host.as_mut_ptr() as *mut c_void, res.ptr as *const c_void, total * 8, ffi::D2H) },
        "lazy D2H coeffs",
    )?;
    Ok(host
        .par_chunks_exact(n)
        .map(|c| PolynomialCoeffs::new(c.iter().map(|&x| F::from_canonical_u64(x)).collect()))
        .collect())
}

/// Populates `batch.polynomials` from VRAM if its host coefficients were deferred, and verifies
/// the resulting column count matches `expected_cols`.
pub(crate) fn ensure_host_coeffs<F: RichField + plonky2_field::extension::Extendable<D>, C: crate::plonk::config::GenericConfig<D, F = F>, const D: usize>(
    batch: &mut crate::fri::oracle::PolynomialBatch<F, C, D>,
    coeff_role: u8,
    expected_cols: usize,
) -> anyhow::Result<()> {
    if batch.polynomials.is_empty() {
        let polys = download_kept_coeffs::<F>(coeff_role, batch.degree_log)
            .map_err(|e| anyhow::anyhow!("failed to restore deferred VRAM polynomial coefficients: {e}"))?;
        batch.polynomials = polys;
    }
    anyhow::ensure!(
        batch.polynomials.len() == expected_cols,
        "restored polynomial count mismatch for role={coeff_role}: got {}, expected {expected_cols}",
        batch.polynomials.len()
    );
    Ok(())
}

/// Full circuit identity + layout parameters for GPU caches (`PLANS`, `CONST_CACHE`, `SIGMAS`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CircuitCacheKey {
    pub circuit_digest: [u64; 4],
    pub degree_bits: usize,
    pub rate_bits: usize,
    pub num_wires: usize,
    pub num_routed_wires: usize,
    pub num_constants: usize,
    pub num_selectors: usize,
    pub quotient_degree_factor: usize,
    pub num_gates: usize,
}

pub(crate) fn circuit_digest_words<F: RichField, H: Hasher<F>>(digest: &H::Hash) -> [u64; 4] {
    use plonky2_field::types::PrimeField64;
    let elems = crate::plonk::config::GenericHashOut::to_vec(digest);
    let mut out = [0u64; 4];
    for (dst, src) in out.iter_mut().zip(elems.iter()) {
        *dst = src.to_canonical_u64();
    }
    out
}

pub(crate) fn circuit_cache_key<
    F: RichField + plonky2_field::extension::Extendable<D>,
    C: crate::plonk::config::GenericConfig<D, F = F>,
    const D: usize,
>(
    common: &crate::plonk::circuit_data::CommonCircuitData<F, D>,
    prover_data: &crate::plonk::circuit_data::ProverOnlyCircuitData<F, C, D>,
) -> CircuitCacheKey {
    CircuitCacheKey {
        circuit_digest: circuit_digest_words::<F, C::Hasher>(&prover_data.circuit_digest),
        degree_bits: common.degree_bits(),
        rate_bits: common.config.fri_config.rate_bits,
        num_wires: common.config.num_wires,
        num_routed_wires: common.config.num_routed_wires,
        num_constants: common.num_constants,
        num_selectors: common.selectors_info.num_selectors(),
        quotient_degree_factor: common.quotient_degree_factor,
        num_gates: common.gates.len(),
    }
}

/// Monotonic per-instance identity for `ProverOnlyCircuitData::representative_map`, preventing
/// pointer-reuse aliasing in `RepMapCache` and cleaning up unpinned entries on drop.
#[derive(Debug)]
pub(crate) struct RepMapToken(u64);

static NEXT_REP_MAP_ID: AtomicU64 = AtomicU64::new(1);

impl RepMapToken {
    pub(crate) fn new() -> Self {
        Self(NEXT_REP_MAP_ID.fetch_add(1, Ordering::Relaxed))
    }

    pub(crate) fn id(&self) -> u64 {
        self.0
    }
}

impl PartialEq for RepMapToken {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for RepMapToken {}

impl Drop for RepMapToken {
    fn drop(&mut self) {
        if let Some(cache) = REP_MAP_CACHE.get() {
            let mut c = cache.lock().unwrap_or_else(|e| e.into_inner());
            let mut freed = 0usize;
            c.entries.retain(|k, e| {
                if k.rep_map_id == self.0 && e.pins == 0 {
                    unsafe { ffi::cudaFree(e.d_map as *mut c_void) };
                    freed += e.bytes;
                    false
                } else {
                    true
                }
            });
            c.bytes -= freed;
        }
    }
}

/// Cache key distinguishing circuit digest, monotonic `RepMapToken` identity, and dimensions so
/// different shapes or mappings never alias or overwrite a pinned entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct RepMapKey {
    rep_map_id: u64,
    circuit_digest: [u64; 4],
    num_wires: usize,
    degree: usize,
    rep_map_len: usize,
}

/// Per-circuit compacted `representative_map` cached in VRAM so `PartitionWitness` can be scattered
/// straight into column-major `ROLE_WIRE_VALUES` on GPU without CPU `full_witness()` + `canonicalize`.
struct RepMapEntry {
    unique_reps: std::sync::Arc<Vec<u32>>,
    d_map: usize,
    bytes: usize,
    last_use: u64,
    pins: u32,
}

struct RepMapCache {
    entries: std::collections::HashMap<RepMapKey, RepMapEntry>,
    bytes: usize,
    tick: u64,
}

static REP_MAP_CACHE: OnceLock<Mutex<RepMapCache>> = OnceLock::new();

fn rep_map_budget() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("PLONKY2_GPU_REP_MAP_CACHE_BYTES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(if high_vram_pipeline() { 4 << 30 } else { 512 << 20 })
    })
}

struct RepMapPin {
    key: RepMapKey,
    unique_reps: std::sync::Arc<Vec<u32>>,
    d_map: *const u32,
}

impl Drop for RepMapPin {
    fn drop(&mut self) {
        if let Some(cache) = REP_MAP_CACHE.get() {
            if let Some(e) = cache.lock().unwrap_or_else(|e| e.into_inner()).entries.get_mut(&self.key) {
                e.pins = e.pins.saturating_sub(1);
            }
        }
    }
}

fn evict_lru_rep_map(c: &mut RepMapCache) -> bool {
    let Some((&old, (ptr, b))) = c
        .entries
        .iter()
        .filter(|(_, e)| e.pins == 0)
        .min_by_key(|(_, e)| e.last_use)
        .map(|(k, e)| (k, (e.d_map, e.bytes)))
    else {
        return false;
    };
    unsafe { ffi::cudaFree(ptr as *mut c_void) };
    c.entries.remove(&old);
    c.bytes -= b;
    true
}

pub(crate) fn clear_rep_map_cache() {
    if let Some(cache) = REP_MAP_CACHE.get() {
        let mut c = cache.lock().unwrap_or_else(|e| e.into_inner());
        while evict_lru_rep_map(&mut c) {}
    }
}

fn pin_rep_map(
    rep_map_id: u64,
    circuit_digest: [u64; 4],
    rep_map: &[usize],
    num_wires: usize,
    degree: usize,
) -> GpuResult<Option<RepMapPin>> {
    let total = num_wires.checked_mul(degree).ok_or("witness size overflow")?;
    if total == 0 || rep_map.len() < total || rep_map.len() >= u32::MAX as usize {
        return Ok(None);
    }
    let key = RepMapKey {
        rep_map_id,
        circuit_digest,
        num_wires,
        degree,
        rep_map_len: rep_map.len(),
    };
    let cache = REP_MAP_CACHE.get_or_init(|| {
        Mutex::new(RepMapCache { entries: std::collections::HashMap::new(), bytes: 0, tick: 0 })
    });
    {
        let mut c = cache.lock().unwrap_or_else(|e| e.into_inner());
        c.tick += 1;
        let tick = c.tick;
        if let Some(e) = c.entries.get_mut(&key) {
            e.last_use = tick;
            e.pins += 1;
            return Ok(Some(RepMapPin {
                key,
                unique_reps: e.unique_reps.clone(),
                d_map: e.d_map as *const u32,
            }));
        }
    }
    let bytes = total * 4;
    if bytes > rep_map_budget() {
        return Ok(None);
    }
    // Build strictly ascending `unique_reps` + column-major `wire_to_compact` outside the cache
    // lock. Ascending order makes per-proof `pack_unique_into` scan `witness.values` sequentially.
    let mut rep_to_compact = vec![u32::MAX; rep_map.len()];
    for &rep_idx in &rep_map[..total] {
        rep_to_compact[rep_idx] = 0;
    }
    let mut unique_reps: Vec<u32> = Vec::with_capacity(rep_map.len().min(total));
    for (rep_idx, slot) in rep_to_compact.iter_mut().enumerate() {
        if *slot == 0 {
            *slot = unique_reps.len() as u32;
            unique_reps.push(rep_idx as u32);
        }
    }
    let mut wire_to_compact = vec![0u32; total];
    // Parallel row-tiled transpose keeps `rep_map` reads sequential and writes column chunks in L1.
    #[derive(Copy, Clone)]
    struct PtrU32(*mut u32);
    unsafe impl Send for PtrU32 {}
    unsafe impl Sync for PtrU32 {}
    let dst_base = PtrU32(wire_to_compact.as_mut_ptr());
    const TILE_ROWS: usize = 32;
    const CHUNK_ROWS: usize = 512;
    let num_chunks = degree.div_ceil(CHUNK_ROWS);
    (0..num_chunks).into_par_iter().for_each(|chunk| {
        let chunk_start = chunk * CHUNK_ROWS;
        let chunk_end = (chunk_start + CHUNK_ROWS).min(degree);
        let mut tile = vec![0u32; TILE_ROWS * num_wires];
        let mut row_base = chunk_start;
        while row_base < chunk_end {
            let rows = (chunk_end - row_base).min(TILE_ROWS);
            let rep_slice = &rep_map[row_base * num_wires..(row_base + rows) * num_wires];
            for (dst, &rep_idx) in tile[..rows * num_wires].iter_mut().zip(rep_slice) {
                *dst = rep_to_compact[rep_idx];
            }
            for col in 0..num_wires {
                // SAFETY: each chunk writes strictly disjoint `row_base..row_base + rows` per col.
                let base = dst_base;
                let dst = unsafe { base.0.add(col * degree + row_base) };
                for r in 0..rows {
                    unsafe { dst.add(r).write(tile[r * num_wires + col]) };
                }
            }
            row_base += rows;
        }
    });
    let unique_reps = std::sync::Arc::new(unique_reps);

    let mut c = cache.lock().unwrap_or_else(|e| e.into_inner());
    c.tick += 1;
    let tick = c.tick;
    if let Some(e) = c.entries.get_mut(&key) {
        e.last_use = tick;
        e.pins += 1;
        return Ok(Some(RepMapPin {
            key,
            unique_reps: e.unique_reps.clone(),
            d_map: e.d_map as *const u32,
        }));
    }
    while c.bytes + bytes <= rep_map_budget() && !device_room(bytes) && evict_lru_rep_map(&mut c) {}
    if !device_room(bytes) {
        trim_resident_pool();
    }
    while c.bytes + bytes > rep_map_budget() && evict_lru_rep_map(&mut c) {}
    if c.bytes + bytes > rep_map_budget() || !device_room(bytes) {
        return Ok(None);
    }
    let mut p = core::ptr::null_mut();
    cuda(unsafe { ffi::cudaMalloc(&mut p, bytes) }, "cudaMalloc (rep_map)")?;
    let copied = cuda(
        unsafe { ffi::cudaMemcpy(p, wire_to_compact.as_ptr() as *const c_void, bytes, ffi::H2D) },
        "rep_map H2D",
    )
    .and_then(|()| cuda(unsafe { ffi::cudaDeviceSynchronize() }, "rep_map sync"));
    if let Err(e) = copied {
        unsafe { ffi::cudaFree(p) };
        return Err(e);
    }
    c.entries.insert(
        key,
        RepMapEntry {
            unique_reps: unique_reps.clone(),
            d_map: p as usize,
            bytes,
            last_use: tick,
            pins: 1,
        },
    );
    c.bytes += bytes;
    Ok(Some(RepMapPin { key, unique_reps, d_map: p as *const u32 }))
}

/// Returns this thread's kept LDEs to the pool, or quarantines them if a stream operating on
/// this proof could not be confirmed idle.
pub(crate) fn release_resident() {
    for v in LEAF_VIEWS.with(|v| v.borrow_mut().drain(..).collect::<Vec<_>>()) {
        v.store(false, Ordering::SeqCst);
    }
    let sync_failed = PROOF_SYNC_FAILED
        .with(|f| f.borrow_mut().take())
        .is_some_and(|flag| flag.load(Ordering::SeqCst));
    let kept: Vec<Resident> = RESIDENT.with(|r| r.borrow_mut().drain(..).collect());
    if sync_failed {
        if !kept.is_empty() {
            QUARANTINED.fetch_add(kept.len() as u64, Ordering::Relaxed);
            log::error!(
                "plonky2 GPU: quarantining {} resident proof buffer(s) after stream sync failure",
                kept.len()
            );
        }
        return;
    }
    for r in kept {
        RESIDENT_POOL.give(r.ptr, r.bytes);
    }
}

/// Device buffers for kept LDEs, reused by size; at most `PLONKY2_GPU_RESIDENT_BYTES` (default
/// 4 GiB) allocated. Taking needs the GPU lock (it may cudaMalloc / cudaFree); giving does not.
struct DevPool {
    free: Mutex<Vec<(usize, usize)>>,
    held: AtomicU64,
    refused: AtomicU64,
    taken: AtomicU64,
}

static RESIDENT_POOL: DevPool =
    DevPool { free: Mutex::new(Vec::new()), held: AtomicU64::new(0), refused: AtomicU64::new(0), taken: AtomicU64::new(0) };

fn resident_budget() -> u64 {
    static V: OnceLock<u64> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("PLONKY2_GPU_RESIDENT_BYTES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(if high_vram_pipeline() { 10 << 30 } else { 4 << 30 })
    })
}

/// Device memory left free for the commitments' workspace when caching LDEs for the quotient
/// (`PLONKY2_GPU_RESERVE_BYTES`, default 1.5 GiB on >= 16 GiB GPUs with full pipeline, else 3 GiB).
fn device_reserve() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("PLONKY2_GPU_RESERVE_BYTES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(if high_vram_pipeline() { 1536 << 20 } else { 3 << 30 })
    })
}

/// The device's free memory (0 if unknown).
fn device_free() -> usize {
    if !gpu_available() {
        return 0;
    }
    let (mut free, mut total) = (0usize, 0usize);
    if unsafe { ffi::cudaMemGetInfo(&mut free, &mut total) } == 0 {
        free
    } else {
        0
    }
}

/// Whether `bytes` more device memory can be allocated while keeping the reserve free.
pub(crate) fn device_room(bytes: usize) -> bool {
    let free = device_free();
    free != 0 && free >= bytes + device_reserve()
}

impl DevPool {
    fn take(&self, bytes: usize) -> Option<*mut c_void> {
        if !gpu_available() {
            return None;
        }
        let mut free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = free.iter().position(|&(b, _)| b == bytes) {
            self.taken.fetch_add(1, Ordering::Relaxed);
            return Some(free.swap_remove(i).1 as *mut c_void);
        }
        // Free idle buffers of other sizes while over the budget.
        while self.held.load(Ordering::Relaxed) + bytes as u64 > resident_budget() {
            let Some((b, ptr)) = free.pop() else { break };
            unsafe { ffi::cudaFree(ptr as *mut c_void) };
            self.held.fetch_sub(b as u64, Ordering::Relaxed);
        }
        // Idle buffers count against the device's free memory too: free them for room, but only
        // when that can make enough (otherwise keep them for reuse).
        if !device_room(bytes) {
            let idle: usize = free.iter().map(|&(b, _)| b).sum();
            if device_free() + idle >= bytes + device_reserve() {
                while !device_room(bytes) {
                    let Some((b, ptr)) = free.pop() else { break };
                    unsafe { ffi::cudaFree(ptr as *mut c_void) };
                    self.held.fetch_sub(b as u64, Ordering::Relaxed);
                }
            }
        }
        if self.held.load(Ordering::Relaxed) + bytes as u64 > resident_budget() || !device_room(bytes) {
            self.refused.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let mut p = core::ptr::null_mut();
        if unsafe { ffi::cudaMalloc(&mut p, bytes) } != 0 {
            unsafe { ffi::cudaGetLastError() };
            self.refused.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        self.held.fetch_add(bytes as u64, Ordering::Relaxed);
        self.taken.fetch_add(1, Ordering::Relaxed);
        Some(p)
    }

    fn give(&self, ptr: usize, bytes: usize) {
        self.free.lock().unwrap_or_else(|e| e.into_inner()).push((bytes, ptr));
    }

    /// Frees the idle buffers (call under the GPU lock).
    fn trim(&self) {
        let idle: Vec<(usize, usize)> = self.free.lock().unwrap_or_else(|e| e.into_inner()).drain(..).collect();
        for (b, ptr) in idle {
            unsafe { ffi::cudaFree(ptr as *mut c_void) };
            self.held.fetch_sub(b as u64, Ordering::Relaxed);
        }
    }
}

/// Frees idle kept-LDE buffers (call under the GPU lock).
pub(crate) fn trim_resident_pool() {
    RESIDENT_POOL.trim();
}

/// (kept-LDE buffers handed out, refused for the budget, bytes allocated).
pub fn resident_stats() -> (u64, u64, u64) {
    (
        RESIDENT_POOL.taken.load(Ordering::Relaxed),
        RESIDENT_POOL.refused.load(Ordering::Relaxed),
        RESIDENT_POOL.held.load(Ordering::Relaxed),
    )
}

fn in_proof() -> bool {
    IN_PROOF.with(|d| d.get() > 0)
}

struct CudaPinned;

impl leaf_pool::HostAlloc for CudaPinned {
    fn alloc(&self, bytes: usize) -> Option<*mut u8> {
        let mut p = core::ptr::null_mut();
        let ok = unsafe { ffi::cudaMallocHost(&mut p, bytes) } == 0;
        if ok {
            log::info!("plonky2 GPU leaf pool: pinned {bytes} bytes");
        }
        ok.then_some(p as *mut u8)
    }

    unsafe fn free(&self, ptr: *mut u8, _bytes: usize) {
        ffi::cudaFreeHost(ptr as *mut c_void);
    }
}

fn make_leaf_pool() -> Option<std::sync::Arc<leaf_pool::LeafPool>> {
    if std::env::var("PLONKY2_GPU_LEAF_LEASE").ok().as_deref() != Some("1") {
        return None;
    }
    let mut budget = std::env::var("PLONKY2_GPU_LEAF_POOL_BYTES")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(leaf_pool::DEFAULT_BUDGET);
    if budget > leaf_pool::MAX_BUDGET {
        log::warn!("PLONKY2_GPU_LEAF_POOL_BYTES={budget} exceeds the 32 GiB cap; using 32 GiB");
        budget = leaf_pool::MAX_BUDGET;
    }
    Some(leaf_pool::LeafPool::new(budget, Box::new(CudaPinned)))
}

/// `PLONKY2_GPU_CANON_OUTSIDE_LOCK=1`: canonicalise into the claimed output set's own input
/// staging before taking the GPU lock (the set is not reused before its upload completed).
fn canon_outside_lock() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| stage_enabled("PLONKY2_GPU_CANON_OUTSIDE_LOCK"))
}

/// `PLONKY2_GPU_DEVICE_WORKSPACE=1`: one device workspace, protected by the GPU lock, grown on
/// demand and reused, instead of cudaMalloc / cudaFree per commitment.
fn device_workspace() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| stage_enabled("PLONKY2_GPU_DEVICE_WORKSPACE"))
}

/// `PLONKY2_GPU_OVERLAP_D2H=1`: download the leaves on a separate non-blocking stream while the
/// Merkle kernels run (both only read the device leaves), instead of after them.
fn overlap_d2h() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| stage_enabled("PLONKY2_GPU_OVERLAP_D2H"))
}

static BACKEND: OnceLock<Option<Backend>> = OnceLock::new();
/// Set after any device error; the rest of the process stays on the CPU.
static FAILED: AtomicBool = AtomicBool::new(false);

static GPU_COMMITS: AtomicU64 = AtomicU64::new(0);
static CPU_COMMITS: AtomicU64 = AtomicU64::new(0);
static GPU_ERRORS: AtomicU64 = AtomicU64::new(0);
static OOM_RETRIES: AtomicU64 = AtomicU64::new(0);
static OOM_FALLBACKS: AtomicU64 = AtomicU64::new(0);
static QUARANTINED: AtomicU64 = AtomicU64::new(0);
static LOCK_WAIT_NS: AtomicU64 = AtomicU64::new(0);
static BUF_WAIT_NS: AtomicU64 = AtomicU64::new(0);
static PINNED_BYTES: AtomicU64 = AtomicU64::new(0);
static DEVICE_WS_BYTES: AtomicU64 = AtomicU64::new(0);
static DEVICE_WS_PEAK: AtomicU64 = AtomicU64::new(0);
static DEVICE_WS_ALLOCS: AtomicU64 = AtomicU64::new(0);
static DEVICE_CALL_ALLOCS: AtomicU64 = AtomicU64::new(0);
static PINNED_PEAK: AtomicU64 = AtomicU64::new(0);
static EXEC_NS: AtomicU64 = AtomicU64::new(0);
static REBUILD_NS: AtomicU64 = AtomicU64::new(0);

/// Process-wide commitment counters of the CUDA backend.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuStats {
    pub gpu_commits: u64,
    pub cpu_commits: u64,
    pub gpu_errors: u64,
    /// Errors after which the device could not be confirmed idle; their buffers were leaked.
    pub quarantined: u64,
    pub buffer_wait_ns: u64,
    pub lock_wait_ns: u64,
    pub exec_ns: u64,
    pub rebuild_ns: u64,
    /// Page-locked host memory currently held by the backend, and its peak.
    pub pinned_bytes: u64,
    pub pinned_peak_bytes: u64,
    pub pinned_allocs: PinnedCallsByCause,
    pub pinned_frees: PinnedCallsByCause,
    /// Pinned bytes the returned output sets hold now, and their budget.
    pub idle_output_bytes: u64,
    pub output_buffer_budget_bytes: u64,
    /// Output buffer sets: pool size and how many are free right now.
    pub pool_size: u64,
    pub pool_free: u64,
    /// Leaf leases (PLONKY2_GPU_LEAF_LEASE=1): granted, refused (copied instead), leased bytes now
    /// and at peak, pinned bytes held by the leaf pool at peak.
    pub leases_granted: u64,
    pub leases_refused: u64,
    pub leased_bytes: u64,
    pub leased_peak_bytes: u64,
    pub leaf_pool_peak_bytes: u64,
    /// Pinned bytes the leaf pool holds right now (leased + idle cache), at most its budget.
    pub leaf_pool_bytes: u64,
    /// Leaf pool pinned allocations and frees (reclaims of idle buffers to fit a new class).
    pub leaf_pool_allocs: u64,
    pub leaf_pool_frees: u64,
    /// Device workspace (PLONKY2_GPU_DEVICE_WORKSPACE=1): bytes now / peak, cudaMalloc calls; and
    /// per-commitment cudaMalloc calls when the workspace is off.
    pub device_ws_bytes: u64,
    pub device_ws_peak_bytes: u64,
    pub device_ws_allocs: u64,
    pub device_call_allocs: u64,
    /// Quotient evaluation (PLONKY2_GPU_QUOTIENT=1): on the GPU, on the CPU, check mismatches,
    /// device time and GPU lock wait.
    pub quotient_gpu: u64,
    pub quotient_cpu: u64,
    pub quotient_mismatch: u64,
    pub quotient_exec_ns: u64,
    pub quotient_lock_wait_ns: u64,
    /// Quotients that read the commitments' kept wires and Z LDEs; constants cache hits; kept-LDE
    /// buffers handed out, refused for the budget, and bytes allocated.
    pub quotient_reused_lde: u64,
    pub quotient_const_hits: u64,
    pub quotient_unlocked: u64,
    pub kept_lde_taken: u64,
    pub kept_lde_refused: u64,
    pub kept_lde_bytes: u64,
    /// FRI proof-of-work searches done on the GPU (PLONKY2_GPU_POW=1) and their wall time.
    pub pow_gpu: u64,
    pub pow_ns: u64,
    /// Commitments that ran out of device memory: retried after dropping the quotient caches, and
    /// computed on the CPU after all.
    pub oom_retries: u64,
    pub oom_fallbacks: u64,
    /// FRI final polynomials (PLONKY2_GPU_FRI=1) from the GPU, from the CPU while enabled, check
    /// mismatches, and GPU wall time.
    pub fri_gpu: u64,
    pub fri_cpu: u64,
    pub fri_mismatch: u64,
    pub fri_ns: u64,
    /// Commitments from values interpolated on the device (PLONKY2_GPU_INTT=1).
    pub intt_commits: u64,
    /// Commitments whose leaves stayed on the device (PLONKY2_GPU_DEVICE_LEAVES=1).
    pub device_leaf_commits: u64,
    /// Proofs whose permutation partial products ran on the GPU (PLONKY2_GPU_PP=1).
    pub pp_gpu: u64,
    /// Opening sets computed on the GPU (PLONKY2_GPU_OPEN=1).
    pub open_gpu: u64,
    /// Commitments that ran on a lane other than lane 0, and the extra lanes created
    /// (PLONKY2_GPU_COMMIT_LANES).
    pub extra_lane_commits: u64,
    pub extra_lanes: u64,
}

pub fn stats() -> GpuStats {
    GpuStats {
        gpu_commits: GPU_COMMITS.load(Ordering::Relaxed),
        cpu_commits: CPU_COMMITS.load(Ordering::Relaxed),
        gpu_errors: GPU_ERRORS.load(Ordering::Relaxed),
        quarantined: QUARANTINED.load(Ordering::Relaxed),
        buffer_wait_ns: BUF_WAIT_NS.load(Ordering::Relaxed),
        lock_wait_ns: LOCK_WAIT_NS.load(Ordering::Relaxed),
        exec_ns: EXEC_NS.load(Ordering::Relaxed),
        rebuild_ns: REBUILD_NS.load(Ordering::Relaxed),
        pinned_bytes: PINNED_BYTES.load(Ordering::Relaxed),
        pinned_peak_bytes: PINNED_PEAK.load(Ordering::Relaxed),
        pinned_allocs: pinned_calls_by_cause(&PINNED_ALLOCS),
        pinned_frees: pinned_calls_by_cause(&PINNED_FREES),
        idle_output_bytes: BACKEND.get().and_then(|b| b.as_ref()).map_or(0, |b| {
            let state = b.pool.state.lock().unwrap_or_else(|e| e.into_inner());
            state.free.iter().map(OutputSet::pinned_bytes).sum::<usize>() as u64
        }),
        output_buffer_budget_bytes: BACKEND.get().and_then(|b| b.as_ref()).map_or(0, |b| b.pool.byte_budget as u64),
        pool_size: BACKEND.get().and_then(|b| b.as_ref()).map_or(0, |b| b.pool.size as u64),
        pool_free: BACKEND.get().and_then(|b| b.as_ref()).map_or(0, |b| b.pool.state.lock().map_or(0, |s| s.free.len() as u64)),
        leases_granted: leaf_stat(|p| p.granted.load(Ordering::Relaxed)),
        leases_refused: leaf_stat(|p| p.refused.load(Ordering::Relaxed)),
        leased_bytes: leaf_stat(|p| p.leased_bytes.load(Ordering::Relaxed)),
        leased_peak_bytes: leaf_stat(|p| p.leased_peak.load(Ordering::Relaxed)),
        leaf_pool_peak_bytes: leaf_stat(|p| p.allocated_peak.load(Ordering::Relaxed)),
        leaf_pool_bytes: leaf_stat(|p| p.allocated() as u64),
        leaf_pool_allocs: leaf_stat(|p| p.allocs.load(Ordering::Relaxed)),
        leaf_pool_frees: leaf_stat(|p| p.frees.load(Ordering::Relaxed)),
        device_ws_bytes: DEVICE_WS_BYTES.load(Ordering::Relaxed),
        device_ws_peak_bytes: DEVICE_WS_PEAK.load(Ordering::Relaxed),
        device_ws_allocs: DEVICE_WS_ALLOCS.load(Ordering::Relaxed),
        device_call_allocs: DEVICE_CALL_ALLOCS.load(Ordering::Relaxed),
        quotient_gpu: quotient::quotient_stats().0,
        quotient_cpu: quotient::quotient_stats().1,
        quotient_mismatch: quotient::quotient_stats().2,
        quotient_exec_ns: quotient::quotient_stats().3,
        quotient_lock_wait_ns: quotient::quotient_stats().4,
        quotient_reused_lde: quotient::reuse_stats().1,
        quotient_const_hits: quotient::reuse_stats().0,
        quotient_unlocked: quotient::reuse_stats().2,
        kept_lde_taken: resident_stats().0,
        kept_lde_refused: resident_stats().1,
        kept_lde_bytes: resident_stats().2,
        pow_gpu: pow::pow_stats().0,
        pow_ns: pow::pow_stats().1,
        oom_retries: OOM_RETRIES.load(Ordering::Relaxed),
        oom_fallbacks: OOM_FALLBACKS.load(Ordering::Relaxed),
        fri_gpu: fri::fri_stats().0,
        fri_cpu: fri::fri_stats().1,
        fri_mismatch: fri::fri_stats().2,
        fri_ns: fri::fri_stats().3,
        intt_commits: INTT_COMMITS.load(Ordering::Relaxed),
        device_leaf_commits: DEVICE_LEAF_COMMITS.load(Ordering::Relaxed),
        pp_gpu: perm::pp_count(),
        open_gpu: open::open_count(),
        extra_lane_commits: EXTRA_LANE_COMMITS.load(Ordering::Relaxed),
        extra_lanes: EXTRA_LANES.state.lock().unwrap_or_else(|e| e.into_inner()).created as u64,
    }
}

fn leaf_stat(f: impl Fn(&leaf_pool::LeafPool) -> u64) -> u64 {
    BACKEND.get().and_then(|b| b.as_ref()).and_then(|b| b.leaf_pool.as_deref()).map_or(0, f)
}

pub(crate) fn count_cpu_commit() {
    CPU_COMMITS.fetch_add(1, Ordering::Relaxed);
}

fn backend() -> Option<&'static Backend> {
    BACKEND
        .get_or_init(|| {
            gpu_mode()?;
            let min_lde_rows = std::env::var("PLONKY2_GPU_MIN_LDE_ROWS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(if full_pipeline_enabled() { 32768 } else { 1usize << 20 });
            let buffers = std::env::var("PLONKY2_GPU_OUTPUT_BUFFERS")
                .ok()
                .and_then(|v| v.parse().ok())
                .filter(|&n: &usize| n >= 1)
                .unwrap_or_else(|| commit_lanes().max(2));
            let buffer_bytes = std::env::var("PLONKY2_GPU_OUTPUT_BUFFER_BYTES")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(DEFAULT_OUTPUT_BUFFER_BYTES);
            log::info!(
                "plonky2 GPU backend enabled: device 0 of CUDA_VISIBLE_DEVICES={:?}, min LDE rows {min_lde_rows}, \
                 {buffers} output buffer sets, twiddles up to 2^{MAX_LG}",
                std::env::var("CUDA_VISIBLE_DEVICES").ok()
            );
            let leaf_pool = make_leaf_pool();
            if let Some(secs) = std::env::var("PLONKY2_GPU_STATS_LOG_SECS").ok().and_then(|v| v.parse::<u64>().ok()).filter(|&s| s > 0) {
                std::thread::spawn(move || loop {
                    std::thread::sleep(std::time::Duration::from_secs(secs));
                    log::info!("plonky2 GPU stats {:?}", stats());
                    if ktime::enabled() {
                        log::info!("plonky2 GPU ktime {}", ktime::summary());
                    }
                });
            }
            log::info!(
                "plonky2 GPU leaf leases: {}",
                leaf_pool.as_ref().map_or("off".to_string(), |p| format!("on, budget {} bytes", p.budget()))
            );
            Some(Backend {
                leaf_pool,
                min_lde_rows,
                state: Mutex::new(State {
                    lane: Lane::empty(),
                    retired: false,
                    q: quotient::QuotientBufs::new(),
                }),
                pool: Pool::new(buffers, buffer_bytes),
            })
        })
        .as_ref()
}

/// `PLONKY2_GPU_SYNC`: how host threads wait for the device. `spin` (CUDA's choice for this
/// setup; burns a core while waiting), `yield`, or `block` (sleep until the work completes).
fn sync_flags() -> u32 {
    match std::env::var("PLONKY2_GPU_SYNC").ok().as_deref() {
        Some("block") => 4, // cudaDeviceScheduleBlockingSync
        Some("yield") => 2, // cudaDeviceScheduleYield
        Some("spin") => 1,  // cudaDeviceScheduleSpin
        _ => 0,             // cudaDeviceScheduleAuto
    }
}

fn init_device() -> GpuResult<()> {
    use plonky2_field::types::{Field, PrimeField64};
    let mut count = 0;
    let status = unsafe { ffi::cudaGetDeviceCount(&mut count) };
    gpu_probe::check_count(status, count).map_err(|code| match code {
        0 => String::from("no visible CUDA devices"),
        _ => format!("cudaGetDeviceCount failed with CUDA error {code}"),
    })?;
    let flags = sync_flags();
    if flags != 0 {
        // Must precede the first use of the device in this process.
        cuda(unsafe { ffi::cudaSetDeviceFlags(flags) }, "cudaSetDeviceFlags")?;
        log::info!("plonky2 GPU: device schedule flags {flags}");
    }
    cuda(unsafe { ffi::cudaSetDevice(0) }, "cudaSetDevice")?;
    for lg in 2..=MAX_LG {
        zeknox(unsafe { ffi::init_twiddle_factors(0, lg) }, "init_twiddle_factors")?;
    }
    zeknox(unsafe { ffi::init_coset(0, MAX_LG, GoldilocksField::coset_shift().to_canonical_u64()) }, "init_coset")?;
    sync("init")
}

/// Why a commitment stayed on the CPU (recorded in the stage log).
pub(crate) fn cpu_reason<F: RichField, H: Hasher<F>>(lg_n: usize, rate_bits: usize, cols: usize, blinding: bool) -> &'static str {
    if FAILED.load(Ordering::Relaxed) {
        return "gpu_failed_earlier";
    }
    let Some(b) = backend() else { return "gpu_disabled" };
    if TypeId::of::<F>() != TypeId::of::<GoldilocksField>() || TypeId::of::<H>() != TypeId::of::<PoseidonHash>() {
        return "unsupported_field_or_hash";
    }
    if blinding && (!own_lde(lg_n, rate_bits) || zeknox_merkle()) {
        return "blinding_salt";
    }
    let leaf_cols = cols + if blinding { SALT_SIZE } else { 0 };
    if leaf_cols <= HASH_U64 {
        return "leaf_too_small";
    }
    if lg_n < 2 || lg_n + rate_bits > MAX_LG {
        return "size_out_of_range";
    }
    if (1usize << (lg_n + rate_bits)) < b.min_lde_rows {
        return "below_threshold";
    }
    ""
}

/// Input data for a GPU polynomial commitment.
enum PolynomialCommitInput<'a, F: RichField> {
    /// Host polynomial coefficients (`&[&[F]]`).
    HostCoeffs(&'a [&'a [F]]),
    /// Host subgroup values (`&[&[F]]`), interpolated on the device via `plonky2_intt`.
    HostValues(&'a [&'a [F]]),
    /// `PartitionWitness` scattered into `ROLE_WIRE_VALUES` on the device via cached `rep_map`.
    PartitionWitness {
        witness: &'a crate::iop::witness::PartitionWitness<'a, F>,
        pin: &'a RepMapPin,
    },
    /// Subgroup values already resident in VRAM (`ROLE_ZS_VALUES`), interpolated via `plonky2_intt`.
    DeviceValues { ptr: *const c_void, cols: usize, lg_n: usize },
    /// Polynomial coefficients already resident in VRAM (`ROLE_QUOTIENT_COEFFS`), no INTT needed.
    DeviceCoeffs { ptr: *const c_void, cols: usize, lg_n: usize },
}

impl<F: RichField> PolynomialCommitInput<'_, F> {
    fn values_in(&self) -> bool {
        matches!(self, Self::HostValues(_) | Self::PartitionWitness { .. } | Self::DeviceValues { .. })
    }

    fn shape(&self) -> Option<(usize, usize)> {
        match *self {
            Self::HostCoeffs(c) | Self::HostValues(c) => {
                let n = c.first()?.len();
                if n == 0 || !n.is_power_of_two() || c.iter().any(|col| col.len() != n) {
                    return None;
                }
                Some((c.len(), n.trailing_zeros() as usize))
            }
            Self::PartitionWitness { witness, .. } => {
                if witness.num_wires == 0 || !witness.degree.is_power_of_two() {
                    return None;
                }
                Some((witness.num_wires, witness.degree.trailing_zeros() as usize))
            }
            Self::DeviceValues { cols, lg_n, .. } | Self::DeviceCoeffs { cols, lg_n, .. } => {
                (cols > 0).then_some((cols, lg_n))
            }
        }
    }
}

/// Commits to `polynomials` on the GPU when eligible. `Err(reason)` means the caller must use the
/// CPU path; the reason is recorded in the stage log by the caller.
pub(crate) fn try_commit<F: RichField, H: Hasher<F>>(
    polynomials: &[PolynomialCoeffs<F>],
    rate_bits: usize,
    blinding: bool,
    cap_height: usize,
) -> Result<MerkleTree<F, H>, &'static str> {
    let columns: Vec<&[F]> = polynomials.iter().map(|p| p.coeffs.as_slice()).collect();
    commit_input::<F, H>(PolynomialCommitInput::HostCoeffs(&columns), rate_bits, blinding, cap_height).map(|(tree, _)| tree)
}

/// Commits to polynomials given by their values on the subgroup (`PLONKY2_GPU_INTT=1`): returns
/// the tree and the coefficients (empty when deferred in VRAM). On `Err` nothing is counted, so
/// the caller can interpolate on the CPU and commit the coefficients instead.
pub(crate) fn try_commit_values<F: RichField, H: Hasher<F>>(
    values: &[PolynomialValues<F>],
    rate_bits: usize,
    blinding: bool,
    cap_height: usize,
) -> Result<(MerkleTree<F, H>, Vec<PolynomialCoeffs<F>>), &'static str> {
    let columns: Vec<&[F]> = values.iter().map(|v| v.values.as_slice()).collect();
    try_commit_value_columns::<F, H>(&columns, rate_bits, blinding, cap_height)
}

/// `try_commit_values` on borrowed columns (the prover's witness, without copying it).
pub(crate) fn try_commit_value_columns<F: RichField, H: Hasher<F>>(
    columns: &[&[F]],
    rate_bits: usize,
    blinding: bool,
    cap_height: usize,
) -> Result<(MerkleTree<F, H>, Vec<PolynomialCoeffs<F>>), &'static str> {
    if !intt_enabled() {
        return Err("intt_disabled");
    }
    let n = columns.first().map_or(0, |v| v.len());
    if n == 0 || !n.is_power_of_two() || !own_lde(n.trailing_zeros() as usize, rate_bits) {
        return Err("intt_unsupported_size");
    }
    let seq = COMMIT_SEQ.with(|c| c.get());
    let result = commit_input::<F, H>(PolynomialCommitInput::HostValues(columns), rate_bits, blinding, cap_height);
    match result {
        Ok((tree, Some(coeffs))) => {
            #[cfg(test)]
            for (v, c) in columns.iter().zip(&coeffs) {
                assert_eq!(PolynomialValues::new(v.to_vec()).ifft().coeffs, c.coeffs, "device interpolation differs from the CPU IFFT");
            }
            INTT_COMMITS.fetch_add(1, Ordering::Relaxed);
            Ok((tree, coeffs))
        }
        Ok((_, None)) => unreachable!("values commitments return coefficients"),
        Err(e) => {
            // The coefficient commitment that follows counts this commitment again.
            COMMIT_SEQ.with(|c| c.set(seq));
            Err(e)
        }
    }
}

/// Commits directly from a `PartitionWitness` using the VRAM-cached per-circuit `representative_map`,
/// avoiding CPU `full_witness()` + `canonicalize_into` + full-matrix H2D.
pub(crate) fn try_commit_partition_witness<F: RichField, H: Hasher<F>>(
    rep_map_id: u64,
    circuit_digest: [u64; 4],
    witness: &crate::iop::witness::PartitionWitness<'_, F>,
    rate_bits: usize,
    blinding: bool,
    cap_height: usize,
) -> Result<(MerkleTree<F, H>, Vec<PolynomialCoeffs<F>>), &'static str> {
    if !intt_enabled() || cfg!(test) {
        return Err("pw_gather_disabled");
    }
    if witness.num_wires == 0
        || !witness.degree.is_power_of_two()
        || !own_lde(witness.degree.trailing_zeros() as usize, rate_bits)
        || witness.values.len() != witness.representative_map.len()
    {
        return Err("pw_unsupported_shape");
    }
    let lg_n = witness.degree.trailing_zeros() as usize;
    let reason = cpu_reason::<F, H>(lg_n, rate_bits, witness.num_wires, blinding);
    if !reason.is_empty() {
        return Err(reason);
    }
    let pin = match pin_rep_map(rep_map_id, circuit_digest, witness.representative_map, witness.num_wires, witness.degree) {
        Ok(Some(p)) => p,
        Ok(None) => return Err("rep_map_no_room"),
        Err(e) => {
            log::warn!("plonky2 GPU rep_map cache failed, using CPU full_witness: {e}");
            return Err("rep_map_err");
        }
    };
    let seq = COMMIT_SEQ.with(|c| c.get());
    let result = commit_input::<F, H>(
        PolynomialCommitInput::PartitionWitness { witness, pin: &pin },
        rate_bits,
        blinding,
        cap_height,
    );
    drop(pin);
    match result {
        Ok((tree, Some(coeffs))) => {
            INTT_COMMITS.fetch_add(1, Ordering::Relaxed);
            Ok((tree, coeffs))
        }
        Ok((_, None)) => unreachable!("values commitments return coefficients"),
        Err(e) => {
            COMMIT_SEQ.with(|c| c.set(seq));
            Err(e)
        }
    }
}

/// Commits directly from subgroup values already resident in VRAM (`ROLE_ZS_VALUES`).
pub(crate) fn try_commit_device_values<F: RichField, H: Hasher<F>>(
    role: u8,
    cols: usize,
    lg_n: usize,
    rate_bits: usize,
    blinding: bool,
    cap_height: usize,
) -> Result<(MerkleTree<F, H>, Vec<PolynomialCoeffs<F>>), &'static str> {
    if !intt_enabled() || !own_lde(lg_n, rate_bits) {
        return Err("intt_unsupported_size");
    }
    let Some(res) = kept(role, cols, lg_n, false) else {
        return Err("device_values_missing");
    };
    let seq = COMMIT_SEQ.with(|c| c.get());
    let result = commit_input::<F, H>(
        PolynomialCommitInput::DeviceValues { ptr: res.ptr as *const c_void, cols, lg_n },
        rate_bits,
        blinding,
        cap_height,
    );
    match result {
        Ok((tree, Some(coeffs))) => {
            INTT_COMMITS.fetch_add(1, Ordering::Relaxed);
            Ok((tree, coeffs))
        }
        Ok((_, None)) => unreachable!("values commitments return coefficients"),
        Err(e) => {
            COMMIT_SEQ.with(|c| c.set(seq));
            Err(e)
        }
    }
}

/// Commits directly from polynomial coefficients already resident in VRAM (`ROLE_QUOTIENT_COEFFS`).
pub(crate) fn try_commit_device_coeffs<F: RichField, H: Hasher<F>>(
    ptr: *const c_void,
    cols: usize,
    lg_n: usize,
    rate_bits: usize,
    blinding: bool,
    cap_height: usize,
) -> Result<MerkleTree<F, H>, &'static str> {
    if !own_lde(lg_n, rate_bits) {
        return Err("device_coeffs_unsupported_size");
    }
    let seq = COMMIT_SEQ.with(|c| c.get());
    let result = commit_input::<F, H>(
        PolynomialCommitInput::DeviceCoeffs { ptr, cols, lg_n },
        rate_bits,
        blinding,
        cap_height,
    );
    match result {
        Ok((tree, _)) => Ok(tree),
        Err(e) => {
            COMMIT_SEQ.with(|c| c.set(seq));
            Err(e)
        }
    }
}

fn release_oom_caches(b: &Backend, held: &mut HeldLane) {
    match held {
        HeldLane::Main { guard } => {
            let s = guard.as_mut().expect("held");
            quotient::release_device_caches(&mut s.q);
        }
        HeldLane::Extra { .. } => {
            quotient::release_device_caches(&mut b.state.lock().unwrap_or_else(|e| e.into_inner()).q);
        }
    }
    clear_rep_map_cache();
}

fn restage_host_input_for_oom_retry<F: RichField>(
    set: &mut OutputSet,
    pre_canon: bool,
    values_in: bool,
    input: &PolynomialCommitInput<'_, F>,
    cols: usize,
    lg_n: usize,
    rate_bits: usize,
) -> GpuResult<bool> {
    if !(pre_canon && values_in) {
        return Ok(pre_canon);
    }
    #[cfg(feature = "gpu-fault-injection")]
    if fault_injection::is_armed()
        && std::env::var("PLONKY2_GPU_FAULT_RESTAGE_FAIL").ok().as_deref() == Some("1")
    {
        fault_injection::record_hit("oom_restage_error");
        return Err(GpuError::from_cuda_code(
            CUDA_ERROR_MEMORY_ALLOCATION,
            "injected input restage failure".to_string(),
        ));
    }
    range("gpu:restage", || stage_host_input(set, input, cols, lg_n, rate_bits))
}

/// Leaks the lane and every buffer its transfers may still write, and stops using the GPU.
fn quarantine_unconfirmed(
    b: &Backend,
    held: HeldLane,
    out: OutputGuard,
    lease: Option<leaf_pool::Lease>,
    kept: KeptGuard,
) {
    mark_proof_sync_failed();
    QUARANTINED.fetch_add(1, Ordering::Relaxed);
    log::error!("plonky2 GPU: could not confirm device idle after an error; quarantining lane and buffers");
    FAILED.store(true, Ordering::SeqCst);
    b.pool.close();
    held.quarantine();
    EXTRA_LANES.close();
    out.quarantine();
    core::mem::forget(lease);
    core::mem::forget(kept);
}

/// Commits to `input` on the GPU.
#[allow(clippy::type_complexity)]
fn commit_input<F: RichField, H: Hasher<F>>(
    input: PolynomialCommitInput<'_, F>,
    rate_bits: usize,
    blinding: bool,
    cap_height: usize,
) -> Result<(MerkleTree<F, H>, Option<Vec<PolynomialCoeffs<F>>>), &'static str> {
    let total = Instant::now();
    let values_in = input.values_in();
    let Some((cols, lg_n)) = input.shape() else {
        return Err("irregular_input");
    };
    let n = 1usize << lg_n;
    // Counted before any CPU decision, so the proof's commitment positions stay aligned.
    let capture_role = next_capture_role();
    let reason = cpu_reason::<F, H>(lg_n, rate_bits, cols, blinding);
    if !reason.is_empty() {
        return Err(reason);
    }
    if cap_height > lg_n + rate_bits {
        return Err("cap_too_high");
    }
    let b: &'static Backend = backend().expect("checked by cpu_reason");

    // 0. The commitments of a proof whose quotient (and FRI) run on the GPU extend straight into a
    // kept buffer, which those read instead of recomputing the LDE. The kept LDE stores only the
    // `cols` polynomial columns (unsalted); blinding salt is derived per row during Merkle hashing
    // and leaf reads.
    let salt_seed = blinding.then(fresh_salt_seed);
    let leaf_cols = cols + if blinding { SALT_SIZE } else { 0 };
    let lde_bytes = cols * (n << rate_bits) * 8;
    let leaves_bytes = leaf_cols * (n << rate_bits) * 8;
    let mut kept = KeptGuard(if capture_role.is_some() { RESIDENT_POOL.take(lde_bytes).map(|p| (p as usize, lde_bytes)) } else { None });
    // Lease leaf storage (non-blocking; None -> leaves are copied out of the output set). Leaves
    // that stay on the device in the kept buffer need no host storage.
    let device_leaves = kept.0.is_some() && device_leaves_enabled() && own_lde(lg_n, rate_bits) && !zeknox_merkle();
    let mut lease = if in_proof() && !device_leaves {
        b.leaf_pool.as_ref().and_then(|p| p.try_lease(leaves_bytes))
    } else {
        None
    };
    let lease_ptr = lease.as_mut().map(|l| l.as_mut_ptr() as *mut u64);

    // 1. Claim an exclusive output set (bounded pool).
    let buf_wait_start = Instant::now();
    let Some(mut out) = range("gpu:buffer_wait", || b.pool.acquire()) else {
        drop(lease);
        drop(kept);
        return Err("gpu_failed_earlier");
    };
    let buf_wait = buf_wait_start.elapsed().as_secs_f64();
    out.is_lease_refused = in_proof() && !device_leaves && b.leaf_pool.is_some() && lease_ptr.is_none();

    // 1b. Stage host inputs into the set's pinned staging outside the GPU lock when applicable.
    let pre_canon = match stage_host_input(
        out.set.as_mut().expect("claimed"),
        &input,
        cols,
        lg_n,
        rate_bits,
    ) {
        Ok(staged) => staged,
        Err(e) => {
            let label = if matches!(input, PolynomialCommitInput::PartitionWitness { .. }) {
                "witness staging"
            } else {
                "staging"
            };
            fail_backend(b);
            drop(out);
            drop(lease);
            drop(kept);
            GPU_ERRORS.fetch_add(1, Ordering::Relaxed);
            log::error!("plonky2 GPU {label} failed, falling back to CPU for the rest of the process: {e}");
            return Err("gpu_error");
        }
    };

    // 2. A lane (lane 0 under the GPU lock for large or zeknox commitments): upload, kernels,
    // download into the claimed set, all on the lane's streams.
    let large = leaves_bytes > LANE_BIG_BYTES || !own_lde(lg_n, rate_bits) || zeknox_merkle();
    let wait = Instant::now();
    let Some(mut held) = range("gpu:lock_wait", || acquire_lane(b, large)) else {
        drop(out);
        drop(lease);
        drop(kept);
        return Err("gpu_failed_earlier");
    };
    let lock_wait = wait.elapsed().as_secs_f64();
    // Track whether idle confirmation was already checked on the OOM path so we never invoke
    // `confirm_device_idle_after_error` twice for the same failure.
    let mut idle_checked: Option<bool> = None;
    // A panic here unwinds with transfers possibly in flight: check the device before anything drops.
    let attempted = std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| {
        let mut result = range("gpu:device", || {
            run(held.lane(), out.set.as_mut().expect("claimed"), &mut kept, pre_canon, lease_ptr, &input, cols, lg_n, rate_bits, salt_seed, cap_height, capture_role)
        });
        // Out of device memory while growing buffers: confirm device idle while keeping the lane
        // held, drop quotient/rep-map caches, re-stage overwritten host input, and try once more.
        if result.as_ref().is_err_and(GpuError::is_oom) {
            let idle = confirm_device_idle_after_error();
            if !idle {
                idle_checked = Some(false);
            } else {
                unsafe { ffi::cudaGetLastError() };
                release_oom_caches(b, &mut held);
                // D2H coefficients write into `out.set.input` for `values_in` commitments, so the
                // failed attempt may have overwritten the staged evaluations/witness before OOM.
                match restage_host_input_for_oom_retry(
                    out.set.as_mut().expect("claimed"),
                    pre_canon,
                    values_in,
                    &input,
                    cols,
                    lg_n,
                    rate_bits,
                ) {
                    Ok(retry_pre_canon) => {
                        OOM_RETRIES.fetch_add(1, Ordering::Relaxed);
                        result = range("gpu:device", || {
                            run(
                                held.lane(),
                                out.set.as_mut().expect("claimed"),
                                &mut kept,
                                retry_pre_canon,
                                lease_ptr,
                                &input,
                                cols,
                                lg_n,
                                rate_bits,
                                salt_seed,
                                cap_height,
                                capture_role,
                            )
                        });
                    }
                    Err(stage_err) => {
                        idle_checked = Some(true);
                        result = Err(stage_err);
                    }
                }
            }
        }
        result
    }));
    let result = match attempted {
        Ok(result) => result,
        Err(panic) => {
            if !confirm_device_idle_after_error() {
                quarantine_unconfirmed(b, held, out, lease, kept);
            }
            std::panic::resume_unwind(panic)
        }
    };

    match result {
        Ok((leaves_flat_len, digests_len, cap_len, exec_s, device, dev_digests, coeffs_deferred)) => {
            // 3. Device work is complete (the lane's streams synchronised); release the lane cleanly
            // before rebuilding on the CPU.
            held.release();
            // 4. Rebuild outside the GPU lock; the set returns to the pool when `out` drops.
            let rebuild = Instant::now();
            let leased = lease.is_some();
            let has_device_leaves = device.is_some();
            let tree = range("gpu:rebuild", || {
                rebuild_tree::<F, H>(
                    out.set.as_ref().expect("claimed"),
                    lease,
                    cols,
                    leaf_cols,
                    lg_n + rate_bits,
                    cap_height,
                    leaves_flat_len,
                    digests_len,
                    cap_len,
                    device,
                    dev_digests,
                )
            });
            // The interpolated coefficients were downloaded into the set's staging unless deferred in VRAM.
            let coeffs = values_in.then(|| {
                if coeffs_deferred {
                    Vec::new()
                } else {
                    range("gpu:coeffs", || {
                        out.set.as_ref().expect("claimed").input.as_slice()[..cols * n]
                            .par_chunks(n)
                            .map(|c| PolynomialCoeffs::new(c.iter().map(|&x| F::from_canonical_u64(x)).collect()))
                            .collect::<Vec<_>>()
                    })
                }
            });
            drop(out);
            let rebuild_s = rebuild.elapsed().as_secs_f64();
            let mode = if has_device_leaves {
                "leaves:device"
            } else if leased {
                "leaves:lease"
            } else if b.leaf_pool.is_none() {
                "leaves:copy"
            } else if !in_proof() {
                "leaves:copy_preprocessing"
            } else {
                "leaves:copy_refused"
            };
            stage_log::commit_event("gpu", mode, lg_n, rate_bits, cols, buf_wait, lock_wait, exec_s, rebuild_s, total.elapsed().as_secs_f64());
            BUF_WAIT_NS.fetch_add((buf_wait * 1e9) as u64, Ordering::Relaxed);
            GPU_COMMITS.fetch_add(1, Ordering::Relaxed);
            LOCK_WAIT_NS.fetch_add((lock_wait * 1e9) as u64, Ordering::Relaxed);
            EXEC_NS.fetch_add((exec_s * 1e9) as u64, Ordering::Relaxed);
            REBUILD_NS.fetch_add((rebuild_s * 1e9) as u64, Ordering::Relaxed);
            Ok((tree, coeffs))
        }
        Err(e) => {
            // Keep `held` locked/held while confirming device idle!
            let idle = idle_checked.unwrap_or_else(confirm_device_idle_after_error);
            if e.is_oom() && idle {
                // Still no room after dropping the caches: release the lane and buffers cleanly
                // and run this commitment on the CPU; the GPU stays on for the next ones.
                unsafe { ffi::cudaGetLastError() };
                held.release();
                drop(out);
                drop(lease);
                drop(kept);
                OOM_FALLBACKS.fetch_add(1, Ordering::Relaxed);
                log::warn!("plonky2 GPU commitment: out of device memory, this commitment on the CPU: {}", e.message());
                return Err("gpu_oom");
            }
            if idle {
                fail_backend(b);
                held.release();
                drop(out);
                drop(lease);
                drop(kept);
            } else {
                // Sync failed: do not return the lane or output/lease/kept buffers to any pool.
                quarantine_unconfirmed(b, held, out, lease, kept);
            }
            GPU_ERRORS.fetch_add(1, Ordering::Relaxed);
            log::error!("plonky2 GPU commitment failed, falling back to CPU for the rest of the process: {}", e.message());
            Err("gpu_error")
        }
    }
}

fn stage_host_input<F: RichField>(
    set: &mut OutputSet,
    input: &PolynomialCommitInput<'_, F>,
    cols: usize,
    lg_n: usize,
    rate_bits: usize,
) -> GpuResult<bool> {
    let n = 1usize << lg_n;
    match input {
        PolynomialCommitInput::HostCoeffs(columns) | PolynomialCommitInput::HostValues(columns) if canon_outside_lock() => {
            canonicalize_into(&mut set.input, columns, own_lde(lg_n, rate_bits))?;
            Ok(true)
        }
        PolynomialCommitInput::PartitionWitness { witness, pin } => {
            // Ensure at least `cols * n` capacity BEFORE packing so a subsequent non-deferred
            // `out.input.ensure(cols * n)` in `run()` never reallocates and discards packed values.
            pack_unique_into(&mut set.input, witness, &pin.unique_reps, cols * n)?;
            Ok(true)
        }
        _ => Ok(false),
    }
}

fn fail_backend(b: &Backend) {
    FAILED.store(true, Ordering::SeqCst);
    b.pool.close();
    EXTRA_LANES.close();
}

fn confirm_device_idle_after_error() -> bool {
    #[cfg(feature = "gpu-fault-injection")]
    if fault_injection::is_armed()
        && matches!(std::env::var("PLONKY2_GPU_FAULT").as_deref(), Ok("d2h_inflight_sync_fail" | "d2h_inflight_panic"))
    {
        fault_injection::SYNC_FAIL_CONFIRM_HITS.fetch_add(1, Ordering::SeqCst);
        return false;
    }
    unsafe { ffi::cudaDeviceSynchronize() == 0 }
}

/// Packs unique partition witness values into pinned `staging[..unique_reps.len()]` in parallel.
/// Ensures at least `min_cap` u64 capacity upfront so any non-deferred coefficient D2H into the
/// same buffer never reallocates and overwrites packed witness values before H2D.
/// Non-canonical Goldilocks values are canonicalised on the GPU by `gather_witness_kernel`.
fn pack_unique_into<F: RichField>(
    staging: &mut Pinned,
    witness: &crate::iop::witness::PartitionWitness<'_, F>,
    unique_reps: &[u32],
    min_cap: usize,
) -> GpuResult<()> {
    let buf = staging.ensure(unique_reps.len().max(min_cap))?;
    let dst = &mut buf[..unique_reps.len()];
    let values = &witness.values;
    range("gpu:pack_unique", || {
        dst.par_iter_mut().zip(unique_reps.par_iter()).for_each(|(d, &rep)| {
            *d = values[rep as usize].map_or(0, |v| plonky2_field::types::PrimeField64::to_noncanonical_u64(&v));
        });
    });
    Ok(())
}

/// Upload, LDE, transpose, Merkle, download into the pinned buffers. Returns the element counts
/// written (leaves, digests, cap, in u64) and the execution time.
/// Canonicalises the coefficients (column after column) into `staging`.
/// With `raw` (the own-LDE path, whose kernels canonicalise on load) the elements are copied as
/// they are.
fn canonicalize_into<F: RichField>(staging: &mut Pinned, columns: &[&[F]], raw: bool) -> GpuResult<()> {
    let n = columns[0].len();
    let input = staging.ensure(columns.len() * n)?;
    if raw && TypeId::of::<F>() == TypeId::of::<GoldilocksField>() {
        range("gpu:stage_raw", || {
            input.par_chunks_mut(n).zip(columns.par_iter()).for_each(|(dst, p)| {
                // SAFETY: F == GoldilocksField, repr(transparent) over u64.
                dst.copy_from_slice(unsafe { core::slice::from_raw_parts(p.as_ptr() as *const u64, p.len()) });
            })
        });
        return Ok(());
    }
    range("gpu:canonicalize", || {
        input.par_chunks_mut(n).zip(columns.par_iter()).for_each(|(dst, p)| {
            for (d, c) in dst.iter_mut().zip(p.iter()) {
                let x = plonky2_field::types::PrimeField64::to_noncanonical_u64(c);
                *d = if x >= P { x - P } else { x };
            }
        })
    });
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run<F: RichField>(
    lane: &mut Lane,
    out: &mut OutputSet,
    kept_guard: &mut KeptGuard,
    pre_canon: bool,
    lease_ptr: Option<*mut u64>,
    source: &PolynomialCommitInput<'_, F>,
    cols: usize,
    lg_n: usize,
    rate_bits: usize,
    salt_seed: Option<[u64; 4]>,
    cap_height: usize,
    capture_role: Option<u8>,
) -> GpuResult<(usize, usize, usize, f64, Option<DeviceLeafView>, Option<DeviceDigestView>, bool)> {
    let t = Instant::now();
    let values_in = source.values_in();
    let leaf_cols = cols + if salt_seed.is_some() { SALT_SIZE } else { 0 };
    let n = 1usize << lg_n;
    let lg_rows = lg_n + rate_bits;
    let rows = 1usize << lg_rows;
    let caps = 1usize << cap_height;
    let num_digests = 2 * (rows - caps);

    #[cfg(feature = "gpu-fault-injection")]
    if inject("run_error") {
        return Err(GpuError::fatal("injected run_error"));
    }

    let kept = kept_guard.0.map(|(p, _)| p as *mut c_void);
    let leaf_order = own_lde(lg_n, rate_bits);
    let own_merkle = !zeknox_merkle();
    // The tree's leaves stay in the kept LDE (`PLONKY2_GPU_DEVICE_LEAVES=1`).
    let device_leaves = kept.is_some() && leaf_order && own_merkle && device_leaves_enabled();
    // Keep Merkle digests in VRAM too during proofs (`PLONKY2_GPU_DEVICE_DIGESTS=1`), avoiding
    // 134 MB D2H + CPU rebuild on 2^18 commitments.
    let digests_bytes = num_digests * HASH_U64 * 8;
    let want_device_digests = device_leaves && device_digests_enabled() && num_digests > 0 && !cfg!(test);
    let kept_digests = if want_device_digests { RESIDENT_POOL.take(digests_bytes) } else { None };
    let device_digests = kept_digests.is_some();

    // Defer host `d2h_coeffs` + `Vec<PolynomialCoeffs>` rebuild when keeping coefficients in VRAM
    // for lazy CPU fallback (saves 285 MB + 42 MB D2H and ~15 ms host rebuild on 2^18).
    let coeff_role = capture_role.and_then(coeff_role_for);
    let want_defer_coeffs = values_in && device_leaves && device_digests && coeff_role.is_some() && defer_host_coeffs_enabled();
    let kept_coeffs = if want_defer_coeffs { RESIDENT_POOL.take(cols * n * 8) } else { None };
    let coeffs_deferred = kept_coeffs.is_some();

    // Track resident buffers with stream cleanup so a sync failure quarantines them instead of
    // returning potentially in-flight buffers to `RESIDENT_POOL`.
    let mut run_guard = StreamGuard::unset();
    let digests_slot = run_guard.track(kept_digests.map(|p| (p as usize, digests_bytes)));
    let coeffs_slot = run_guard.track(kept_coeffs.map(|p| (p as usize, cols * n * 8)));

    // Grow the pinned outputs first: cudaMallocHost may synchronise and must not split the
    // overlapped download from the Merkle kernels below.
    let mut leaves: Option<&mut [u64]> = if device_leaves {
        None
    } else {
        Some(match lease_ptr {
            // SAFETY: the lease holds at least `leaf_cols * rows` u64 and is exclusively ours.
            Some(p) => unsafe { core::slice::from_raw_parts_mut(p, leaf_cols * rows) },
            None => out.leaves.ensure(leaf_cols * rows)?,
        })
    };
    let host_digests_u64 = if device_digests { 0 } else { num_digests * HASH_U64 };
    let digests = out.digests.ensure(host_digests_u64 + caps * HASH_U64)?;
    // Interpolated coefficients go to the set's staging (after the values left it), unless deferred.
    let coeffs_host: Option<*mut u64> = if values_in && !coeffs_deferred {
        Some(out.input.ensure(cols * n)?.as_mut_ptr())
    } else {
        None
    };
    let overlap = overlap_d2h();

    lane.ready()?;
    let stream = lane.stream as *mut c_void;
    let copy_stream = lane.copy_stream as *mut c_void;
    let event = lane.event as *mut c_void;
    run_guard.set_streams(stream, copy_stream);

    // Values are uploaded beside the coefficient buffer and interpolated into it. The wires'
    // values go to a kept buffer when the partial products will read them on the device.
    let keep_values = values_in
        && !matches!(source, PolynomialCommitInput::DeviceValues { .. })
        && capture_role == Some(ROLE_WIRES)
        && perm::enabled();
    let kept_values = if keep_values { RESIDENT_POOL.take(cols * n * 8) } else { None };
    let values_slot = run_guard.track(kept_values.map(|p| (p as usize, cols * n * 8)));

    let unique_len = match source {
        PolynomialCommitInput::PartitionWitness { pin, .. } => pin.unique_reps.len(),
        _ => 0,
    };

    // Device memory: reuse lane workspace whenever the actual buffers allocated in the workspace
    // (excluding kept LDE / kept digests / kept coeffs / skipped leaves) fit within `workspace_limit()`.
    let need_ws_in = !matches!(source, PolynomialCommitInput::DeviceCoeffs { .. }) && kept_coeffs.is_none();
    let need_ws_values = match source {
        PolynomialCommitInput::HostValues(_) | PolynomialCommitInput::PartitionWitness { .. } => kept_values.is_none(),
        _ => false,
    };
    let ws_need_bytes = if need_ws_in { cols * n * 8 } else { 0 }
        + if kept.is_none() { cols * rows * 8 } else { 0 }
        + if device_leaves { 0 } else { leaf_cols * rows * 8 }
        + if device_digests { 0 } else { digests_bytes }
        + if need_ws_values { cols * n * 8 } else { 0 }
        + unique_len * 8;
    let ws_on = device_workspace() && ws_need_bytes <= workspace_limit();
    let mut owned: Vec<DeviceBuffer> = Vec::new();
    let mut dev = |slot: usize, len: usize| -> GpuResult<*mut c_void> {
        if ws_on {
            lane.ws.bufs[slot].ensure(len)
        } else {
            let b = range("gpu:alloc", || DeviceBuffer::alloc(len))?;
            DEVICE_CALL_ALLOCS.fetch_add(1, Ordering::Relaxed);
            let p = b.ptr;
            owned.push(b);
            Ok(p)
        }
    };
    let d_in: *mut c_void = match source {
        PolynomialCommitInput::DeviceCoeffs { ptr, .. } => *ptr as *mut c_void,
        _ => match kept_coeffs {
            Some(p) => p,
            None => dev(WS_IN, cols * n)?,
        },
    };

    let d_lde = match kept {
        Some(p) => p,
        None => dev(WS_LDE, cols * rows)?,
    };
    let d_leaves = if device_leaves { core::ptr::null_mut() } else { dev(WS_LEAVES, leaf_cols * rows)? };
    let d_digests = match kept_digests {
        Some(p) => p,
        None => dev(WS_DIGESTS, num_digests * HASH_U64)?,
    };
    let d_cap = dev(WS_CAP, caps * HASH_U64)?;
    let d_up: *mut c_void = match source {
        PolynomialCommitInput::DeviceValues { ptr, .. } => *ptr as *mut c_void,
        PolynomialCommitInput::DeviceCoeffs { .. } => d_in,
        _ => match kept_values {
            Some(p) => p,
            None if values_in => dev(WS_VALUES, cols * n)?,
            None => d_in,
        },
    };
    let d_unique = if unique_len > 0 { dev(WS_UNIQUE, unique_len)? } else { core::ptr::null_mut() };

    // Device time per phase (lab): only our kernels run on the lane's stream.
    let big = leaf_cols * rows * 8 > LANE_BIG_BYTES;
    let ph = |small: &'static str, large: &'static str| if big { large } else { small };
    if leaf_order && own_merkle {
        ktime::start(stream);
    }

    match source {
        PolynomialCommitInput::HostCoeffs(columns) | PolynomialCommitInput::HostValues(columns) => {
            let input: &[u64] = if pre_canon {
                &out.input.as_slice()[..cols * n]
            } else {
                canonicalize_into(&mut lane.input, columns, own_lde(lg_n, rate_bits))?;
                &lane.input.as_slice()[..cols * n]
            };
            range("gpu:h2d", || {
                cuda(unsafe { ffi::cudaMemcpyAsync(d_up, input.as_ptr() as *const c_void, cols * n * 8, ffi::H2D, stream) }, "H2D")
            })?;
            ktime::lap(stream, ph("c.h2d", "c.h2d.L"));
        }
        PolynomialCommitInput::PartitionWitness { pin, .. } => {
            let input = &out.input.as_slice()[..unique_len];
            range("gpu:h2d_unique", || {
                cuda(unsafe { ffi::cudaMemcpyAsync(d_unique, input.as_ptr() as *const c_void, unique_len * 8, ffi::H2D, stream) }, "H2D unique witness")
            })?;
            range("gpu:gather_witness", || {
                cuda(
                    unsafe { plonky2_gather_witness(d_up as *mut u64, d_unique as *const u64, pin.d_map, cols * n, stream) },
                    "gather witness",
                )
            })?;
            ktime::lap(stream, ph("c.h2d", "c.h2d.L"));
        }
        PolynomialCommitInput::DeviceValues { .. } | PolynomialCommitInput::DeviceCoeffs { .. } => {
            // Already resident in VRAM: zero H2D!
        }
    }
    if values_in {
        use plonky2_field::types::{Field, PrimeField64};
        let omega_n = GoldilocksField::primitive_root_of_unity(lg_n).to_canonical_u64();
        range("gpu:intt", || {
            cuda(
                unsafe { plonky2_intt(d_in as *mut u64, d_up as *const u64, lg_n as u32, cols as u32, omega_n, stream) },
                "intt",
            )
        })?;
        ktime::lap(stream, ph("c.intt", "c.intt.L"));
        // With `device_leaves`, `copy_stream` is idle: overlap the coefficients D2H with LDE + Merkle!
        if device_leaves {
            if let Some(host) = coeffs_host {
                cuda(unsafe { ffi::cudaEventRecord(event, stream) }, "intt event")?;
                cuda(unsafe { ffi::cudaStreamWaitEvent(copy_stream, event, 0) }, "coeffs wait")?;
                range("gpu:d2h_coeffs", || {
                    cuda(unsafe { ffi::cudaMemcpyAsync(host as *mut c_void, d_in, cols * n * 8, ffi::D2H, copy_stream) }, "D2H coefficients (async)")
                })?;
            }
        }
    }

    range("gpu:lde", || coset_lde_on(d_lde, d_in, lg_n, rate_bits, cols, stream))?;
    ktime::lap(stream, ph("c.lde", "c.lde.L"));
    if !device_leaves {
        if let Some(host) = coeffs_host {
            // Into pinned staging after the interpolation, ordered on the lane's stream.
            range("gpu:d2h_coeffs", || {
                cuda(unsafe { ffi::cudaMemcpyAsync(host as *mut c_void, d_in, cols * n * 8, ffi::D2H, stream) }, "D2H coefficients")
            })?;
            ktime::lap(stream, ph("c.d2h_coef", "c.d2h_coef.L"));
        }
    }
    #[cfg(feature = "gpu-fault-injection")]
    if coeffs_host.is_some() && inject("oom_after_d2h_coeffs") {
        if device_leaves {
            fault_injection::OOM_AFTER_D2H_COEFFS_DEVICE_LEAVES_HITS.fetch_add(1, Ordering::SeqCst);
        }
        let coeffs_stream = if device_leaves { copy_stream } else { stream };
        stream_sync(coeffs_stream, "fault oom_after_d2h_coeffs")?;
        return Err(GpuError::from_cuda_code(
            CUDA_ERROR_MEMORY_ALLOCATION,
            "injected fault after D2H coefficients".to_string(),
        ));
    }
    if device_leaves {
        // The tree hashes the column-major LDE; no row-major copy is needed.
    } else if leaf_order {
        // Already in leaf order: transpose to row-major leaves (plus blinding salt if enabled).
        if let Some(seed) = salt_seed {
            quotient::init_once()?;
            range("gpu:transpose", || {
                cuda(
                    unsafe {
                        plonky2_transpose_salted(
                            d_leaves as *mut u64,
                            d_lde as *const u64,
                            rows as u32,
                            cols as u32,
                            seed[0],
                            seed[1],
                            seed[2],
                            seed[3],
                            stream,
                        )
                    },
                    "transpose (salted)",
                )?;
                cuda(unsafe { ffi::cudaEventRecord(event, stream) }, "transpose event")
            })?;
        } else {
            range("gpu:transpose", || {
                cuda(unsafe { plonky2_transpose(d_leaves as *mut u64, d_lde as *const u64, rows as u32, cols as u32, stream) }, "transpose")?;
                // The overlapped leaf download (copy stream) starts after the transpose.
                cuda(unsafe { ffi::cudaEventRecord(event, stream) }, "transpose event")
            })?;
        }
        ktime::lap(stream, ph("c.transpose", "c.transpose.L"));
    } else {
        // zeknox's transpose synchronises internally, so the submit range includes the kernel
        // time; the separate sync range then only catches what is left.
        let tcfg = ffi::TransposeConfig { batches: cols as u32, are_inputs_on_device: true, are_outputs_on_device: true };
        range("gpu:transpose:submit", || {
            zeknox(unsafe { ffi::compute_transpose_rev(0, d_leaves, d_lde, lg_rows as u32, tcfg) }, "transpose")
        })?;
        range("gpu:transpose:sync", || sync("transpose"))?;
    }

    if let (true, Some(leaves)) = (overlap, leaves.as_deref_mut()) {
        // Starts once the leaves are complete (zeknox's transpose synchronised the device; ours
        // recorded the event), alongside the Merkle kernels; the final syncs wait for it.
        if leaf_order {
            cuda(unsafe { ffi::cudaStreamWaitEvent(copy_stream, event, 0) }, "leaves wait")?;
        }
        cuda(
            unsafe {
                ffi::cudaMemcpyAsync(leaves.as_mut_ptr() as *mut c_void, d_leaves, leaf_cols * rows * 8, ffi::D2H, copy_stream)
            },
            "D2H leaves (async)",
        )?;
        // Lab: fail while the async download is submitted but not yet confirmed complete.
        #[cfg(feature = "gpu-fault-injection")]
        if inject("d2h_inflight_panic") {
            panic!("injected panic with the leaf download in flight");
        }
        #[cfg(feature = "gpu-fault-injection")]
        if inject("d2h_inflight_error") || inject("d2h_inflight_sync_fail") {
            fault_injection::arm_and_wait_for_pool_waiter();
            return Err(GpuError::fatal("injected failure with the leaf download in flight"));
        }
    }
    if device_leaves {
        quotient::init_once()?;
        range("gpu:merkle:submit", || {
            cuda(
                unsafe {
                    match salt_seed {
                        Some(seed) => plonky2_merkle_cols_salted(
                            d_digests as *mut u64,
                            d_cap as *mut u64,
                            d_lde as *const u64,
                            lg_rows as u32,
                            cols as u32,
                            cap_height as u32,
                            seed[0],
                            seed[1],
                            seed[2],
                            seed[3],
                            stream,
                        ),
                        None => plonky2_merkle_cols(
                            d_digests as *mut u64,
                            d_cap as *mut u64,
                            d_lde as *const u64,
                            lg_rows as u32,
                            cols as u32,
                            cap_height as u32,
                            stream,
                        ),
                    }
                },
                "merkle (columns)",
            )
        })?;
        ktime::lap(stream, ph("c.merkle_cols", "c.merkle_cols.L"));
    } else if own_merkle {
        // Digests straight into plonky2's layout (cuda/quotient.cu); needs the Poseidon constants.
        quotient::init_once()?;
        range("gpu:merkle:submit", || {
            cuda(
                unsafe {
                    plonky2_merkle(d_digests as *mut u64, d_cap as *mut u64, d_leaves as *const u64, lg_rows as u32, leaf_cols as u32, cap_height as u32, stream)
                },
                "merkle",
            )
        })?;
        ktime::lap(stream, ph("c.merkle", "c.merkle.L"));
    } else {
        // zeknox's Merkle runs on the legacy stream: the leaves must be complete first.
        stream_sync(stream, "before merkle")?;
        range("gpu:merkle:submit", || unsafe {
            ffi::fill_digests_buf_linear_gpu_with_gpu_ptr(
                d_digests,
                d_cap,
                d_leaves,
                num_digests as u64,
                caps as u64,
                rows as u64,
                leaf_cols as u64,
                cap_height as u64,
                0,
                0,
            )
        });
    }
    let (dg, cp) = digests.split_at_mut(host_digests_u64);
    if own_merkle {
        // The downloads queue behind the Merkle kernels on the lane's stream; one wait for both
        // streams at the end.
        range("gpu:d2h:submit", || -> GpuResult<()> {
            if let (false, Some(leaves)) = (overlap, leaves) {
                cuda(unsafe { ffi::cudaMemcpyAsync(leaves.as_mut_ptr() as *mut c_void, d_leaves, leaf_cols * rows * 8, ffi::D2H, stream) }, "D2H leaves")?;
            }
            if !device_digests && num_digests > 0 {
                cuda(
                    unsafe { ffi::cudaMemcpyAsync(dg.as_mut_ptr() as *mut c_void, d_digests, num_digests * HASH_U64 * 8, ffi::D2H, stream) },
                    "D2H digests",
                )?;
            }
            cuda(unsafe { ffi::cudaMemcpyAsync(cp.as_mut_ptr() as *mut c_void, d_cap, caps * HASH_U64 * 8, ffi::D2H, stream) }, "D2H cap")
        })?;
        ktime::lap(stream, ph("c.d2h", "c.d2h.L"));
        range("gpu:merkle+d2h:sync", || {
            stream_sync(stream, "download")?;
            stream_sync(copy_stream, "leaf download")
        })?;
        ktime::collect();
        run_guard.disarm();
        return Ok(finish(
            kept_guard,
            run_guard.take(values_slot),
            run_guard.take(digests_slot),
            run_guard.take(coeffs_slot),
            capture_role,
            coeff_role,
            cols,
            leaf_cols,
            lg_n,
            lg_rows,
            leaf_order,
            device_leaves,
            salt_seed,
            num_digests,
            caps,
            rows,
            t,
            owned,
        ));
    }
    // zeknox's Merkle (legacy stream): wait for the kernels and the overlapped leaf download.
    range(if overlap { "gpu:merkle+d2h_leaves:sync" } else { "gpu:merkle:sync" }, || sync("merkle"))?;

    let _d2h = NvtxScope::new("gpu:d2h");
    if let (false, Some(leaves)) = (overlap, leaves) {
        cuda(unsafe { ffi::cudaMemcpy(leaves.as_mut_ptr() as *mut c_void, d_leaves, leaf_cols * rows * 8, ffi::D2H) }, "D2H leaves")?;
    }
    if num_digests > 0 {
        // Reorder zeknox's digests into plonky2's layout on the device; the host then only copies.
        let d_plonky2 = dev(WS_DIGESTS_PLONKY2, num_digests * HASH_U64)?;
        let per_subtree = num_digests / caps;
        cuda(
            unsafe { plonky2_digest_layout(d_plonky2 as *mut u64, d_digests as *const u64, per_subtree as u32, (lg_rows - cap_height) as u32, caps as u32) },
            "digest layout",
        )?;
        cuda(unsafe { ffi::cudaMemcpy(dg.as_mut_ptr() as *mut c_void, d_plonky2, num_digests * HASH_U64 * 8, ffi::D2H) }, "D2H digests")?;
    }
    cuda(unsafe { ffi::cudaMemcpy(cp.as_mut_ptr() as *mut c_void, d_cap, caps * HASH_U64 * 8, ffi::D2H) }, "D2H cap")?;
    sync("download")?;
    drop(_d2h);
    run_guard.disarm();
    Ok(finish(
        kept_guard,
        run_guard.take(values_slot),
        run_guard.take(digests_slot),
        run_guard.take(coeffs_slot),
        capture_role,
        coeff_role,
        cols,
        leaf_cols,
        lg_n,
        lg_rows,
        leaf_order,
        device_leaves,
        salt_seed,
        num_digests,
        caps,
        rows,
        t,
        owned,
    ))
}

/// The end of a successful `run`: frees per-call device memory and records the kept buffers.
#[allow(clippy::too_many_arguments)]
fn finish(
    kept_guard: &mut KeptGuard,
    values_buf: Option<(usize, usize)>,
    digests_buf: Option<(usize, usize)>,
    coeffs_buf: Option<(usize, usize)>,
    capture_role: Option<u8>,
    coeff_role: Option<u8>,
    cols: usize,
    leaf_cols: usize,
    lg_n: usize,
    lg_rows: usize,
    leaf_order: bool,
    device_leaves: bool,
    salt_seed: Option<[u64; 4]>,
    num_digests: usize,
    caps: usize,
    rows: usize,
    t: Instant,
    owned: Vec<DeviceBuffer>,
) -> (usize, usize, usize, f64, Option<DeviceLeafView>, Option<DeviceDigestView>, bool) {
    range("gpu:free", || drop(owned));
    let mut view = None;
    let mut digest_view = None;
    if let Some((p, bytes)) = kept_guard.0.take() {
        let role = capture_role.expect("kept only with a role");
        RESIDENT.with(|r| r.borrow_mut().push(Resident { ptr: p, bytes, cols, lg_rows, leaf_order, role }));
        if device_leaves {
            let alive = std::sync::Arc::new(AtomicBool::new(true));
            LEAF_VIEWS.with(|v| v.borrow_mut().push(alive.clone()));
            DEVICE_LEAF_COMMITS.fetch_add(1, Ordering::Relaxed);
            view = Some(DeviceLeafView { ptr: p, alive: alive.clone(), salt_seed });
            if let Some((dp, dbytes)) = digests_buf {
                RESIDENT.with(|r| {
                    r.borrow_mut().push(Resident {
                        ptr: dp,
                        bytes: dbytes,
                        cols: HASH_U64,
                        lg_rows,
                        leaf_order: false,
                        role: ROLE_DIGESTS,
                    })
                });
                digest_view = Some(DeviceDigestView { ptr: dp, alive, num_digests });
            }
        }
    }
    if let Some((p, bytes)) = values_buf {
        // Canonical subgroup values, column-major; `lg_rows` is the subgroup's size here.
        RESIDENT.with(|r| r.borrow_mut().push(Resident { ptr: p, bytes, cols, lg_rows: lg_n, leaf_order: false, role: ROLE_WIRE_VALUES }));
    }
    let coeffs_deferred = if let (Some((cp, cbytes)), Some(role)) = (coeffs_buf, coeff_role) {
        RESIDENT.with(|r| r.borrow_mut().push(Resident { ptr: cp, bytes: cbytes, cols, lg_rows: lg_n, leaf_order: false, role }));
        true
    } else {
        false
    };
    let host_digests_len = if digest_view.is_some() { 0 } else { num_digests * HASH_U64 };
    (
        if view.is_some() { 0 } else { leaf_cols * rows },
        host_digests_len,
        caps * HASH_U64,
        t.elapsed().as_secs_f64(),
        view,
        digest_view,
        coeffs_deferred,
    )
}

/// Returns a kept buffer to the pool if its run fails before it is recorded.
struct KeptGuard(Option<(usize, usize)>);

impl Drop for KeptGuard {
    fn drop(&mut self) {
        if let Some((p, b)) = self.0.take() {
            RESIDENT_POOL.give(p, b);
        }
    }
}

/// Synchronises up to two CUDA streams on early exit and either returns tracked resident buffers
/// to `RESIDENT_POOL` (when sync confirms idle) or quarantines them (when sync fails).
/// `Some(null_mut())` represents the CUDA default stream; `None` is an unused stream slot.
struct StreamGuard {
    streams: [Option<*mut c_void>; 2],
    disarmed: bool,
    kept: [Option<(usize, usize)>; 3],
    next_slot: usize,
}

impl StreamGuard {
    fn new(stream: *mut c_void) -> Self {
        Self {
            streams: [Some(stream), None],
            disarmed: false,
            kept: [None; 3],
            next_slot: 0,
        }
    }

    fn unset() -> Self {
        Self {
            streams: [None, None],
            disarmed: false,
            kept: [None; 3],
            next_slot: 0,
        }
    }

    fn set_streams(&mut self, s0: *mut c_void, s1: *mut c_void) {
        self.streams = [Some(s0), Some(s1)];
    }

    fn track(&mut self, buf: Option<(usize, usize)>) -> usize {
        let idx = self.next_slot;
        assert!(idx < self.kept.len(), "StreamGuard tracked buffer limit exceeded");
        self.kept[idx] = buf;
        self.next_slot += 1;
        idx
    }

    fn take(&mut self, idx: usize) -> Option<(usize, usize)> {
        self.kept[idx].take()
    }

    fn disarm(&mut self) {
        self.disarmed = true;
    }
}

impl Drop for StreamGuard {
    fn drop(&mut self) {
        let mut sync_ok = true;
        if !self.disarmed {
            for s in self.streams.into_iter().flatten() {
                if unsafe { ffi::cudaStreamSynchronize(s) } != 0 {
                    sync_ok = false;
                }
            }
        }
        if sync_ok {
            for slot in &mut self.kept {
                if let Some((p, b)) = slot.take() {
                    RESIDENT_POOL.give(p, b);
                }
            }
        } else {
            mark_proof_sync_failed();
            let mut quarantined = 0u64;
            for slot in &mut self.kept {
                if slot.take().is_some() {
                    quarantined += 1;
                }
            }
            QUARANTINED.fetch_add(quarantined.max(1), Ordering::Relaxed);
            log::error!(
                "plonky2 GPU stream sync failed on exit; quarantining {quarantined} resident buffer(s)"
            );
        }
    }
}

/// NVTX range for the rest of the enclosing scope (`!Send + !Sync`).
struct NvtxScope(bool, core::marker::PhantomData<*const ()>);

impl NvtxScope {
    fn new(name: &'static str) -> Self {
        if !nvtx_enabled() {
            return Self(false, core::marker::PhantomData);
        }
        let c = std::ffi::CString::new(name).unwrap();
        unsafe { plonky2_nvtx_push(c.as_ptr()) };
        Self(true, core::marker::PhantomData)
    }
}

impl Drop for NvtxScope {
    fn drop(&mut self) {
        if self.0 {
            unsafe { plonky2_nvtx_pop() };
        }
    }
}

/// Builds the plonky2 `MerkleTree` from the pinned buffers: row-major leaves, zeknox's linear
/// digest layout (per cap subtree, node k has children 2k+2 and 2k+3) converted to plonky2's
/// recursive layout, and the cap.
#[allow(clippy::too_many_arguments)]
/// A commitment's leaves left on the device: its kept LDE (column-major, leaf order) and whether
/// that buffer still belongs to the proof.
pub(crate) struct DeviceLeafView {
    ptr: usize,
    alive: std::sync::Arc<AtomicBool>,
    salt_seed: Option<[u64; 4]>,
}

/// A commitment's Merkle digests left in VRAM (`PLONKY2_GPU_DEVICE_DIGESTS=1`).
pub(crate) struct DeviceDigestView {
    ptr: usize,
    alive: std::sync::Arc<AtomicBool>,
    num_digests: usize,
}

/// Thread-local growable device scratch buffer + stream for batched FRI query gathers.
struct GatherScratch {
    stream: usize,
    d_idx: usize,
    cap_idx: usize,
    d_out: usize,
    cap_out: usize,
}
impl Drop for GatherScratch {
    fn drop(&mut self) {
        if self.stream != 0 {
            let s = self.stream as *mut c_void;
            if unsafe { ffi::cudaStreamSynchronize(s) } != 0 {
                mark_proof_sync_failed();
                QUARANTINED.fetch_add(1, Ordering::Relaxed);
                log::error!("plonky2 GPU gather: could not confirm stream idle on drop; quarantining scratch buffers");
                return;
            }
            if self.d_idx != 0 {
                unsafe { ffi::cudaFree(self.d_idx as *mut c_void) };
            }
            if self.d_out != 0 {
                unsafe { ffi::cudaFree(self.d_out as *mut c_void) };
            }
            unsafe { ffi::cudaStreamDestroy(s) };
        } else {
            if self.d_idx != 0 {
                unsafe { ffi::cudaFree(self.d_idx as *mut c_void) };
            }
            if self.d_out != 0 {
                unsafe { ffi::cudaFree(self.d_out as *mut c_void) };
            }
        }
    }
}
impl GatherScratch {
    const fn empty() -> Self {
        Self { stream: 0, d_idx: 0, cap_idx: 0, d_out: 0, cap_out: 0 }
    }
    fn quarantine(&mut self, proof_sync_failed: Option<&AtomicBool>) {
        self.stream = 0;
        self.d_idx = 0;
        self.cap_idx = 0;
        self.d_out = 0;
        self.cap_out = 0;
        mark_proof_sync_failed();
        if let Some(flag) = proof_sync_failed {
            flag.store(true, Ordering::SeqCst);
        }
        QUARANTINED.fetch_add(1, Ordering::Relaxed);
        log::error!("plonky2 GPU gather: could not confirm stream idle; quarantining scratch buffers immediately");
    }
    fn stream(&mut self) -> GpuResult<*mut c_void> {
        if self.stream == 0 {
            let mut s = core::ptr::null_mut();
            cuda(unsafe { ffi::cudaStreamCreateWithFlags(&mut s, 1) }, "gather scratch stream create")?;
            self.stream = s as usize;
        }
        Ok(self.stream as *mut c_void)
    }
    fn ensure_idx(&mut self, len: usize) -> GpuResult<*mut u32> {
        if self.cap_idx < len.max(1) {
            let cap = len.max(128);
            let mut p = core::ptr::null_mut();
            cuda(unsafe { ffi::cudaMalloc(&mut p, cap * 4) }, "gather scratch idx alloc")?;
            if self.d_idx != 0 {
                unsafe { ffi::cudaFree(self.d_idx as *mut c_void) };
            }
            self.d_idx = p as usize;
            self.cap_idx = cap;
        }
        Ok(self.d_idx as *mut u32)
    }
    fn ensure_out(&mut self, len_u64: usize) -> GpuResult<*mut u64> {
        if self.cap_out < len_u64.max(1) {
            let cap = len_u64.max(16384);
            let mut p = core::ptr::null_mut();
            cuda(unsafe { ffi::cudaMalloc(&mut p, cap * 8) }, "gather scratch out alloc")?;
            if self.d_out != 0 {
                unsafe { ffi::cudaFree(self.d_out as *mut c_void) };
            }
            self.d_out = p as usize;
            self.cap_out = cap;
        }
        Ok(self.d_out as *mut u64)
    }
}

std::thread_local! {
    static GATHER_SCRATCH: core::cell::RefCell<GatherScratch> = const { core::cell::RefCell::new(GatherScratch::empty()) };
}

/// Runs a gather operation on the thread-local `GatherScratch`, synchronizing on error and
/// quarantining the scratch stream/buffers immediately if synchronization cannot confirm idle.
/// Propagates sync failure to `proof_sync_failed` across threads (e.g. Rayon query workers).
fn with_gather_scratch<R>(
    proof_sync_failed: &AtomicBool,
    f: impl FnOnce(&mut GatherScratch, *mut c_void) -> GpuResult<R>,
) -> GpuResult<R> {
    GATHER_SCRATCH.with(|cell| {
        let mut s = cell.borrow_mut();
        let stream = s.stream()?;
        let res = f(&mut s, stream);
        if res.is_err() {
            if unsafe { ffi::cudaStreamSynchronize(stream) } != 0 {
                s.quarantine(Some(proof_sync_failed));
            }
        }
        res
    })
}

/// Registers an auxiliary GPU buffer in `RESIDENT` and returns an `alive` handle cleared when
/// `ProofScope` releases resident memory (used by `fri::final_poly` for device-backed `first_tree`).
pub(crate) fn keep_aux_resident(ptr: usize, bytes: usize) -> std::sync::Arc<AtomicBool> {
    let alive = std::sync::Arc::new(AtomicBool::new(true));
    LEAF_VIEWS.with(|v| v.borrow_mut().push(alive.clone()));
    RESIDENT.with(|r| {
        r.borrow_mut().push(Resident {
            ptr,
            bytes,
            cols: 0,
            lg_rows: 0,
            leaf_order: false,
            role: ROLE_DIGESTS,
        })
    });
    alive
}

pub(crate) fn device_digests<F: RichField, H: Hasher<F>>(
    view: DeviceDigestView,
    lg_rows: usize,
    cap_height: usize,
) -> crate::hash::merkle_tree::DeviceDigests<H::Hash> {
    let (ptr, alive, num_digests) = (view.ptr, view.alive, view.num_digests);
    let sync_failed = current_proof_sync_flag();
    let sync_failed_batch = sync_failed.clone();
    let alive2 = alive.clone();
    let alive3 = alive.clone();
    let num_layers = lg_rows - cap_height;
    let fetch_proof = move |leaf_index: usize| -> Result<Vec<H::Hash>, String> {
        if !alive.load(Ordering::SeqCst) {
            return Err("device digests read after the proof released its kept buffers".into());
        }
        if num_layers == 0 {
            return Ok(Vec::new());
        }
        let mut raw = vec![0u64; num_layers * HASH_U64];
        with_gather_scratch(&sync_failed, |s, stream| {
            let d_out = s.ensure_out(num_layers * HASH_U64)?;
            cuda(
                unsafe {
                    plonky2_gather_merkle_proof(
                        d_out,
                        ptr as *const u64,
                        leaf_index as u32,
                        lg_rows as u32,
                        cap_height as u32,
                        stream,
                    )
                },
                "device digests: gather kernel",
            )?;
            cuda(
                unsafe {
                    ffi::cudaMemcpyAsync(
                        raw.as_mut_ptr() as *mut c_void,
                        d_out as *const c_void,
                        num_layers * HASH_U64 * 8,
                        ffi::D2H,
                        stream,
                    )
                },
                "device digests: proof copy",
            )?;
            cuda(unsafe { ffi::cudaStreamSynchronize(stream) }, "device digests: proof sync")
        })?;
        let hashes: Vec<HashOut<GoldilocksField>> = raw
            .chunks_exact(HASH_U64)
            .map(|c| HashOut { elements: [GoldilocksField(c[0]), GoldilocksField(c[1]), GoldilocksField(c[2]), GoldilocksField(c[3])] })
            .collect();
        // SAFETY: H == PoseidonHash over GoldilocksField (checked by `cpu_reason`).
        Ok(unsafe { cast_vec::<HashOut<GoldilocksField>, H::Hash>(hashes) })
    };
    let fetch_proofs_batch = move |indices: &[usize]| -> Result<Vec<Vec<H::Hash>>, String> {
        if !alive3.load(Ordering::SeqCst) {
            return Err("device digests read after the proof released its kept buffers".into());
        }
        let nq = indices.len();
        if nq == 0 || num_layers == 0 {
            return Ok(vec![Vec::new(); nq]);
        }
        let idx_u32: Vec<u32> = indices.iter().map(|&i| i as u32).collect();
        let total_u64 = nq * num_layers * HASH_U64;
        let mut raw = vec![0u64; total_u64];
        with_gather_scratch(&sync_failed_batch, |s, stream| {
            let d_idx = s.ensure_idx(nq)?;
            let d_out = s.ensure_out(total_u64)?;
            cuda(
                unsafe { ffi::cudaMemcpyAsync(d_idx as *mut c_void, idx_u32.as_ptr() as *const c_void, nq * 4, ffi::H2D, stream) },
                "device digests batch: idx H2D",
            )?;
            cuda(
                unsafe {
                    plonky2_gather_merkle_proofs_batch(
                        d_out,
                        ptr as *const u64,
                        d_idx,
                        nq as u32,
                        lg_rows as u32,
                        cap_height as u32,
                        stream,
                    )
                },
                "device digests batch: gather",
            )?;
            cuda(
                unsafe { ffi::cudaMemcpyAsync(raw.as_mut_ptr() as *mut c_void, d_out as *const c_void, total_u64 * 8, ffi::D2H, stream) },
                "device digests batch: D2H",
            )?;
            cuda(unsafe { ffi::cudaStreamSynchronize(stream) }, "device digests batch: sync")
        })?;
        Ok(raw
            .chunks_exact(num_layers * HASH_U64)
            .map(|q| {
                let hashes: Vec<HashOut<GoldilocksField>> = q
                    .chunks_exact(HASH_U64)
                    .map(|c| HashOut { elements: [GoldilocksField(c[0]), GoldilocksField(c[1]), GoldilocksField(c[2]), GoldilocksField(c[3])] })
                    .collect();
                unsafe { cast_vec::<HashOut<GoldilocksField>, H::Hash>(hashes) }
            })
            .collect())
    };
    let fetch_all = move || -> Vec<H::Hash> {
        assert!(alive2.load(Ordering::SeqCst), "device digests read after the proof released its kept buffers");
        let mut raw = vec![0u64; num_digests * HASH_U64];
        let rc = unsafe {
            ffi::cudaMemcpy(raw.as_mut_ptr() as *mut c_void, ptr as *const c_void, num_digests * HASH_U64 * 8, ffi::D2H)
        };
        assert_eq!(rc, 0, "device digests: copy failed ({rc})");
        let hashes: Vec<HashOut<GoldilocksField>> = raw
            .chunks_exact(HASH_U64)
            .map(|c| HashOut { elements: [GoldilocksField(c[0]), GoldilocksField(c[1]), GoldilocksField(c[2]), GoldilocksField(c[3])] })
            .collect();
        unsafe { cast_vec::<HashOut<GoldilocksField>, H::Hash>(hashes) }
    };
    crate::hash::merkle_tree::DeviceDigests {
        fetch_proof: std::sync::Arc::new(fetch_proof),
        fetch_proofs_batch: std::sync::Arc::new(fetch_proofs_batch),
        fetch_all: std::sync::Arc::new(fetch_all),
        cache: std::sync::Arc::new(Mutex::new(std::collections::HashMap::new())),
    }
}

/// Leaves read from a kept LDE (column-major): row `r` is element `r` of every column, plus 4
/// derived blinding salt elements when `view.salt_seed` is set.
fn device_leaves<F: RichField>(view: DeviceLeafView, cols: usize, rows: usize) -> crate::hash::leaf_matrix::DeviceLeaves<F> {
    let (ptr, alive, salt_seed) = (view.ptr, view.alive, view.salt_seed);
    let sync_failed_batch = current_proof_sync_flag();
    let leaf_cols = cols + if salt_seed.is_some() { SALT_SIZE } else { 0 };
    let alive2 = alive.clone();
    let alive3 = alive.clone();
    let fetch_row = move |r: usize| -> Result<Vec<F>, String> {
        if !alive.load(Ordering::SeqCst) {
            return Err("device leaves read after the proof released its kept LDEs".into());
        }
        let mut v = vec![0u64; leaf_cols];
        // One element per column: source pitch is a column, destination pitch one element.
        cuda(
            unsafe {
                ffi::cudaMemcpy2D(v.as_mut_ptr() as *mut c_void, 8, (ptr + r * 8) as *const c_void, rows * 8, 8, cols, ffi::D2H)
            },
            "device leaves: row copy",
        )?;
        if let Some(seed) = salt_seed {
            v[cols..cols + SALT_SIZE].copy_from_slice(&derive_leaf_salt(seed, r));
        }
        Ok(v.into_iter().map(F::from_canonical_u64).collect())
    };
    let fetch_batch = move |indices: &[usize]| -> Result<Vec<Vec<F>>, String> {
        if !alive3.load(Ordering::SeqCst) {
            return Err("device leaves read after the proof released its kept LDEs".into());
        }
        let nq = indices.len();
        if nq == 0 {
            return Ok(Vec::new());
        }
        let idx_u32: Vec<u32> = indices.iter().map(|&i| i as u32).collect();
        let total_u64 = nq * cols;
        let mut raw = vec![0u64; total_u64];
        with_gather_scratch(&sync_failed_batch, |s, stream| {
            let d_idx = s.ensure_idx(nq)?;
            let d_out = s.ensure_out(total_u64)?;
            cuda(
                unsafe { ffi::cudaMemcpyAsync(d_idx as *mut c_void, idx_u32.as_ptr() as *const c_void, nq * 4, ffi::H2D, stream) },
                "device leaves batch: idx H2D",
            )?;
            cuda(
                unsafe { plonky2_gather_leaves_batch(d_out, ptr as *const u64, d_idx, nq as u32, rows as u32, cols as u32, 1, stream) },
                "device leaves batch: gather",
            )?;
            cuda(
                unsafe { ffi::cudaMemcpyAsync(raw.as_mut_ptr() as *mut c_void, d_out as *const c_void, total_u64 * 8, ffi::D2H, stream) },
                "device leaves batch: D2H",
            )?;
            cuda(unsafe { ffi::cudaStreamSynchronize(stream) }, "device leaves batch: sync")
        })?;
        Ok(indices
            .iter()
            .zip(raw.chunks_exact(cols))
            .map(|(&r, row)| {
                let mut v = Vec::with_capacity(leaf_cols);
                v.extend(row.iter().map(|&x| F::from_canonical_u64(x)));
                if let Some(seed) = salt_seed {
                    v.extend(derive_leaf_salt(seed, r).into_iter().map(F::from_canonical_u64));
                }
                v
            })
            .collect())
    };
    let fetch_all = move || -> Result<Vec<F>, String> {
        if !alive2.load(Ordering::SeqCst) {
            return Err("device leaves read after the proof released its kept LDEs".into());
        }
        let mut col_major = vec![0u64; cols * rows];
        cuda(
            unsafe { ffi::cudaMemcpy(col_major.as_mut_ptr() as *mut c_void, ptr as *const c_void, cols * rows * 8, ffi::D2H) },
            "device leaves: copy",
        )?;
        let mut out = vec![F::ZERO; leaf_cols * rows];
        out.par_chunks_mut(leaf_cols).enumerate().for_each(|(r, row)| {
            for (c, x) in row[..cols].iter_mut().enumerate() {
                *x = F::from_canonical_u64(col_major[c * rows + r]);
            }
            if let Some(seed) = salt_seed {
                for (dst, s) in row[cols..cols + SALT_SIZE].iter_mut().zip(derive_leaf_salt(seed, r)) {
                    *dst = F::from_canonical_u64(s);
                }
            }
        });
        Ok(out)
    };
    crate::hash::leaf_matrix::DeviceLeaves::new_fallible(rows, leaf_cols, Box::new(fetch_row), Box::new(fetch_all))
        .with_batch(Box::new(fetch_batch))
}

/// Row-major device-resident leaves (used by FRI first commit-phase tree in VRAM).
pub(crate) fn device_leaves_row_major<F: RichField>(
    ptr: usize,
    alive: std::sync::Arc<AtomicBool>,
    rows: usize,
    cols: usize,
) -> crate::hash::leaf_matrix::DeviceLeaves<F> {
    let sync_failed_batch = current_proof_sync_flag();
    let alive2 = alive.clone();
    let alive3 = alive.clone();
    let fetch_row = move |r: usize| -> Result<Vec<F>, String> {
        if !alive.load(Ordering::SeqCst) {
            return Err("device leaves (row-major) read after proof released kept buffers".into());
        }
        let mut v = vec![0u64; cols];
        cuda(
            unsafe {
                ffi::cudaMemcpy(v.as_mut_ptr() as *mut c_void, (ptr + r * cols * 8) as *const c_void, cols * 8, ffi::D2H)
            },
            "device leaves (row-major): row copy",
        )?;
        Ok(v.into_iter().map(F::from_canonical_u64).collect())
    };
    let fetch_batch = move |indices: &[usize]| -> Result<Vec<Vec<F>>, String> {
        if !alive3.load(Ordering::SeqCst) {
            return Err("device leaves (row-major) read after proof released kept buffers".into());
        }
        let nq = indices.len();
        if nq == 0 {
            return Ok(Vec::new());
        }
        let idx_u32: Vec<u32> = indices.iter().map(|&i| i as u32).collect();
        let total_u64 = nq * cols;
        let mut raw = vec![0u64; total_u64];
        with_gather_scratch(&sync_failed_batch, |s, stream| {
            let d_idx = s.ensure_idx(nq)?;
            let d_out = s.ensure_out(total_u64)?;
            cuda(
                unsafe { ffi::cudaMemcpyAsync(d_idx as *mut c_void, idx_u32.as_ptr() as *const c_void, nq * 4, ffi::H2D, stream) },
                "device leaves (row-major) batch: idx H2D",
            )?;
            cuda(
                unsafe { plonky2_gather_leaves_batch(d_out, ptr as *const u64, d_idx, nq as u32, rows as u32, cols as u32, 0, stream) },
                "device leaves (row-major) batch: gather",
            )?;
            cuda(
                unsafe { ffi::cudaMemcpyAsync(raw.as_mut_ptr() as *mut c_void, d_out as *const c_void, total_u64 * 8, ffi::D2H, stream) },
                "device leaves (row-major) batch: D2H",
            )?;
            cuda(unsafe { ffi::cudaStreamSynchronize(stream) }, "device leaves (row-major) batch: sync")
        })?;
        Ok(raw
            .chunks_exact(cols)
            .map(|row| row.iter().map(|&x| F::from_canonical_u64(x)).collect())
            .collect())
    };
    let fetch_all = move || -> Result<Vec<F>, String> {
        if !alive2.load(Ordering::SeqCst) {
            return Err("device leaves (row-major) read after proof released kept buffers".into());
        }
        let mut raw = vec![0u64; rows * cols];
        cuda(
            unsafe { ffi::cudaMemcpy(raw.as_mut_ptr() as *mut c_void, ptr as *const c_void, rows * cols * 8, ffi::D2H) },
            "device leaves (row-major): copy",
        )?;
        Ok(raw.into_par_iter().map(F::from_canonical_u64).collect())
    };
    crate::hash::leaf_matrix::DeviceLeaves::new_fallible(rows, cols, Box::new(fetch_row), Box::new(fetch_all))
        .with_batch(Box::new(fetch_batch))
}

/// Device leaf commitments (`PLONKY2_GPU_DEVICE_LEAVES=1`).
pub fn device_leaf_commits() -> u64 {
    DEVICE_LEAF_COMMITS.load(Ordering::Relaxed)
}

#[allow(clippy::too_many_arguments)]
fn rebuild_tree<F: RichField, H: Hasher<F>>(
    state: &OutputSet,
    lease: Option<leaf_pool::Lease>,
    cols: usize,
    leaf_cols: usize,
    lg_rows: usize,
    cap_height: usize,
    leaves_len: usize,
    digests_len: usize,
    cap_len: usize,
    device: Option<DeviceLeafView>,
    dev_digests: Option<DeviceDigestView>,
) -> MerkleTree<F, H> {
    debug_assert_eq!(TypeId::of::<F>(), TypeId::of::<GoldilocksField>());
    debug_assert_eq!(TypeId::of::<H>(), TypeId::of::<PoseidonHash>());
    if let Some(view) = device {
        let digest_flat = unsafe { core::slice::from_raw_parts(state.digests.ptr, digests_len + cap_len) };
        if let Some(dview) = dev_digests {
            let cap: Vec<HashOut<GoldilocksField>> = digest_flat
                .chunks_exact(HASH_U64)
                .map(|c| HashOut { elements: [GoldilocksField(c[0]), GoldilocksField(c[1]), GoldilocksField(c[2]), GoldilocksField(c[3])] })
                .collect();
            // SAFETY: F == GoldilocksField and H == PoseidonHash (checked by `cpu_reason`).
            return unsafe {
                MerkleTree {
                    leaves: crate::hash::leaf_matrix::LeafMatrix::from_device(device_leaves::<F>(view, cols, 1 << lg_rows)),
                    digests: Vec::new(),
                    cap: MerkleCap(cast_vec::<HashOut<GoldilocksField>, H::Hash>(cap)),
                    device_digests: Some(device_digests::<F, H>(dview, lg_rows, cap_height)),
                }
            };
        }
        let (digests, cap) = rebuild_digests(digest_flat, digests_len, lg_rows, cap_height);
        // SAFETY: F == GoldilocksField and H == PoseidonHash (checked by `cpu_reason`).
        return unsafe {
            MerkleTree {
                leaves: crate::hash::leaf_matrix::LeafMatrix::from_device(device_leaves::<F>(view, cols, 1 << lg_rows)),
                digests: cast_vec::<HashOut<GoldilocksField>, H::Hash>(digests),
                cap: MerkleCap(cast_vec::<HashOut<GoldilocksField>, H::Hash>(cap)),
                device_digests: None,
            }
        };
    }
    #[cfg(feature = "gpu-fault-injection")]
    if inject("rebuild_panic") {
        panic!("injected rebuild_panic");
    }
    if let Some(mut lease) = lease {
        // The leaves are already in the leased buffer: hand it to the tree, no copy.
        let ptr = lease.as_mut_ptr() as *const F;
        let digest_flat = unsafe { core::slice::from_raw_parts(state.digests.ptr, digests_len + cap_len) };
        let (digests, cap) = rebuild_digests(digest_flat, digests_len, lg_rows, cap_height);
        // SAFETY: F == GoldilocksField (repr(transparent) u64); `leaves_len` elements were
        // downloaded into the lease, which `ExternalLeaves` keeps alive and never writes again.
        let leaves = unsafe { crate::hash::leaf_matrix::ExternalLeaves::new(ptr, leaves_len, Box::new(lease)) };
        return unsafe {
            MerkleTree {
                leaves: crate::hash::leaf_matrix::LeafMatrix::from_external(leaves, leaf_cols),
                digests: cast_vec::<HashOut<GoldilocksField>, H::Hash>(digests),
                cap: MerkleCap(cast_vec::<HashOut<GoldilocksField>, H::Hash>(cap)),
                device_digests: None,
            }
        };
    }
    let leaves_flat = unsafe { core::slice::from_raw_parts(state.leaves.ptr, leaves_len) };
    let digest_flat = unsafe { core::slice::from_raw_parts(state.digests.ptr, digests_len + cap_len) };

    // One contiguous row-major copy out of the pinned buffer (no per-row allocation).
    let mut leaves: Vec<GoldilocksField> = Vec::with_capacity(leaves_flat.len());
    {
        let spare = &mut leaves.spare_capacity_mut()[..leaves_flat.len()];
        spare.par_chunks_mut(1 << 16).zip(leaves_flat.par_chunks(1 << 16)).for_each(|(dst, src)| {
            for (d, &x) in dst.iter_mut().zip(src) {
                d.write(GoldilocksField(x));
            }
        });
    }
    // SAFETY: every element up to `leaves_flat.len()` was written above.
    unsafe { leaves.set_len(leaves_flat.len()) };
    let (digests, cap) = rebuild_digests(digest_flat, digests_len, lg_rows, cap_height);

    // SAFETY: F == GoldilocksField and H == PoseidonHash (checked by `cpu_reason`), so
    // H::Hash == HashOut<GoldilocksField>; the casts are identities.
    unsafe {
        MerkleTree {
            leaves: crate::hash::leaf_matrix::LeafMatrix::from_flat(cast_vec::<GoldilocksField, F>(leaves), leaf_cols),
            digests: cast_vec::<HashOut<GoldilocksField>, H::Hash>(digests),
            cap: MerkleCap(cast_vec::<HashOut<GoldilocksField>, H::Hash>(cap)),
            device_digests: None,
        }
    }
}

/// zeknox's linear digests (per cap subtree, node k has children 2k+2 and 2k+3) followed by the
/// cap, converted to plonky2's recursive digest layout and cap.
fn rebuild_digests(
    digest_flat: &[u64],
    digests_len: usize,
    lg_rows: usize,
    cap_height: usize,
) -> (Vec<HashOut<GoldilocksField>>, Vec<HashOut<GoldilocksField>>) {
    let (lin_flat, cap_flat) = digest_flat.split_at(digests_len);
    let to_hash = |c: &[u64]| -> HashOut<GoldilocksField> {
        HashOut { elements: [GoldilocksField(c[0]), GoldilocksField(c[1]), GoldilocksField(c[2]), GoldilocksField(c[3])] }
    };
    let caps = 1usize << cap_height;
    let subtree_leaves = 1usize << (lg_rows - cap_height);
    let per_subtree = if subtree_leaves > 1 { 2 * subtree_leaves - 2 } else { 0 };
    // Already in plonky2's layout (reordered on the device by `plonky2_digest_layout`).
    debug_assert_eq!(lin_flat.len(), caps * per_subtree * HASH_U64);
    let num_digests = lin_flat.len() / HASH_U64;
    let digests = if num_digests >= (1 << 14) {
        let mut out: Vec<HashOut<GoldilocksField>> = Vec::with_capacity(num_digests);
        {
            let spare = &mut out.spare_capacity_mut()[..num_digests];
            spare
                .par_chunks_mut(1 << 13)
                .zip(lin_flat.par_chunks((1 << 13) * HASH_U64))
                .for_each(|(dst, src)| {
                    for (d, c) in dst.iter_mut().zip(src.chunks_exact(HASH_U64)) {
                        d.write(to_hash(c));
                    }
                });
        }
        // SAFETY: every element up to `num_digests` was written above.
        unsafe { out.set_len(num_digests) };
        out
    } else {
        lin_flat.chunks_exact(HASH_U64).map(to_hash).collect()
    };
    let cap = cap_flat.chunks_exact(HASH_U64).map(to_hash).collect();
    (digests, cap)
}

/// Position in plonky2's subtree layout of the digest at heap index `k` (see
/// `plonky2_digest_layout` in cuda/quotient.cu).
#[cfg(test)]
fn heap_to_plonky2_index(k: usize, lg_leaves: usize) -> usize {
    let d = (usize::BITS - 1 - (k + 2).leading_zeros()) as usize;
    let index = k + 2 - (1 << d);
    let layer = lg_leaves - d;
    2 * (((index >> 1) << (layer + 1)) + (1 << layer) - 1) + (index & 1)
}

/// `out` is one subtree in plonky2's layout (left subtree || left digest || right digest || right
/// subtree), `lin` the same subtree in zeknox's heap layout, `left` the heap index of the left
/// child of the subtree's root. The reference for the device reordering.
#[cfg(test)]
fn linear_to_recursive<T: Send + Copy>(out: &mut [T], lin: &[u64], left: usize, to_hash: &(impl Fn(&[u64]) -> T + Sync)) {
    let half = out.len() / 2;
    out[half - 1] = to_hash(&lin[left * HASH_U64..(left + 1) * HASH_U64]);
    out[half] = to_hash(&lin[(left + 1) * HASH_U64..(left + 2) * HASH_U64]);
    if out.len() > 2 {
        let (lo, rest) = out.split_at_mut(half - 1);
        let hi = &mut rest[2..];
        if lo.len() >= 1 << 12 {
            join(
                || linear_to_recursive(lo, lin, 2 * left + 2, to_hash),
                || linear_to_recursive(hi, lin, 2 * (left + 1) + 2, to_hash),
            );
        } else {
            linear_to_recursive(lo, lin, 2 * left + 2, to_hash);
            linear_to_recursive(hi, lin, 2 * (left + 1) + 2, to_hash);
        }
    }
}

/// Reinterprets a `Vec<A>` as `Vec<B>` for identical types `A == B`.
unsafe fn cast_vec<A: 'static, B: 'static>(v: Vec<A>) -> Vec<B> {
    assert_eq!(TypeId::of::<A>(), TypeId::of::<B>());
    let mut v = core::mem::ManuallyDrop::new(v);
    Vec::from_raw_parts(v.as_mut_ptr() as *mut B, v.len(), v.capacity())
}

#[cfg(test)]
mod layout_tests {
    use super::*;

    #[test]
    fn heap_index_mapping_matches_linear_to_recursive() {
        for lg in 1..=12 {
            let per = (1usize << (lg + 1)) - 2;
            let lin: Vec<u64> = (0..per as u64).flat_map(|k| [k, 0, 0, 0]).collect();
            let mut out = vec![u64::MAX; per];
            linear_to_recursive(&mut out, &lin, 0, &|c: &[u64]| c[0]);
            for k in 0..per {
                assert_eq!(out[heap_to_plonky2_index(k, lg)], k as u64, "lg {lg} heap index {k}");
            }
        }
    }
}

#[cfg(test)]
mod pool_tests {
    use std::sync::{mpsc, Arc, Mutex as StdMutex};
    use std::time::Duration;

    use super::*;

    fn pool(n: usize) -> &'static Pool {
        Box::leak(Box::new(Pool::new(n, DEFAULT_OUTPUT_BUFFER_BYTES)))
    }

    fn free(p: &Pool) -> usize {
        p.state.lock().unwrap().free.len()
    }

    fn extra_free(p: &ExtraLanePool) -> usize {
        p.state.lock().unwrap().free.len()
    }

    fn isolated_lane_env() -> (&'static Mutex<State>, &'static ExtraLanePool, &'static AtomicBool) {
        let main_state = Box::leak(Box::new(Mutex::new(State {
            lane: Lane::empty(),
            retired: false,
            q: quotient::QuotientBufs::new(),
        })));
        let extra = Box::leak(Box::new(ExtraLanePool::new()));
        let failed = Box::leak(Box::new(AtomicBool::new(false)));
        (main_state, extra, failed)
    }

    #[test]
    fn returned_sets_share_one_byte_budget() {
        if !gpu_available() {
            return;
        }
        let p: &'static Pool = Box::leak(Box::new(Pool::new(2, 3072 * 8)));
        let mut a = p.acquire().expect("first set");
        let mut b = p.acquire().expect("second set");
        for guard in [&mut a, &mut b] {
            let set = guard.set.as_mut().expect("claimed");
            set.leaves.ensure(2048).expect("leaves");
            set.digests.ensure(512).expect("digests");
        }
        drop(a);
        drop(b);
        let state = p.state.lock().unwrap();
        let kept: Vec<(usize, usize)> = state.free.iter().map(|s| (s.leaves.len, s.digests.len)).collect();
        assert_eq!(kept, [(2048, 512), (0, 512)]);
    }

    #[test]
    fn a_failed_host_free_keeps_the_buffer() {
        if !gpu_available() {
            return;
        }
        let mut not_pinned = vec![0u64; 4];
        let mut buffer = Pinned { ptr: not_pinned.as_mut_ptr(), len: 4, cause: PinnedCause::Growth };
        buffer.release();
        assert_eq!((buffer.ptr.is_null(), buffer.len), (false, 4));
    }

    std::thread_local! {
        static PANIC_ON_FREE_LOG: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
    }

    struct PanicOnFreeLog;

    impl log::Log for PanicOnFreeLog {
        fn enabled(&self, _: &log::Metadata<'_>) -> bool {
            true
        }

        fn log(&self, record: &log::Record<'_>) {
            if PANIC_ON_FREE_LOG.get() && record.args().to_string().contains("cudaFreeHost") {
                panic!("logger failed");
            }
        }

        fn flush(&self) {}
    }

    #[test]
    fn a_panicking_free_log_leaves_the_buffer_empty() {
        // A process has one global logger and other tests install their own, so this runs alone.
        const ALONE: &str = "PLONKY2_GPU_PANIC_LOG_CHILD";
        if std::env::var_os(ALONE).is_none() {
            let child = std::process::Command::new(std::env::current_exe().expect("test executable"))
                .env(ALONE, "1")
                .args(["--exact", "gpu::pool_tests::a_panicking_free_log_leaves_the_buffer_empty"])
                .output()
                .expect("spawn the test alone");
            let stdout = String::from_utf8_lossy(&child.stdout);
            assert!(child.status.success() && stdout.contains("1 passed"), "{stdout}");
            return;
        }
        log::set_logger(&PanicOnFreeLog).expect("no other test installs a logger");
        log::set_max_level(log::LevelFilter::Info);
        let len = PINNED_LOG_BYTES / 8;
        PINNED_BYTES.fetch_add(PINNED_LOG_BYTES as u64, Ordering::Relaxed);
        // Never dereferenced: the CUDA free has already happened at this point.
        let mut buffer = Pinned { ptr: core::ptr::NonNull::dangling().as_ptr(), len, cause: PinnedCause::Growth };
        PANIC_ON_FREE_LOG.set(true);
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| buffer.clear_freed(Instant::now())));
        PANIC_ON_FREE_LOG.set(false);
        assert!(unwound.is_err(), "the free of a large buffer is logged");
        assert_eq!((buffer.ptr.is_null(), buffer.len), (true, 0));
    }

    #[test]
    fn capacity_is_bounded_and_waiter_is_woken_on_return() {
        let p = pool(2);
        let a = p.acquire().expect("first acquire");
        let b = p.acquire().expect("second acquire");
        assert_eq!(free(p), 0);
        let (tx, rx) = mpsc::channel();
        let t = std::thread::spawn(move || {
            let _c = p.acquire().expect("third acquire");
            tx.send(()).unwrap();
        });
        // The third claimer must wait while both sets are out.
        assert!(rx.recv_timeout(Duration::from_millis(200)).is_err());
        drop(a);
        rx.recv_timeout(Duration::from_secs(5)).expect("waiter woken after a return");
        t.join().unwrap();
        drop(b);
        assert_eq!(free(p), 2);
    }

    #[test]
    fn panic_while_holding_a_set_returns_it_and_wakes_waiter() {
        let p = pool(1);
        let (tx, rx) = mpsc::channel();
        let holder = std::thread::spawn(move || {
            let _g = p.acquire().expect("holder acquire");
            tx.send(()).unwrap();
            std::thread::sleep(Duration::from_millis(100));
            panic!("simulated rebuild panic");
        });
        rx.recv().unwrap();
        let waiter = std::thread::spawn(move || {
            let _g = p.acquire().expect("waiter acquire");
        });
        assert!(holder.join().is_err(), "holder panicked");
        waiter.join().expect("waiter got the set after the panic");
        assert_eq!(free(p), 1);
    }

    #[test]
    fn returning_a_set_does_not_need_the_gpu_lock() {
        let p = pool(1);
        let gpu_lock: &'static Mutex<()> = Box::leak(Box::new(Mutex::new(())));
        let g = p.acquire().expect("acquire");
        let held = gpu_lock.lock().unwrap();
        // Return the set from another thread while the "GPU lock" is held here.
        let t = std::thread::spawn(move || drop(g));
        t.join().unwrap();
        drop(held);
        assert_eq!(free(p), 1);
    }

    #[test]
    fn pool_close_wakes_waiters_with_none_and_quarantined_set_never_reenters() {
        let p = pool(1);
        let guard_a = p.acquire().expect("thread A acquires the only set");
        assert_eq!(free(p), 0);

        let (entered_tx, entered_rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let waiter = std::thread::spawn(move || {
            entered_tx.send(()).unwrap();
            let res = p.acquire();
            done_tx.send(res.is_some()).unwrap();
        });

        entered_rx.recv().unwrap();
        // Give thread B a moment to block on the condvar inside `Pool::acquire`.
        std::thread::sleep(Duration::from_millis(50));
        assert!(done_rx.try_recv().is_err(), "waiter must remain blocked while pool is open and empty");

        // Thread A quarantines its set and closes the pool.
        p.close();
        guard_a.quarantine();

        let acquired = done_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("blocked waiter must wake immediately on close");
        assert!(!acquired, "woken waiter must receive None after pool close");
        waiter.join().unwrap();

        assert!(p.acquire().is_none(), "subsequent acquire on closed pool must return None");
        assert_eq!(free(p), 0, "quarantined set must never be returned to the pool");

        // Also verify normal close (even with idle set in free) always returns None.
        let p2 = pool(1);
        let g2 = p2.acquire().unwrap();
        p2.close();
        drop(g2);
        assert_eq!(free(p2), 1);
        assert!(p2.acquire().is_none(), "closed pool must never yield a set even if free is non-empty");
    }

    #[test]
    fn primary_lane_handoff_completes_sync_before_reacquire_or_quarantine() {
        // 1. Idle confirmed -> release happens only after sync confirmation, then B acquires.
        let (main_state, extra, failed) = isolated_lane_env();
        let events: Arc<StdMutex<Vec<&'static str>>> = Arc::new(StdMutex::new(Vec::new()));
        let held_a = acquire_lane_from(main_state, extra, failed, 2, true).expect("A acquires main");
        assert!(matches!(held_a, HeldLane::Main { .. }));

        let (entered_tx, entered_rx) = mpsc::channel();
        let (res_tx, res_rx) = mpsc::channel();
        let events_b = events.clone();
        let tb = std::thread::spawn(move || {
            entered_tx.send(()).unwrap();
            let got = acquire_lane_from(main_state, extra, failed, 2, true);
            events_b.lock().unwrap().push("b_acquired");
            let ok = got.is_some();
            if let Some(h) = got {
                h.release();
            }
            res_tx.send(ok).unwrap();
        });
        entered_rx.recv().unwrap();
        std::thread::sleep(Duration::from_millis(50));

        events.lock().unwrap().push("confirm_start");
        std::thread::sleep(Duration::from_millis(50));
        events.lock().unwrap().push("confirm_done");
        held_a.release();

        assert!(res_rx.recv_timeout(Duration::from_secs(2)).unwrap());
        tb.join().unwrap();
        assert_eq!(*events.lock().unwrap(), vec!["confirm_start", "confirm_done", "b_acquired"]);

        // 2. Idle NOT confirmed -> quarantine happens while holding main, B wakes after and gets None.
        let events2: Arc<StdMutex<Vec<&'static str>>> = Arc::new(StdMutex::new(Vec::new()));
        let held_a2 = acquire_lane_from(main_state, extra, failed, 2, true).expect("A acquires main again");
        let (entered_tx2, entered_rx2) = mpsc::channel();
        let (res_tx2, res_rx2) = mpsc::channel();
        let events_b2 = events2.clone();
        let tb2 = std::thread::spawn(move || {
            entered_tx2.send(()).unwrap();
            let got = acquire_lane_from(main_state, extra, failed, 2, true);
            events_b2.lock().unwrap().push("b_returned_after_quarantine");
            res_tx2.send(got.is_some()).unwrap();
        });
        entered_rx2.recv().unwrap();
        std::thread::sleep(Duration::from_millis(50));

        events2.lock().unwrap().push("confirm_start");
        std::thread::sleep(Duration::from_millis(50));
        events2.lock().unwrap().push("confirm_done");
        failed.store(true, Ordering::SeqCst);
        held_a2.quarantine();

        assert!(!res_rx2.recv_timeout(Duration::from_secs(2)).unwrap(), "quarantined primary lane must never be re-acquired");
        tb2.join().unwrap();
        assert_eq!(*events2.lock().unwrap(), vec!["confirm_start", "confirm_done", "b_returned_after_quarantine"]);
        assert!(acquire_lane_from(main_state, extra, failed, 2, true).is_none());
    }

    #[test]
    fn extra_lane_handoff_completes_sync_before_reacquire_and_quarantined_never_reacquired() {
        let (main_state, extra, failed) = isolated_lane_env();
        // Hold main lane so small requests must contend on the single extra lane (lanes = 2).
        let main_guard = main_state.lock().unwrap();

        // 1. Idle confirmed -> extra lane returned after sync confirmation, then B acquires it.
        let events: Arc<StdMutex<Vec<&'static str>>> = Arc::new(StdMutex::new(Vec::new()));
        let held_a = acquire_lane_from(main_state, extra, failed, 2, false).expect("A acquires extra");
        assert!(matches!(held_a, HeldLane::Extra { .. }));

        let (entered_tx, entered_rx) = mpsc::channel();
        let (res_tx, res_rx) = mpsc::channel();
        let events_b = events.clone();
        let tb = std::thread::spawn(move || {
            entered_tx.send(()).unwrap();
            let got = acquire_lane_from(main_state, extra, failed, 2, false);
            events_b.lock().unwrap().push("b_acquired");
            let is_extra = matches!(got, Some(HeldLane::Extra { .. }));
            if let Some(h) = got {
                h.release();
            }
            res_tx.send(is_extra).unwrap();
        });
        entered_rx.recv().unwrap();
        std::thread::sleep(Duration::from_millis(50));

        events.lock().unwrap().push("confirm_start");
        std::thread::sleep(Duration::from_millis(50));
        events.lock().unwrap().push("confirm_done");
        held_a.release();

        assert!(res_rx.recv_timeout(Duration::from_secs(2)).unwrap());
        tb.join().unwrap();
        assert_eq!(*events.lock().unwrap(), vec!["confirm_start", "confirm_done", "b_acquired"]);
        assert_eq!(extra_free(extra), 1);

        // 2. Idle NOT confirmed -> quarantine does NOT push back to free and does NOT notify available.
        let held_a2 = acquire_lane_from(main_state, extra, failed, 2, false).expect("A acquires extra");
        assert!(matches!(held_a2, HeldLane::Extra { .. }));
        assert_eq!(extra_free(extra), 0);

        let (entered_tx2, entered_rx2) = mpsc::channel();
        let (res_tx2, res_rx2) = mpsc::channel();
        let tb2 = std::thread::spawn(move || {
            entered_tx2.send(()).unwrap();
            let got = acquire_lane_from(main_state, extra, failed, 2, false);
            res_tx2.send(got.is_some()).unwrap();
        });
        entered_rx2.recv().unwrap();
        std::thread::sleep(Duration::from_millis(50));

        held_a2.quarantine();
        // Even after quarantining, free queue remains empty and waiter stays blocked (no spurious notify).
        assert_eq!(extra_free(extra), 0, "quarantined extra lane must never enter free queue");
        assert!(res_rx2.try_recv().is_err(), "quarantine must not notify extra lane as available");

        // Closing the extra pool wakes the waiter cleanly with None (never re-acquires extra lane).
        extra.close();
        assert!(!res_rx2.recv_timeout(Duration::from_secs(2)).unwrap());
        tb2.join().unwrap();
        drop(main_guard);
        assert_eq!(extra_free(extra), 0);
        assert!(acquire_lane_from(main_state, extra, failed, 2, false).is_none());
    }

    #[test]
    fn nested_proof_scope_preserves_outer_capture_state_and_is_not_send() {
        static_assertions::assert_not_impl_any!(ProofScope: Send, Sync);

        let before_q = QUARANTINED.load(Ordering::Relaxed);
        let free_before = RESIDENT_POOL.free.lock().unwrap().len();
        let outer_alive = std::sync::Arc::new(AtomicBool::new(true));
        let inner_alive = std::sync::Arc::new(AtomicBool::new(true));

        {
            let _outer = proof_scope();
            begin_capture(3);
            assert_eq!(next_capture_role(), Some(0));
            record_resident_buf(0xABCD_0001, 64, 1, 3, false, ROLE_WIRES);
            LEAF_VIEWS.with(|v| v.borrow_mut().push(outer_alive.clone()));
            let outer_flag = current_proof_sync_flag();
            assert!(!outer_flag.load(Ordering::SeqCst));

            {
                let _inner = proof_scope();
                // Inner starts isolated: outer resident buffers are not visible or clobbered.
                assert!(kept(ROLE_WIRES, 1, 3, false).is_none());
                begin_capture(2);
                assert_eq!(next_capture_role(), Some(0));
                record_resident_buf(0xDEAD_0002, 64, 1, 3, false, ROLE_WIRES);
                LEAF_VIEWS.with(|v| v.borrow_mut().push(inner_alive.clone()));
                mark_proof_sync_failed();
                assert!(current_proof_sync_flag().load(Ordering::SeqCst));
            }

            // Inner quarantined ONLY its own buffer and cleared ONLY its own leaf view.
            assert!(!inner_alive.load(Ordering::SeqCst));
            assert_eq!(QUARANTINED.load(Ordering::Relaxed), before_q + 1);
            assert_eq!(RESIDENT_POOL.free.lock().unwrap().len(), free_before);

            // Outer resident buffer, leaf view, capture sequence, and sync flag remain intact!
            assert!(outer_alive.load(Ordering::SeqCst));
            assert!(!outer_flag.load(Ordering::SeqCst));
            assert!(!current_proof_sync_flag().load(Ordering::SeqCst));
            assert_eq!(kept(ROLE_WIRES, 1, 3, false).map(|r| r.ptr), Some(0xABCD_0001));
            assert_eq!(next_capture_role(), Some(1), "outer COMMIT_SEQ must resume at 1");
        }

        // Outer dropped cleanly without sync failure: its buffer returns to RESIDENT_POOL.
        assert!(!outer_alive.load(Ordering::SeqCst));
        assert_eq!(QUARANTINED.load(Ordering::Relaxed), before_q + 1);
        assert_eq!(RESIDENT_POOL.free.lock().unwrap().len(), free_before + 1);
        // Clean up the synthetic sentinel pointer popped back into RESIDENT_POOL so later real
        // GPU tests cannot pick up 0xABCD_0001!
        RESIDENT_POOL.free.lock().unwrap().retain(|&(_, p)| p != 0xABCD_0001);
    }
}

#[cfg(test)]
mod blinding_and_intt_tests {
    use plonky2_field::types::{Field, PrimeField64, Sample};

    use super::*;
    use crate::hash::merkle_proofs::verify_merkle_proof_to_cap;
    use crate::iop::witness::{PartialWitness, WitnessWrite};
    use crate::plonk::circuit_builder::CircuitBuilder;
    use crate::plonk::circuit_data::CircuitConfig;
    use crate::plonk::config::PoseidonGoldilocksConfig;

    #[test]
    fn salted_commit_matches_cpu_merkle_across_col_residues() {
        if backend().is_none() {
            eprintln!("skipped: set PLONKY2_GPU=1 (or full) and PLONKY2_GPU_MIN_LDE_ROWS=64");
            return;
        }
        let lg_n = 7usize;
        let rate_bits = 3usize;
        let cap_height = 2usize;
        let n = 1usize << lg_n;
        let rows = n << rate_bits;
        for cols in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 135] {
            let polys: Vec<PolynomialCoeffs<GoldilocksField>> =
                (0..cols).map(|_| PolynomialCoeffs::new(GoldilocksField::rand_vec(n))).collect();
            let _scope = proof_scope();
            // Exercise device_leaves when enabled (capture_role = 0) AND row-major path (not kept).
            for keep in [false, true] {
                if keep {
                    begin_capture(1);
                } else {
                    begin_capture(0);
                }
                let tree = try_commit::<GoldilocksField, PoseidonHash>(&polys, rate_bits, true, cap_height)
                    .expect("salted GPU commit must succeed");
                assert_eq!(tree.leaves.len(), rows);
                for &idx in &[0usize, 1, 17, rows / 2, rows - 1] {
                    assert_eq!(tree.leaves[idx].len(), cols + SALT_SIZE);
                    let proof = tree.prove(idx);
                    verify_merkle_proof_to_cap::<GoldilocksField, PoseidonHash>(
                        tree.leaves[idx].to_vec(),
                        idx,
                        &tree.cap,
                        &proof,
                    )
                    .expect("merkle proof for salted leaf must verify");
                }
                // Check full CPU Merkle tree parity against the returned salted leaves.
                let nested: Vec<Vec<GoldilocksField>> = (0..rows).map(|r| tree.leaves[r].to_vec()).collect();
                let cpu_tree = MerkleTree::<GoldilocksField, PoseidonHash>::new(nested, cap_height);
                assert_eq!(tree.cap, cpu_tree.cap, "cap mismatch for cols={cols} keep={keep}");
                assert_eq!(tree.digests, cpu_tree.digests, "digests mismatch for cols={cols} keep={keep}");
                // Verify polynomial LDE evaluations in leaves[r][..cols] match CPU coset FFT.
                let col0_lde = polys[0].lde(rate_bits).coset_fft(GoldilocksField::coset_shift()).values;
                for &r in &[0usize, 5, rows - 1] {
                    let nat = crate::util::reverse_bits(r, lg_n + rate_bits);
                    assert_eq!(tree.leaves[r][0], col0_lde[nat], "lde value mismatch for cols={cols}");
                }
                // Distinct rows must get distinct salts.
                assert_ne!(&tree.leaves[0][cols..], &tree.leaves[1][cols..]);
            }
        }
    }

    #[test]
    fn zk_circuit_proves_on_gpu_and_verifies() -> anyhow::Result<()> {
        if backend().is_none() {
            eprintln!("skipped: set PLONKY2_GPU=full");
            return Ok(());
        }
        type C = PoseidonGoldilocksConfig;
        type F = GoldilocksField;
        const D: usize = 2;

        let config = CircuitConfig::standard_recursion_zk_config();
        assert!(config.zero_knowledge);
        let mut builder = CircuitBuilder::<F, D>::new(config);
        let mut x = builder.add_virtual_target();
        builder.register_public_input(x);
        // Push degree to 2^12 so LDE rows = 2^15 = 32768.
        for _ in 0..4200 {
            x = builder.mul_add(x, x, x);
        }
        builder.register_public_input(x);
        let data = builder.build::<C>();
        assert!(data.common.degree_bits() >= 12);

        let before = stats().gpu_commits;
        let mut pw = PartialWitness::new();
        pw.set_target(data.prover_only.public_inputs[0], F::from_canonical_u64(7))?;
        let proof = data.prove(pw)?;
        data.verify(proof)?;
        assert!(stats().gpu_commits > before, "expected ZK commitments to execute on GPU");
        Ok(())
    }

    #[test]
    fn coset_intt_three_pass_matches_cpu_for_lg_19_to_21() {
        if backend().is_none() {
            eprintln!("skipped: set PLONKY2_GPU=1");
            return;
        }
        extern "C" {
            fn plonky2_coset_intt(
                dst: *mut u64,
                src: *const u64,
                lg_n: u32,
                cols: u32,
                omega_n: u64,
                shift_inv: u64,
                stream: *mut c_void,
            ) -> i32;
        }
        for lg_n in [19usize, 20, 21] {
            let n = 1usize << lg_n;
            let cols = 2usize;
            let host_vals: Vec<Vec<GoldilocksField>> = (0..cols)
                .map(|c| {
                    (0..n)
                        .map(|i| GoldilocksField::from_canonical_u64(((i as u64).wrapping_mul(6364136223846793005).wrapping_add(c as u64 + 1)) % P))
                        .collect()
                })
                .collect();
            let flat_in: Vec<u64> = host_vals.iter().flat_map(|v| v.iter().map(|x| x.to_canonical_u64())).collect();
            let d_src = DeviceBuffer::alloc(cols * n).expect("alloc src");
            let d_dst = DeviceBuffer::alloc(cols * n).expect("alloc dst");
            cuda(unsafe { ffi::cudaMemcpy(d_src.ptr, flat_in.as_ptr() as *const c_void, cols * n * 8, ffi::H2D) }, "h2d").unwrap();
            let omega = GoldilocksField::primitive_root_of_unity(lg_n).to_canonical_u64();
            let shift_inv = GoldilocksField::coset_shift().inverse().to_canonical_u64();
            cuda(
                unsafe { plonky2_coset_intt(d_dst.ptr as *mut u64, d_src.ptr as *const u64, lg_n as u32, cols as u32, omega, shift_inv, core::ptr::null_mut()) },
                "coset_intt",
            )
            .unwrap();
            sync("coset_intt").unwrap();
            let mut flat_out = vec![0u64; cols * n];
            cuda(unsafe { ffi::cudaMemcpy(flat_out.as_mut_ptr() as *mut c_void, d_dst.ptr, cols * n * 8, ffi::D2H) }, "d2h").unwrap();

            for (c, vals) in host_vals.into_iter().enumerate() {
                let expected = PolynomialValues::new(vals).coset_ifft(GoldilocksField::coset_shift()).coeffs;
                let got = &flat_out[c * n..(c + 1) * n];
                for (i, (&e, &g)) in expected.iter().zip(got.iter()).enumerate() {
                    assert_eq!(e.to_canonical_u64(), g, "lg_n={lg_n} col={c} idx={i}");
                }
            }
        }
    }

    #[test]
    fn device_digests_gather_matches_cpu_merkle_proof() {
        if backend().is_none() {
            eprintln!("skipped: set PLONKY2_GPU=full");
            return;
        }
        let lg_rows = 10usize;
        let rows = 1usize << lg_rows;
        let cols = 12usize;
        for cap_height in [0usize, 2, 4] {
            let leaves: Vec<Vec<GoldilocksField>> = (0..rows).map(|_| GoldilocksField::rand_vec(cols)).collect();
            let cpu = MerkleTree::<GoldilocksField, PoseidonHash>::new(leaves, cap_height);
            let flat: Vec<u64> = cpu.digests.iter().flat_map(|h| h.elements.iter().map(|e| e.to_canonical_u64())).collect();
            let d_dig = DeviceBuffer::alloc(flat.len()).expect("alloc digests");
            cuda(unsafe { ffi::cudaMemcpy(d_dig.ptr, flat.as_ptr() as *const c_void, flat.len() * 8, ffi::H2D) }, "h2d").unwrap();
            let alive = std::sync::Arc::new(AtomicBool::new(true));
            let dd = device_digests::<GoldilocksField, PoseidonHash>(
                DeviceDigestView { ptr: d_dig.ptr as usize, alive, num_digests: cpu.digests.len() },
                lg_rows,
                cap_height,
            );
            for &idx in &[0usize, 1, 13, 255, rows / 2, rows - 2, rows - 1] {
                assert_eq!(
                    (dd.fetch_proof)(idx).expect("single proof gather failed"),
                    cpu.prove(idx).siblings,
                    "cap_height={cap_height} idx={idx}"
                );
            }
            let batch_indices = vec![0usize, 1, 13, 255, rows / 2, rows - 2, rows - 1];
            let batched = (dd.fetch_proofs_batch)(&batch_indices).expect("batched proof gather failed");
            assert_eq!(batched.len(), batch_indices.len());
            for (&idx, sibs) in batch_indices.iter().zip(&batched) {
                assert_eq!(sibs, &cpu.prove(idx).siblings, "batch cap_height={cap_height} idx={idx}");
            }
            assert_eq!((dd.fetch_all)(), cpu.digests);
            // Verify both custom and Speedy serialization materialize GPU-only digests.
            let dev_tree = MerkleTree::<GoldilocksField, PoseidonHash> {
                leaves: cpu.leaves.clone(),
                digests: Vec::new(),
                cap: cpu.cap.clone(),
                device_digests: Some(dd),
            };
            assert!(dev_tree.digests.is_empty());
            assert!(!cpu.digests.is_empty());
            {
                use crate::util::serialization::{Buffer, Read, Write};
                let mut bytes = Vec::new();
                bytes.write_merkle_tree(&dev_tree).expect("custom write_merkle_tree");
                let mut buf = Buffer::new(&bytes);
                let decoded = buf.read_merkle_tree::<GoldilocksField, PoseidonHash>().expect("custom read_merkle_tree");
                assert_eq!(decoded.digests, cpu.digests, "custom serialization must materialize digests");
                assert_eq!(decoded.cap, cpu.cap);
            }
            #[cfg(feature = "serialize_speedy")]
            {
                use speedy::{Readable, Writable};
                let speedy_bytes = dev_tree.write_to_vec().expect("speedy write_to_vec");
                let speedy_decoded =
                    MerkleTree::<GoldilocksField, PoseidonHash>::read_from_buffer(&speedy_bytes)
                        .expect("speedy read_from_buffer");
                assert_eq!(speedy_decoded.digests, cpu.digests, "speedy serialization must materialize digests");
                assert_eq!(speedy_decoded.cap, cpu.cap);
            }
        }
    }

    #[test]
    fn gather_witness_and_deinterleave_match_cpu() {
        if backend().is_none() {
            eprintln!("skipped: set PLONKY2_GPU=full");
            return;
        }
        // 1. Verify plonky2_gather_witness (including non-canonical values >= GL_P) matches CPU.
        let degree = 256usize;
        let num_wires = 17usize;
        let total = degree * num_wires;
        let num_unique = 73usize;
        let unique_raw: Vec<u64> = (0..num_unique)
            .map(|i| {
                let base = ((i as u64).wrapping_mul(11400714819323198485)) % P;
                if i % 5 == 0 { base.wrapping_add(P) } else { base }
            })
            .collect();
        let wire_to_compact: Vec<u32> = (0..total).map(|i| ((i * 37 + 11) % num_unique) as u32).collect();
        let d_unique = DeviceBuffer::alloc(num_unique).unwrap();
        let d_map = DeviceBuffer::alloc(total.div_ceil(2)).unwrap();
        let d_dst = DeviceBuffer::alloc(total).unwrap();
        cuda(unsafe { ffi::cudaMemcpy(d_unique.ptr, unique_raw.as_ptr() as *const c_void, num_unique * 8, ffi::H2D) }, "h2d unique").unwrap();
        cuda(unsafe { ffi::cudaMemcpy(d_map.ptr, wire_to_compact.as_ptr() as *const c_void, total * 4, ffi::H2D) }, "h2d map").unwrap();
        cuda(
            unsafe { plonky2_gather_witness(d_dst.ptr as *mut u64, d_unique.ptr as *const u64, d_map.ptr as *const u32, total, core::ptr::null_mut()) },
            "gather_witness",
        )
        .unwrap();
        sync("gather_witness").unwrap();
        let mut got = vec![0u64; total];
        cuda(unsafe { ffi::cudaMemcpy(got.as_mut_ptr() as *mut c_void, d_dst.ptr, total * 8, ffi::D2H) }, "d2h dst").unwrap();
        for (i, &g) in got.iter().enumerate() {
            let raw = unique_raw[wire_to_compact[i] as usize];
            let expected = if raw >= P { raw - P } else { raw };
            assert_eq!(g, expected, "gather_witness mismatch at {i}");
        }

        // 2. Verify plonky2_deinterleave_bitrev_coset0 matches CPU bitrev deinterleave.
        let lg_n = 10usize;
        let n = 1usize << lg_n;
        let leaf_ext: Vec<u64> = (0..2 * n).map(|i| ((i as u64).wrapping_mul(2654435761) + 7) % P).collect();
        let d_src = DeviceBuffer::alloc(2 * n).unwrap();
        let d_ab = DeviceBuffer::alloc(2 * n).unwrap();
        cuda(unsafe { ffi::cudaMemcpy(d_src.ptr, leaf_ext.as_ptr() as *const c_void, 2 * n * 8, ffi::H2D) }, "h2d leaf_ext").unwrap();
        cuda(
            unsafe { plonky2_deinterleave_bitrev_coset0(d_ab.ptr as *mut u64, d_src.ptr as *const u64, lg_n as u32, core::ptr::null_mut()) },
            "deinterleave",
        )
        .unwrap();
        sync("deinterleave").unwrap();
        let mut got_ab = vec![0u64; 2 * n];
        cuda(unsafe { ffi::cudaMemcpy(got_ab.as_mut_ptr() as *mut c_void, d_ab.ptr, 2 * n * 8, ffi::D2H) }, "d2h ab").unwrap();
        for r in 0..n {
            let nat = crate::util::reverse_bits(r, lg_n);
            assert_eq!(got_ab[nat], leaf_ext[2 * r], "deinterleave a mismatch at r={r}");
            assert_eq!(got_ab[n + nat], leaf_ext[2 * r + 1], "deinterleave b mismatch at r={r}");
        }
    }

    #[test]
    fn pack_unique_cold_staging_and_lg18_split_match_cpu() {
        if backend().is_none() {
            eprintln!("skipped: set PLONKY2_GPU=full");
            return;
        }
        // 1. Regression for cold `Pinned` staging when unique_reps.len() < cols * n:
        //    calling `staging.ensure(cols * n)` after `pack_unique_into` must NOT reallocate.
        let degree = 128usize;
        let num_wires = 16usize;
        let total = degree * num_wires;
        let rep_map: Vec<usize> = (0..total).map(|i| i % 23).collect();
        let mut pw = crate::iop::witness::PartitionWitness::<GoldilocksField>::new(num_wires, degree, &rep_map);
        for r in 0..23 {
            pw.values[r] = Some(GoldilocksField::from_canonical_u64((r as u64 + 1) * 1234567));
        }
        let unique_reps: Vec<u32> = (0..23u32).collect();
        let mut staging = Pinned::empty();
        pack_unique_into(&mut staging, &pw, &unique_reps, total).unwrap();
        let ptr_before = staging.ptr;
        let _ = staging.ensure(total).unwrap();
        assert_eq!(staging.ptr, ptr_before, "cold staging must not reallocate and wipe packed witness");
        for (i, &rep) in unique_reps.iter().enumerate() {
            assert_eq!(staging.as_slice()[i], pw.values[rep as usize].unwrap().to_canonical_u64());
        }
        staging.release();

        // 2. Verify split `lg_n == 18` INTT + coset LDE matches CPU IFFT + coset FFT.
        let lg_n = 18usize;
        let n = 1usize << lg_n;
        let rate_bits = 2usize;
        let rows = n << rate_bits;
        let vals: Vec<GoldilocksField> = (0..n)
            .map(|i| GoldilocksField::from_canonical_u64(((i as u64).wrapping_mul(6364136223846793005).wrapping_add(17)) % P))
            .collect();
        let raw_vals: Vec<u64> = vals.iter().map(|v| v.to_canonical_u64()).collect();
        let d_vals = DeviceBuffer::alloc(n).unwrap();
        let d_coeffs = DeviceBuffer::alloc(n).unwrap();
        let d_lde = DeviceBuffer::alloc(rows).unwrap();
        cuda(unsafe { ffi::cudaMemcpy(d_vals.ptr, raw_vals.as_ptr() as *const c_void, n * 8, ffi::H2D) }, "h2d lg18").unwrap();
        let omega_n = GoldilocksField::primitive_root_of_unity(lg_n).to_canonical_u64();
        cuda(
            unsafe { plonky2_intt(d_coeffs.ptr as *mut u64, d_vals.ptr as *const u64, lg_n as u32, 1, omega_n, core::ptr::null_mut()) },
            "intt lg18",
        )
        .unwrap();
        coset_lde_on(d_lde.ptr, d_coeffs.ptr, lg_n, rate_bits, 1, core::ptr::null_mut()).unwrap();
        sync("lg18 split").unwrap();
        let mut got_coeffs = vec![0u64; n];
        let mut got_lde = vec![0u64; rows];
        cuda(unsafe { ffi::cudaMemcpy(got_coeffs.as_mut_ptr() as *mut c_void, d_coeffs.ptr, n * 8, ffi::D2H) }, "d2h lg18 coeffs").unwrap();
        cuda(unsafe { ffi::cudaMemcpy(got_lde.as_mut_ptr() as *mut c_void, d_lde.ptr, rows * 8, ffi::D2H) }, "d2h lg18 lde").unwrap();

        let expected_coeffs = PolynomialValues::new(vals).ifft();
        for (i, (&e, &g)) in expected_coeffs.coeffs.iter().zip(&got_coeffs).enumerate() {
            assert_eq!(e.to_canonical_u64(), g, "lg18 INTT mismatch at {i}");
        }
        let expected_lde = expected_coeffs.lde(rate_bits).coset_fft(GoldilocksField::coset_shift()).values;
        for &r in &[0usize, 1, 13, 1024, rows / 2, rows - 1] {
            let nat = crate::util::reverse_bits(r, lg_n + rate_bits);
            assert_eq!(expected_lde[nat].to_canonical_u64(), got_lde[r], "lg18 LDE mismatch at leaf {r}");
        }
    }

    #[test]
    fn representative_map_same_length_set_rotates_gpu_cache() {
        if backend().is_none() {
            eprintln!("skipped: set PLONKY2_GPU=full");
            return;
        }
        let degree = 64usize;
        let num_wires = 8usize;
        let total = degree * num_wires;
        let digest = [0x1111u64, 0x2222, 0x3333, 0x4444];

        let mut rep_map = crate::plonk::circuit_data::RepresentativeMap::new(
            (0..total).map(|i| i % 17).collect(),
        );
        let id1 = rep_map.token_id();
        let pin1 = pin_rep_map(id1, digest, &rep_map, num_wires, degree).unwrap().expect("pin1");
        let _d_map1 = pin1.d_map as usize;
        drop(pin1);

        // Replace with a distinct mapping of the exact same length and same digest/shape.
        let map2: Vec<usize> = (0..total).map(|i| (i * 5 + 3) % 19).collect();
        rep_map.set(map2);
        let id2 = rep_map.token_id();
        assert_ne!(id1, id2, "RepresentativeMap::set must rotate token_id");
        let pin2 = pin_rep_map(id2, digest, &rep_map, num_wires, degree).unwrap().expect("pin2");
        // Verify GPU gather with pin2 matches CPU for the updated mapping.
        let mut pw = crate::iop::witness::PartitionWitness::<GoldilocksField>::new(num_wires, degree, &rep_map);
        for r in 0..19 {
            pw.values[r] = Some(GoldilocksField::from_canonical_u64((r as u64 + 10) * 99991));
        }
        let mut staging = Pinned::empty();
        pack_unique_into(&mut staging, &pw, &pin2.unique_reps, total).unwrap();
        let d_unique = DeviceBuffer::alloc(pin2.unique_reps.len()).unwrap();
        let d_out = DeviceBuffer::alloc(total).unwrap();
        cuda(
            unsafe {
                ffi::cudaMemcpy(
                    d_unique.ptr,
                    staging.as_slice().as_ptr() as *const c_void,
                    pin2.unique_reps.len() * 8,
                    ffi::H2D,
                )
            },
            "h2d unique",
        )
        .unwrap();
        cuda(
            unsafe {
                plonky2_gather_witness(
                    d_out.ptr as *mut u64,
                    d_unique.ptr as *const u64,
                    pin2.d_map,
                    total,
                    core::ptr::null_mut(),
                )
            },
            "gather witness map2",
        )
        .unwrap();
        sync("gather map2").unwrap();
        let mut got = vec![0u64; total];
        cuda(unsafe { ffi::cudaMemcpy(got.as_mut_ptr() as *mut c_void, d_out.ptr, total * 8, ffi::D2H) }, "d2h map2").unwrap();
        let cpu = pw.full_witness();
        for c in 0..num_wires {
            for r in 0..degree {
                assert_eq!(got[c * degree + r], cpu.wire_values[c][r].to_canonical_u64(), "mismatch col={c} row={r}");
            }
        }
        staging.release();
        drop(pin2);
    }

    #[test]
    fn device_queries_propagate_errors_without_panic() {
        use crate::hash::leaf_matrix::{DeviceLeaves, LeafMatrix};
        use crate::hash::merkle_tree::DeviceDigests;

        // 1. Batch fails, single succeeds -> prefetch degrades cleanly and try_prove / try_get return Ok.
        let ok_hash = HashOut::<GoldilocksField>::ZERO;
        let dd_ok = DeviceDigests {
            fetch_proof: std::sync::Arc::new(move |_| Ok(vec![ok_hash])),
            fetch_proofs_batch: std::sync::Arc::new(|_| Err("injected batch OOM".into())),
            fetch_all: std::sync::Arc::new(Vec::new),
            cache: std::sync::Arc::new(Mutex::new(std::collections::HashMap::new())),
        };
        dd_ok.prefetch(&[0, 1]);
        assert_eq!(dd_ok.try_prove(0).expect("single fallback should succeed"), vec![ok_hash]);

        let lm_ok = LeafMatrix::from_device(
            DeviceLeaves::new_fallible(
                4,
                2,
                Box::new(|r| Ok(vec![GoldilocksField::from_canonical_u64(r as u64), GoldilocksField::ONE])),
                Box::new(|| Err("unused".into())),
            )
            .with_batch(Box::new(|_| Err("injected batch OOM".into()))),
        );
        lm_ok.prefetch_rows(&[0, 2]);
        assert_eq!(
            lm_ok.try_get(2).expect("single row fallback should succeed"),
            &[GoldilocksField::from_canonical_u64(2), GoldilocksField::ONE]
        );

        // 2. Both batch and single fail -> try_prove / try_get return Err (no panic).
        let dd_err = DeviceDigests::<HashOut<GoldilocksField>> {
            fetch_proof: std::sync::Arc::new(|idx| Err(format!("injected single fail at {idx}"))),
            fetch_proofs_batch: std::sync::Arc::new(|_| Err("injected batch fail".into())),
            fetch_all: std::sync::Arc::new(Vec::new),
            cache: std::sync::Arc::new(Mutex::new(std::collections::HashMap::new())),
        };
        dd_err.prefetch(&[3]);
        let err = dd_err.try_prove(3).expect_err("single proof error must propagate");
        assert!(err.to_string().contains("leaf_index=3"));

        let lm_err = LeafMatrix::from_device(
            DeviceLeaves::<GoldilocksField>::new_fallible(
                4,
                2,
                Box::new(|r| Err(format!("injected single row fail at {r}"))),
                Box::new(|| Err("injected all fail".into())),
            )
            .with_batch(Box::new(|_| Err("injected batch fail".into()))),
        );
        lm_err.prefetch_rows(&[1]);
        let err = lm_err.try_get(1).expect_err("single row error must propagate");
        assert!(err.to_string().contains("row 1"));
    }

    #[test]
    fn proof_sync_failure_quarantines_resident_buffers_and_default_stream_guard() {
        // Default stream `Some(null_mut())` is tracked distinctly from unused `None` slots.
        let mut g = StreamGuard::new(core::ptr::null_mut());
        assert_eq!(g.streams[0], Some(core::ptr::null_mut()));
        assert_eq!(g.streams[1], None);
        g.disarm();
        drop(g);

        // Cross-thread sync failure (e.g. Rayon query worker) must propagate to the owning
        // proof thread and quarantine all resident leases on `ProofScope` drop.
        let before_q = QUARANTINED.load(Ordering::Relaxed);
        let free_before = RESIDENT_POOL.free.lock().unwrap().len();
        {
            let _scope = proof_scope();
            // Synthetic sentinel pointer: must NEVER be returned to RESIDENT_POOL when sync failed.
            record_resident_buf(0xDEAD_BEEF, 64, 1, 3, false, ROLE_WIRES);
            let shared_flag = current_proof_sync_flag();
            std::thread::spawn(move || {
                let mut scratch = GatherScratch::empty();
                scratch.quarantine(Some(&shared_flag));
            })
            .join()
            .expect("worker thread panicked");
        }
        let after_q = QUARANTINED.load(Ordering::Relaxed);
        let free_after = RESIDENT_POOL.free.lock().unwrap().len();
        assert_eq!(after_q, before_q + 2, "both scratch quarantine and resident buffer quarantine must be recorded");
        assert_eq!(free_after, free_before, "quarantined buffer must not enter RESIDENT_POOL");

        // Verify `proof_scope -> begin_capture(2) -> record_resident_buf -> mark_proof_sync_failed
        // -> release_resident` without any device view or `current_proof_sync_flag` call.
        let before_q2 = QUARANTINED.load(Ordering::Relaxed);
        let free_before2 = RESIDENT_POOL.free.lock().unwrap().len();
        {
            let _scope = proof_scope();
            begin_capture(2);
            record_resident_buf(0xCAFE_BABE, 64, 1, 3, false, ROLE_WIRES);
            mark_proof_sync_failed();
            release_resident();
        }
        let after_q2 = QUARANTINED.load(Ordering::Relaxed);
        let free_after2 = RESIDENT_POOL.free.lock().unwrap().len();
        assert_eq!(after_q2, before_q2 + 1, "begin_capture path without device views must still quarantine");
        assert_eq!(free_after2, free_before2, "quarantined buffer after begin_capture must not enter RESIDENT_POOL");
    }

    #[test]
    fn gpu_error_classifies_oom_by_ffi_code_not_message_text() {
        let cuda_oom_without_keyword =
            GpuError::from_cuda_code(CUDA_ERROR_MEMORY_ALLOCATION, "device alloc failed".to_string());
        assert!(cuda_oom_without_keyword.is_oom());

        let zeknox_neg_oom_without_keyword =
            GpuError::from_zeknox_code(-CUDA_ERROR_MEMORY_ALLOCATION, "zeknox alloc failed".to_string());
        assert!(zeknox_neg_oom_without_keyword.is_oom());

        let zeknox_pos_oom_without_keyword =
            GpuError::from_zeknox_code(CUDA_ERROR_MEMORY_ALLOCATION, "zeknox alloc failed".to_string());
        assert!(zeknox_pos_oom_without_keyword.is_oom());

        let cuda_non_oom_with_keyword =
            GpuError::from_cuda_code(1, "out of memory mentioned in non-OOM text".to_string());
        assert!(!cuda_non_oom_with_keyword.is_oom());

        let zeknox_non_oom_with_keyword =
            GpuError::from_zeknox_code(-700, "out of memory mentioned in illegal address text".to_string());
        assert!(!zeknox_non_oom_with_keyword.is_oom());
    }
}
