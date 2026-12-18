//! Permutation partial products and Z on the GPU (lab, `PLONKY2_GPU_PP=1`).
//!
//! `plonky2_partial_products` (cuda/quotient.cu) evaluates `wires_permutation_partial_products_and_zs`
//! for both challenges: per row, the chunk quotients (one inversion per row with Montgomery's
//! trick) and their product; Z as the exclusive prefix product of the row products (a scan); then
//! the partial products. Field arithmetic is exact, so the values equal the CPU's. The routed wire
//! values are read from the wires commitment's kept values when it interpolated them on the device,
//! else uploaded; each circuit's sigmas are uploaded once and kept.

use std::collections::HashMap;

use plonky2_field::extension::Extendable;
use plonky2_field::polynomial::PolynomialValues;
use plonky2_field::types::{Field, PrimeField64};

use super::*;
use crate::iop::witness::MatrixWitness;
use crate::plonk::circuit_data::{CommonCircuitData, ProverOnlyCircuitData};
use crate::plonk::config::GenericConfig;

#[repr(C)]
struct PpArgs {
    wires: *const u64,
    sigmas: *const u64,
    k_is: *const u64,
    q: *mut u64,
    row: *mut u64,
    block: *mut u64,
    out: *mut u64,
    beta: [u64; 2],
    gamma: [u64; 2],
    omega: u64,
    lg_n: u32,
    num_routed: u32,
    degree: u32,
    num_chunks: u32,
    num_prods: u32,
}

extern "C" {
    fn plonky2_partial_products(args: *const PpArgs, stream: *mut c_void) -> i32;
}

/// Rows per block of the device scan (`PP_SCAN`).
const PP_SCAN: usize = 1024;
const PP_MAX_CHUNKS: usize = 32;

static PP_FAILED: AtomicBool = AtomicBool::new(false);
static PP_GPU: AtomicU64 = AtomicU64::new(0);
static PP_NO_ROOM: AtomicU64 = AtomicU64::new(0);
static PP_KEPT_VALUES: AtomicU64 = AtomicU64::new(0);

/// Partial products that read the wires commitment's kept values instead of uploading them.
#[cfg(test)]
pub(crate) fn kept_values_count() -> u64 {
    PP_KEPT_VALUES.load(Ordering::Relaxed)
}

pub(crate) fn pp_count() -> u64 {
    PP_GPU.load(Ordering::Relaxed)
}

/// Proofs that stayed on the CPU because the sigmas did not fit.
#[cfg(test)]
pub(crate) fn no_room_count() -> u64 {
    PP_NO_ROOM.load(Ordering::Relaxed)
}

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| super::stage_enabled("PLONKY2_GPU_PP"))
}

fn sigma_budget() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("PLONKY2_GPU_SIGMA_CACHE_BYTES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(if super::high_vram_pipeline() { 2 << 30 } else { 512 << 20 })
    })
}

/// Cache key binding device sigmas to full circuit digest, layout, and sigma dimensions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SigmaKey {
    circuit: CircuitCacheKey,
    n: usize,
    num_routed: usize,
}

/// Each circuit's sigmas ([n][num_routed], canonical) on the device, never evicted; at most
/// `PLONKY2_GPU_SIGMA_CACHE_BYTES` (default 512 MiB), beyond which circuits stay on the CPU.
struct SigmaCache {
    entries: HashMap<SigmaKey, usize>,
    bytes: usize,
}

static SIGMAS: Mutex<Option<SigmaCache>> = Mutex::new(None);

fn sigmas_on_device<F: RichField>(key: SigmaKey, sigmas: &[Vec<F>], num_routed: usize) -> GpuResult<Option<*const u64>> {
    let mut guard = SIGMAS.lock().unwrap_or_else(|e| e.into_inner());
    let cache = guard.get_or_insert_with(|| SigmaCache { entries: HashMap::new(), bytes: 0 });
    if let Some(&p) = cache.entries.get(&key) {
        return Ok(Some(p as *const u64));
    }
    let bytes = sigmas.len() * num_routed * 8;
    if cache.bytes + bytes > sigma_budget() || !device_room(bytes) {
        PP_NO_ROOM.fetch_add(1, Ordering::Relaxed);
        return Ok(None);
    }
    let mut host = vec![0u64; sigmas.len() * num_routed];
    host.par_chunks_mut(num_routed).zip(sigmas.par_iter()).for_each(|(dst, row)| {
        for (d, s) in dst.iter_mut().zip(&row[..num_routed]) {
            *d = s.to_canonical_u64();
        }
    });
    let mut p = core::ptr::null_mut();
    cuda(unsafe { ffi::cudaMalloc(&mut p, bytes) }, "cudaMalloc (sigmas)")?;
    // From pageable memory the copy may still be in flight when cudaMemcpy returns, and the
    // partial products read the sigmas on a non-blocking stream: wait for it.
    let copied = cuda(unsafe { ffi::cudaMemcpy(p, host.as_ptr() as *const c_void, bytes, ffi::H2D) }, "sigmas H2D")
        .and_then(|()| cuda(unsafe { ffi::cudaDeviceSynchronize() }, "sigmas sync"));
    if let Err(e) = copied {
        unsafe { ffi::cudaFree(p) };
        return Err(e);
    }
    cache.entries.insert(key, p as usize);
    cache.bytes += bytes;
    Ok(Some(p as *const u64))
}

/// The partial products and Z of every challenge, as `all_wires_permutation_partial_products`
/// returns them (per challenge: the partial products, then Z), or `None` to use the CPU.
pub(crate) fn partial_products<F: RichField + Extendable<D>, C: GenericConfig<D, F = F>, const D: usize>(
    witness: &MatrixWitness<F>,
    betas: &[F],
    gammas: &[F],
    prover_data: &ProverOnlyCircuitData<F, C, D>,
    common: &CommonCircuitData<F, D>,
) -> Option<Vec<Vec<PolynomialValues<F>>>> {
    if !enabled() || PP_FAILED.load(Ordering::Relaxed) || FAILED.load(Ordering::Relaxed) {
        return None;
    }
    if TypeId::of::<F>() != TypeId::of::<GoldilocksField>() || common.config.num_challenges != 2 {
        return None;
    }
    backend()?;
    let n = prover_data.subgroup.len();
    let num_routed = common.config.num_routed_wires;
    let degree = common.quotient_degree_factor;
    let num_chunks = num_routed.div_ceil(degree.max(1));
    let num_prods = common.num_partial_products;
    if !n.is_power_of_two()
        || n < 2
        || n > PP_SCAN * PP_SCAN
        || degree == 0
        || num_chunks > PP_MAX_CHUNKS
        || num_prods + 1 != num_chunks
        || witness.wire_values.len() < num_routed
        || witness.wire_values[..num_routed].iter().any(|w| w.len() != n)
        || prover_data.sigmas.len() != n
        || prover_data.sigmas.iter().any(|s| s.len() < num_routed)
        || common.k_is.len() < num_routed
    {
        return None;
    }
    let lg_n = n.trailing_zeros() as usize;
    let key = SigmaKey {
        circuit: super::circuit_cache_key(common, prover_data),
        n,
        num_routed,
    };
    let result = range("gpu:partial_products", || -> GpuResult<Option<Vec<u64>>> {
        let Some(sigmas) = sigmas_on_device(key, &prover_data.sigmas, num_routed)? else {
            return Ok(None);
        };
        let wires_dev = kept(ROLE_WIRE_VALUES, common.config.num_wires, lg_n, false).map(|r| r.ptr as *const u64);
        if wires_dev.is_some() {
            PP_KEPT_VALUES.fetch_add(1, Ordering::Relaxed);
        }
        let mut ctx = PpCtx::take()?;
        let r = ctx.run(witness, wires_dev, betas, gammas, &common.k_is[..num_routed], sigmas, n, lg_n, num_routed, degree, num_chunks, num_prods);
        if r.is_ok() {
            ctx.give();
        }
        r.map(Some)
    });
    let out = match result {
        Ok(Some(v)) => v,
        Ok(None) => return None,
        Err(e) if e.contains("out of memory") => {
            unsafe { ffi::cudaGetLastError() };
            log::warn!("plonky2 GPU partial products: out of device memory, this proof on the CPU");
            return None;
        }
        Err(e) => {
            PP_FAILED.store(true, Ordering::Relaxed);
            log::error!("plonky2 GPU partial products failed, using the CPU from now on: {e}");
            return None;
        }
    };
    // Device columns: Z of each challenge, then each challenge's partial products.
    let cols: Vec<PolynomialValues<F>> = out
        .par_chunks_exact(n)
        .map(|c| PolynomialValues::new(c.iter().map(|&x| F::from_canonical_u64(x)).collect()))
        .collect();
    let mut cols = cols.into_iter().map(Some).collect::<Vec<_>>();
    let res = (0..2)
        .map(|c| {
            let mut v: Vec<PolynomialValues<F>> =
                (0..num_prods).map(|k| cols[2 + c * num_prods + k].take().unwrap()).collect();
            v.push(cols[c].take().unwrap());
            v
        })
        .collect();
    PP_GPU.fetch_add(1, Ordering::Relaxed);
    Some(res)
}

/// Computes partial products and Z directly into a `RESIDENT_POOL` buffer (`ROLE_ZS_VALUES`)
/// using the already-resident `ROLE_WIRE_VALUES`, avoiding a 42 MB D2H + host alloc + H2D roundtrip.
/// Returns `Some(out_cols)` on success, `None` to fall back to the host path.
pub(crate) fn partial_products_to_device<F: RichField + Extendable<D>, C: GenericConfig<D, F = F>, const D: usize>(
    betas: &[F],
    gammas: &[F],
    prover_data: &ProverOnlyCircuitData<F, C, D>,
    common: &CommonCircuitData<F, D>,
) -> Option<usize> {
    if !enabled() || !intt_enabled() || cfg!(test) || PP_FAILED.load(Ordering::Relaxed) || FAILED.load(Ordering::Relaxed) {
        return None;
    }
    if TypeId::of::<F>() != TypeId::of::<GoldilocksField>() || common.config.num_challenges != 2 {
        return None;
    }
    backend()?;
    let n = prover_data.subgroup.len();
    let num_routed = common.config.num_routed_wires;
    let degree = common.quotient_degree_factor;
    let num_chunks = num_routed.div_ceil(degree.max(1));
    let num_prods = common.num_partial_products;
    if !n.is_power_of_two()
        || n < 2
        || n > PP_SCAN * PP_SCAN
        || degree == 0
        || num_chunks > PP_MAX_CHUNKS
        || num_prods + 1 != num_chunks
        || prover_data.sigmas.len() != n
        || prover_data.sigmas.iter().any(|s| s.len() < num_routed)
        || common.k_is.len() < num_routed
    {
        return None;
    }
    let lg_n = n.trailing_zeros() as usize;
    let wires_dev = kept(ROLE_WIRE_VALUES, common.config.num_wires, lg_n, false)?.ptr as *const u64;
    let out_cols = 2 + 2 * num_prods;
    let out_bytes = out_cols * n * 8;
    let key = SigmaKey {
        circuit: super::circuit_cache_key(common, prover_data),
        n,
        num_routed,
    };
    let result = range("gpu:partial_products_dev", || -> GpuResult<Option<(usize, usize)>> {
        let Some(sigmas) = sigmas_on_device(key, &prover_data.sigmas, num_routed)? else {
            return Ok(None);
        };
        let Some(out_ptr) = RESIDENT_POOL.take(out_bytes) else {
            return Ok(None);
        };
        PP_KEPT_VALUES.fetch_add(1, Ordering::Relaxed);
        let mut ctx = match PpCtx::take() {
            Ok(c) => c,
            Err(e) => {
                RESIDENT_POOL.give(out_ptr as usize, out_bytes);
                return Err(e);
            }
        };
        let r = ctx.run_to_device(
            wires_dev,
            (out_ptr as usize, out_bytes),
            betas,
            gammas,
            &common.k_is[..num_routed],
            sigmas,
            n,
            lg_n,
            num_routed,
            degree,
            num_chunks,
            num_prods,
        );
        if r.is_ok() {
            ctx.give();
        }
        r.map(Some)
    });
    match result {
        Ok(Some((p, b))) => {
            record_resident_buf(p, b, out_cols, lg_n, false, ROLE_ZS_VALUES);
            PP_GPU.fetch_add(1, Ordering::Relaxed);
            Some(out_cols)
        }
        Ok(None) => None,
        Err(e) if e.contains("out of memory") => {
            unsafe { ffi::cudaGetLastError() };
            log::warn!("plonky2 GPU partial products (device): out of device memory, falling back");
            None
        }
        Err(e) => {
            PP_FAILED.store(true, Ordering::Relaxed);
            log::error!("plonky2 GPU partial products failed, using the CPU from now on: {e}");
            None
        }
    }
}

/// A non-blocking stream with pinned staging and device scratch, reused across proofs.
struct PpCtx {
    stream: usize,
    staging: Pinned,
    out: Pinned,
    d: DevBuf,
}

impl Drop for PpCtx {
    fn drop(&mut self) {
        if self.stream == 0 {
            return;
        }
        let s = self.stream as *mut c_void;
        if unsafe { ffi::cudaStreamSynchronize(s) } == 0 {
            self.staging.release();
            self.out.release();
            self.d.release();
            unsafe { ffi::cudaStreamDestroy(s) };
        } else {
            mark_proof_sync_failed();
            QUARANTINED.fetch_add(1, Ordering::Relaxed);
            log::error!("plonky2 GPU partial products: could not confirm stream idle on drop; quarantining context buffers");
        }
    }
}

// The raw pointers are only used by the thread that took the context from the pool.
unsafe impl Send for PpCtx {}

static PP_CTXS: Mutex<Vec<PpCtx>> = Mutex::new(Vec::new());

impl PpCtx {
    fn take() -> GpuResult<Self> {
        if let Some(c) = PP_CTXS.lock().unwrap_or_else(|e| e.into_inner()).pop() {
            return Ok(c);
        }
        let mut stream = core::ptr::null_mut();
        cuda(unsafe { ffi::cudaStreamCreateWithFlags(&mut stream, 1) }, "partial products stream")?;
        Ok(Self { stream: stream as usize, staging: Pinned::empty(), out: Pinned::empty(), d: DevBuf::empty() })
    }

    /// Returns the context for reuse (only after success: after an error its stream may still be
    /// busy, so it is dropped).
    fn give(self) {
        PP_CTXS.lock().unwrap_or_else(|e| e.into_inner()).push(self);
    }

    #[allow(clippy::too_many_arguments)]
    fn run<F: RichField>(
        &mut self,
        witness: &MatrixWitness<F>,
        wires_dev: Option<*const u64>,
        betas: &[F],
        gammas: &[F],
        k_is: &[F],
        sigmas: *const u64,
        n: usize,
        lg_n: usize,
        num_routed: usize,
        degree: usize,
        num_chunks: usize,
        num_prods: usize,
    ) -> GpuResult<Vec<u64>> {
        let stream = self.stream as *mut c_void;
        let blocks = n.div_ceil(PP_SCAN);
        let out_cols = 2 + 2 * num_prods;
        // Staging: the routed wire values (unless already on the device) then k_is; device: the
        // same, then the scratch and output.
        let wire_len = if wires_dev.is_some() { 0 } else { num_routed * n };
        let host = self.staging.ensure(wire_len + num_routed)?;
        if wires_dev.is_none() {
            // The kernel canonicalises on load. SAFETY: F == GoldilocksField (checked by the
            // caller), repr(transparent) over u64.
            host[..wire_len].par_chunks_mut(n).zip(witness.wire_values[..num_routed].par_iter()).for_each(|(dst, w)| {
                dst.copy_from_slice(unsafe { core::slice::from_raw_parts(w.as_ptr() as *const u64, w.len()) });
            });
        }
        for (d, k) in host[wire_len..].iter_mut().zip(k_is) {
            *d = k.to_canonical_u64();
        }
        let up = wire_len + num_routed;
        let total = up + 2 * num_chunks * n + 2 * n + 2 * blocks + out_cols * n;
        let base = self.d.ensure(total)? as *mut u64;
        super::ktime::start(stream);
        cuda(unsafe { ffi::cudaMemcpyAsync(base as *mut c_void, host.as_ptr() as *const c_void, up * 8, ffi::H2D, stream) }, "partial products H2D")?;
        super::ktime::lap(stream, "pp.h2d");
        let at = |off: usize| unsafe { base.add(off) };
        let args = PpArgs {
            wires: wires_dev.unwrap_or(at(0)),
            sigmas,
            k_is: at(wire_len),
            q: at(up),
            row: at(up + 2 * num_chunks * n),
            block: at(up + 2 * num_chunks * n + 2 * n),
            out: at(up + 2 * num_chunks * n + 2 * n + 2 * blocks),
            beta: [betas[0].to_canonical_u64(), betas[1].to_canonical_u64()],
            gamma: [gammas[0].to_canonical_u64(), gammas[1].to_canonical_u64()],
            omega: GoldilocksField::primitive_root_of_unity(lg_n).to_canonical_u64(),
            lg_n: lg_n as u32,
            num_routed: num_routed as u32,
            degree: degree as u32,
            num_chunks: num_chunks as u32,
            num_prods: num_prods as u32,
        };
        cuda(unsafe { plonky2_partial_products(&args, stream) }, "partial products launch")?;
        super::ktime::lap(stream, "pp.kernel");
        let out = self.out.ensure(out_cols * n)?;
        cuda(unsafe { ffi::cudaMemcpyAsync(out.as_mut_ptr() as *mut c_void, args.out as *const c_void, out_cols * n * 8, ffi::D2H, stream) }, "partial products D2H")?;
        super::ktime::lap(stream, "pp.d2h");
        cuda(unsafe { ffi::cudaStreamSynchronize(stream) }, "partial products sync")?;
        super::ktime::collect();
        Ok(out[..out_cols * n].to_vec())
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn run_to_device<F: RichField>(
        &mut self,
        wires_dev: *const u64,
        out_buf: (usize, usize),
        betas: &[F],
        gammas: &[F],
        k_is: &[F],
        sigmas: *const u64,
        n: usize,
        lg_n: usize,
        num_routed: usize,
        degree: usize,
        num_chunks: usize,
        num_prods: usize,
    ) -> GpuResult<(usize, usize)> {
        let stream = self.stream as *mut c_void;
        let mut stream_guard = StreamGuard::new(stream);
        let out_slot = stream_guard.track(Some(out_buf));
        let out_dev = out_buf.0 as *mut u64;
        let blocks = n.div_ceil(PP_SCAN);
        let host = self.staging.ensure(num_routed)?;
        for (d, k) in host.iter_mut().zip(k_is) {
            *d = k.to_canonical_u64();
        }
        let total = num_routed + 2 * num_chunks * n + 2 * n + 2 * blocks;
        let base = self.d.ensure(total)? as *mut u64;
        super::ktime::start(stream);
        cuda(
            unsafe { ffi::cudaMemcpyAsync(base as *mut c_void, host.as_ptr() as *const c_void, num_routed * 8, ffi::H2D, stream) },
            "partial products k_is H2D",
        )?;
        let at = |off: usize| unsafe { base.add(off) };
        let args = PpArgs {
            wires: wires_dev,
            sigmas,
            k_is: at(0),
            q: at(num_routed),
            row: at(num_routed + 2 * num_chunks * n),
            block: at(num_routed + 2 * num_chunks * n + 2 * n),
            out: out_dev,
            beta: [betas[0].to_canonical_u64(), betas[1].to_canonical_u64()],
            gamma: [gammas[0].to_canonical_u64(), gammas[1].to_canonical_u64()],
            omega: GoldilocksField::primitive_root_of_unity(lg_n).to_canonical_u64(),
            lg_n: lg_n as u32,
            num_routed: num_routed as u32,
            degree: degree as u32,
            num_chunks: num_chunks as u32,
            num_prods: num_prods as u32,
        };
        cuda(unsafe { plonky2_partial_products(&args, stream) }, "partial products launch")?;
        super::ktime::lap(stream, "pp.kernel");
        cuda(unsafe { ffi::cudaStreamSynchronize(stream) }, "partial products sync")?;
        stream_guard.disarm();
        super::ktime::collect();
        Ok(stream_guard.take(out_slot).expect("tracked output"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plonk::circuit_builder::CircuitBuilder;
    use crate::plonk::circuit_data::CircuitConfig;
    use crate::plonk::config::PoseidonGoldilocksConfig;

    #[test]
    fn sigma_cache_key_binds_full_digest_and_layout() {
        let mut b = CircuitBuilder::<GoldilocksField, 2>::new(CircuitConfig::standard_recursion_config());
        let x = b.add_virtual_target();
        let y = b.add_virtual_target();
        let z = b.add(x, y);
        b.register_public_input(z);
        let d = b.build::<PoseidonGoldilocksConfig>();

        let c = super::super::circuit_cache_key(&d.common, &d.prover_only);
        let base = SigmaKey {
            circuit: c,
            n: d.prover_only.sigmas.len(),
            num_routed: d.common.config.num_routed_wires,
        };
        let mut diff_word2 = base;
        diff_word2.circuit.circuit_digest[2] ^= 0x55;
        assert_ne!(base, diff_word2);

        let mut diff_degree = base;
        diff_degree.n *= 2;
        assert_ne!(base, diff_degree);

        let mut diff_routed = base;
        diff_routed.num_routed += 1;
        assert_ne!(base, diff_routed);
    }
}
