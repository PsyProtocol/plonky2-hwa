#![cfg(feature = "cuda")]

use std::io::Write as _;
use std::process::{Command, Stdio};
use std::sync::{Arc, OnceLock};
use std::thread;

use plonky2::field::goldilocks_field::GoldilocksField;
use plonky2::field::types::Field;
use plonky2::fri::oracle::PolynomialBatch;
use plonky2::hash::poseidon::PoseidonHash;
use plonky2::iop::witness::{PartialWitness, WitnessWrite};
use plonky2::plonk::circuit_builder::CircuitBuilder;
use plonky2::plonk::circuit_data::{CircuitConfig, CircuitData};
use plonky2::plonk::config::PoseidonGoldilocksConfig;
use plonky2::util::serialization::{Buffer, Read, Write};

type F = GoldilocksField;
type C = PoseidonGoldilocksConfig;
const D: usize = 2;

fn build_poseidon_circuit(zero_knowledge: bool, rounds: usize) -> (CircuitData<F, C, D>, Vec<plonky2::iop::target::Target>) {
    let mut cfg = CircuitConfig::standard_recursion_config();
    cfg.zero_knowledge = zero_knowledge;
    let mut builder = CircuitBuilder::<F, D>::new(cfg);
    let inputs: Vec<_> = (0..4).map(|_| builder.add_virtual_target()).collect();
    let mut state = inputs.clone();
    for _ in 0..rounds {
        let h = builder.hash_n_to_hash_no_pad::<PoseidonHash>(state);
        state = h.elements.to_vec();
    }
    for _ in 0..4_000 {
        builder.add_gate(plonky2::gates::noop::NoopGate, vec![]);
    }
    builder.register_public_inputs(&state);
    (builder.build::<C>(), inputs)
}

fn require_gpu_env() -> bool {
    std::env::var("PSY_REQUIRE_GPU").ok().as_deref() == Some("1")
}

fn full_mode_active() -> bool {
    std::env::var("PLONKY2_GPU").ok().as_deref() == Some("full")
        || (std::env::var("PLONKY2_GPU").ok().as_deref() == Some("1")
            && std::env::var("PLONKY2_GPU_FULL").ok().as_deref() == Some("1"))
}

#[test]
fn probe_visible_gpu_child() {
    if std::env::var("PLONKY2_GPU_PIPELINE_CHILD").ok().as_deref() != Some("probe_visible_gpu_child") {
        return;
    }
    // Trigger backend probe/init by committing a minimal batch.
    let n = 4usize;
    let values = vec![plonky2::field::polynomial::PolynomialValues::new(vec![F::ONE; n]); 5];
    let _ = PolynomialBatch::<F, C, D>::from_values(
        values,
        3,
        false,
        1,
        &mut plonky2::util::timing::TimingTree::default(),
        None,
    );
    let st = plonky2::gpu::stats();
    if st.pool_size > 0 {
        println!("GPU_DETECTED=1");
    } else {
        println!("GPU_DETECTED=0");
    }
}

fn detect_visible_gpu_in_child() -> bool {
    static DETECTED: OnceLock<bool> = OnceLock::new();
    *DETECTED.get_or_init(|| {
        let exe = std::env::current_exe().expect("current test executable");
        let out = Command::new(&exe)
            .env("PLONKY2_GPU_PIPELINE_CHILD", "probe_visible_gpu_child")
            .env("PLONKY2_GPU", "full")
            .arg("--exact")
            .arg("probe_visible_gpu_child")
            .arg("--nocapture")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output();
        match out {
            Ok(o) => o.status.success() && String::from_utf8_lossy(&o.stdout).contains("GPU_DETECTED=1"),
            Err(_) => false,
        }
    })
}

/// Resolves the `PLONKY2_GPU` mode for isolated child tests.
/// When `PSY_REQUIRE_GPU=1` or a GPU is detected, never skips silently.
fn resolve_gpu_mode_for_parent() -> Option<String> {
    let require = require_gpu_env();
    let configured = std::env::var("PLONKY2_GPU").unwrap_or_default();
    let visible = std::env::var("CUDA_VISIBLE_DEVICES").ok();

    if require {
        assert_ne!(
            visible.as_deref(),
            Some(""),
            "PSY_REQUIRE_GPU=1 cannot pass with empty CUDA_VISIBLE_DEVICES"
        );
        if configured.is_empty() {
            return Some("full".to_string());
        }
        assert!(
            configured == "1" || configured == "full",
            "PSY_REQUIRE_GPU=1 requires PLONKY2_GPU=1 or full, got {configured:?}"
        );
        return Some(configured);
    }

    if visible.as_deref() == Some("") {
        return None;
    }
    if configured == "1" || configured == "full" {
        return Some(configured);
    }
    if !configured.is_empty() {
        return None;
    }
    if detect_visible_gpu_in_child() {
        Some("full".to_string())
    } else {
        None
    }
}

fn run_isolated_gpu_child(child_fn: &str, mode: &str) {
    let exe = std::env::current_exe().expect("current test executable");
    let mut cmd = Command::new(&exe);
    cmd.env("PLONKY2_GPU_PIPELINE_CHILD", child_fn)
        .env("PLONKY2_GPU", mode)
        .env("PSY_REQUIRE_GPU", "1");
    if mode == "1"
        && std::env::var("PLONKY2_GPU_FULL").ok().as_deref() != Some("1")
        && std::env::var("PLONKY2_GPU_MIN_LDE_ROWS").unwrap_or_default().is_empty()
    {
        cmd.env("PLONKY2_GPU_MIN_LDE_ROWS", "32768");
    }
    let out = cmd
        .arg("--exact")
        .arg(child_fn)
        .arg("--nocapture")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .unwrap_or_else(|e| panic!("failed to spawn isolated GPU test child {child_fn}: {e}"));
    let _ = std::io::stdout().write_all(&out.stdout);
    let _ = std::io::stderr().write_all(&out.stderr);
    assert!(
        out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
        "isolated GPU test {child_fn} failed (status={:?})",
        out.status
    );
}

#[test]
fn full_gpu_pipeline_proves_zk_and_non_zk_and_concurrently() {
    let Some(mode) = resolve_gpu_mode_for_parent() else {
        eprintln!("skipping GPU integration test: no GPU visible and PSY_REQUIRE_GPU!=1");
        return;
    };
    run_isolated_gpu_child("full_gpu_pipeline_child", &mode);
}

#[test]
fn full_gpu_pipeline_child() {
    if std::env::var("PLONKY2_GPU_PIPELINE_CHILD").ok().as_deref() != Some("full_gpu_pipeline_child") {
        return;
    }

    let before = plonky2::gpu::stats();
    assert_eq!(before.gpu_commits, 0, "child process must start with clean GPU stats");
    let (data_plain, inputs_plain) = build_poseidon_circuit(false, 80);
    let (data_zk, inputs_zk) = build_poseidon_circuit(true, 80);
    let data_plain = Arc::new(data_plain);
    let data_zk = Arc::new(data_zk);

    for &(zk, seed) in &[(false, 1u64), (true, 2u64), (false, 3u64), (true, 4u64)] {
        let (data, inputs) = if zk { (&data_zk, &inputs_zk) } else { (&data_plain, &inputs_plain) };
        let mut pw = PartialWitness::new();
        for (i, &t) in inputs.iter().enumerate() {
            pw.set_target(t, F::from_canonical_u64(seed * 100 + i as u64)).unwrap();
        }
        let proof = data.prove(pw).expect("GPU proof failed");
        data.verify(proof).expect("GPU proof verification failed");
    }

    // Exercise concurrent multi-threaded proving across shared CircuitData instances.
    let mut handles = Vec::new();
    for tid in 0..4u64 {
        let dp = Arc::clone(&data_plain);
        let dz = Arc::clone(&data_zk);
        let ip = inputs_plain.clone();
        let iz = inputs_zk.clone();
        handles.push(thread::spawn(move || {
            for iter in 0..3u64 {
                let (data, inputs) = if (tid + iter) % 2 == 0 { (&dp, &ip) } else { (&dz, &iz) };
                let mut pw = PartialWitness::new();
                for (i, &t) in inputs.iter().enumerate() {
                    pw.set_target(t, F::from_canonical_u64(1000 + tid * 37 + iter * 7 + i as u64)).unwrap();
                }
                let proof = data.prove(pw).expect("concurrent GPU proof failed");
                data.verify(proof).expect("concurrent GPU proof verify failed");
            }
        }));
    }
    for h in handles {
        h.join().expect("worker thread panicked");
    }

    let after = plonky2::gpu::stats();
    assert!(after.pool_size > 0, "expected initialized GPU backend");
    assert_eq!(after.gpu_errors, 0, "unexpected GPU errors during full pipeline test");
    assert_eq!(after.quarantined, 0, "unexpected quarantined GPU contexts");
    assert_eq!(after.quotient_mismatch, 0, "quotient GPU/CPU mismatch");
    assert_eq!(after.fri_mismatch, 0, "FRI GPU/CPU mismatch");
    assert!(after.gpu_commits > 0, "expected GPU commitments to execute");
    if full_mode_active() {
        assert!(after.device_leaf_commits > 0, "expected device-resident leaves");
        assert!(after.intt_commits > 0, "expected GPU INTT commitments");
        assert!(after.pp_gpu > 0, "expected GPU partial products");
        assert!(after.quotient_gpu > 0, "expected GPU quotient evaluations");
        assert!(after.open_gpu > 0, "expected GPU opening evaluations");
        assert!(after.fri_gpu > 0, "expected GPU FRI runs");
    }
    assert_eq!(after.pool_free, after.pool_size, "output buffer sets leaked after proofs");
}

#[test]
fn multi_challenge_lookup_circuit_proves_and_verifies_on_gpu() {
    let Some(mode) = resolve_gpu_mode_for_parent() else {
        eprintln!("skipping GPU lookup test: no GPU visible and PSY_REQUIRE_GPU!=1");
        return;
    };
    run_isolated_gpu_child("multi_challenge_lookup_child", &mode);
}

#[test]
fn multi_challenge_lookup_child() {
    if std::env::var("PLONKY2_GPU_PIPELINE_CHILD").ok().as_deref() != Some("multi_challenge_lookup_child") {
        return;
    }

    let mut cfg = CircuitConfig::standard_recursion_config();
    cfg.num_challenges = 2;
    let mut builder = CircuitBuilder::<F, D>::new(cfg);
    let table_inputs: Vec<u16> = (0..256).collect();
    let lut = builder.add_lookup_table_from_fn(|x| (x.wrapping_mul(7) ^ 0x3c) & 0xff, &table_inputs);
    let mut inputs = Vec::new();
    let mut acc = builder.zero();
    for _ in 0..64 {
        let inp = builder.add_virtual_target();
        inputs.push(inp);
        let out = builder.add_lookup_from_index(inp, lut);
        acc = builder.add(acc, out);
    }
    // Pad enough gates to cross GPU LDE row threshold (2^15 = 32768) and exercise deferred host
    // coeffs + CPU opening fallback (`gpu::open::openings` returns None when `num_lookup_polys != 0`).
    let mut state = vec![acc; 4];
    for _ in 0..80 {
        state = builder.hash_n_to_hash_no_pad::<PoseidonHash>(state).elements.to_vec();
    }
    for _ in 0..4_000 {
        builder.add_gate(plonky2::gates::noop::NoopGate, vec![]);
    }
    builder.register_public_inputs(&state);
    let data = builder.build::<C>();
    assert!(data.common.num_lookup_polys > 0, "circuit must contain lookup polynomials");
    assert_eq!(data.common.config.num_challenges, 2, "must exercise multi-challenge lookup");

    let mut pw = PartialWitness::new();
    for (i, &t) in inputs.iter().enumerate() {
        pw.set_target(t, F::from_canonical_u64((i * 3) as u64 % 256)).unwrap();
    }
    let proof = data.prove(pw).expect("multi-challenge lookup GPU proof failed");
    data.verify(proof).expect("multi-challenge lookup GPU verify failed");

    let after = plonky2::gpu::stats();
    assert!(after.pool_size > 0, "expected initialized GPU backend");
    assert_eq!(after.gpu_errors, 0, "unexpected GPU errors during lookup test");
    assert_eq!(after.quarantined, 0, "unexpected quarantined buffers during lookup test");
    assert!(after.gpu_commits > 0, "expected GPU commitments for lookup circuit");
    if full_mode_active() {
        assert!(after.intt_commits > 0, "expected GPU INTT commitments for lookup circuit");
        assert!(after.pp_gpu > 0, "expected GPU partial products for lookup circuit");
    }
    assert_eq!(after.pool_free, after.pool_size, "output buffer sets leaked after lookup proof");
}

#[test]
fn merkle_tree_serialization_roundtrips_custom_and_speedy() {
    let Some(mode) = resolve_gpu_mode_for_parent() else {
        eprintln!("skipping GPU serialization test: no GPU visible and PSY_REQUIRE_GPU!=1");
        return;
    };
    run_isolated_gpu_child("merkle_tree_serialization_child", &mode);
}

#[test]
fn merkle_tree_serialization_child() {
    if std::env::var("PLONKY2_GPU_PIPELINE_CHILD").ok().as_deref() != Some("merkle_tree_serialization_child") {
        return;
    }

    let _scope = plonky2::gpu::proof_scope();
    let n = 1usize << 12;
    let cols = 12usize;
    let values: Vec<plonky2::field::polynomial::PolynomialValues<F>> = (0..cols)
        .map(|c| {
            plonky2::field::polynomial::PolynomialValues::new(
                (0..n).map(|r| F::from_canonical_u64((c * 131 + r * 17 + 5) as u64)).collect(),
            )
        })
        .collect();
    let batch = PolynomialBatch::<F, C, D>::from_values(
        values,
        3,
        false,
        4,
        &mut plonky2::util::timing::TimingTree::default(),
        None,
    )
    .expect("PolynomialBatch::from_values failed");
    assert!(
        batch.merkle_tree.leaves.len() > batch.merkle_tree.cap.len(),
        "tree must require non-empty digests"
    );

    let idx = 37usize;
    let proof_orig = batch.merkle_tree.prove(idx);

    let mut bytes = Vec::new();
    bytes.write_merkle_tree(&batch.merkle_tree).expect("write_merkle_tree failed");
    let mut buf = Buffer::new(&bytes);
    let decoded = buf.read_merkle_tree::<F, PoseidonHash>().expect("read_merkle_tree failed");
    assert_eq!(decoded.cap, batch.merkle_tree.cap);
    assert!(!decoded.digests.is_empty(), "custom serialized merkle tree must include digests");
    assert_eq!(proof_orig.siblings, decoded.prove(idx).siblings);

    #[cfg(feature = "serialize_speedy")]
    {
        use speedy::{Readable, Writable};
        let speedy_bytes = batch.merkle_tree.write_to_vec().expect("speedy write_to_vec failed");
        let speedy_decoded =
            plonky2::hash::merkle_tree::MerkleTree::<F, PoseidonHash>::read_from_buffer(&speedy_bytes)
                .expect("speedy read_from_buffer failed");
        assert_eq!(speedy_decoded.cap, batch.merkle_tree.cap);
        assert!(!speedy_decoded.digests.is_empty(), "speedy serialized merkle tree must include digests");
        assert_eq!(proof_orig.siblings, speedy_decoded.prove(idx).siblings);
    }

    let after = plonky2::gpu::stats();
    assert!(after.pool_size > 0, "expected initialized GPU backend");
    assert!(after.gpu_commits > 0, "expected GPU commitment during serialization test");
    assert_eq!(after.gpu_errors, 0);
    assert_eq!(after.quarantined, 0);
    assert_eq!(after.pool_free, after.pool_size);
}

/// Child of `cuda_feature_no_device_falls_back_to_cpu`. The parent sets `PLONKY2_GPU` and an empty
/// `CUDA_VISIBLE_DEVICES` before this process starts, so device init cannot race with a later env write.
/// Ignored unless that parent spawned us: running it in-process would latch the backend here.
#[test]
fn prove_with_no_visible_device() {
    if std::env::var("PLONKY2_GPU_NO_DEVICE_PROOF").ok().as_deref() != Some("1") {
        return;
    }
    let mode = std::env::var("PLONKY2_GPU").expect("parent must set PLONKY2_GPU");
    assert!(mode == "1" || mode == "full", "unexpected PLONKY2_GPU={mode}");
    assert_eq!(
        std::env::var("CUDA_VISIBLE_DEVICES").expect("parent must set CUDA_VISIBLE_DEVICES"),
        "",
        "child must see no CUDA device"
    );

    let before = plonky2::gpu::stats();
    let (data, inputs) = build_poseidon_circuit(false, 8);
    let mut pw = PartialWitness::new();
    for (i, &t) in inputs.iter().enumerate() {
        pw.set_target(t, F::from_canonical_u64(11 + i as u64)).unwrap();
    }
    let proof = data.prove(pw).expect("CPU fallback proof failed");
    data.verify(proof).expect("CPU fallback proof verification failed");

    let after = plonky2::gpu::stats();
    assert_eq!(after.gpu_commits, before.gpu_commits, "GPU commitments ran with no device");
    assert!(after.cpu_commits > before.cpu_commits, "expected CPU commitments after GPU init failed");
    assert_eq!(after.gpu_errors, before.gpu_errors, "no-device init must disable the backend, not error mid-proof");
    assert_eq!(after.device_leaf_commits, before.device_leaf_commits);
    assert_eq!(after.intt_commits, before.intt_commits);
    assert_eq!(after.open_gpu, before.open_gpu);
    assert_eq!(after.fri_gpu, before.fri_gpu);
    assert_eq!(after.quotient_gpu, before.quotient_gpu);
    assert_eq!(after.pool_size, 0, "disabled GPU must not allocate a backend");
}

/// CUDA is compiled in and `PLONKY2_GPU` asks for the GPU, but no device is visible. Init fails
/// once, the backend stays off, and the proof is produced and verified on the CPU. Each mode is a
/// fresh process because the backend latches env and device state on first use.
#[test]
fn cuda_feature_no_device_falls_back_to_cpu() {
    let exe = std::env::current_exe().expect("current test executable");

    for mode in ["1", "full"] {
        let mut cmd = Command::new(&exe);
        cmd.env("PLONKY2_GPU_NO_DEVICE_PROOF", "1")
            .env("PLONKY2_GPU", mode)
            .env("CUDA_VISIBLE_DEVICES", "")
            .arg("--exact")
            .arg("prove_with_no_visible_device")
            .arg("--nocapture")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let out = cmd.output().unwrap_or_else(|e| panic!("failed to spawn no-device child for PLONKY2_GPU={mode}: {e}"));
        let _ = std::io::stderr().write_all(&out.stderr);
        assert!(
            out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
            "no-device fallback failed for PLONKY2_GPU={mode}: {}",
            String::from_utf8_lossy(&out.stdout)
        );
    }
}
