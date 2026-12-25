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

fn run_isolated_gpu_child_with_env(
    child_fn: &str,
    mode: &str,
    extra_env: &[(&str, &str)],
    remove_env: &[&str],
) -> String {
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
    for key in remove_env {
        cmd.env_remove(key);
    }
    for &(k, v) in extra_env {
        cmd.env(k, v);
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
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(
        out.status.success() && stdout.contains("1 passed"),
        "isolated GPU test {child_fn} failed (status={:?})",
        out.status
    );
    stdout
}

fn run_isolated_gpu_child(child_fn: &str, mode: &str) {
    let _ = run_isolated_gpu_child_with_env(child_fn, mode, &[], &[]);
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

#[cfg(feature = "gpu-fault-injection")]
#[test]
fn fault_injection_run_error_falls_back_to_cpu_and_verifies() {
    let Some(mode) = resolve_gpu_mode_for_parent() else {
        eprintln!("skipping GPU fault-injection test (run_error): no GPU visible and PSY_REQUIRE_GPU!=1");
        return;
    };
    let stdout = run_isolated_gpu_child_with_env(
        "fault_injection_run_error_child",
        &mode,
        &[
            ("PLONKY2_GPU_FAULT", "run_error"),
            ("PLONKY2_GPU_FAULT_COUNT", "1"),
            ("PLONKY2_GPU_FAULT_DEFER_ARM", "1"),
        ],
        &["PLONKY2_GPU_FAULT_WAIT_WAITER"],
    );
    assert!(stdout.contains("[FAULT_HIT] kind=run_error "), "missing [FAULT_HIT] line in child stdout");
}

#[cfg(feature = "gpu-fault-injection")]
#[test]
fn fault_injection_run_error_child() {
    if std::env::var("PLONKY2_GPU_PIPELINE_CHILD").ok().as_deref() != Some("fault_injection_run_error_child") {
        return;
    }

    let (data, inputs) = build_poseidon_circuit(false, 80);
    let before = plonky2::gpu::stats();
    plonky2::gpu::arm_fault_injection();

    let mut pw1 = PartialWitness::new();
    for (i, &t) in inputs.iter().enumerate() {
        pw1.set_target(t, F::from_canonical_u64(10 + i as u64)).unwrap();
    }
    let proof1 = data.prove(pw1).expect("CPU fallback proof after run_error failed");
    data.verify(proof1).expect("CPU fallback verification after run_error failed");

    let fi1 = plonky2::gpu::fault_injection_stats();
    let after1 = plonky2::gpu::stats();
    assert!(fi1.run_error_hits > 0, "run_error injection point was not hit during prove");
    assert_eq!(fi1.run_error_hits, 1, "expected exactly 1 run_error hit");
    assert!(fi1.backend_failed, "GPU backend must transition to failed after run_error");
    assert!(fi1.pool_closed, "output pool must be closed after run_error");
    assert!(fi1.extra_lanes_closed, "extra lane pool must be closed after run_error");
    assert_eq!(after1.gpu_errors, 1, "expected 1 recorded GPU error");
    assert_eq!(after1.quarantined, 0, "idle was confirmed after run_error, so no quarantine expected");
    assert_eq!(
        after1.gpu_commits, before.gpu_commits,
        "injected run_error must prevent GPU commitment completion during prove"
    );
    assert!(after1.cpu_commits > before.cpu_commits, "CPU fallback commitments must execute after run_error");
    assert_eq!(after1.pool_free, after1.pool_size, "output buffer set must return cleanly when idle is confirmed");

    let mut pw2 = PartialWitness::new();
    for (i, &t) in inputs.iter().enumerate() {
        pw2.set_target(t, F::from_canonical_u64(200 + i as u64)).unwrap();
    }
    let proof2 = data.prove(pw2).expect("subsequent CPU proof failed");
    data.verify(proof2).expect("subsequent CPU proof verification failed");

    let fi2 = plonky2::gpu::fault_injection_stats();
    let after2 = plonky2::gpu::stats();
    assert_eq!(after2.gpu_commits, before.gpu_commits, "disabled GPU backend must remain on CPU");
    assert!(after2.cpu_commits > after1.cpu_commits, "subsequent proof must commit on CPU");
    assert_eq!(fi2.run_error_hits, fi1.run_error_hits, "run_error must not re-fire once backend failed");

    println!(
        "[FAULT_HIT] kind=run_error hits={} gpu_errors={} quarantined={} prove_gpu_commits={} cpu_commits={} backend_failed={} pool_closed={} pool_free={}/{} cpu_verify=ok subsequent_cpu_verify=ok",
        fi2.run_error_hits,
        after2.gpu_errors,
        after2.quarantined,
        after2.gpu_commits - before.gpu_commits,
        after2.cpu_commits - before.cpu_commits,
        fi2.backend_failed,
        fi2.pool_closed,
        after2.pool_free,
        after2.pool_size,
    );
}

#[cfg(feature = "gpu-fault-injection")]
#[test]
fn fault_injection_d2h_inflight_sync_fail_unblocks_waiter_and_quarantines() {
    let Some(mode) = resolve_gpu_mode_for_parent() else {
        eprintln!("skipping GPU fault-injection test (d2h_inflight_sync_fail): no GPU visible and PSY_REQUIRE_GPU!=1");
        return;
    };
    let stdout = run_isolated_gpu_child_with_env(
        "fault_injection_d2h_inflight_sync_fail_child",
        &mode,
        &[
            ("PLONKY2_GPU", "full"),
            ("PLONKY2_GPU_OVERLAP_D2H", "1"),
            ("PLONKY2_GPU_DEVICE_LEAVES", "0"),
            ("PLONKY2_GPU_OUTPUT_BUFFERS", "1"),
            ("PLONKY2_GPU_FAULT", "d2h_inflight_sync_fail"),
            ("PLONKY2_GPU_FAULT_COUNT", "1"),
            ("PLONKY2_GPU_FAULT_DEFER_ARM", "1"),
            ("PLONKY2_GPU_FAULT_WAIT_WAITER", "1"),
        ],
        &["PLONKY2_GPU_MERKLE", "PLONKY2_GPU_LDE", "PLONKY2_GPU_LEAF_LEASE"],
    );
    assert!(
        stdout.contains("[FAULT_HIT] kind=d2h_inflight_sync_fail "),
        "missing [FAULT_HIT] line in child stdout"
    );
}

#[cfg(feature = "gpu-fault-injection")]
#[test]
fn fault_injection_d2h_inflight_sync_fail_child() {
    if std::env::var("PLONKY2_GPU_PIPELINE_CHILD").ok().as_deref() != Some("fault_injection_d2h_inflight_sync_fail_child") {
        return;
    }

    let (data, inputs) = build_poseidon_circuit(false, 80);
    let data = Arc::new(data);
    let before = plonky2::gpu::stats();
    assert_eq!(before.pool_size, 1, "single output set required for deterministic contention");
    assert_eq!(before.pool_free, 1, "pool must have 1 free set before prove");
    plonky2::gpu::arm_fault_injection();

    let (res_tx, res_rx) = std::sync::mpsc::channel();
    let data_waiter = Arc::clone(&data);
    let inputs_waiter = inputs.clone();
    let waiter = thread::spawn(move || {
        plonky2::gpu::wait_for_d2h_inflight_fault_armed();
        let t_wait = std::time::Instant::now();
        let mut pw_b = PartialWitness::new();
        for (i, &t) in inputs_waiter.iter().enumerate() {
            pw_b.set_target(t, F::from_canonical_u64(300 + i as u64)).unwrap();
        }
        let proof_b = data_waiter.prove(pw_b).expect("waiter CPU fallback proof failed");
        data_waiter.verify(proof_b).expect("waiter CPU fallback verification failed");
        res_tx.send(t_wait.elapsed().as_millis() as u64).unwrap();
    });

    let mut pw_a = PartialWitness::new();
    for (i, &t) in inputs.iter().enumerate() {
        pw_a.set_target(t, F::from_canonical_u64(100 + i as u64)).unwrap();
    }
    let proof_a = data.prove(pw_a).expect("holder CPU fallback proof failed");
    data.verify(proof_a).expect("holder CPU fallback verification failed");

    let waiter_elapsed_ms = res_rx
        .recv_timeout(std::time::Duration::from_secs(30))
        .expect("concurrent Pool::acquire waiter must unblock and finish boundedly");
    waiter.join().expect("waiter thread panicked");

    let fi1 = plonky2::gpu::fault_injection_stats();
    let after1 = plonky2::gpu::stats();
    assert!(fi1.d2h_inflight_sync_fail_hits > 0, "d2h_inflight_sync_fail injection point in run() was not hit");
    assert!(fi1.sync_fail_confirm_hits > 0, "confirm_device_idle_after_error() sync fail branch was not hit");
    assert!(fi1.pool_wait_hits > 0, "concurrent waiter never blocked in Pool::acquire");
    assert!(after1.quarantined > 0, "expected quarantined resources after sync failure");
    assert!(fi1.quarantined_output_sets > 0, "expected failed output buffer set to be quarantined");
    assert!(fi1.quarantined_lanes > 0, "expected failed lane to be quarantined");
    assert_eq!(after1.pool_size, 1, "single output set required for deterministic contention");
    assert_eq!(after1.pool_free, 0, "quarantined output set must never be returned to free pool");
    assert_eq!(fi1.extra_lanes_free, 0, "quarantined extra lane must never enter free queue");
    assert!(fi1.pool_closed, "output pool must be closed after sync fail");
    assert!(fi1.extra_lanes_closed, "extra lane pool must be closed after sync fail");
    assert!(fi1.backend_failed, "GPU backend must be marked failed after sync fail");
    assert_eq!(after1.gpu_commits, before.gpu_commits);
    assert!(after1.cpu_commits > before.cpu_commits);
    assert!(after1.gpu_errors >= 1);

    let mut pw_c = PartialWitness::new();
    for (i, &t) in inputs.iter().enumerate() {
        pw_c.set_target(t, F::from_canonical_u64(500 + i as u64)).unwrap();
    }
    let proof_c = data.prove(pw_c).expect("subsequent CPU fallback proof failed");
    data.verify(proof_c).expect("subsequent CPU fallback verification failed");

    let fi2 = plonky2::gpu::fault_injection_stats();
    let after2 = plonky2::gpu::stats();
    assert_eq!(after2.pool_free, 0, "quarantined output set must remain excluded from pool");
    assert_eq!(after2.gpu_commits, before.gpu_commits);
    assert!(after2.cpu_commits > after1.cpu_commits);
    assert!(fi2.pool_closed);

    println!(
        "[FAULT_HIT] kind=d2h_inflight_sync_fail hits={} sync_fail_confirm_hits={} pool_wait_hits={} quarantined={} quarantined_output_sets={} quarantined_lanes={} pool_closed={} extra_lanes_closed={} pool_free={}/{} waiter_elapsed_ms={} prove_gpu_commits={} cpu_commits={} cpu_verify=ok waiter_verify=ok subsequent_cpu_verify=ok",
        fi2.d2h_inflight_sync_fail_hits,
        fi2.sync_fail_confirm_hits,
        fi2.pool_wait_hits,
        after2.quarantined,
        fi2.quarantined_output_sets,
        fi2.quarantined_lanes,
        fi2.pool_closed,
        fi2.extra_lanes_closed,
        after2.pool_free,
        after2.pool_size,
        waiter_elapsed_ms,
        after2.gpu_commits - before.gpu_commits,
        after2.cpu_commits - before.cpu_commits,
    );
}

#[cfg(feature = "gpu-fault-injection")]
#[test]
fn fault_injection_d2h_inflight_panic_quarantines_the_output_set() {
    let Some(mode) = resolve_gpu_mode_for_parent() else {
        eprintln!("skipping GPU fault-injection test (d2h_inflight_panic): no GPU visible and PSY_REQUIRE_GPU!=1");
        return;
    };
    let stdout = run_isolated_gpu_child_with_env(
        "fault_injection_d2h_inflight_panic_child",
        &mode,
        &[
            ("PLONKY2_GPU", "full"),
            ("PLONKY2_GPU_OVERLAP_D2H", "1"),
            ("PLONKY2_GPU_DEVICE_LEAVES", "0"),
            ("PLONKY2_GPU_OUTPUT_BUFFERS", "1"),
            ("PLONKY2_GPU_LEAF_LEASE", "1"),
            ("PLONKY2_GPU_PP", "0"),
            ("PLONKY2_GPU_FAULT", "d2h_inflight_panic"),
            ("PLONKY2_GPU_FAULT_COUNT", "1"),
            ("PLONKY2_GPU_FAULT_DEFER_ARM", "1"),
        ],
        &["PLONKY2_GPU_MERKLE", "PLONKY2_GPU_LDE", "PLONKY2_GPU_FAULT_WAIT_WAITER"],
    );
    assert!(stdout.contains("[FAULT_HIT] kind=d2h_inflight_panic "), "missing [FAULT_HIT] line in child stdout");
}

#[cfg(feature = "gpu-fault-injection")]
#[test]
fn fault_injection_d2h_inflight_panic_child() {
    if std::env::var("PLONKY2_GPU_PIPELINE_CHILD").ok().as_deref() != Some("fault_injection_d2h_inflight_panic_child") {
        return;
    }
    let (data, inputs) = build_poseidon_circuit(false, 80);
    let witness = |base: u64| {
        let mut pw = PartialWitness::new();
        for (i, &t) in inputs.iter().enumerate() {
            pw.set_target(t, F::from_canonical_u64(base + i as u64)).unwrap();
        }
        pw
    };
    assert_eq!(plonky2::gpu::stats().pool_free, 1);
    plonky2::gpu::arm_fault_injection();

    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| data.prove(witness(100))));
    assert!(unwound.is_err(), "the injected panic did not reach the caller");

    let state = plonky2::gpu::fault_injection_stats();
    assert_eq!(plonky2::gpu::stats().pool_free, 0, "a set with an unconfirmed download went back to the pool");
    assert_eq!(state.quarantined_output_sets, 1);
    assert_eq!(state.resident_pool_free, 0, "the kept buffer of an unconfirmed commitment went back to its pool");
    assert_eq!(plonky2::gpu::stats().leases_granted, 1, "the panicked commitment must have leased its leaf buffer");
    assert!(plonky2::gpu::stats().leased_bytes > 0, "a leaf buffer with an unconfirmed download went back to the leaf pool");
    assert!(state.pool_closed && state.extra_lanes_closed && state.backend_failed);

    let proof = data.prove(witness(500)).expect("CPU fallback proof failed");
    data.verify(proof).expect("CPU fallback verification failed");
    println!("[FAULT_HIT] kind=d2h_inflight_panic quarantined_output_sets=1 cpu_verify=ok");
}

#[cfg(feature = "gpu-fault-injection")]
#[test]
fn fault_injection_rebuild_panic_host_path_unwinds_cleanly() {
    let Some(mode) = resolve_gpu_mode_for_parent() else {
        eprintln!("skipping GPU fault-injection test (rebuild_panic host): no GPU visible and PSY_REQUIRE_GPU!=1");
        return;
    };
    let stdout = run_isolated_gpu_child_with_env(
        "fault_injection_rebuild_panic_host_child",
        &mode,
        &[
            ("PLONKY2_GPU", "full"),
            ("PLONKY2_GPU_DEVICE_LEAVES", "0"),
            ("PLONKY2_GPU_LEAF_LEASE", "1"),
            ("PLONKY2_GPU_FAULT", "rebuild_panic"),
            ("PLONKY2_GPU_FAULT_COUNT", "1"),
            ("PLONKY2_GPU_FAULT_DEFER_ARM", "1"),
        ],
        &["PLONKY2_GPU_MERKLE", "PLONKY2_GPU_LDE", "PLONKY2_GPU_FAULT_WAIT_WAITER"],
    );
    assert!(stdout.contains("[FAULT_HIT] kind=rebuild_panic_host "), "missing [FAULT_HIT] line in child stdout");
}

#[cfg(feature = "gpu-fault-injection")]
#[test]
fn fault_injection_rebuild_panic_host_child() {
    if std::env::var("PLONKY2_GPU_PIPELINE_CHILD").ok().as_deref() != Some("fault_injection_rebuild_panic_host_child") {
        return;
    }

    let (data, inputs) = build_poseidon_circuit(false, 80);
    let data = Arc::new(data);
    let before = plonky2::gpu::stats();
    plonky2::gpu::arm_fault_injection();

    let mut pw1 = PartialWitness::new();
    for (i, &t) in inputs.iter().enumerate() {
        pw1.set_target(t, F::from_canonical_u64(42 + i as u64)).unwrap();
    }
    let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| data.prove(pw1)));
    assert!(panic_res.is_err(), "host rebuild path must panic on rebuild_panic injection");

    let fi_unwind = plonky2::gpu::fault_injection_stats();
    let st_unwind = plonky2::gpu::stats();
    assert!(fi_unwind.rebuild_panic_hits > 0, "host rebuild_panic injection point was not hit");
    assert_eq!(fi_unwind.rebuild_panic_hits, 1, "expected exactly 1 host rebuild_panic hit");
    assert_eq!(st_unwind.gpu_commits, before.gpu_commits, "panicked commitment must not count as completed");
    assert!(st_unwind.pool_size > 0 && st_unwind.pool_free == st_unwind.pool_size, "OutputGuard must return output set on panic unwind");
    assert!(st_unwind.leases_granted > 0, "host rebuild test must exercise leaf lease cleanup");
    assert_eq!(st_unwind.leased_bytes, 0, "leaf lease must be returned to leaf pool on panic unwind");
    assert_eq!(st_unwind.quarantined, 0, "host rebuild_panic after lane release must not quarantine");
    assert_eq!(st_unwind.gpu_errors, 0, "host rebuild_panic must not mark backend failed");
    assert!(!fi_unwind.backend_failed && !fi_unwind.pool_closed && !fi_unwind.extra_lanes_closed && !fi_unwind.main_lane_retired);
    assert!(fi_unwind.resident_pool_free > 0, "ProofScope unwind must return resident buffers to RESIDENT_POOL");

    // Same-thread and cross-thread recovery proofs must succeed on GPU without poisoned/deadlocked locks.
    let mut pw2 = PartialWitness::new();
    for (i, &t) in inputs.iter().enumerate() {
        pw2.set_target(t, F::from_canonical_u64(400 + i as u64)).unwrap();
    }
    let proof2 = data.prove(pw2).expect("same-thread GPU proof after rebuild_panic unwind failed");
    data.verify(proof2).expect("same-thread GPU verification after rebuild_panic unwind failed");

    let data_worker = Arc::clone(&data);
    let inputs_worker = inputs.clone();
    thread::spawn(move || {
        let mut pw3 = PartialWitness::new();
        for (i, &t) in inputs_worker.iter().enumerate() {
            pw3.set_target(t, F::from_canonical_u64(500 + i as u64)).unwrap();
        }
        let proof3 = data_worker.prove(pw3).expect("worker GPU proof after rebuild_panic unwind failed");
        data_worker.verify(proof3).expect("worker GPU verification after rebuild_panic unwind failed");
    })
    .join()
    .expect("recovery worker thread panicked");

    let fi_after = plonky2::gpu::fault_injection_stats();
    let after = plonky2::gpu::stats();
    assert_eq!(fi_after.rebuild_panic_hits, 1);
    assert!(after.gpu_commits >= before.gpu_commits + 6, "expected subsequent proofs after unwind to run on GPU");
    assert_eq!(after.gpu_errors, 0);
    assert_eq!(after.quarantined, 0);
    assert_eq!(after.pool_free, after.pool_size);
    assert_eq!(after.leased_bytes, 0);

    println!(
        "[FAULT_HIT] kind=rebuild_panic_host hits={} unwind_caught=true post_unwind_pool_free={}/{} post_unwind_leased_bytes={} post_unwind_resident_pool_free={} post_unwind_quarantined={} recovery_gpu_commits={} final_pool_free={}/{} recovery_verify=ok",
        fi_unwind.rebuild_panic_hits,
        st_unwind.pool_free,
        st_unwind.pool_size,
        st_unwind.leased_bytes,
        fi_unwind.resident_pool_free,
        st_unwind.quarantined,
        after.gpu_commits - before.gpu_commits,
        after.pool_free,
        after.pool_size,
    );
}

#[cfg(feature = "gpu-fault-injection")]
#[test]
fn fault_injection_rebuild_panic_device_leaf_negative_control() {
    let Some(mode) = resolve_gpu_mode_for_parent() else {
        eprintln!("skipping GPU fault-injection test (rebuild_panic device-leaf): no GPU visible and PSY_REQUIRE_GPU!=1");
        return;
    };
    let stdout = run_isolated_gpu_child_with_env(
        "fault_injection_rebuild_panic_device_leaf_child",
        &mode,
        &[
            ("PLONKY2_GPU", "full"),
            ("PLONKY2_GPU_DEVICE_LEAVES", "1"),
            ("PLONKY2_GPU_FAULT", "rebuild_panic"),
            ("PLONKY2_GPU_FAULT_COUNT", "1"),
            ("PLONKY2_GPU_FAULT_DEFER_ARM", "1"),
        ],
        &["PLONKY2_GPU_MERKLE", "PLONKY2_GPU_LDE", "PLONKY2_GPU_LEAF_LEASE", "PLONKY2_GPU_FAULT_WAIT_WAITER"],
    );
    assert!(
        stdout.contains("[FAULT_HIT] kind=rebuild_panic_device_leaf_neg_ctrl "),
        "missing [FAULT_HIT] line in child stdout"
    );
}

#[cfg(feature = "gpu-fault-injection")]
#[test]
fn fault_injection_rebuild_panic_device_leaf_child() {
    if std::env::var("PLONKY2_GPU_PIPELINE_CHILD").ok().as_deref() != Some("fault_injection_rebuild_panic_device_leaf_child") {
        return;
    }

    let (data, inputs) = build_poseidon_circuit(false, 80);
    let before = plonky2::gpu::stats();
    assert_eq!(before.device_leaf_commits, 0);
    plonky2::gpu::arm_fault_injection();

    let mut pw = PartialWitness::new();
    for (i, &t) in inputs.iter().enumerate() {
        pw.set_target(t, F::from_canonical_u64(77 + i as u64)).unwrap();
    }
    let proof = data.prove(pw).expect("device-leaf path must return early before host rebuild_panic");
    data.verify(proof).expect("device-leaf proof verification failed");

    let fi = plonky2::gpu::fault_injection_stats();
    let after = plonky2::gpu::stats();
    assert_eq!(fi.rebuild_panic_hits, 0, "device-leaf fast path must NOT reach host rebuild_panic");
    assert!(after.device_leaf_commits >= before.device_leaf_commits + 3, "expected device-resident leaf commitments");
    assert!(after.gpu_commits >= before.gpu_commits + 3, "expected GPU commitments on device-leaf path");
    assert_eq!(after.gpu_errors, 0);
    assert_eq!(after.quarantined, 0);
    assert_eq!(after.pool_free, after.pool_size);

    println!(
        "[FAULT_HIT] kind=rebuild_panic_device_leaf_neg_ctrl hits={} device_leaf_commits={} gpu_commits={} gpu_errors={} quarantined={} pool_free={}/{} verify=ok",
        fi.rebuild_panic_hits,
        after.device_leaf_commits - before.device_leaf_commits,
        after.gpu_commits - before.gpu_commits,
        after.gpu_errors,
        after.quarantined,
        after.pool_free,
        after.pool_size,
    );
}

#[cfg(feature = "gpu-fault-injection")]
#[test]
fn fault_injection_oom_after_d2h_coeffs_restages_input() {
    let Some(mode) = resolve_gpu_mode_for_parent() else {
        eprintln!("skipping GPU fault-injection test (oom_after_d2h_coeffs): no GPU visible and PSY_REQUIRE_GPU!=1");
        return;
    };
    let stdout = run_isolated_gpu_child_with_env(
        "fault_injection_oom_after_d2h_coeffs_child",
        &mode,
        &[
            ("PLONKY2_GPU", "full"),
            ("PLONKY2_GPU_DEVICE_LEAVES", "0"),
            ("PLONKY2_GPU_FAULT", "oom_after_d2h_coeffs"),
            ("PLONKY2_GPU_FAULT_COUNT", "1"),
            ("PLONKY2_GPU_FAULT_DEFER_ARM", "1"),
        ],
        &[
            "PLONKY2_GPU_MERKLE",
            "PLONKY2_GPU_LDE",
            "PLONKY2_GPU_LEAF_LEASE",
            "PLONKY2_GPU_DEVICE_DIGESTS",
            "PLONKY2_GPU_FAULT_RESTAGE_FAIL",
        ],
    );
    assert!(
        stdout.contains("[FAULT_HIT] kind=oom_after_d2h_coeffs "),
        "missing [FAULT_HIT] line in child stdout"
    );
}

#[cfg(feature = "gpu-fault-injection")]
#[test]
fn fault_injection_oom_after_d2h_coeffs_device_leaves_restages_input() {
    let Some(mode) = resolve_gpu_mode_for_parent() else {
        eprintln!("skipping GPU fault-injection test (oom_after_d2h_coeffs device-leaves): no GPU visible and PSY_REQUIRE_GPU!=1");
        return;
    };
    let stdout = run_isolated_gpu_child_with_env(
        "fault_injection_oom_after_d2h_coeffs_child",
        &mode,
        &[
            ("PLONKY2_GPU", "full"),
            ("PLONKY2_GPU_DEVICE_LEAVES", "1"),
            ("PLONKY2_GPU_DEVICE_DIGESTS", "0"),
            ("PLONKY2_GPU_FAULT", "oom_after_d2h_coeffs"),
            ("PLONKY2_GPU_FAULT_COUNT", "1"),
            ("PLONKY2_GPU_FAULT_DEFER_ARM", "1"),
        ],
        &[
            "PLONKY2_GPU_MERKLE",
            "PLONKY2_GPU_LDE",
            "PLONKY2_GPU_LEAF_LEASE",
            "PLONKY2_GPU_FAULT_RESTAGE_FAIL",
        ],
    );
    assert!(
        stdout.contains("[FAULT_HIT] kind=oom_after_d2h_coeffs "),
        "missing [FAULT_HIT] line in child stdout"
    );
}

#[cfg(feature = "gpu-fault-injection")]
#[test]
fn fault_injection_oom_after_d2h_coeffs_child() {
    if std::env::var("PLONKY2_GPU_PIPELINE_CHILD").ok().as_deref() != Some("fault_injection_oom_after_d2h_coeffs_child") {
        return;
    }

    let (data, inputs) = build_poseidon_circuit(false, 80);
    let before = plonky2::gpu::stats();
    plonky2::gpu::arm_fault_injection();

    let mut pw = PartialWitness::new();
    for (i, &t) in inputs.iter().enumerate() {
        pw.set_target(t, F::from_canonical_u64(31 + i as u64)).unwrap();
    }
    let proof = data.prove(pw).expect("OOM retry after D2H coefficients must re-stage input and succeed");
    data.verify(proof).expect("proof produced after OOM retry must verify cleanly");

    let expect_device_leaves = std::env::var("PLONKY2_GPU_DEVICE_LEAVES").ok().as_deref() == Some("1");
    let fi = plonky2::gpu::fault_injection_stats();
    let after = plonky2::gpu::stats();
    let device_leaf_delta = after.device_leaf_commits - before.device_leaf_commits;
    assert_eq!(fi.oom_after_d2h_coeffs_hits, 1, "expected OOM after D2H coefficients hit");
    assert_eq!(fi.oom_restage_error_hits, 0);
    if expect_device_leaves {
        assert!(
            device_leaf_delta > 0,
            "expected device_leaf_commits delta > 0 in device-leaves mode, got {device_leaf_delta}"
        );
        assert_eq!(
            fi.oom_after_d2h_coeffs_device_leaves_hits, 1,
            "expected OOM fault hit while device_leaves mode was active"
        );
    } else {
        assert_eq!(
            device_leaf_delta, 0,
            "expected device_leaf_commits delta == 0 in host-leaves mode, got {device_leaf_delta}"
        );
        assert_eq!(
            fi.oom_after_d2h_coeffs_device_leaves_hits, 0,
            "expected zero device_leaves fault hits in host-leaves mode"
        );
    }
    assert_eq!(after.oom_retries, before.oom_retries + 1);
    assert_eq!(after.oom_fallbacks, before.oom_fallbacks);
    assert!(after.gpu_commits >= before.gpu_commits + 3);
    assert_eq!(after.gpu_errors, 0);
    assert_eq!(after.quarantined, 0);
    assert_eq!(after.pool_free, after.pool_size);

    println!(
        "[FAULT_HIT] kind=oom_after_d2h_coeffs mode={} hits={} device_leaves_hits={} oom_retries={} oom_fallbacks={} device_leaf_commits={} gpu_commits={} gpu_errors={} quarantined={} pool_free={}/{} verify=ok",
        if expect_device_leaves { "device_leaves" } else { "host_leaves" },
        fi.oom_after_d2h_coeffs_hits,
        fi.oom_after_d2h_coeffs_device_leaves_hits,
        after.oom_retries - before.oom_retries,
        after.oom_fallbacks - before.oom_fallbacks,
        device_leaf_delta,
        after.gpu_commits - before.gpu_commits,
        after.gpu_errors,
        after.quarantined,
        after.pool_free,
        after.pool_size,
    );
}

#[cfg(feature = "gpu-fault-injection")]
#[test]
fn fault_injection_oom_after_d2h_coeffs_host_values_matches_reference() {
    let Some(mode) = resolve_gpu_mode_for_parent() else {
        eprintln!("skipping GPU fault-injection test (oom_after_d2h_coeffs host-values): no GPU visible and PSY_REQUIRE_GPU!=1");
        return;
    };
    let stdout = run_isolated_gpu_child_with_env(
        "fault_injection_oom_after_d2h_coeffs_host_values_child",
        &mode,
        &[
            ("PLONKY2_GPU", "full"),
            ("PLONKY2_GPU_DEVICE_LEAVES", "0"),
            ("PLONKY2_GPU_FAULT", "oom_after_d2h_coeffs"),
            ("PLONKY2_GPU_FAULT_COUNT", "1"),
            ("PLONKY2_GPU_FAULT_DEFER_ARM", "1"),
        ],
        &[
            "PLONKY2_GPU_MERKLE",
            "PLONKY2_GPU_LDE",
            "PLONKY2_GPU_LEAF_LEASE",
            "PLONKY2_GPU_DEVICE_DIGESTS",
            "PLONKY2_GPU_FAULT_RESTAGE_FAIL",
        ],
    );
    assert!(
        stdout.contains("[FAULT_HIT] kind=oom_after_d2h_coeffs_host_values "),
        "missing [FAULT_HIT] line in child stdout"
    );
}

#[cfg(feature = "gpu-fault-injection")]
#[test]
fn fault_injection_oom_after_d2h_coeffs_host_values_child() {
    if std::env::var("PLONKY2_GPU_PIPELINE_CHILD").ok().as_deref()
        != Some("fault_injection_oom_after_d2h_coeffs_host_values_child")
    {
        return;
    }

    use plonky2::fri::oracle::PolynomialBatch;
    use plonky2::field::polynomial::PolynomialValues;

    let lg_n = 12usize;
    let n = 1usize << lg_n;
    let cols = 16usize;
    let rate_bits = 3usize;
    let cap_height = 4usize;

    let values: Vec<PolynomialValues<F>> = (0..cols)
        .map(|col| {
            PolynomialValues::new(
                (0..n)
                    .map(|row| F::from_canonical_u64(((col as u64 + 1) * 1_000_003 + row as u64 * 97 + 17) % 1_000_000_007))
                    .collect(),
            )
        })
        .collect();

    // Baseline commitment with fault injection still disarmed.
    let expected = PolynomialBatch::<F, C, D>::from_values(values.clone(), rate_bits, false, cap_height, &mut Default::default(), None)
        .expect("baseline HostValues commitment must succeed");

    let before = plonky2::gpu::stats();
    plonky2::gpu::arm_fault_injection();
    let retried = PolynomialBatch::<F, C, D>::from_values(values, rate_bits, false, cap_height, &mut Default::default(), None)
        .expect("OOM retry on HostValues commitment must succeed");

    let fi = plonky2::gpu::fault_injection_stats();
    let after = plonky2::gpu::stats();
    assert_eq!(fi.oom_after_d2h_coeffs_hits, 1);
    assert_eq!(fi.oom_restage_error_hits, 0);
    assert_eq!(after.oom_retries, before.oom_retries + 1);
    assert_eq!(after.oom_fallbacks, before.oom_fallbacks);
    assert_eq!(after.gpu_commits, before.gpu_commits + 1);
    assert_eq!(after.gpu_errors, 0);
    assert_eq!(after.quarantined, 0);
    assert_eq!(retried.merkle_tree.cap, expected.merkle_tree.cap, "Merkle cap after HostValues OOM retry must match baseline");
    assert_eq!(retried.polynomials, expected.polynomials, "Interpolated coefficients after HostValues OOM retry must match baseline");

    println!(
        "[FAULT_HIT] kind=oom_after_d2h_coeffs_host_values hits={} oom_retries={} oom_fallbacks={} gpu_commits={} cap_eq=true coeffs_eq=true",
        fi.oom_after_d2h_coeffs_hits,
        after.oom_retries - before.oom_retries,
        after.oom_fallbacks - before.oom_fallbacks,
        after.gpu_commits - before.gpu_commits,
    );
}

#[cfg(feature = "gpu-fault-injection")]
#[test]
fn fault_injection_oom_restage_error_falls_back_to_cpu() {
    let Some(mode) = resolve_gpu_mode_for_parent() else {
        eprintln!("skipping GPU fault-injection test (oom_restage_error): no GPU visible and PSY_REQUIRE_GPU!=1");
        return;
    };
    let stdout = run_isolated_gpu_child_with_env(
        "fault_injection_oom_restage_error_child",
        &mode,
        &[
            ("PLONKY2_GPU", "full"),
            ("PLONKY2_GPU_DEVICE_LEAVES", "0"),
            ("PLONKY2_GPU_FAULT", "oom_after_d2h_coeffs"),
            ("PLONKY2_GPU_FAULT_COUNT", "1"),
            ("PLONKY2_GPU_FAULT_RESTAGE_FAIL", "1"),
            ("PLONKY2_GPU_FAULT_DEFER_ARM", "1"),
        ],
        &[
            "PLONKY2_GPU_MERKLE",
            "PLONKY2_GPU_LDE",
            "PLONKY2_GPU_LEAF_LEASE",
            "PLONKY2_GPU_DEFER_COEFFS",
        ],
    );
    assert!(
        stdout.contains("[FAULT_HIT] kind=oom_restage_error "),
        "missing [FAULT_HIT] line in child stdout"
    );
}

#[cfg(feature = "gpu-fault-injection")]
#[test]
fn fault_injection_oom_restage_error_child() {
    if std::env::var("PLONKY2_GPU_PIPELINE_CHILD").ok().as_deref() != Some("fault_injection_oom_restage_error_child") {
        return;
    }

    let (data, inputs) = build_poseidon_circuit(false, 80);
    let before = plonky2::gpu::stats();
    plonky2::gpu::arm_fault_injection();

    let mut pw = PartialWitness::new();
    for (i, &t) in inputs.iter().enumerate() {
        pw.set_target(t, F::from_canonical_u64(53 + i as u64)).unwrap();
    }
    let proof = data.prove(pw).expect("restage OOM must safely fall back to CPU");
    data.verify(proof).expect("CPU fallback proof after restage OOM must verify");

    let fi = plonky2::gpu::fault_injection_stats();
    let after = plonky2::gpu::stats();
    assert_eq!(fi.oom_after_d2h_coeffs_hits, 1);
    assert_eq!(fi.oom_restage_error_hits, 1);
    assert_eq!(after.oom_retries, before.oom_retries, "must not retry GPU run when restage fails");
    assert_eq!(after.oom_fallbacks, before.oom_fallbacks + 1);
    assert_eq!(after.gpu_errors, 0);
    assert_eq!(after.quarantined, 0);
    assert_eq!(after.pool_free, after.pool_size);

    println!(
        "[FAULT_HIT] kind=oom_restage_error hits={} restage_hits={} oom_retries={} oom_fallbacks={} gpu_errors={} quarantined={} pool_free={}/{} verify=ok",
        fi.oom_after_d2h_coeffs_hits,
        fi.oom_restage_error_hits,
        after.oom_retries - before.oom_retries,
        after.oom_fallbacks - before.oom_fallbacks,
        after.gpu_errors,
        after.quarantined,
        after.pool_free,
        after.pool_size,
    );
}
