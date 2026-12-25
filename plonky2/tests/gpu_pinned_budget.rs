//! The pinned output buffers the GPU backend keeps between commitments stay within their byte
//! budget, and give the same results as the CPU. Each scenario runs in its own process because
//! the backend reads its environment once.
#![cfg(feature = "cuda")]

use std::process::Command;

use plonky2::field::goldilocks_field::GoldilocksField;
use plonky2::field::polynomial::PolynomialValues;
use plonky2::field::types::Field;
use plonky2::fri::oracle::PolynomialBatch;
use plonky2::hash::poseidon::PoseidonHash;
use plonky2::iop::witness::{PartialWitness, WitnessWrite};
use plonky2::plonk::circuit_builder::CircuitBuilder;
use plonky2::plonk::circuit_data::CircuitConfig;
use plonky2::plonk::config::PoseidonGoldilocksConfig;
use plonky2::util::timing::TimingTree;

type F = GoldilocksField;
type C = PoseidonGoldilocksConfig;
const D: usize = 2;

const SCENARIO: &str = "PLONKY2_GPU_PINNED_BUDGET_SCENARIO";
const COLS: usize = 135;
const RATE_BITS: usize = 3;

fn commit_fingerprint() -> String {
    let n = 1usize << 12;
    let values = (0..COLS)
        .map(|col| {
            PolynomialValues::new((0..n).map(|row| F::from_canonical_u64((col * n + row) as u64)).collect())
        })
        .collect();
    let batch = PolynomialBatch::<F, C, D>::from_values(values, RATE_BITS, false, 4, &mut TimingTree::default(), None).expect("commitment");
    let leaf = batch.merkle_tree.leaves[12_345].to_vec();
    format!("{:?} {leaf:?}", batch.merkle_tree.cap)
}

/// Proves and verifies one circuit and returns the byte size of its wires commitment's leaves.
/// The prover draws random wire values, so two proofs never match byte for byte.
fn prove_and_verify() -> u64 {
    let mut builder = CircuitBuilder::<F, D>::new(CircuitConfig::standard_recursion_config());
    let inputs: Vec<_> = (0..4).map(|_| builder.add_virtual_target()).collect();
    let mut state = inputs.clone();
    for _ in 0..80 {
        state = builder.hash_n_to_hash_no_pad::<PoseidonHash>(state).elements.to_vec();
    }
    for _ in 0..4_000 {
        builder.add_gate(plonky2::gates::noop::NoopGate, vec![]);
    }
    builder.register_public_inputs(&state);
    let data = builder.build::<C>();

    let mut witness = PartialWitness::new();
    for (i, &target) in inputs.iter().enumerate() {
        witness.set_target(target, F::from_canonical_usize(100 + i)).unwrap();
    }
    let proof = data.prove(witness).expect("proof");
    data.verify(proof).expect("proof verifies");
    ((data.common.config.num_wires * data.common.degree() * 8) << RATE_BITS) as u64
}

#[test]
fn scenario_child() {
    let Ok(scenario) = std::env::var(SCENARIO) else {
        return;
    };
    match scenario.as_str() {
        "commit" => println!("FINGERPRINT={}", commit_fingerprint()),
        "commit_within_budget" => {
            println!("FINGERPRINT={}", commit_fingerprint());
            let stats = plonky2::gpu::stats();
            assert_eq!(stats.gpu_errors, 0);
            assert!(stats.gpu_commits > 0, "the commitment must run on the GPU");
            assert!(
                stats.pinned_bytes <= 1 << 20,
                "{} pinned bytes kept with a 1 MiB output buffer budget",
                stats.pinned_bytes
            );
            assert_eq!(stats.output_buffer_budget_bytes, 1 << 20);
            assert!(stats.idle_output_bytes <= 1 << 20);
            assert!(stats.pinned_allocs.growth.count > 0);
            assert!(stats.pinned_frees.over_budget.count > 0, "the budget must free buffers");
            assert!(stats.pinned_frees.over_budget.bytes > 0 && stats.pinned_frees.over_budget.ns > 0);
            commit_fingerprint();
            let again = plonky2::gpu::stats();
            let refills = again.pinned_allocs.over_budget;
            assert!(refills.count > 0, "the next commitment reallocates what the budget freed");
            assert!(refills.bytes > 0 && refills.ns > 0);
            assert_eq!(again.pinned_allocs.lease_refused.count, 0);
        }
        "prove_with_refused_leases" => {
            let leaf_bytes = prove_and_verify();
            println!("FINGERPRINT=verified");
            let stats = plonky2::gpu::stats();
            assert_eq!(stats.gpu_errors, 0);
            assert!(stats.leases_refused > 0, "a 1 byte leaf pool must refuse leases");
            assert!(
                stats.pinned_bytes < leaf_bytes,
                "{} pinned bytes kept after refused leases; one leaf buffer is {leaf_bytes}",
                stats.pinned_bytes
            );
            assert!(stats.pinned_frees.lease_refused.count > 0);
            prove_and_verify();
            let again = plonky2::gpu::stats();
            assert!(again.pinned_allocs.lease_refused.count > 0, "the next proof reallocates the leaf buffer");
            assert!(again.pinned_allocs.lease_refused.bytes > 0);
            assert_eq!(again.pinned_frees.over_budget.count, 0);
        }
        other => panic!("unknown scenario {other}"),
    }
}

fn run_scenario(scenario: &str, env: &[(&str, &str)]) -> String {
    let out = Command::new(std::env::current_exe().expect("test executable"))
        .env(SCENARIO, scenario)
        .envs(env.iter().copied())
        .args(["--exact", "scenario_child", "--nocapture"])
        .output()
        .expect("spawn scenario");
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(
        out.status.success(),
        "scenario {scenario} failed:\n{stdout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    stdout
        .lines()
        .find_map(|line| line.split_once("FINGERPRINT=").map(|(_, f)| f.to_string()))
        .expect("scenario prints a fingerprint")
}

fn gpu_tests_enabled() -> bool {
    let enabled = std::env::var("PSY_REQUIRE_GPU").ok().as_deref() == Some("1");
    if !enabled {
        eprintln!("skipping GPU test: PSY_REQUIRE_GPU!=1");
    }
    enabled
}

#[test]
fn idle_output_buffers_stay_within_the_byte_budget() {
    if !gpu_tests_enabled() {
        return;
    }
    let cpu = run_scenario("commit", &[("PLONKY2_GPU", "0")]);
    let gpu = run_scenario(
        "commit_within_budget",
        &[
            ("PLONKY2_GPU", "1"),
            ("PLONKY2_GPU_MIN_LDE_ROWS", "1"),
            ("PLONKY2_GPU_CANON_OUTSIDE_LOCK", "1"),
            ("PLONKY2_GPU_OUTPUT_BUFFER_BYTES", "1048576"),
        ],
    );
    assert_eq!(gpu, cpu);
}

#[test]
fn refused_leases_do_not_grow_the_kept_buffers() {
    if !gpu_tests_enabled() {
        return;
    }
    run_scenario(
        "prove_with_refused_leases",
        &[
            ("PLONKY2_GPU", "1"),
            ("PLONKY2_GPU_MIN_LDE_ROWS", "1"),
            ("PLONKY2_GPU_LEAF_LEASE", "1"),
            ("PLONKY2_GPU_LEAF_POOL_BYTES", "1"),
            ("PLONKY2_GPU_OUTPUT_BUFFER_BYTES", "1099511627776"),
        ],
    );
}
