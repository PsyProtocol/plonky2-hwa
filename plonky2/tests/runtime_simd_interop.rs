//! Build the library without cfg(test), so the unchecked release path is exercised.
//! check_cpu.sh exchanges serialized proofs across separate Cargo feature builds.
#![cfg(all(feature = "std", target_arch = "x86_64", not(feature = "cuda")))]

use plonky2::field::goldilocks_field::GoldilocksField as F;
use plonky2::field::types::Field;
use plonky2::gates::merkle_poseidon::MerklePoseidonGate;
use plonky2::gates::noop::NoopGate;
use plonky2::gates::poseidon::PoseidonGate;
use plonky2::hash::hash_types::HashOut;
use plonky2::hash::merkle_proofs::MerkleProofTarget;
use plonky2::hash::poseidon::PoseidonHash;
use plonky2::iop::witness::{PartialWitness, WitnessWrite};
use plonky2::plonk::circuit_builder::CircuitBuilder;
use plonky2::plonk::circuit_data::CircuitConfig;
use plonky2::plonk::config::{Hasher, PoseidonGoldilocksConfig};
use plonky2::plonk::proof::ProofWithPublicInputs;

#[test]
fn exchange_proofs() -> anyhow::Result<()> {
    let width = <PoseidonHash as Hasher<F>>::batch_width();
    // Check the release path independently of the dispatcher's own selection.
    #[cfg(feature = "runtime-simd")]
    {
        let expected = if !is_x86_feature_detected!("avx2") {
            1
        } else if is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512dq")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512cd")
            && is_x86_feature_detected!("avx512vl")
        {
            8
        } else {
            4
        };
        assert_eq!(width, expected);
    }
    if let Ok(expected) = std::env::var("PLONKY2_TEST_WIDTH") {
        assert_eq!(width, expected.parse::<usize>()?);
    }
    eprintln!("Merkle batch width {width}");
    let mut builder = CircuitBuilder::<F, 2>::new(CircuitConfig::standard_recursion_config());
    // One reservation for a two-level path exercises both gate types.
    builder.reserve_merkle_poseidon_rows(1);
    let x = builder.add_virtual_target();
    let y = builder.square(x);
    builder.register_public_input(y);
    let leaf = builder.add_virtual_hash();
    let root = builder.add_virtual_hash();
    let hash = |x| HashOut {
        elements: [x, x + 1, x + 2, x + 3].map(F::from_canonical_u64),
    };
    let siblings = [hash(11), hash(21)];
    let path = MerkleProofTarget {
        siblings: siblings.map(|h| builder.constant_hash(h)).to_vec(),
    };
    let bits = [builder.constant_bool(true), builder.constant_bool(false)];
    builder.verify_merkle_proof::<PoseidonHash>(leaf.elements.to_vec(), &bits, root, &path);
    builder.register_public_inputs(&root.elements);
    for _ in 0..64 {
        builder.add_gate(NoopGate, vec![]);
    }
    let data = builder.build::<PoseidonGoldilocksConfig>();
    assert!(data
        .common
        .gates
        .iter()
        .any(|g| g.0.as_any().is::<MerklePoseidonGate>()));
    assert!(data
        .common
        .gates
        .iter()
        .any(|g| g.0.as_any().is::<PoseidonGate<F, 2>>()));
    let parent = PoseidonHash::two_to_one(siblings[0], hash(1));
    let expected_root = PoseidonHash::two_to_one(parent, siblings[1]);
    let mut pw = PartialWitness::new();
    pw.set_hash_target(leaf, hash(1))?;
    pw.set_hash_target(root, expected_root)?;
    pw.set_target(x, F::from_canonical_u64(7))?;
    let proof = data.prove(pw)?;
    let bytes = proof.to_bytes();
    data.verify(proof)?;
    let incoming = match std::env::var_os("PLONKY2_TEST_READ_PROOF") {
        Some(path) => std::fs::read(path)?,
        None => bytes.clone(),
    };
    let mut other = ProofWithPublicInputs::from_bytes(incoming, &data.common)?;
    assert_eq!(other.public_inputs[0], F::from_canonical_u64(49));
    assert_eq!(other.public_inputs[1..], expected_root.elements);
    data.verify(other.clone())?;
    for i in 0..other.public_inputs.len() {
        other.public_inputs[i] += F::ONE;
        assert!(data.verify(other.clone()).is_err());
        other.public_inputs[i] -= F::ONE;
    }
    if let Some(path) = std::env::var_os("PLONKY2_TEST_WRITE_PROOF") {
        std::fs::write(path, bytes)?;
    }
    Ok(())
}
