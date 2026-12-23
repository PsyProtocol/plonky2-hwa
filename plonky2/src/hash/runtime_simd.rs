//! CPU Poseidon Merkle dispatch and bit-exact differential tests.
use crate::field::goldilocks_field::GoldilocksField as G;
use crate::hash::hash_types::HashOut;

pub(super) mod x86 {
    use core::any::Any;

    use super::super::{hash_or_noop_batch_packed, two_to_one_batch_packed};
    use super::{HashOut, G};
    use crate::field::packed::PackedField;
    use crate::field::runtime::{Kernel, PackedOperation, Packing};
    use crate::hash::hash_types::RichField;

    pub(in crate::hash::poseidon) struct Kernels<F: RichField> {
        pub width: usize,
        leaves: Kernel<[Vec<F>], Vec<HashOut<F>>>,
        parents: Kernel<[HashOut<F>], Vec<HashOut<F>>>,
    }

    // Downcast the function table, never the input slices or hash outputs. Other
    // RichField implementations retain their usual compile-time packing.
    pub(in crate::hash::poseidon) fn kernels<F: RichField>() -> Option<&'static Kernels<F>> {
        static GOLDILOCKS: std::sync::OnceLock<Option<Kernels<G>>> = std::sync::OnceLock::new();
        let table = GOLDILOCKS.get_or_init(detect).as_ref()?;
        (table as &dyn Any).downcast_ref()
    }

    fn detect() -> Option<Kernels<G>> {
        let packing = Packing::detect();
        (packing.width() > 1).then(|| bind(packing))
    }

    pub(super) fn bind(packing: Packing) -> Kernels<G> {
        Kernels {
            width: packing.width(),
            leaves: packing.bind::<Leaves>(),
            parents: packing.bind::<Parents>(),
        }
    }

    #[cfg(any(test, feature = "runtime-simd-check"))]
    use crate::hash::poseidon::PoseidonHash;
    #[cfg(any(test, feature = "runtime-simd-check"))]
    use crate::plonk::config::Hasher;

    impl<F: RichField> Kernels<F> {
        pub(in crate::hash::poseidon) fn leaves(&self, rows: &[Vec<F>]) -> Vec<HashOut<F>> {
            let result = self.leaves.call(rows);
            #[cfg(any(test, feature = "runtime-simd-check"))]
            super::check(
                &result,
                rows.iter().map(|row| PoseidonHash::hash_or_noop(row)),
            );
            result
        }

        pub(in crate::hash::poseidon) fn parents(&self, hashes: &[HashOut<F>]) -> Vec<HashOut<F>> {
            let result = self.parents.call(hashes);
            #[cfg(any(test, feature = "runtime-simd-check"))]
            super::check(
                &result,
                hashes
                    .chunks_exact(2)
                    .map(|p| PoseidonHash::two_to_one(p[0], p[1])),
            );
            result
        }
    }

    struct Leaves;
    struct Parents;

    impl PackedOperation for Leaves {
        type Input = [Vec<G>];
        type Output = Vec<HashOut<G>>;

        #[inline(always)]
        fn run<P: PackedField<Scalar = G>>(input: &Self::Input) -> Self::Output {
            hash_or_noop_batch_packed::<G, P>(input)
        }
    }

    impl PackedOperation for Parents {
        type Input = [HashOut<G>];
        type Output = Vec<HashOut<G>>;

        #[inline(always)]
        fn run<P: PackedField<Scalar = G>>(input: &Self::Input) -> Self::Output {
            two_to_one_batch_packed::<G, P>(input)
        }
    }
}

/// Check every output before returning the batch to the tree builder.
/// Field equality identifies distinct representatives of the same residue.
/// Compare the raw limbs and keep witness-derived values out of panic messages.
#[cfg(any(test, feature = "runtime-simd-check"))]
fn check<F: crate::hash::hash_types::RichField>(
    hashes: &[HashOut<F>],
    reference: impl ExactSizeIterator<Item = HashOut<F>>,
) {
    assert_eq!(hashes.len(), reference.len(), "Merkle hash count mismatch");
    for (i, (actual, expected)) in hashes.iter().zip(reference).enumerate() {
        assert!(
            actual.elements.map(|x| x.to_noncanonical_u64())
                == expected.elements.map(|x| x.to_noncanonical_u64()),
            "Merkle hash mismatch at index {i}",
        );
    }
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    use super::*;
    use crate::field::types::Field;
    use crate::hash::merkle_proofs::verify_merkle_proof_to_cap;
    use crate::hash::merkle_tree::MerkleTree;
    use crate::hash::poseidon::PoseidonHash;
    use crate::hash::poseidon_goldilocks::packed_tests::random_raw_vec;
    use crate::plonk::config::Hasher;

    fn raw(digests: &[HashOut<G>]) -> Vec<[u64; 4]> {
        digests.iter().map(|h| h.elements.map(|x| x.0)).collect()
    }

    #[test]
    #[should_panic(expected = "Merkle hash mismatch at index 1")]
    fn checker_rejects_different_representatives_of_zero() {
        use crate::field::types::Field64;

        let zero = HashOut {
            elements: [G::ZERO; 4],
        };
        let mut altered = zero;
        altered.elements[3].0 = G::ORDER;
        assert_eq!(zero, altered);
        check(&[zero, altered], [zero, zero].into_iter());
    }

    #[test]
    #[should_panic(expected = "Merkle hash count mismatch")]
    fn checker_rejects_missing_output() {
        check(
            &[],
            core::iter::once(HashOut {
                elements: [G::ZERO; 4],
            }),
        );
    }

    #[test]
    fn all_supported_backends_match_scalar_bits() {
        let width = <PoseidonHash as Hasher<G>>::batch_width();
        assert_eq!(width, crate::field::runtime::Packing::detect().width());
        eprintln!("Poseidon batch width: {width}");
        let mut rng = ChaCha8Rng::seed_from_u64(0x1251_2026);
        for len in [0, 1, 4, 5, 7, 8, 9, 16, 17, 135] {
            let mut rows: Vec<_> = (0..18).map(|_| random_raw_vec(&mut rng, len)).collect();
            for count in [0, 1, 2, 4, 7, 8, 9, 16, 18] {
                let inputs = &rows[..count];
                let hashes: Vec<_> = inputs
                    .iter()
                    .map(|r| PoseidonHash::hash_or_noop(r))
                    .collect();
                let pairs = &hashes[..count / 2 * 2];
                let parents: Vec<_> = pairs
                    .chunks_exact(2)
                    .map(|p| PoseidonHash::two_to_one(p[0], p[1]))
                    .collect();
                assert_eq!(raw(&PoseidonHash::hash_or_noop_batch(inputs)), raw(&hashes));
                assert_eq!(raw(&PoseidonHash::two_to_one_batch(pairs)), raw(&parents));
                {
                    use crate::field::runtime::Packing;
                    for backend in [Packing::avx2(), Packing::avx512()].into_iter().flatten() {
                        let kernels = x86::bind(backend);
                        assert_eq!(raw(&kernels.leaves(inputs)), raw(&hashes));
                        assert_eq!(raw(&kernels.parents(pairs)), raw(&parents));
                    }
                }
            }
            rows[1].push(G::ONE);
            let expected: Vec<_> = rows.iter().map(|r| PoseidonHash::hash_or_noop(r)).collect();
            assert_eq!(
                raw(&PoseidonHash::hash_or_noop_batch(&rows)),
                raw(&expected)
            );
        }
    }

    #[test]
    fn verify_every_path_and_reject_changes() {
        let mut rng = ChaCha8Rng::seed_from_u64(0x512);
        let rows = (0..32).map(|_| random_raw_vec(&mut rng, 135)).collect();
        let tree = MerkleTree::<G, PoseidonHash>::new(rows, 2);
        for i in 0..32 {
            let mut proof = tree.prove(i);
            let mut row = tree.get(i).to_vec();
            verify_merkle_proof_to_cap(row.clone(), i, &tree.cap, &proof).unwrap();
            row[134] += G::ONE;
            assert!(verify_merkle_proof_to_cap(row, i, &tree.cap, &proof).is_err());
            proof.siblings[0].elements[0] += G::ONE;
            assert!(
                verify_merkle_proof_to_cap(tree.get(i).to_vec(), i, &tree.cap, &proof).is_err()
            );
        }
    }

    #[test]
    fn proof_round_trip_and_reject_individual_changes() -> anyhow::Result<()> {
        use crate::iop::witness::{PartialWitness, WitnessWrite};
        use crate::plonk::circuit_builder::CircuitBuilder;
        use crate::plonk::circuit_data::CircuitConfig;
        use crate::plonk::config::PoseidonGoldilocksConfig;
        use crate::plonk::proof::ProofWithPublicInputs;

        let mut builder = CircuitBuilder::<G, 2>::new(CircuitConfig::standard_recursion_config());
        let x = builder.add_virtual_target();
        let square = builder.square(x);
        builder.register_public_input(square);
        // Ensure the tree has complete vector groups below its cap.
        for _ in 0..64 {
            builder.add_gate(crate::gates::noop::NoopGate, vec![]);
        }
        let mut pw = PartialWitness::new();
        pw.set_target(x, G::from_canonical_u64(7))?;
        let data = builder.build::<PoseidonGoldilocksConfig>();
        let bytes = data.prove(pw)?.to_bytes();
        let mut proof = ProofWithPublicInputs::from_bytes(bytes, &data.common)?;
        assert_eq!(proof.public_inputs, vec![G::from_canonical_u64(49)]);
        data.verify(proof.clone())?;
        let mut changed = proof.clone();
        changed.public_inputs[0] += G::ONE;
        assert!(data.verify(changed).is_err());

        let mut changed = proof.clone();
        changed.proof.openings.wires[0] +=
            <G as crate::field::extension::Extendable<2>>::Extension::ONE;
        assert!(data.verify(changed).is_err());

        let mut changed = proof.clone();
        changed.proof.opening_proof.query_round_proofs[0]
            .initial_trees_proof
            .evals_proofs[1]
            .1
            .siblings[0]
            .elements[0] += G::ONE;
        assert!(data.verify(changed).is_err());

        proof.proof.wires_cap.0[0].elements[0] += G::ONE;
        assert!(data.verify(proof).is_err());
        Ok(())
    }
}

#[cfg(test)]
#[path = "runtime_simd_stress.rs"]
mod stress;
