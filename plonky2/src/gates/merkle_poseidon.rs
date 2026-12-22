//! Opt-in Merkle compression with independent extension and base arithmetic.
#[cfg(not(feature = "std"))]
use alloc::{
    string::{String, ToString},
    vec,
    vec::Vec,
};
use core::marker::PhantomData;
use core::ops::Range;

use crate::field::extension::Extendable;
use crate::field::types::Field;
use crate::gates::arithmetic_base::ArithmeticGate;
use crate::gates::arithmetic_extension::ArithmeticExtensionGate;
use crate::gates::gate::Gate;
use crate::gates::poseidon::{
    PoseidonGate, PoseidonGenerator, POSEIDON_CONSTRAINTS, POSEIDON_WIRES,
};
use crate::gates::util::StridedConstraintConsumer;
use crate::hash::hash_types::{HashOutTarget, RichField, NUM_HASH_OUT_ELTS};
use crate::hash::poseidon::SPONGE_WIDTH;
use crate::iop::ext_target::ExtensionTarget;
use crate::iop::generator::{SimpleGenerator, WitnessGeneratorRef};
use crate::iop::target::{BoolTarget, Target};
use crate::plonk::circuit_builder::CircuitBuilder;
use crate::plonk::circuit_data::CommonCircuitData;
use crate::plonk::vars::{
    EvaluationTargets, EvaluationVars, EvaluationVarsBase, EvaluationVarsBaseBatch,
};
use crate::util::serialization::{Buffer, IoResult};

// Keep this layout in sync with G_MERKLE_POSEIDON in cuda/quotient.cu.
pub(super) const CHILDREN: Range<usize> = SPONGE_WIDTH..SPONGE_WIDTH + 2 * NUM_HASH_OUT_ELTS;
pub(super) const DIGEST: Range<usize> = CHILDREN.end..CHILDREN.end + NUM_HASH_OUT_ELTS;
const SWAP: usize = 2 * SPONGE_WIDTH;
const HASH_CONSTRAINTS: usize = POSEIDON_CONSTRAINTS - SPONGE_WIDTH + NUM_HASH_OUT_ELTS;
const ARITH_CONSTRAINTS: usize = 3;
pub(crate) const BASE_SLOT: usize = 2;
const X: usize = ArithmeticGate::wire_ith_multiplicand_0(BASE_SLOT);
const Y: usize = ArithmeticGate::wire_ith_multiplicand_1(BASE_SLOT);
const Z: usize = ArithmeticGate::wire_ith_addend(BASE_SLOT);
const OUT: usize = ArithmeticGate::wire_ith_output(BASE_SLOT);
const _: () = assert!(OUT + 1 == CHILDREN.start && DIGEST.end == SWAP);

#[derive(Debug, Default)]
pub(crate) struct MerklePoseidonRows {
    pub hash: Range<usize>,
    pub extension: Range<usize>,
    pub base: Range<usize>,
}

impl<F: RichField + Extendable<D>, const D: usize> CircuitBuilder<F, D> {
    /// Reserve rows for Poseidon Merkle paths. Each also holds one extension
    /// operation and one x*y+z. Excess operations use the original gates.
    pub fn reserve_merkle_poseidon_rows(&mut self, count: usize) {
        assert_eq!(D, 2);
        assert!(self.config.num_routed_wires > SWAP);
        self.finish_merkle_poseidon_rows();
        let start = self.num_gates();
        for _ in 0..count {
            self.add_gate(MerklePoseidonGate, vec![]);
        }
        let rows = start..self.num_gates();
        self.merkle_poseidon_rows = MerklePoseidonRows {
            hash: rows.clone(),
            extension: rows.clone(),
            base: rows,
        };
    }

    pub(crate) fn finish_merkle_poseidon_rows(&mut self) {
        let rows = core::mem::take(&mut self.merkle_poseidon_rows);
        for (unused, inputs) in [
            (rows.hash, CHILDREN),
            (
                rows.extension,
                0..ArithmeticExtensionGate::<2>::wires_ith_output(0).start,
            ),
            (rows.base, X..OUT),
        ] {
            for row in unused {
                let zero = self.zero();
                for column in inputs.clone() {
                    self.connect(zero, Target::wire(row, column));
                }
                if inputs == CHILDREN {
                    self.connect(zero, Target::wire(row, SWAP));
                }
            }
        }
    }

    pub(crate) fn merkle_poseidon(
        &mut self,
        left: HashOutTarget,
        right: HashOutTarget,
        swap: BoolTarget,
    ) -> HashOutTarget {
        let row = self.merkle_poseidon_rows.hash.next().unwrap();
        for (i, input) in left.elements.into_iter().chain(right.elements).enumerate() {
            self.connect(input, Target::wire(row, CHILDREN.start + i));
        }
        self.connect(swap.target, Target::wire(row, SWAP));
        HashOutTarget {
            elements: core::array::from_fn(|i| Target::wire(row, DIGEST.start + i)),
        }
    }
}

/// 0..8 extension arithmetic, 8..12 base arithmetic, 12..20 children,
/// 20..24 digest. Swap, deltas and all S-box wires keep their usual indices.
#[derive(Clone, Copy, Debug, Default)]
pub struct MerklePoseidonGate;

fn poseidon_wires<T: Copy>(wires: &[T], zero: T) -> [T; POSEIDON_WIRES] {
    let mut full = [zero; POSEIDON_WIRES];
    full[..CHILDREN.len()].copy_from_slice(&wires[CHILDREN]);
    full[SPONGE_WIDTH..SPONGE_WIDTH + NUM_HASH_OUT_ELTS].copy_from_slice(&wires[DIGEST]);
    full[SWAP..].copy_from_slice(&wires[SWAP..POSEIDON_WIRES]);
    full
}

impl MerklePoseidonGate {
    /// Share only unfiltered residuals. This identity holds at arbitrary
    /// evaluation points, including points outside the witness domain.
    pub(crate) fn from_poseidon_batch<F: RichField + Extendable<D>, const D: usize>(
        vars: EvaluationVarsBaseBatch<F>,
        ordinary: &[F],
    ) -> Vec<F> {
        assert_eq!(D, 2);
        let n = vars.len();
        let outputs = HASH_CONSTRAINTS - NUM_HASH_OUT_ELTS;
        let mut result = ordinary[..(HASH_CONSTRAINTS + ARITH_CONSTRAINTS) * n].to_vec();
        for (i, row) in vars.iter().enumerate() {
            let prefix = PoseidonGate::<F, D>::merkle_input_constraints(row);
            for (j, value) in prefix.into_iter().enumerate() {
                result[j * n + i] = value;
            }
            // The ordinary residual is state[j] - wire[12+j]. The digest
            // moves to 20..24. The final state itself is identical.
            for j in 0..NUM_HASH_OUT_ELTS {
                result[(outputs + j) * n + i] +=
                    row.local_wires[SPONGE_WIDTH + j] - row.local_wires[DIGEST.start + j];
            }
        }
        Self::finish_batch::<F, D>(vars, result)
    }

    fn arithmetic_constraints<F: RichField + Extendable<D>, const D: usize>(
        vars: EvaluationVarsBase<F>,
    ) -> [F; ARITH_CONSTRAINTS] {
        let mut result = [F::ZERO; ARITH_CONSTRAINTS];
        ArithmeticExtensionGate::<D> { num_ops: 1 }
            .eval_unfiltered_base_one(vars, StridedConstraintConsumer::new(&mut result[..2], 1, 0));
        let w = vars.local_wires;
        result[2] = w[OUT] - (w[X] * w[Y] + w[Z]);
        result
    }

    fn finish_batch<F: RichField + Extendable<D>, const D: usize>(
        vars: EvaluationVarsBaseBatch<F>,
        mut constraints: Vec<F>,
    ) -> Vec<F> {
        let n = vars.len();
        let start = HASH_CONSTRAINTS * n;
        constraints.truncate(start + ARITH_CONSTRAINTS * n);
        for (i, row) in vars.iter().enumerate() {
            let values = Self::arithmetic_constraints::<F, D>(row);
            for (j, value) in values.into_iter().enumerate() {
                constraints[start + j * n + i] = value;
            }
        }
        constraints
    }
}

impl<F: RichField + Extendable<D>, const D: usize> Gate<F, D> for MerklePoseidonGate {
    fn id(&self) -> String {
        "MerklePoseidonGate".to_string()
    }

    fn serialize(&self, _: &mut Vec<u8>, _: &CommonCircuitData<F, D>) -> IoResult<()> {
        Ok(())
    }

    fn deserialize(_: &mut Buffer, _: &CommonCircuitData<F, D>) -> IoResult<Self> {
        if D != 2 {
            return Err(crate::util::serialization::IoError);
        }
        Ok(Self)
    }

    fn eval_unfiltered(&self, vars: EvaluationVars<F, D>) -> Vec<F::Extension> {
        assert_eq!(D, 2);
        let wires = poseidon_wires(vars.local_wires, F::Extension::ZERO);
        let mut constraints =
            PoseidonGate::<F, D>::new().eval_unfiltered_outputs::<4>(EvaluationVars {
                local_wires: &wires,
                ..vars
            });
        constraints.extend(ArithmeticExtensionGate::<D> { num_ops: 1 }.eval_unfiltered(vars));
        let w = vars.local_wires;
        constraints.push(w[OUT] - (w[X] * w[Y] + w[Z]));
        constraints
    }

    fn eval_unfiltered_base_one(
        &self,
        vars: EvaluationVarsBase<F>,
        mut yield_constr: StridedConstraintConsumer<F>,
    ) {
        assert_eq!(D, 2);
        let inputs: [F; POSEIDON_WIRES] = core::array::from_fn(|i| vars.local_wires[i]);
        let wires = poseidon_wires(&inputs, F::ZERO);
        let batch = EvaluationVarsBaseBatch::new(1, &[], &wires, vars.public_inputs_hash);
        let mut hash = [F::ZERO; POSEIDON_CONSTRAINTS];
        PoseidonGate::<F, D>::new().eval_unfiltered_base_one(
            batch.view(0),
            StridedConstraintConsumer::new(&mut hash, 1, 0),
        );
        yield_constr.many(hash[..HASH_CONSTRAINTS].iter().copied());
        yield_constr.many(Self::arithmetic_constraints::<F, D>(vars));
    }

    fn eval_unfiltered_base_batch(&self, vars: EvaluationVarsBaseBatch<F>) -> Vec<F> {
        assert_eq!(D, 2);
        let n = vars.len();
        if n == 0 {
            return Vec::new();
        }
        // Keep the constraint-major layout. The regular gate handles SIMD packs
        // and any scalar tail with the same field-specific MDS implementation.
        let mut wires = vec![F::ZERO; POSEIDON_WIRES * n];
        wires[..CHILDREN.len() * n]
            .copy_from_slice(&vars.local_wires[CHILDREN.start * n..CHILDREN.end * n]);
        wires[SPONGE_WIDTH * n..(SPONGE_WIDTH + NUM_HASH_OUT_ELTS) * n]
            .copy_from_slice(&vars.local_wires[DIGEST.start * n..DIGEST.end * n]);
        wires[SWAP * n..].copy_from_slice(&vars.local_wires[SWAP * n..POSEIDON_WIRES * n]);
        let batch = EvaluationVarsBaseBatch::new(n, &[], &wires, vars.public_inputs_hash);
        let constraints = PoseidonGate::<F, D>::new().eval_unfiltered_base_batch(batch);
        Self::finish_batch::<F, D>(vars, constraints)
    }

    fn eval_unfiltered_circuit(
        &self,
        builder: &mut CircuitBuilder<F, D>,
        vars: EvaluationTargets<D>,
    ) -> Vec<ExtensionTarget<D>> {
        assert_eq!(D, 2);
        let wires = poseidon_wires(vars.local_wires, builder.zero_extension());
        let mut constraints = PoseidonGate::<F, D>::new().eval_unfiltered_circuit_outputs::<4>(
            builder,
            EvaluationTargets {
                local_wires: &wires,
                ..vars
            },
        );
        constraints.extend(
            ArithmeticExtensionGate::<D> { num_ops: 1 }.eval_unfiltered_circuit(builder, vars),
        );
        let w = vars.local_wires;
        let result = builder.mul_add_extension(w[X], w[Y], w[Z]);
        constraints.push(builder.sub_extension(w[OUT], result));
        constraints
    }

    fn generators(&self, row: usize, constants: &[F]) -> Vec<WitnessGeneratorRef<F, D>> {
        assert_eq!(D, 2);
        let mut generators = ArithmeticExtensionGate::<D> { num_ops: 1 }.generators(row, constants);
        // Slot 2 uses wires 8..12. Its coefficients are always one.
        let mut base = ArithmeticGate {
            num_ops: BASE_SLOT + 1,
        }
        .generators(row, &[F::ONE, F::ONE]);
        generators.push(base.pop().unwrap());
        let hash = PoseidonGenerator::<F, D, true> {
            row,
            _phantom: PhantomData,
        };
        generators.push(WitnessGeneratorRef::new(hash.adapter()));
        generators
    }

    fn num_wires(&self) -> usize {
        POSEIDON_WIRES
    }
    fn num_constants(&self) -> usize {
        2
    }
    fn degree(&self) -> usize {
        7
    }
    fn num_constraints(&self) -> usize {
        HASH_CONSTRAINTS + ARITH_CONSTRAINTS
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::goldilocks_field::GoldilocksField as F;
    use crate::gates::gate_testing::{test_eval_fns, test_low_degree};
    use crate::plonk::config::PoseidonGoldilocksConfig as C;

    #[test]
    fn merkle_poseidon_evaluation() -> anyhow::Result<()> {
        test_low_degree::<F, _, 2>(MerklePoseidonGate);
        test_eval_fns::<F, C, _, 2>(MerklePoseidonGate)
    }

    #[test]
    fn merkle_poseidon_batch_matches_extension_evaluation() {
        use crate::field::extension::FieldExtension;
        use crate::field::types::Sample;
        use crate::gates::gate::GateRef;
        use crate::hash::hash_types::HashOut;
        use crate::plonk::circuit_data::CircuitConfig;
        use crate::plonk::vanishing_poly::{
            evaluate_gate_constraints, evaluate_gate_constraints_base_batch,
            evaluate_gate_constraints_with_pair, PoseidonPair,
        };

        type E = <F as Extendable<2>>::Extension;
        let mut builder = CircuitBuilder::<F, 2>::new(CircuitConfig::standard_recursion_config());
        builder.reserve_merkle_poseidon_rows(1);
        builder.add_gate_to_gate_set(GateRef::new(PoseidonGate::<F, 2>::new()));
        let common = builder.build::<C>().common;
        let hash = HashOut::rand();
        for n in [1, 3, 4, 7, 8, 9, 32, 37] {
            let wires = F::rand_vec(common.config.num_wires * n);
            let constants = F::rand_vec(common.num_constants * n);
            let batch = EvaluationVarsBaseBatch::new(n, &constants, &wires, &hash);
            let pair = PoseidonPair::find(&common).expect("both Poseidon gates");
            let filtered = evaluate_gate_constraints_with_pair(&common, batch, Some(pair));
            assert_eq!(
                filtered,
                evaluate_gate_constraints_base_batch(&common, batch)
            );
            #[cfg(all(feature = "runtime-simd", target_arch = "x86_64", not(feature = "cuda")))]
            {
                use crate::field::runtime::Packing;
                for packing in [Packing::avx2(), Packing::avx512()].into_iter().flatten() {
                    let mut packed = batch;
                    packed.packing = Some(packing);
                    assert_eq!(
                        filtered,
                        evaluate_gate_constraints_with_pair(&common, packed, Some(pair)),
                        "paired Poseidon width={} n={n}",
                        packing.width()
                    );
                }
            }
            let mut raw = batch;
            let offset = common.selectors_info.num_selectors() + common.num_lookup_selectors;
            raw.remove_prefix(offset);
            let full = PoseidonGate::<F, 2>::new().eval_unfiltered_base_batch(raw);
            let shared = MerklePoseidonGate::from_poseidon_batch::<F, 2>(raw, &full);
            let direct = <MerklePoseidonGate as Gate<F, 2>>::eval_unfiltered_base_batch(
                &MerklePoseidonGate,
                raw,
            );
            assert_eq!(shared, direct);
            let mut scalar = vec![F::ZERO; direct.len()];
            for (i, row) in batch.iter().enumerate() {
                <MerklePoseidonGate as Gate<F, 2>>::eval_unfiltered_base_one(
                    &MerklePoseidonGate,
                    raw.view(i),
                    StridedConstraintConsumer::new(&mut scalar, n, i),
                );
                let w: Vec<E> = row
                    .local_wires
                    .iter()
                    .map(|&v| <E as FieldExtension<2>>::from_basefield(v))
                    .collect();
                let c: Vec<E> = row
                    .local_constants
                    .iter()
                    .map(|&v| <E as FieldExtension<2>>::from_basefield(v))
                    .collect();
                let mut vars = EvaluationVars {
                    local_wires: &w,
                    local_constants: &c,
                    public_inputs_hash: &hash,
                };
                for (j, value) in evaluate_gate_constraints(&common, vars)
                    .into_iter()
                    .enumerate()
                {
                    assert_eq!(
                        value,
                        <E as FieldExtension<2>>::from_basefield(filtered[j * n + i])
                    );
                }
                vars.remove_prefix(offset);
                let expected =
                    <MerklePoseidonGate as Gate<F, 2>>::eval_unfiltered(&MerklePoseidonGate, vars);
                assert_eq!(expected.len() * n, direct.len());
                for (j, value) in expected.into_iter().enumerate() {
                    assert_eq!(
                        value,
                        <E as FieldExtension<2>>::from_basefield(direct[j * n + i])
                    );
                }
            }
            assert_eq!(scalar, direct);
        }
    }

    #[test]
    fn merkle_poseidon_round_trip() -> anyhow::Result<()> {
        use crate::hash::hash_types::HashOut;
        use crate::hash::poseidon::PoseidonHash;
        use crate::iop::witness::{PartialWitness, WitnessWrite};
        use crate::plonk::circuit_data::{CircuitConfig, CircuitData};
        use crate::plonk::config::Hasher;
        use crate::util::serialization::{DefaultGateSerializer, DefaultGeneratorSerializer};

        for count in [0, 1, 3] {
            let mut builder =
                CircuitBuilder::<F, 2>::new(CircuitConfig::standard_recursion_config());
            builder.reserve_merkle_poseidon_rows(count);
            let left = builder.add_virtual_hash();
            let right = builder.add_virtual_hash();
            let x = ExtensionTarget([left.elements[0], left.elements[1]]);
            let y = ExtensionTarget([right.elements[0], right.elements[1]]);
            let z = ExtensionTarget([left.elements[2], right.elements[3]]);
            let ext = builder.arithmetic_extension(F::TWO, F::NEG_ONE, x, y, z);
            let product = builder.mul(left.elements[1], right.elements[2]);
            let sum = builder.add(left.elements[3], right.elements[0]);
            let zero = builder.zero();
            for swap in [false, true] {
                let bit = builder.constant_bool(swap);
                let digest = builder.merkle_parent::<PoseidonHash>(left, right, bit, zero);
                builder.register_public_inputs(&digest.elements);
            }
            builder.register_public_inputs(&ext.0);
            builder.register_public_inputs(&[product, sum]);
            let data = builder.build::<C>();
            let generators = DefaultGeneratorSerializer::<C, 2>::default();
            let bytes = data.to_bytes(&DefaultGateSerializer, &generators).unwrap();
            let restored =
                CircuitData::<F, C, 2>::from_bytes(&bytes, &DefaultGateSerializer, &generators)
                    .unwrap();
            let a = HashOut {
                elements: [2, 3, 5, 7].map(F::from_canonical_u64),
            };
            let b = HashOut {
                elements: [11, 13, 17, 19].map(F::from_canonical_u64),
            };
            let mut pw = PartialWitness::new();
            pw.set_hash_target(left, a)?;
            pw.set_hash_target(right, b)?;
            let proof = restored.prove(pw)?;
            let mut expected = PoseidonHash::two_to_one(a, b).elements.to_vec();
            expected.extend(PoseidonHash::two_to_one(b, a).elements);
            use crate::field::extension::FieldExtension;
            let [x, y, z] = [[2, 3], [11, 13], [5, 19]].map(|v| {
                <F as Extendable<2>>::Extension::from_basefield_array(v.map(F::from_canonical_u64))
            });
            let coefficients: [F; 2] = (x * y + x * y - z).to_basefield_array();
            expected.extend(coefficients);
            expected.extend([51, 18].map(F::from_canonical_u64));
            assert_eq!(proof.public_inputs, expected);
            data.verify(proof)?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "merkle_poseidon_tests.rs"]
mod witness_tests;
