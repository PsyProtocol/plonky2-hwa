//! Check the concrete wire and residual indices used in MerklePoseidonGate.lean.
use super::*;
use crate::field::extension::FieldExtension;
use crate::field::goldilocks_field::GoldilocksField as F;
use crate::field::types::Field64;
use crate::hash::hash_types::HashOut;
use crate::hash::poseidon::PoseidonHash;
use crate::iop::generator::generate_partial_witness;
use crate::iop::wire::Wire;
use crate::iop::witness::{PartialWitness, Witness, WitnessWrite};
use crate::plonk::circuit_data::CircuitConfig;
use crate::plonk::config::{Hasher, PoseidonGoldilocksConfig as C};

type E = <F as Extendable<2>>::Extension;

// Independently unpack the three original gates. With the last eight
// outputs set to zero, their residuals give the missing output words.
fn separate(w: &[E], constants: &[E]) -> Vec<E> {
    let hash = HashOut::ZERO;
    let mut full = [E::ZERO; 135];
    full[..8].copy_from_slice(&w[12..20]);
    full[12..16].copy_from_slice(&w[20..24]);
    full[24..].copy_from_slice(&w[24..]);
    let poseidon = |row: &[E]| {
        PoseidonGate::<F, 2>::new().eval_unfiltered(EvaluationVars {
            local_wires: row,
            local_constants: &[],
            public_inputs_hash: &hash,
        })
    };
    let mut expected = poseidon(&full);
    full[16..24].copy_from_slice(&expected[115..]);
    expected[115..].fill(E::ZERO);
    assert_eq!(poseidon(&full), expected);
    expected.truncate(115);
    expected.extend(
        ArithmeticExtensionGate::<2> { num_ops: 1 }.eval_unfiltered(EvaluationVars::<F, 2> {
            local_wires: &w[..8],
            local_constants: constants,
            public_inputs_hash: &hash,
        }),
    );
    expected.extend(
        ArithmeticGate { num_ops: 1 }.eval_unfiltered(EvaluationVars::<F, 2> {
            local_wires: &w[8..12],
            local_constants: &[E::ONE, E::ONE],
            public_inputs_hash: &hash,
        }),
    );
    expected
}

#[test]
fn merkle_poseidon_matches_separate_gates_off_domain() {
    use crate::field::types::Sample;
    for _ in 0..128 {
        let w = E::rand_vec(135);
        let c = E::rand_vec(2);
        let packed = MerklePoseidonGate.eval_unfiltered(EvaluationVars::<F, 2> {
            local_wires: &w,
            local_constants: &c,
            public_inputs_hash: &HashOut::ZERO,
        });
        assert_eq!(packed, separate(&w, &c));
    }
}

fn residuals(wires: &[F], constants: &[F]) -> Vec<F> {
    let hash = HashOut::ZERO;
    let vars = EvaluationVarsBaseBatch::new(1, constants, wires, &hash);
    let mut scalar = vec![F::ZERO; 118];
    <MerklePoseidonGate as Gate<F, 2>>::eval_unfiltered_base_one(
        &MerklePoseidonGate,
        vars.view(0),
        StridedConstraintConsumer::new(&mut scalar, 1, 0),
    );
    let ordinary = PoseidonGate::<F, 2>::new().eval_unfiltered_base_batch(vars);
    let shared = MerklePoseidonGate::from_poseidon_batch::<F, 2>(vars, &ordinary);
    assert_eq!(shared, scalar);
    let lift = |xs: &[F]| {
        xs.iter()
            .copied()
            .map(<E as FieldExtension<2>>::from_basefield)
            .collect::<Vec<_>>()
    };
    assert_eq!(lift(&scalar), separate(&lift(wires), &lift(constants)));
    scalar
}

#[test]
fn merkle_poseidon_witness_and_each_residual() -> anyhow::Result<()> {
    // Use explicit indices so an accidental change to the layout cannot
    // change the expected answer at the same time.
    assert_eq!(POSEIDON_WIRES, 135);
    assert_eq!(HASH_CONSTRAINTS, 115);
    assert_eq!(CHILDREN, 12..20);
    assert_eq!(DIGEST, 20..24);
    assert_eq!([X, Y, Z, OUT, SWAP], [8, 9, 10, 11, 24]);
    let mut builder = CircuitBuilder::<F, 2>::new(CircuitConfig::standard_recursion_config());
    let constants = [F::TWO, F::NEG_ONE];
    let row = builder.add_gate(MerklePoseidonGate, constants.to_vec());
    let ordinary = builder.add_gate(PoseidonGate::<F, 2>::new(), vec![]);
    let data = builder.build_prover::<C>();
    let edge = [
        0,
        1,
        1 << 32,
        F::ORDER - 1,
        F::ORDER,
        F::ORDER + 1,
        u64::MAX,
        7,
    ];
    for swap in [false, true] {
        for offset in 0..edge.len() {
            let mut inputs = PartialWitness::new();
            for column in (0..6).chain(8..11).chain(12..20) {
                inputs.set_target(
                    Target::wire(row, column),
                    F(edge[(column + offset) % edge.len()]),
                )?;
            }
            inputs.set_target(Target::wire(row, 24), F::from_bool(swap))?;
            // Feed independent generator inputs to avoid sharing any copy edges.
            for i in 0..8 {
                inputs.set_target(
                    Target::wire(ordinary, i),
                    F(edge[(12 + i + offset) % edge.len()]),
                )?;
            }
            for i in 8..12 {
                inputs.set_target(Target::wire(ordinary, i), F::ZERO)?;
            }
            inputs.set_target(Target::wire(ordinary, 24), F::from_bool(swap))?;
            let witness = generate_partial_witness(inputs, &data.prover_only, &data.common)?;
            let wires: Vec<_> = (0..135)
                .map(|column| witness.get_wire(Wire { row, column }))
                .collect();
            for (packed, original) in (20..24).zip(12..16).chain((25..135).map(|i| (i, i))) {
                assert_eq!(
                    wires[packed],
                    witness.get_wire(Wire {
                        row: ordinary,
                        column: original
                    }),
                    "generator mismatch at {packed}, swap={swap}, offset={offset}"
                );
            }
            let child = |i| HashOut {
                elements: core::array::from_fn(|j| wires[i + j]),
            };
            let (a, b) = if swap { (16, 12) } else { (12, 16) };
            assert_eq!(
                wires[20..24],
                PoseidonHash::two_to_one(child(a), child(b)).elements
            );
            let ext = |i: usize| {
                <F as Extendable<2>>::Extension::from_basefield_array([wires[i], wires[i + 1]])
            };
            let xy = ext(0) * ext(2);
            assert_eq!(ext(6), xy + xy - ext(4));
            assert_eq!(wires[11], wires[8] * wires[9] + wires[10]);
            assert_eq!(residuals(&wires, &constants), vec![F::ZERO; 118]);

            // Offset each constrained wire separately. Check its own residual,
            // not just a downstream consequence of the corrupted value.
            for (index, column) in (24..135).chain(20..24).chain([6, 7, 11]).enumerate() {
                let mut bad = wires.clone();
                if column == 24 {
                    bad[column] = F::TWO;
                } else {
                    bad[column] += F::ONE;
                }
                assert_ne!(
                    residuals(&bad, &constants)[index],
                    F::ZERO,
                    "column={column}, constraint={index}, swap={swap}, offset={offset}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn merkle_poseidon_builder_copy_classes() {
    let mut b = CircuitBuilder::<F, 2>::new(CircuitConfig::standard_recursion_config());
    let zero = b.zero();
    let left = b.add_virtual_hash();
    let right = b.add_virtual_hash();
    let bit = b.add_virtual_bool_target_unsafe();
    let [x, y, z] = core::array::from_fn(|_| b.add_virtual_extension_target());
    let [a, d, e] = core::array::from_fn(|_| b.add_virtual_target());
    let row = b.num_gates();
    b.reserve_merkle_poseidon_rows(2);
    let ext = b.arithmetic_extension(F::TWO, F::NEG_ONE, x, y, z);
    assert_eq!(ext.0, [Target::wire(row, 6), Target::wire(row, 7)]);
    assert_eq!(b.gate_instances[row].constants, [F::TWO, F::NEG_ONE]);
    assert_eq!(b.mul(a, d), Target::wire(row, 11));
    assert_eq!(b.mul_add(a, d, e), Target::wire(row + 1, 11));
    let digest = b.merkle_parent::<PoseidonHash>(left, right, bit, zero);
    assert_eq!(
        digest.elements,
        core::array::from_fn(|i| Target::wire(row, 20 + i))
    );
    assert_eq!(b.merkle_poseidon_rows.hash, row + 1..row + 2);
    // A new reservation closes the first ranges. Consume only its hash slot.
    let next = b.num_gates();
    b.reserve_merkle_poseidon_rows(1);
    let parent = b.merkle_parent::<PoseidonHash>(digest, left, bit, zero);
    assert_eq!(
        parent.elements,
        core::array::from_fn(|i| Target::wire(next, 20 + i))
    );
    assert!(b.merkle_poseidon_rows.hash.is_empty());
    let fallback = b.num_gates();
    b.merkle_parent::<PoseidonHash>(parent, right, bit, zero);
    assert!(b.gate_instances[fallback]
        .gate_ref
        .0
        .as_any()
        .is::<PoseidonGate<F, 2>>());
    let data = b.build_prover::<C>();
    let class = |t: Target| {
        data.prover_only.representative_map
            [t.index(data.common.config.num_wires, data.common.degree())]
    };
    let check = |r, col, t| {
        assert_eq!(
            class(Target::wire(r, col)),
            class(t),
            "row={r}, column={col}"
        )
    };
    for (col, t) in x.0.into_iter().chain(y.0).chain(z.0).enumerate() {
        check(row, col, t);
    }
    for (col, t) in [a, d, zero].into_iter().enumerate() {
        check(row, 8 + col, t);
    }
    for (col, t) in [a, d, e].into_iter().enumerate() {
        check(row + 1, 8 + col, t);
    }
    for (r, l, h, start) in [
        (row, left, right, 12),
        (next, digest, left, 12),
        (fallback, parent, right, 0),
    ] {
        for (col, t) in l.elements.into_iter().chain(h.elements).enumerate() {
            check(r, start + col, t);
        }
        check(r, 24, bit.target);
    }
    for col in (0..6).chain(12..20).chain([24]) {
        check(row + 1, col, zero);
    }
    for col in (0..6).chain(8..11) {
        check(next, col, zero);
    }
    for col in 8..12 {
        check(fallback, col, zero);
    }
    // Distinct inputs and outputs must not have been accidentally merged.
    let mut classes: Vec<_> = (0..25).map(|col| class(Target::wire(row, col))).collect();
    classes.sort_unstable();
    classes.dedup();
    assert_eq!(classes.len(), 25);
}

#[test]
fn merkle_poseidon_recursive_residuals() -> anyhow::Result<()> {
    use crate::field::types::Sample;
    let mut b = CircuitBuilder::<F, 2>::new(CircuitConfig::standard_recursion_config());
    let wires = b.add_virtual_extension_targets(135);
    let constants = b.add_virtual_extension_targets(2);
    let hash = b.add_virtual_hash();
    let targets = MerklePoseidonGate.eval_unfiltered_circuit(
        &mut b,
        EvaluationTargets {
            local_wires: &wires,
            local_constants: &constants,
            public_inputs_hash: &hash,
        },
    );
    assert_eq!(targets.len(), 118);
    let data = b.build_prover::<C>();
    for swap in [E::ZERO, E::ONE, E::TWO, E::rand()] {
        let mut w = E::rand_vec(135);
        w[24] = swap;
        let c = E::rand_vec(2);
        let mut pw = PartialWitness::new();
        pw.set_extension_targets(&wires, &w)?;
        pw.set_extension_targets(&constants, &c)?;
        pw.set_hash_target(hash, HashOut::ZERO)?;
        let witness = generate_partial_witness(pw, &data.prover_only, &data.common)?;
        let expected = separate(&w, &c);
        assert_eq!(expected.len(), targets.len());
        for (i, &target) in targets.iter().enumerate() {
            assert_eq!(
                witness.get_extension_target(target),
                expected[i],
                "residual {i}"
            );
        }
    }
    Ok(())
}
