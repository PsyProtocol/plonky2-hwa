//! plonky2 prover implementation.

#[cfg(not(feature = "std"))]
use alloc::{format, vec, vec::Vec};
use core::cmp::min;
use core::mem::swap;

use anyhow::{ensure, Result};
use hashbrown::HashMap;
use plonky2_maybe_rayon::*;

use super::circuit_builder::{LookupChallenges, LookupWire};
use crate::field::extension::Extendable;
use crate::field::packable::Packable;
use crate::field::packed::PackedField;
use crate::field::polynomial::PolynomialValues;
use crate::field::types::Field;
use crate::field::zero_poly_coset::ZeroPolyOnCoset;
use crate::fri::oracle::PolynomialBatch;
use crate::gates::lookup::LookupGate;
use crate::gates::lookup_table::LookupTableGate;
use crate::gates::selectors::LookupSelectors;
use crate::hash::hash_types::RichField;
use crate::iop::challenger::Challenger;
use crate::iop::generator::generate_partial_witness;
use crate::iop::target::Target;
use crate::iop::witness::{MatrixWitness, PartialWitness, PartitionWitness, Witness, WitnessWrite};
use crate::plonk::circuit_builder::NUM_COINS_LOOKUP;
use crate::plonk::circuit_data::{CommonCircuitData, ProverOnlyCircuitData};
use crate::plonk::config::{GenericConfig, Hasher, ProverCompute};
use crate::plonk::plonk_common::PlonkOracle;
use crate::plonk::proof::{OpeningSet, Proof, ProofWithPublicInputs};
use crate::plonk::vanishing_poly::{
    eval_vanishing_poly_base_batch, get_lut_poly, PoseidonPair, QuotientBatch, VanishingColumnsBatch,
};
use crate::plonk::vars::EvaluationVarsBaseBatch;
use crate::timed;
use crate::util::partial_products::partial_products_and_z_gx;
use crate::util::timing::TimingTree;
use crate::util::{log2_ceil, transpose};

/// Set all the lookup gate wires (including multiplicities) and pad unused LU slots.
/// Warning: rows are in descending order: the first gate to appear is the last LU gate, and
/// the last gate to appear is the first LUT gate.
pub fn set_lookup_wires<
    F: RichField + Extendable<D>,
    C: GenericConfig<D, F = F>,
    const D: usize,
>(
    prover_data: &ProverOnlyCircuitData<F, C, D>,
    common_data: &CommonCircuitData<F, D>,
    pw: &mut PartitionWitness<F>,
) -> Result<()> {
    for (
        lut_index,
        &LookupWire {
            last_lu_gate: _,
            last_lut_gate,
            first_lut_gate,
        },
    ) in prover_data.lookup_rows.iter().enumerate()
    {
        let lut_len = common_data.luts[lut_index].len();
        let num_entries = LookupGate::num_slots(&common_data.config);
        let num_lut_entries = LookupTableGate::num_slots(&common_data.config);

        // Compute multiplicities.
        let mut multiplicities = vec![0; lut_len];

        let table_value_to_idx: HashMap<u16, usize> = common_data.luts[lut_index]
            .iter()
            .enumerate()
            .map(|(i, (inp_target, _))| (*inp_target, i))
            .collect();

        for (inp_target, _) in prover_data.lut_to_lookups[lut_index].iter() {
            let inp_value = pw.get_target(*inp_target);
            let idx = table_value_to_idx
                .get(&u16::try_from(inp_value.to_canonical_u64()).unwrap())
                .unwrap();

            multiplicities[*idx] += 1;
        }

        // Pad the last `LookupGate` with the first entry from the LUT.
        let remaining_slots = (num_entries
            - (prover_data.lut_to_lookups[lut_index].len() % num_entries))
            % num_entries;
        let (first_inp_value, first_out_value) = common_data.luts[lut_index][0];
        for slot in (num_entries - remaining_slots)..num_entries {
            let inp_target =
                Target::wire(last_lut_gate - 1, LookupGate::wire_ith_looking_inp(slot));
            let out_target =
                Target::wire(last_lut_gate - 1, LookupGate::wire_ith_looking_out(slot));
            pw.set_target(inp_target, F::from_canonical_u16(first_inp_value))?;
            pw.set_target(out_target, F::from_canonical_u16(first_out_value))?;

            multiplicities[0] += 1;
        }

        for lut_entry in 0..lut_len {
            let row = first_lut_gate - lut_entry / num_lut_entries;
            let col = lut_entry % num_lut_entries;

            let mul_target = Target::wire(row, LookupTableGate::wire_ith_multiplicity(col));

            pw.set_target(
                mul_target,
                F::from_canonical_usize(multiplicities[lut_entry]),
            )?;
        }
    }

    Ok(())
}

pub fn prove<F: RichField + Extendable<D>, C: GenericConfig<D, F = F>, const D: usize>(
    prover_data: &ProverOnlyCircuitData<F, C, D>,
    common_data: &CommonCircuitData<F, D>,
    inputs: PartialWitness<F>,
    timing: &mut TimingTree,
) -> Result<ProofWithPublicInputs<F, C, D>>
where
    C::Hasher: Hasher<F>,
    C::InnerHasher: Hasher<F>,
{
    // Large circuits wait for a slot before generating their witness (PLONKY2_LARGE_PROOF_SLOTS).
    let _large_slot = crate::util::proof_gate::acquire(common_data.degree_bits());
    let generators_start = crate::util::stage_log::generators_start();
    let partition_witness = timed!(
        timing,
        &format!("run {} generators", prover_data.generators.len()),
        crate::util::stage_log::range("prove:generators", || generate_partial_witness(inputs, prover_data, common_data))?
    );
    crate::util::stage_log::generators_end(generators_start);

    prove_with_partition_witness(prover_data, common_data, partition_witness, timing)
}

pub fn prove_with_partition_witness<
    F: RichField + Extendable<D>,
    C: GenericConfig<D, F = F>,
    const D: usize,
>(
    prover_data: &ProverOnlyCircuitData<F, C, D>,
    common_data: &CommonCircuitData<F, D>,
    mut partition_witness: PartitionWitness<F>,
    timing: &mut TimingTree,
) -> Result<ProofWithPublicInputs<F, C, D>>
where
    C::Hasher: Hasher<F>,
    C::InnerHasher: Hasher<F>,
{
    // Held already when called from `prove`; otherwise wait here (PLONKY2_LARGE_PROOF_SLOTS).
    let _large_slot = crate::util::proof_gate::acquire(common_data.degree_bits());
    let has_lookup = !common_data.luts.is_empty();
    let config = &common_data.config;
    let num_challenges = config.num_challenges;
    let quotient_degree = common_data.quotient_degree();
    let degree = common_data.degree();

    #[cfg(feature = "cuda")]
    let can_prove_on_gpu = crate::gpu::gpu_available();
    #[cfg(feature = "cuda")]
    let _proof_scope = can_prove_on_gpu.then(|| {
        let scope = crate::gpu::proof_scope();
        crate::gpu::quotient::begin_proof::<F, C, D>(common_data, prover_data);
        scope
    });
    let mut stage_log = crate::util::stage_log::StageLog::start(
        common_data,
        crate::plonk::config::GenericHashOut::to_vec(&prover_data.circuit_digest)[0]
            .to_canonical_u64(),
    );
    crate::util::stage_log::detail("large_proof_wait", crate::util::proof_gate::take_wait());
    set_lookup_wires(prover_data, common_data, &mut partition_witness)?;

    let public_inputs = partition_witness.get_targets(&prover_data.public_inputs);
    let public_inputs_hash = C::InnerHasher::hash_no_pad(&public_inputs);

    // When `!has_lookup`, try scattering `partition_witness` straight into VRAM via the cached
    // per-circuit `representative_map`, avoiding CPU `full_witness()` + `canonicalize_into`.
    let mut partition_witness = Some(partition_witness);
    let mut witness_opt: Option<MatrixWitness<F>> = None;
    #[cfg(feature = "cuda")]
    let gpu_pw_wires = if can_prove_on_gpu && !has_lookup
        && partition_witness.as_ref().is_some_and(|pw| {
            core::ptr::eq(pw.representative_map.as_ptr(), prover_data.representative_map.as_ptr())
                && pw.representative_map.len() == prover_data.representative_map.len()
        })
    {
        let digest_elems = crate::plonk::config::GenericHashOut::to_vec(&prover_data.circuit_digest);
        let circuit_digest = if digest_elems.len() >= 4 {
            [
                digest_elems[0].to_canonical_u64(),
                digest_elems[1].to_canonical_u64(),
                digest_elems[2].to_canonical_u64(),
                digest_elems[3].to_canonical_u64(),
            ]
        } else {
            let mut k = [0u64; 4];
            for (dst, src) in k.iter_mut().zip(digest_elems.iter()) {
                *dst = src.to_canonical_u64();
            }
            k
        };
        crate::util::stage_log::range("commit:wires", || {
            crate::gpu::try_commit_partition_witness::<F, C::Hasher>(
                prover_data.representative_map.token_id(),
                circuit_digest,
                partition_witness.as_ref().expect("partition witness"),
                config.fri_config.rate_bits,
                config.zero_knowledge && PlonkOracle::WIRES.blinding,
                config.fri_config.cap_height,
            )
            .ok()
        })
    } else {
        None
    };
    #[cfg(not(feature = "cuda"))]
    let gpu_pw_wires: Option<(crate::hash::merkle_tree::MerkleTree<F, C::Hasher>, Vec<crate::field::polynomial::PolynomialCoeffs<F>>)> = None;

    let mut wires_commitment = if let Some((merkle_tree, polynomials)) = gpu_pw_wires {
        PolynomialBatch {
            degree_log: common_data.degree_bits(),
            polynomials,
            merkle_tree,
            rate_bits: config.fri_config.rate_bits,
            blinding: config.zero_knowledge && PlonkOracle::WIRES.blinding,
        }
    } else {
        let witness = timed!(
            timing,
            "compute full witness",
            partition_witness.take().expect("partition witness").full_witness()
        );
        // Device interpolation reads the columns directly from the witness.
        #[cfg(feature = "cuda")]
        let gpu_wires = crate::util::stage_log::range("commit:wires", || {
            if !can_prove_on_gpu {
                return None;
            }
            let columns: Vec<&[F]> = witness.wire_values.iter().map(|c| c.as_slice()).collect();
            crate::gpu::try_commit_value_columns::<F, C::Hasher>(
                &columns,
                config.fri_config.rate_bits,
                config.zero_knowledge && PlonkOracle::WIRES.blinding,
                config.fri_config.cap_height,
            )
            .ok()
        });
        #[cfg(not(feature = "cuda"))]
        let gpu_wires: Option<(crate::hash::merkle_tree::MerkleTree<F, C::Hasher>, Vec<crate::field::polynomial::PolynomialCoeffs<F>>)> = None;
        #[cfg(not(feature = "cuda"))]
        let mut witness = witness;
        let batch = match gpu_wires {
            Some((merkle_tree, polynomials)) => PolynomialBatch {
                degree_log: common_data.degree_bits(),
                polynomials,
                merkle_tree,
                rate_bits: config.fri_config.rate_bits,
                blinding: config.zero_knowledge && PlonkOracle::WIRES.blinding,
            },
            None => {
                // Permutation and lookup only read routed wires after commitment.
                // Transfer the remaining buffers directly to the in-place IFFT.
                #[cfg(not(feature = "cuda"))]
                let wires_values: Vec<PolynomialValues<F>> = timed!(
                    timing,
                    "compute wire polynomials",
                    witness
                        .wire_values
                        .par_iter_mut()
                        .enumerate()
                        .map(|(i, column)| {
                            PolynomialValues::new(if i < config.num_routed_wires {
                                column.clone()
                            } else {
                                core::mem::take(column)
                            })
                        })
                        .collect()
                );
                #[cfg(feature = "cuda")]
                let wires_values: Vec<PolynomialValues<F>> = timed!(
                    timing,
                    "compute wire polynomials",
                    witness
                        .wire_values
                        .par_iter()
                        .map(|column| PolynomialValues::new(column.clone()))
                        .collect()
                );
                timed!(
                    timing,
                    "compute wires commitment",
                    crate::util::stage_log::range("commit:wires", || PolynomialBatch::<F, C, D>::from_values(
                        wires_values,
                        config.fri_config.rate_bits,
                        config.zero_knowledge && PlonkOracle::WIRES.blinding,
                        config.fri_config.cap_height,
                        timing,
                        prover_data.fft_root_table.as_ref(),
                    ))?
                )
            }
        };
        witness_opt = Some(witness);
        batch
    };

    if let Some(l) = stage_log.as_mut() {
        l.mark("wires_commitment");
    }
    let mut challenger = Challenger::<F, C::Hasher>::new();

    // Observe the FRI config
    common_data.fri_params.observe(&mut challenger);

    // Observe the instance.
    challenger.observe_hash::<C::Hasher>(prover_data.circuit_digest);
    challenger.observe_hash::<C::InnerHasher>(public_inputs_hash);

    challenger.observe_cap::<C::Hasher>(&wires_commitment.merkle_tree.cap);

    // We need 4 values per challenge: 2 for the combos, 1 for (X-combo) in the accumulators and 1 to prove that the lookup table was computed correctly.
    // We can reuse betas and gammas for two of them.
    let num_lookup_challenges = NUM_COINS_LOOKUP * num_challenges;

    let betas = challenger.get_n_challenges(num_challenges);
    let gammas = challenger.get_n_challenges(num_challenges);

    let deltas = if has_lookup {
        let mut delts = Vec::with_capacity(2 * num_challenges);
        let num_additional_challenges = num_lookup_challenges - 2 * num_challenges;
        let additional = challenger.get_n_challenges(num_additional_challenges);
        delts.extend(&betas);
        delts.extend(&gammas);
        delts.extend(additional);
        delts
    } else {
        vec![]
    };

    assert!(
        common_data.quotient_degree_factor < common_data.config.num_routed_wires,
        "When the number of routed wires is smaller that the degree, we should change the logic to avoid computing partial products."
    );
    // Zero-roundtrip path (`!has_lookup`): compute partial products + Z directly into VRAM
    // (`ROLE_ZS_VALUES`) and commit straight from device memory without 42 MB D2H + H2D.
    #[cfg(feature = "cuda")]
    let gpu_dev_zs: Option<PolynomialBatch<F, C, D>> = if can_prove_on_gpu && !has_lookup {
        let dev_cols = timed!(
            timing,
            "compute partial products",
            crate::util::stage_log::range("prove:partial_products", || {
                crate::gpu::perm::partial_products_to_device(&betas, &gammas, prover_data, common_data)
            })
        );
        if let Some(out_cols) = dev_cols {
            if let Some(l) = stage_log.as_mut() {
                l.mark("partial_products");
            }
            let committed = timed!(
                timing,
                "commit to partial products, Z's and, if any, lookup polynomials",
                crate::util::stage_log::range("commit:zs", || {
                    crate::gpu::try_commit_device_values::<F, C::Hasher>(
                        crate::gpu::ROLE_ZS_VALUES,
                        out_cols,
                        common_data.degree_bits(),
                        config.fri_config.rate_bits,
                        config.zero_knowledge && PlonkOracle::ZS_PARTIAL_PRODUCTS.blinding,
                        config.fri_config.cap_height,
                    )
                    .ok()
                })
            );
            committed.map(|(merkle_tree, polynomials)| PolynomialBatch {
                degree_log: common_data.degree_bits(),
                polynomials,
                merkle_tree,
                rate_bits: config.fri_config.rate_bits,
                blinding: config.zero_knowledge && PlonkOracle::ZS_PARTIAL_PRODUCTS.blinding,
            })
        } else {
            None
        }
    } else {
        None
    };
    #[cfg(not(feature = "cuda"))]
    let gpu_dev_zs: Option<PolynomialBatch<F, C, D>> = None;

    let mut partial_products_zs_and_lookup_commitment = if let Some(batch) = gpu_dev_zs {
        batch
    } else {
        let witness = witness_opt.unwrap_or_else(|| {
            timed!(
                timing,
                "compute full witness",
                partition_witness.take().expect("partition witness").full_witness()
            )
        });
        let mut partial_products_and_zs = timed!(
            timing,
            "compute partial products",
            crate::util::stage_log::range("prove:partial_products", || {
                #[cfg(feature = "cuda")]
                if let Some(v) = can_prove_on_gpu.then(|| {
                    crate::gpu::perm::partial_products(&witness, &betas, &gammas, prover_data, common_data)
                }).flatten() {
                    #[cfg(test)]
                    assert!(
                        v == all_wires_permutation_partial_products(&witness, &betas, &gammas, prover_data, common_data),
                        "GPU partial products differ from the CPU"
                    );
                    return v;
                }
                all_wires_permutation_partial_products(&witness, &betas, &gammas, prover_data, common_data)
            })
        );

        if let Some(l) = stage_log.as_mut() {
            l.mark("partial_products");
        }
        // Z is expected at the front of our batch; see `zs_range` and `partial_products_range`.
        let mut zs_partial_products_lookups: Vec<_> = partial_products_and_zs
            .iter_mut()
            .map(|partial_products_and_z| partial_products_and_z.pop().unwrap())
            .collect();
        zs_partial_products_lookups.extend(partial_products_and_zs.into_iter().flatten());

        // All lookup polys: RE and partial SLDCs.
        let lookup_polys =
            compute_all_lookup_polys(&witness, &deltas, prover_data, common_data, has_lookup);

        drop(witness);
        if has_lookup {
            zs_partial_products_lookups.extend(lookup_polys);
        }

        timed!(
            timing,
            "commit to partial products, Z's and, if any, lookup polynomials",
            crate::util::stage_log::range("commit:zs", || PolynomialBatch::from_values(
                zs_partial_products_lookups,
                config.fri_config.rate_bits,
                config.zero_knowledge && PlonkOracle::ZS_PARTIAL_PRODUCTS.blinding,
                config.fri_config.cap_height,
                timing,
                prover_data.fft_root_table.as_ref(),
            ))?
        )
    };

    if let Some(l) = stage_log.as_mut() {
        l.mark("zs_commitment");
    }
    challenger.observe_cap::<C::Hasher>(&partial_products_zs_and_lookup_commitment.merkle_tree.cap);

    let alphas = challenger.get_n_challenges(num_challenges);

    let pre_transposed_quotient_polys = timed!(
        timing,
        "compute quotient polys",
        crate::util::stage_log::range("prove:quotient_polys", || compute_quotient_polys_pre_transpose::<F, C, D>(
            common_data,
            prover_data,
            &public_inputs_hash,
            &wires_commitment,
            &partial_products_zs_and_lookup_commitment,
            &betas,
            &gammas,
            &deltas,
            &alphas,
        ))?
    );

    if let Some(l) = stage_log.as_mut() {
        l.mark("quotient_polys");
    }
    #[cfg(feature = "cuda")]
    let gpu_quotient_device = can_prove_on_gpu
        .then(|| crate::gpu::quotient::take_device_coeffs(common_data.degree_bits()))
        .flatten();
    #[cfg(feature = "cuda")]
    let gpu_quotient_coeffs = if can_prove_on_gpu && gpu_quotient_device.is_none() {
        crate::gpu::quotient::take_coeffs::<F>()
    } else {
        None
    };
    #[cfg(not(feature = "cuda"))]
    let gpu_quotient_coeffs: Option<Vec<crate::field::polynomial::PolynomialCoeffs<F>>> = None;
    let mut quotient_polys_commitment = timed!(
        timing,
        "commit to quotient polys",
        crate::util::stage_log::range("commit:quotient", || {
            #[cfg(feature = "cuda")]
            if let Some((ptr, cols)) = gpu_quotient_device {
                let blinding = config.zero_knowledge && PlonkOracle::QUOTIENT.blinding;
                if let Ok(merkle_tree) = crate::gpu::try_commit_device_coeffs::<F, C::Hasher>(
                    ptr,
                    cols,
                    common_data.degree_bits(),
                    config.fri_config.rate_bits,
                    blinding,
                    config.fri_config.cap_height,
                ) {
                    return Ok(PolynomialBatch {
                        degree_log: common_data.degree_bits(),
                        polynomials: Vec::new(),
                        merkle_tree,
                        rate_bits: config.fri_config.rate_bits,
                        blinding,
                    });
                }
                let chunks = crate::gpu::download_kept_coeffs::<F>(
                    crate::gpu::ROLE_QUOTIENT_COEFFS,
                    common_data.degree_bits(),
                )
                .map_err(|e| anyhow::anyhow!("failed to recover device-resident quotient coefficients: {e}"))?;
                ensure!(
                    chunks.len() == cols,
                    "device-resident quotient coefficients count mismatch: got {}, expected {}",
                    chunks.len(),
                    cols
                );
                return C::Compute::compute_from_coeffs(
                    timing,
                    chunks,
                    config.fri_config.cap_height,
                    config.fri_config.rate_bits,
                    blinding,
                    prover_data.fft_root_table.as_ref(),
                );
            }
            match gpu_quotient_coeffs {
                // The GPU's coefficients: split into degree-n chunks as `transpose_and_compute_from_coeffs` does.
                Some(polys) => {
                    #[cfg(test)]
                    for (p, v) in polys.iter().zip(crate::util::transpose(&pre_transposed_quotient_polys)) {
                        assert!(p.coeffs == PolynomialValues::new(v).coset_ifft(F::coset_shift()).coeffs, "GPU quotient coefficients differ from the CPU");
                    }
                    let chunks = polys
                        .into_par_iter()
                        .flat_map(|mut quotient_poly| {
                            quotient_poly.trim_to_len(quotient_degree).expect(
                                "Quotient has failed, the vanishing polynomial is not divisible by Z_H",
                            );
                            quotient_poly.chunks(degree)
                        })
                        .collect();
                    C::Compute::compute_from_coeffs(
                        timing,
                        chunks,
                        config.fri_config.cap_height,
                        config.fri_config.rate_bits,
                        config.zero_knowledge && PlonkOracle::QUOTIENT.blinding,
                        prover_data.fft_root_table.as_ref(),
                    )
                }
                None => C::Compute::transpose_and_compute_from_coeffs(
                    timing,
                    pre_transposed_quotient_polys,
                    quotient_degree,
                    degree,
                    config.fri_config.rate_bits,
                    config.zero_knowledge && PlonkOracle::QUOTIENT.blinding,
                    config.fri_config.cap_height,
                    prover_data.fft_root_table.as_ref(),
                ),
            }
        })?
    );

    if let Some(l) = stage_log.as_mut() {
        l.mark("quotient_commitment");
    }
    challenger.observe_cap::<C::Hasher>(&quotient_polys_commitment.merkle_tree.cap);

    let zeta = challenger.get_extension_challenge::<D>();
    // To avoid leaking witness data, we want to ensure that our opening locations, `zeta` and
    // `g * zeta`, are not in our subgroup `H`. It suffices to check `zeta` only, since
    // `(g * zeta)^n = zeta^n`, where `n` is the order of `g`.
    let g = F::Extension::primitive_root_of_unity(common_data.degree_bits());
    ensure!(
        zeta.exp_power_of_2(common_data.degree_bits()) != F::Extension::ONE,
        "Opening point is in the subgroup."
    );

    let openings = timed!(
        timing,
        "construct the opening set, including lookups",
        crate::util::stage_log::range("prove:openings", || -> Result<OpeningSet<F, D>> {
            #[cfg(feature = "cuda")]
            if let Some(o) = can_prove_on_gpu.then(|| crate::gpu::open::openings::<F, C, D>(
                zeta,
                g,
                &prover_data.constants_sigmas_commitment,
                &wires_commitment,
                &partial_products_zs_and_lookup_commitment,
                &quotient_polys_commitment,
                common_data,
                crate::gpu::circuit_cache_key(common_data, prover_data),
            )).flatten() {
                #[cfg(test)]
                assert!(
                    o == OpeningSet::new(
                        zeta,
                        g,
                        &prover_data.constants_sigmas_commitment,
                        &wires_commitment,
                        &partial_products_zs_and_lookup_commitment,
                        &quotient_polys_commitment,
                        common_data
                    ),
                    "GPU openings differ from the CPU"
                );
                return Ok(o);
            }
            #[cfg(feature = "cuda")]
            if can_prove_on_gpu {
                let expected_zs =
                    common_data.num_zs_partial_products_polys() + common_data.num_all_lookup_polys();
                let expected_q = num_challenges * common_data.quotient_degree_factor;
                crate::gpu::ensure_host_coeffs(&mut wires_commitment, crate::gpu::ROLE_WIRES_COEFFS, config.num_wires)?;
                crate::gpu::ensure_host_coeffs(&mut partial_products_zs_and_lookup_commitment, crate::gpu::ROLE_ZS_COEFFS, expected_zs)?;
                crate::gpu::ensure_host_coeffs(&mut quotient_polys_commitment, crate::gpu::ROLE_QUOTIENT_COEFFS, expected_q)?;
            }
            Ok(OpeningSet::new(
                zeta,
                g,
                &prover_data.constants_sigmas_commitment,
                &wires_commitment,
                &partial_products_zs_and_lookup_commitment,
                &quotient_polys_commitment,
                common_data,
            ))
        })?
    );
    if let Some(l) = stage_log.as_mut() {
        l.mark("openings");
    }
    let fri_openings = openings.to_fri_openings();
    challenger.observe_openings(&fri_openings);
    let instance = common_data.get_fri_instance(zeta);
    #[cfg(feature = "cuda")]
    if can_prove_on_gpu {
        crate::gpu::fri::set_context(
            crate::gpu::circuit_cache_key(common_data, prover_data),
            &fri_openings,
        );
    }

    let opening_proof = timed!(
        timing,
        "compute opening proofs",
        crate::util::stage_log::range("prove:fri", || PolynomialBatch::<F, C, D>::try_prove_openings(
            &instance,
            &[
                &prover_data.constants_sigmas_commitment,
                &wires_commitment,
                &partial_products_zs_and_lookup_commitment,
                &quotient_polys_commitment,
            ],
            &mut challenger,
            &common_data.fri_params,
            None,
            None,
            timing,
        ))?
    );

    if let Some(l) = stage_log.as_mut() {
        l.mark("fri_opening_proof");
    }
    let proof = Proof::<F, C, D> {
        wires_cap: wires_commitment.merkle_tree.cap,
        plonk_zs_partial_products_cap: partial_products_zs_and_lookup_commitment.merkle_tree.cap,
        quotient_polys_cap: quotient_polys_commitment.merkle_tree.cap,
        openings,
        opening_proof,
    };
    if let Some(l) = stage_log {
        l.finish();
    }
    Ok(ProofWithPublicInputs::<F, C, D> {
        proof,
        public_inputs,
    })
}

/// Compute the partial products used in the `Z` polynomials.
fn all_wires_permutation_partial_products<
    F: RichField + Extendable<D>,
    C: GenericConfig<D, F = F>,
    const D: usize,
>(
    witness: &MatrixWitness<F>,
    betas: &[F],
    gammas: &[F],
    prover_data: &ProverOnlyCircuitData<F, C, D>,
    common_data: &CommonCircuitData<F, D>,
) -> Vec<Vec<PolynomialValues<F>>> {
    (0..common_data.config.num_challenges)
        .map(|i| {
            wires_permutation_partial_products_and_zs(
                witness,
                betas[i],
                gammas[i],
                prover_data,
                common_data,
            )
        })
        .collect()
}

/// Compute the partial products used in the `Z` polynomial.
/// Returns the polynomials interpolating `partial_products(f / g)`
/// where `f, g` are the products in the definition of `Z`: `Z(g^i) = f / g`.
fn wires_permutation_partial_products_and_zs<
    F: RichField + Extendable<D>,
    C: GenericConfig<D, F = F>,
    const D: usize,
>(
    witness: &MatrixWitness<F>,
    beta: F,
    gamma: F,
    prover_data: &ProverOnlyCircuitData<F, C, D>,
    common_data: &CommonCircuitData<F, D>,
) -> Vec<PolynomialValues<F>> {
    let degree = common_data.quotient_degree_factor;
    let subgroup = &prover_data.subgroup;
    let k_is = &common_data.k_is;
    let num_prods = common_data.num_partial_products;
    // The product of each chunk of `degree` quotients num_j / den_j, computed as
    // (prod num_j) / (prod den_j): the same values with one division per chunk, and the chunk
    // denominators of many points inverted together.
    let num_routed = common_data.config.num_routed_wires;
    let num_chunks = num_routed.div_ceil(degree);
    let n = subgroup.len();
    let mut chunk_nums = vec![F::ZERO; n * num_chunks];
    let mut chunk_dens = vec![F::ZERO; n * num_chunks];
    chunk_nums
        .par_chunks_mut(num_chunks)
        .zip(chunk_dens.par_chunks_mut(num_chunks))
        .zip(subgroup.par_iter())
        .enumerate()
        .for_each(|(i, ((nums, dens), &x))| {
            let s_sigmas = &prover_data.sigmas[i];
            for (c, (num, den)) in nums.iter_mut().zip(dens.iter_mut()).enumerate() {
                let mut np = F::ONE;
                let mut dp = F::ONE;
                for j in c * degree..min((c + 1) * degree, num_routed) {
                    let wire_value = witness.get_wire(i, j);
                    let s_id = k_is[j] * x;
                    np *= wire_value + beta * s_id + gamma;
                    dp *= wire_value + beta * s_sigmas[j] + gamma;
                }
                *num = np;
                *den = dp;
            }
        });
    const INVERSE_BATCH: usize = 1 << 12;
    chunk_nums
        .par_chunks_mut(INVERSE_BATCH)
        .zip(chunk_dens.par_chunks(INVERSE_BATCH))
        .for_each(|(nums, dens)| {
            for (num, inv) in nums.iter_mut().zip(F::batch_multiplicative_inverse(dens)) {
                *num *= inv;
            }
        });
    let all_quotient_chunk_products = chunk_nums.chunks(num_chunks);

    let mut z_x = F::ONE;
    let mut all_partial_products_and_zs = Vec::with_capacity(n);
    for quotient_chunk_products in all_quotient_chunk_products {
        let mut partial_products_and_z_gx =
            partial_products_and_z_gx(z_x, quotient_chunk_products);
        // The last term is Z(gx), but we replace it with Z(x), otherwise Z would end up shifted.
        swap(&mut z_x, &mut partial_products_and_z_gx[num_prods]);
        all_partial_products_and_zs.push(partial_products_and_z_gx);
    }

    transpose(&all_partial_products_and_zs)
        .into_par_iter()
        .map(PolynomialValues::new)
        .collect()
}

/// Computes lookup polynomials for a given challenge.
/// The polynomials hold the value of RE, Sum and Ldc of the Tip5 paper (<https://eprint.iacr.org/2023/107.pdf>). To reduce their
/// numbers, we batch multiple slots in a single polynomial. Since RE only involves degree one constraints, we can batch
/// all the slots of a row. For Sum and Ldc, batching increases the constraint degree, so we bound the number of
/// partial polynomials according to `max_quotient_degree_factor`.
/// As another optimization, Sum and LDC polynomials are shared (in so called partial SLDC polynomials), and the last value
/// of the last partial polynomial is Sum(end) - LDC(end). If the lookup argument is valid, then it must be equal to 0.
fn compute_lookup_polys<
    F: RichField + Extendable<D>,
    C: GenericConfig<D, F = F>,
    const D: usize,
>(
    witness: &MatrixWitness<F>,
    deltas: &[F; 4],
    prover_data: &ProverOnlyCircuitData<F, C, D>,
    common_data: &CommonCircuitData<F, D>,
) -> Vec<PolynomialValues<F>> {
    let degree = common_data.degree();
    let num_lu_slots = LookupGate::num_slots(&common_data.config);
    let max_lookup_degree = common_data.config.max_quotient_degree_factor - 1;
    let num_partial_lookups = num_lu_slots.div_ceil(max_lookup_degree);
    let num_lut_slots = LookupTableGate::num_slots(&common_data.config);
    let max_lookup_table_degree = num_lut_slots.div_ceil(num_partial_lookups);

    // First poly is RE, the rest are partial SLDCs.
    let mut final_poly_vecs = Vec::with_capacity(num_partial_lookups + 1);
    for _ in 0..num_partial_lookups + 1 {
        final_poly_vecs.push(PolynomialValues::<F>::new(vec![F::ZERO; degree]));
    }

    for LookupWire {
        last_lu_gate: last_lu_row,
        last_lut_gate: last_lut_row,
        first_lut_gate: first_lut_row,
    } in prover_data.lookup_rows.clone()
    {
        // Set values for partial Sums and RE.
        for row in (last_lut_row..(first_lut_row + 1)).rev() {
            // Get combos for Sum.
            let looked_combos: Vec<F> = (0..num_lut_slots)
                .map(|s| {
                    let looked_inp = witness.get_wire(row, LookupTableGate::wire_ith_looked_inp(s));
                    let looked_out = witness.get_wire(row, LookupTableGate::wire_ith_looked_out(s));

                    looked_inp + deltas[LookupChallenges::ChallengeA as usize] * looked_out
                })
                .collect();
            // Get (alpha - combo).
            let minus_looked_combos: Vec<F> = (0..num_lut_slots)
                .map(|s| deltas[LookupChallenges::ChallengeAlpha as usize] - looked_combos[s])
                .collect();
            // Get 1/(alpha - combo).
            let looked_combo_inverses = F::batch_multiplicative_inverse(&minus_looked_combos);

            // Get lookup combos, used to check the well formation of the LUT.
            let lookup_combos: Vec<F> = (0..num_lut_slots)
                .map(|s| {
                    let looked_inp = witness.get_wire(row, LookupTableGate::wire_ith_looked_inp(s));
                    let looked_out = witness.get_wire(row, LookupTableGate::wire_ith_looked_out(s));

                    looked_inp + deltas[LookupChallenges::ChallengeB as usize] * looked_out
                })
                .collect();

            // Compute next row's first value of RE.
            // If `row == first_lut_row`, then `final_poly_vecs[0].values[row + 1] == 0`.
            let mut new_re = final_poly_vecs[0].values[row + 1];
            for elt in &lookup_combos {
                new_re = new_re * deltas[LookupChallenges::ChallengeDelta as usize] + *elt
            }
            final_poly_vecs[0].values[row] = new_re;

            for slot in 0..num_partial_lookups {
                let prev = if slot != 0 {
                    final_poly_vecs[slot].values[row]
                } else {
                    // If `row == first_lut_row`, then `final_poly_vecs[num_partial_lookups].values[row + 1] == 0`.
                    final_poly_vecs[num_partial_lookups].values[row + 1]
                };
                let sum = (slot * max_lookup_table_degree
                    ..min((slot + 1) * max_lookup_table_degree, num_lut_slots))
                    .fold(prev, |acc, s| {
                        acc + witness.get_wire(row, LookupTableGate::wire_ith_multiplicity(s))
                            * looked_combo_inverses[s]
                    });
                final_poly_vecs[slot + 1].values[row] = sum;
            }
        }

        // Set values for partial LDCs.
        for row in (last_lu_row..last_lut_row).rev() {
            // Get looking combos.
            let looking_combos: Vec<F> = (0..num_lu_slots)
                .map(|s| {
                    let looking_in = witness.get_wire(row, LookupGate::wire_ith_looking_inp(s));
                    let looking_out = witness.get_wire(row, LookupGate::wire_ith_looking_out(s));

                    looking_in + deltas[LookupChallenges::ChallengeA as usize] * looking_out
                })
                .collect();
            // Get (alpha - combo).
            let minus_looking_combos: Vec<F> = (0..num_lu_slots)
                .map(|s| deltas[LookupChallenges::ChallengeAlpha as usize] - looking_combos[s])
                .collect();
            // Get 1 / (alpha - combo).
            let looking_combo_inverses = F::batch_multiplicative_inverse(&minus_looking_combos);

            for slot in 0..num_partial_lookups {
                let prev = if slot == 0 {
                    // Valid at _any_ row, even `first_lu_row`.
                    final_poly_vecs[num_partial_lookups].values[row + 1]
                } else {
                    final_poly_vecs[slot].values[row]
                };
                let sum = (slot * max_lookup_degree
                    ..min((slot + 1) * max_lookup_degree, num_lu_slots))
                    .fold(F::ZERO, |acc, s| acc + looking_combo_inverses[s]);
                final_poly_vecs[slot + 1].values[row] = prev - sum;
            }
        }
    }

    final_poly_vecs
}

/// Computes lookup polynomials for all challenges.
fn compute_all_lookup_polys<
    F: RichField + Extendable<D>,
    C: GenericConfig<D, F = F>,
    const D: usize,
>(
    witness: &MatrixWitness<F>,
    deltas: &[F],
    prover_data: &ProverOnlyCircuitData<F, C, D>,
    common_data: &CommonCircuitData<F, D>,
    lookup: bool,
) -> Vec<PolynomialValues<F>> {
    if lookup {
        let polys: Vec<Vec<PolynomialValues<F>>> = (0..common_data.config.num_challenges)
            .map(|c| {
                compute_lookup_polys(
                    witness,
                    &deltas[c * NUM_COINS_LOOKUP..(c + 1) * NUM_COINS_LOOKUP]
                        .try_into()
                        .unwrap(),
                    prover_data,
                    common_data,
                )
            })
            .collect();
        polys.concat()
    } else {
        vec![]
    }
}

const BATCH_SIZE: usize = 32;

/// The quotient polynomials' values on the quotient domain: on the GPU when possible
/// (`PLONKY2_GPU_QUOTIENT=1`, feature `cuda`), otherwise on the CPU.
#[allow(clippy::too_many_arguments)]
fn compute_quotient_polys_pre_transpose<
    'a,
    F: RichField + Extendable<D>,
    C: GenericConfig<D, F = F>,
    const D: usize,
>(
    common_data: &CommonCircuitData<F, D>,
    prover_data: &'a ProverOnlyCircuitData<F, C, D>,
    public_inputs_hash: &<<C as GenericConfig<D>>::InnerHasher as Hasher<F>>::Hash,
    wires_commitment: &'a PolynomialBatch<F, C, D>,
    zs_partial_products_and_lookup_commitment: &'a PolynomialBatch<F, C, D>,
    betas: &[F],
    gammas: &[F],
    deltas: &[F],
    alphas: &[F],
) -> Result<Vec<Vec<F>>> {
    let cpu = || {
        compute_quotient_polys_cpu::<F, C, D>(
            common_data,
            prover_data,
            public_inputs_hash,
            wires_commitment,
            zs_partial_products_and_lookup_commitment,
            betas,
            gammas,
            deltas,
            alphas,
        )
    };
    #[cfg(feature = "cuda")]
    if crate::gpu::gpu_available() {
        use crate::gpu::quotient;
        let pih = crate::plonk::config::GenericHashOut::to_vec(public_inputs_hash);
        let zs = zs_partial_products_and_lookup_commitment;
        match quotient::try_compute::<F, C, D>(
            common_data,
            prover_data,
            &pih,
            wires_commitment,
            zs,
            betas,
            gammas,
            alphas,
        ) {
            Ok(mut gpu) => {
                if !gpu.needs_check() {
                    // With the coefficients from the GPU the commitment needs no values (tests
                    // still return them, to compare the coefficients with the CPU's).
                    if gpu.stash_coeffs() && !cfg!(test) {
                        return Ok(Vec::new());
                    }
                    return Ok(gpu.values());
                }
                let values = gpu.values();
                let expected = cpu()?;
                let Some(k) = (0..expected.len()).find(|&k| values[k] != expected[k]) else {
                    gpu.passed();
                    gpu.stash_coeffs();
                    return Ok(values);
                };
                quotient::record_mismatch();
                gpu.failed();
                let why = quotient::diagnose::<F, C, D>(
                    common_data,
                    prover_data,
                    &pih,
                    wires_commitment,
                    zs,
                    betas,
                    gammas,
                    alphas,
                    k,
                );
                log::error!("plonky2 GPU quotient differs from the CPU at point {k}: {why}");
                #[cfg(test)]
                panic!("GPU quotient differs from the CPU at point {k}: {why}");
                #[cfg(not(test))]
                return Ok(expected);
            }
            Err(_) => {
                let values = cpu()?;
                quotient::record_cpu();
                return Ok(values);
            }
        }
    }
    cpu()
}

#[allow(clippy::too_many_arguments)]
fn compute_quotient_polys_cpu<
    'a,
    F: RichField + Extendable<D>,
    C: GenericConfig<D, F = F>,
    const D: usize,
>(
    common_data: &CommonCircuitData<F, D>,
    prover_data: &'a ProverOnlyCircuitData<F, C, D>,
    public_inputs_hash: &<<C as GenericConfig<D>>::InnerHasher as Hasher<F>>::Hash,
    wires_commitment: &'a PolynomialBatch<F, C, D>,
    zs_partial_products_and_lookup_commitment: &'a PolynomialBatch<F, C, D>,
    betas: &[F],
    gammas: &[F],
    deltas: &[F],
    alphas: &[F],
) -> Result<Vec<Vec<F>>> {
    // Materialize any device-resident leaf matrices onto host fallibly before the parallel row
    // loops so CPU quotient fallback never triggers a panicking `LeafMatrix::index` device read.
    prover_data.constants_sigmas_commitment.try_materialize_leaves()?;
    wires_commitment.try_materialize_leaves()?;
    zs_partial_products_and_lookup_commitment.try_materialize_leaves()?;

    let poseidon_pair = PoseidonPair::find(common_data);
    let num_challenges = common_data.config.num_challenges;
    let has_lookup = common_data.num_lookup_polys != 0;
    let quotient_degree_bits = log2_ceil(common_data.quotient_degree_factor);

    assert!(
        quotient_degree_bits <= common_data.config.fri_config.rate_bits,
        "Having constraints of degree higher than the rate is not supported yet."
    );

    let step = 1 << (common_data.config.fri_config.rate_bits - quotient_degree_bits);
    let next_step = 1 << quotient_degree_bits;

    let points = F::two_adic_subgroup(common_data.degree_bits() + quotient_degree_bits);
    let lde_size = points.len();
    let z_h_on_coset = ZeroPolyOnCoset::new(common_data.degree_bits(), quotient_degree_bits);

    let lut_re_poly_evals: Vec<Vec<F>> = if has_lookup {
        let num_lut_slots = LookupTableGate::num_slots(&common_data.config);
        (0..num_challenges)
            .map(|i| {
                let cur_deltas = &deltas[NUM_COINS_LOOKUP * i..NUM_COINS_LOOKUP * (i + 1)];
                let cur_challenge_delta = cur_deltas[LookupChallenges::ChallengeDelta as usize];
                (LookupSelectors::StartEnd as usize..common_data.num_lookup_selectors)
                    .map(|r| {
                        let lut_index = r - LookupSelectors::StartEnd as usize;
                        let lut_row_number =
                            common_data.luts[lut_index].len().div_ceil(num_lut_slots);
                        let degree = num_lut_slots * lut_row_number;
                        get_lut_poly(common_data, lut_index, cur_deltas, degree)
                            .eval(cur_challenge_delta)
                    })
                    .collect()
            })
            .collect()
    } else {
        vec![]
    };
    let lut_re_poly_evals_refs: Vec<&[F]> =
        lut_re_poly_evals.iter().map(|v| v.as_slice()).collect();

    // The original per-batch evaluation: one point at a time, needed for circuits with lookups.
    let reference_batch = |indices_batch: &[usize], xs_batch: &[F]| -> Result<Vec<Vec<F>>> {
        let n = xs_batch.len();
        let mut shifted_xs_batch = Vec::with_capacity(n);
        let mut local_zs_batch_vecs = Vec::with_capacity(n);
        let mut next_zs_batch_vecs = Vec::with_capacity(n);
        let mut local_lookup_batch_vecs = Vec::with_capacity(n);
        let mut next_lookup_batch_vecs = Vec::with_capacity(n);
        let mut partial_products_batch_vecs = Vec::with_capacity(n);
        let mut s_sigmas_batch_vecs = Vec::with_capacity(n);

        let mut local_constants_batch = vec![F::ZERO; n * common_data.num_constants];
        let mut local_wires_batch = vec![F::ZERO; n * common_data.config.num_wires];

        for (k, (&i, &x)) in indices_batch.iter().zip(xs_batch).enumerate() {
            shifted_xs_batch.push(F::coset_shift() * x);

            let i_next = (i + next_step) % lde_size;
            let local_constants_sigmas = prover_data
                .constants_sigmas_commitment
                .try_get_lde_values(i, step)?;
            let local_wires = wires_commitment.try_get_lde_values(i, step)?;
            let local_zs_partial_and_lookup =
                zs_partial_products_and_lookup_commitment.try_get_lde_values(i, step)?;
            let next_zs_partial_and_lookup =
                zs_partial_products_and_lookup_commitment.try_get_lde_values(i_next, step)?;

            s_sigmas_batch_vecs
                .push(local_constants_sigmas[common_data.sigmas_range()].to_vec());
            local_zs_batch_vecs
                .push(local_zs_partial_and_lookup[common_data.zs_range()].to_vec());
            next_zs_batch_vecs
                .push(next_zs_partial_and_lookup[common_data.zs_range()].to_vec());
            partial_products_batch_vecs.push(
                local_zs_partial_and_lookup[common_data.partial_products_range()].to_vec(),
            );
            if has_lookup {
                local_lookup_batch_vecs
                    .push(local_zs_partial_and_lookup[common_data.lookup_range()].to_vec());
                next_lookup_batch_vecs
                    .push(next_zs_partial_and_lookup[common_data.lookup_range()].to_vec());
            }

            for (j, &c) in local_constants_sigmas[common_data.constants_range()]
                .iter()
                .enumerate()
            {
                local_constants_batch[j * n + k] = c;
            }
            for (j, &w) in local_wires.iter().enumerate() {
                local_wires_batch[j * n + k] = w;
            }
        }

        let local_zs_batch: Vec<&[F]> =
            local_zs_batch_vecs.iter().map(|v| v.as_slice()).collect();
        let next_zs_batch: Vec<&[F]> =
            next_zs_batch_vecs.iter().map(|v| v.as_slice()).collect();
        let local_lookup_batch: Vec<&[F]> = local_lookup_batch_vecs
            .iter()
            .map(|v| v.as_slice())
            .collect();
        let next_lookup_batch: Vec<&[F]> = next_lookup_batch_vecs
            .iter()
            .map(|v| v.as_slice())
            .collect();
        let partial_products_batch: Vec<&[F]> = partial_products_batch_vecs
            .iter()
            .map(|v| v.as_slice())
            .collect();
        let s_sigmas_batch: Vec<&[F]> =
            s_sigmas_batch_vecs.iter().map(|v| v.as_slice()).collect();

        let vars_batch = EvaluationVarsBaseBatch::new(
            n,
            &local_constants_batch,
            &local_wires_batch,
            public_inputs_hash,
        );

        Ok(eval_vanishing_poly_base_batch::<F, D>(
            common_data,
            &indices_batch,
            &shifted_xs_batch,
            vars_batch,
            &local_zs_batch,
            &next_zs_batch,
            &local_lookup_batch,
            &next_lookup_batch,
            &partial_products_batch,
            &s_sigmas_batch,
            betas,
            gammas,
            deltas,
            alphas,
            &z_h_on_coset,
            &lut_re_poly_evals_refs,
        ))
    };

    // Same values as `reference_batch` for circuits without lookups: the LDE rows are gathered
    // straight into column-major batch buffers and the vanishing terms are evaluated
    // `P::WIDTH` points at a time.
    let packed_width = <<F as Packable>::Packing as PackedField>::WIDTH;
    #[cfg(all(
        feature = "runtime-simd",
        target_arch = "x86_64",
        not(feature = "cuda")
    ))]
    let packing = {
        use crate::field::goldilocks_field::GoldilocksField;
        use crate::field::runtime::Packing;
        let backend = Packing::detect();
        (core::any::TypeId::of::<F>() == core::any::TypeId::of::<GoldilocksField>()
            && backend.width() > packed_width)
            .then_some(backend)
    };
    let packed_batch = |indices_batch: &[usize], xs_batch: &[F]| -> Result<Vec<Vec<F>>> {
        let n = xs_batch.len();
        let num_routed_wires = common_data.config.num_routed_wires;
        let num_prods = common_data.num_partial_products;
        let shifted_xs_batch: Vec<F> = xs_batch.iter().map(|&x| F::coset_shift() * x).collect();
        let mut local_constants_batch = vec![F::ZERO; n * common_data.num_constants];
        let mut local_wires_batch = vec![F::ZERO; n * common_data.config.num_wires];
        let mut s_sigmas_batch = vec![F::ZERO; n * num_routed_wires];
        let mut local_zs_batch = vec![F::ZERO; n * num_challenges];
        let mut next_zs_batch = vec![F::ZERO; n * num_challenges];
        let mut partial_products_batch = vec![F::ZERO; n * num_challenges * num_prods];
        // Column `c` of point `k` goes to `[c * n + k]`.
        let scatter = |dst: &mut [F], row: &[F], k: usize| {
            for (c, &v) in row.iter().enumerate() {
                dst[c * n + k] = v;
            }
        };
        for (k, &i) in indices_batch.iter().enumerate() {
            let i_next = (i + next_step) % lde_size;
            let local_constants_sigmas = prover_data
                .constants_sigmas_commitment
                .try_get_lde_values(i, step)?;
            let local_zs_partial =
                zs_partial_products_and_lookup_commitment.try_get_lde_values(i, step)?;
            let next_zs_partial =
                zs_partial_products_and_lookup_commitment.try_get_lde_values(i_next, step)?;
            scatter(
                &mut local_constants_batch,
                &local_constants_sigmas[common_data.constants_range()],
                k,
            );
            scatter(
                &mut s_sigmas_batch,
                &local_constants_sigmas[common_data.sigmas_range()],
                k,
            );
            scatter(
                &mut local_wires_batch,
                wires_commitment.try_get_lde_values(i, step)?,
                k,
            );
            scatter(&mut local_zs_batch, &local_zs_partial[common_data.zs_range()], k);
            scatter(&mut next_zs_batch, &next_zs_partial[common_data.zs_range()], k);
            scatter(
                &mut partial_products_batch,
                &local_zs_partial[common_data.partial_products_range()],
                k,
            );
        }
        let vars_batch = EvaluationVarsBaseBatch::new(
            n,
            &local_constants_batch,
            &local_wires_batch,
            public_inputs_hash,
        );
        #[cfg(all(
            feature = "runtime-simd",
            target_arch = "x86_64",
            not(feature = "cuda")
        ))]
        let vars_batch = {
            let mut vars = vars_batch;
            vars.packing = packing.filter(|p| n % p.width() == 0);
            vars
        };
        Ok(QuotientBatch {
            common_data,
            poseidon_pair,
            indices_batch,
            xs_batch: &shifted_xs_batch,
            vars_batch,
            columns: VanishingColumnsBatch {
                local_zs: &local_zs_batch,
                next_zs: &next_zs_batch,
                partial_products: &partial_products_batch,
                s_sigmas: &s_sigmas_batch,
            },
            betas,
            gammas,
            alphas,
            z_h_on_coset: &z_h_on_coset,
        }
        .evaluate())
    };

    let use_packed = !has_lookup && !crate::util::stage_log::quotient_reference();
    let points_batches = points.par_chunks(BATCH_SIZE);
    let quotient_batches: Vec<Vec<Vec<F>>> = points_batches
        .enumerate()
        .map(|(batch_i, xs_batch)| -> Result<Vec<Vec<F>>> {
            let n = xs_batch.len();
            let indices_batch: Vec<usize> =
                (BATCH_SIZE * batch_i..BATCH_SIZE * batch_i + n).collect();

            let mut quotient_values_batch = if use_packed && n % packed_width == 0 {
                let values = packed_batch(&indices_batch, xs_batch)?;
                // Every proof made by the test suite checks the packed path against the original.
                #[cfg(any(
                    test,
                    all(
                        feature = "runtime-simd-check",
                        target_arch = "x86_64",
                        not(feature = "cuda")
                    )
                ))]
                assert!(
                    values == reference_batch(&indices_batch, xs_batch)?,
                    "packed quotient evaluation differs from the reference in batch {batch_i}"
                );
                values
            } else {
                reference_batch(&indices_batch, xs_batch)?
            };

            for (&i, quotient_values) in indices_batch.iter().zip(quotient_values_batch.iter_mut())
            {
                let denominator_inv = z_h_on_coset.eval_inverse(i);
                quotient_values
                    .iter_mut()
                    .for_each(|v| *v *= denominator_inv);
            }
            Ok(quotient_values_batch)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(quotient_batches.into_iter().flatten().collect())
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use super::*;
    use crate::field::goldilocks_field::GoldilocksField;
    use crate::fri::oracle::PolynomialBatch;
    use crate::hash::leaf_matrix::{DeviceLeaves, LeafMatrix};
    use crate::hash::merkle_tree::MerkleTree;
    use crate::iop::challenger::Challenger;
    use crate::plonk::circuit_builder::CircuitBuilder;
    use crate::plonk::circuit_data::CircuitConfig;
    use crate::plonk::config::PoseidonGoldilocksConfig;

    #[test]
    fn cpu_quotient_fallback_handles_resident_and_failing_device_leaves() {
        type F = GoldilocksField;
        type C = PoseidonGoldilocksConfig;
        const D: usize = 2;

        let mut builder = CircuitBuilder::<F, D>::new(CircuitConfig::standard_recursion_config());
        let x = builder.add_virtual_target();
        let y = builder.add_virtual_target();
        let z = builder.mul_add(x, y, x);
        builder.register_public_input(z);
        let data = builder.build::<C>();
        let common = &data.common;
        let prover_data = &data.prover_only;

        let mut inputs = PartialWitness::new();
        inputs.set_target(x, F::from_canonical_u64(7)).unwrap();
        inputs.set_target(y, F::from_canonical_u64(11)).unwrap();
        let mut pw = generate_partial_witness(inputs, prover_data, common).unwrap();
        set_lookup_wires(prover_data, common, &mut pw).unwrap();
        let public_inputs = pw.get_targets(&prover_data.public_inputs);
        let public_inputs_hash = <C as GenericConfig<D>>::InnerHasher::hash_no_pad(&public_inputs);
        let witness = pw.full_witness();
        let mut timing = TimingTree::default();

        let wires_values: Vec<PolynomialValues<F>> = witness
            .wire_values
            .iter()
            .map(|c| PolynomialValues::new(c.clone()))
            .collect();
        let wires_batch = PolynomialBatch::<F, C, D>::from_values(
            wires_values,
            common.config.fri_config.rate_bits,
            false,
            common.config.fri_config.cap_height,
            &mut timing,
            prover_data.fft_root_table.as_ref(),
        )
        .unwrap();

        let mut partial_products_and_zs =
            all_wires_permutation_partial_products(&witness, &[F::from_canonical_u64(3); 2], &[F::from_canonical_u64(5); 2], prover_data, common);
        let plonk_z_vecs: Vec<_> = partial_products_and_zs
            .iter_mut()
            .map(|v| v.pop().unwrap())
            .collect();
        let zs_vals = [plonk_z_vecs, partial_products_and_zs.concat()].concat();
        let zs_batch = PolynomialBatch::<F, C, D>::from_values(
            zs_vals,
            common.config.fri_config.rate_bits,
            false,
            common.config.fri_config.cap_height,
            &mut timing,
            prover_data.fft_root_table.as_ref(),
        )
        .unwrap();

        let betas = [F::from_canonical_u64(3); 2];
        let gammas = [F::from_canonical_u64(5); 2];
        let deltas = [];
        let alphas = [F::from_canonical_u64(7), F::from_canonical_u64(13)];

        // 1. Non-resident baseline.
        let expected = compute_quotient_polys_cpu(
            common,
            prover_data,
            &public_inputs_hash,
            &wires_batch,
            &zs_batch,
            &betas,
            &gammas,
            &deltas,
            &alphas,
        )
        .expect("non-resident CPU quotient must succeed");

        // 2. Resident (DeviceLeaves) CPU quotient fallback materializes once via try_all and matches.
        let to_device_batch = |src: &PolynomialBatch<F, C, D>, all_calls: Arc<AtomicUsize>| {
            let rows = src.merkle_tree.leaves.len();
            let width = src.merkle_tree.leaves[0].len();
            let flat: Vec<F> = src.merkle_tree.leaves.iter().flat_map(|r| r.iter().copied()).collect();
            PolynomialBatch::<F, C, D> {
                polynomials: src.polynomials.clone(),
                merkle_tree: MerkleTree {
                    leaves: LeafMatrix::from_device(DeviceLeaves::new_fallible(
                        rows,
                        width,
                        Box::new(|_| Err("per-row read must not run after materialize".into())),
                        Box::new(move || {
                            all_calls.fetch_add(1, Ordering::SeqCst);
                            Ok(flat.clone())
                        }),
                    )),
                    digests: src.merkle_tree.digests.clone(),
                    cap: src.merkle_tree.cap.clone(),
                    #[cfg(feature = "cuda")]
                    device_digests: None,
                },
                degree_log: src.degree_log,
                rate_bits: src.rate_bits,
                blinding: src.blinding,
            }
        };

        let w_calls = Arc::new(AtomicUsize::new(0));
        let z_calls = Arc::new(AtomicUsize::new(0));
        let dev_wires = to_device_batch(&wires_batch, w_calls.clone());
        let dev_zs = to_device_batch(&zs_batch, z_calls.clone());
        let got = compute_quotient_polys_cpu(
            common,
            prover_data,
            &public_inputs_hash,
            &dev_wires,
            &dev_zs,
            &betas,
            &gammas,
            &deltas,
            &alphas,
        )
        .expect("resident DeviceLeaves CPU quotient fallback must succeed");
        assert_eq!(got, expected);
        assert_eq!(w_calls.load(Ordering::SeqCst), 1);
        assert_eq!(z_calls.load(Ordering::SeqCst), 1);

        // 3. Failing DeviceLeaves returns Err cleanly (no panic) and also fails try_get_lde_values.
        let failing_batch = |src: &PolynomialBatch<F, C, D>| {
            let rows = src.merkle_tree.leaves.len();
            let width = src.merkle_tree.leaves[0].len();
            PolynomialBatch::<F, C, D> {
                polynomials: src.polynomials.clone(),
                merkle_tree: MerkleTree {
                    leaves: LeafMatrix::from_device(DeviceLeaves::new_fallible(
                        rows,
                        width,
                        Box::new(|r| Err(format!("injected row fail at {r}"))),
                        Box::new(|| Err("injected fetch_all fail".into())),
                    )),
                    digests: src.merkle_tree.digests.clone(),
                    cap: src.merkle_tree.cap.clone(),
                    #[cfg(feature = "cuda")]
                    device_digests: None,
                },
                degree_log: src.degree_log,
                rate_bits: src.rate_bits,
                blinding: src.blinding,
            }
        };
        let fail_wires = failing_batch(&wires_batch);
        assert!(fail_wires.try_get_lde_values(0, 1).is_err());
        let err = compute_quotient_polys_cpu(
            common,
            prover_data,
            &public_inputs_hash,
            &fail_wires,
            &zs_batch,
            &betas,
            &gammas,
            &deltas,
            &alphas,
        )
        .expect_err("device read failure must propagate as Err instead of panicking");
        assert!(err.to_string().contains("injected fetch_all fail"));

        // 4. Failing FRI final_poly_cpu (e.g., invalid oracle count) propagates Err cleanly without
        //    counting as a CPU fallback success.
        let mut challenger = Challenger::<F, <C as GenericConfig<D>>::Hasher>::new();
        let instance = common.get_fri_instance(<F as Extendable<D>>::Extension::from(F::from_canonical_u64(19)));
        let fri_err = PolynomialBatch::<F, C, D>::try_prove_openings(
            &instance,
            &[&wires_batch],
            &mut challenger,
            &common.fri_params,
            None,
            None,
            &mut timing,
        )
        .expect_err("invalid oracle layout must fail cleanly");
        assert!(fri_err.to_string().contains("out of bounds"));
    }
}
