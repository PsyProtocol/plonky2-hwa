//! Hashing configuration to be used when building a circuit.
//!
//! This module defines a [`Hasher`] trait as well as its recursive
//! counterpart [`AlgebraicHasher`] for in-circuit hashing. It also
//! provides concrete configurations, one fully recursive leveraging
//! the Poseidon hash function both internally and natively, and one
//! mixing Poseidon internally and truncated Keccak externally.

#[cfg(not(feature = "std"))]
use alloc::{vec, vec::Vec};
use core::fmt::Debug;

use plonky2_field::polynomial::PolynomialValues;
use plonky2_maybe_rayon::*;
use plonky2_util::log2_strict;
use serde::de::DeserializeOwned;
use serde::Serialize;

use crate::field::extension::quadratic::QuadraticExtension;
use crate::field::extension::{Extendable, FieldExtension};
use crate::field::fft::FftRootTable;
use crate::field::goldilocks_field::GoldilocksField;
use crate::field::polynomial::PolynomialCoeffs;
use crate::fri::oracle::PolynomialBatch;
use crate::hash::hash_types::{HashOut, RichField};
use crate::hash::hashing::PlonkyPermutation;
use crate::hash::keccak::KeccakHash;
use crate::hash::merkle_tree::MerkleTree;
use crate::hash::poseidon::PoseidonHash;
use crate::iop::target::{BoolTarget, Target};
use crate::plonk::circuit_builder::CircuitBuilder;
use crate::timed;
use crate::util::timing::TimingTree;
use crate::util::{reverse_index_bits_in_place, transpose};

pub trait GenericHashOut<F: RichField>:
    Copy + Clone + Debug + Eq + PartialEq + Send + Sync + Serialize + DeserializeOwned
{
    fn to_bytes(&self) -> Vec<u8>;
    fn from_bytes(bytes: &[u8]) -> Self;

    fn to_vec(&self) -> Vec<F>;
}

/// Trait for hash functions.
pub trait Hasher<F: RichField>:
    'static + Sized + Copy + Debug + Eq + PartialEq + Send + Sync
{
    /// Tagged outer transcript over canonical little-endian 32-byte scalars.
    /// Existing BN254 hashers inherit the forwarding implementation.
    const USE_SCALAR_TRANSCRIPT: bool = Self::USE_BN254_TRANSCRIPT;

    fn scalar_transcript_round(
        state: &mut [[u8; 32]; 4],
        inputs: &[[u8; 32]],
        tag: u64,
    ) -> [F; 3] {
        Self::bn254_transcript_round(state, inputs, tag)
    }

    /// Select the BN254 Poseidon v1 transcript for non-recursive outer proofs.
    const USE_BN254_TRANSCRIPT: bool = false;
    fn bn254_transcript_round(
        _state: &mut [[u8; 32]; 4],
        _inputs: &[[u8; 32]],
        _tag: u64,
    ) -> [F; 3] {
        unreachable!()
    }
    /// Size of `Hash` in bytes.
    const HASH_SIZE: usize;

    /// Hash Output
    type Hash: GenericHashOut<F>;

    /// Permutation used in the sponge construction.
    type Permutation: PlonkyPermutation<F>;

    /// Hash a message without any padding step. Note that this can enable length-extension attacks.
    /// However, it is still collision-resistant in cases where the input has a fixed length.
    fn hash_no_pad(input: &[F]) -> Self::Hash;

    /// Pad the message using the `pad10*1` rule, then hash it.
    fn hash_pad(input: &[F]) -> Self::Hash {
        let mut padded_input = input.to_vec();
        padded_input.push(F::ONE);
        while (padded_input.len() + 1) % Self::Permutation::RATE != 0 {
            padded_input.push(F::ZERO);
        }
        padded_input.push(F::ONE);
        Self::hash_no_pad(&padded_input)
    }

    /// Hash the slice if necessary to reduce its length to ~256 bits. If it already fits, this is a
    /// no-op.
    fn hash_or_noop(inputs: &[F]) -> Self::Hash {
        if inputs.len() * 8 <= Self::HASH_SIZE {
            let mut inputs_bytes = vec![0u8; Self::HASH_SIZE];
            for i in 0..inputs.len() {
                inputs_bytes[i * 8..(i + 1) * 8]
                    .copy_from_slice(&inputs[i].to_canonical_u64().to_le_bytes());
            }
            Self::Hash::from_bytes(&inputs_bytes)
        } else {
            Self::hash_no_pad(inputs)
        }
    }

    fn two_to_one(left: Self::Hash, right: Self::Hash) -> Self::Hash;

    /// Compile-time batch width. Use [`Hasher::batch_width`] for runtime dispatch.
    const BATCH_WIDTH: usize = 1;

    /// Effective number of independent inputs processed at once. Merkle construction
    /// uses the batch methods when this is greater than one.
    #[inline]
    fn batch_width() -> usize {
        Self::BATCH_WIDTH
    }

    /// Hashes every input with [`Hasher::hash_or_noop`].
    ///
    /// Implementations must return exactly `inputs.iter().map(|x| Self::hash_or_noop(x))`, down
    /// to the in-memory representation of every digest.
    fn hash_or_noop_batch(inputs: &[Vec<F>]) -> Vec<Self::Hash> {
        inputs.iter().map(|x| Self::hash_or_noop(x)).collect()
    }

    /// Compresses consecutive pairs: output `i` is
    /// `Self::two_to_one(inputs[2 * i], inputs[2 * i + 1])`. `inputs.len()` must be even.
    ///
    /// Implementations must match [`Hasher::two_to_one`] exactly, down to the in-memory
    /// representation of every digest.
    fn two_to_one_batch(inputs: &[Self::Hash]) -> Vec<Self::Hash> {
        assert_eq!(
            inputs.len() % 2,
            0,
            "two_to_one_batch needs an even number of inputs"
        );
        inputs
            .chunks_exact(2)
            .map(|pair| Self::two_to_one(pair[0], pair[1]))
            .collect()
    }
}

/// Trait for algebraic hash functions, built from a permutation using the sponge construction.
pub trait AlgebraicHasher<F: RichField>: 'static + Hasher<F, Hash = HashOut<F>> {
    type AlgebraicPermutation: PlonkyPermutation<Target>;

    /// Circuit to conditionally swap two chunks of the inputs (useful in verifying Merkle proofs),
    /// then apply the permutation.
    fn permute_swapped<const D: usize>(
        inputs: Self::AlgebraicPermutation,
        swap: BoolTarget,
        builder: &mut CircuitBuilder<F, D>,
    ) -> Self::AlgebraicPermutation
    where
        F: RichField + Extendable<D>;
}

/// Trait to abstract heavy prover computations (FFT + Merkle Hashing).
/// An external crate can implement this to provide GPU acceleration.
pub trait ProverCompute<F: RichField + Extendable<D>, C: GenericConfig<D, F = F>, const D: usize>:
    'static + Debug + Clone + Send + Sync
{
    /// Takes polynomial coefficients, performs ifft, then performs LDE (FFT), and commits to the Merkle tree.

    fn transpose_and_compute_from_coeffs(
        timing: &mut TimingTree,
        pre_transposed_quotient_polys: Vec<Vec<F>>,
        quotient_degree: usize,
        degree: usize,
        rate_bits: usize,
        blinding: bool,
        cap_height: usize,
        fft_root_table: Option<&FftRootTable<F>>,
    ) -> anyhow::Result<PolynomialBatch<F, C, D>>;

    fn compute_from_values(
        timing: &mut TimingTree,
        values: Vec<PolynomialValues<F>>,
        rate_bits: usize,
        blinding: bool,
        cap_height: usize,
        fft_root_table: Option<&FftRootTable<F>>,
    ) -> anyhow::Result<PolynomialBatch<F, C, D>>;

    /// Takes polynomial coefficients, performs LDE (FFT), and commits to the Merkle tree.
    fn compute_from_coeffs(
        timing: &mut TimingTree,
        polynomials: Vec<PolynomialCoeffs<F>>,
        cap_height: usize,
        rate_bits: usize,
        blinding: bool,
        fft_root_table: Option<&FftRootTable<F>>,
    ) -> anyhow::Result<PolynomialBatch<F, C, D>>;

    fn build_merkle_tree(
        timing: &mut TimingTree,
        leaves: Vec<Vec<F>>,
        cap_height: usize,
    ) -> anyhow::Result<MerkleTree<F, C::Hasher>>;
}

const LDE_BATCH_COLUMNS: usize = 32;
const LDE_BATCH_COLUMN_THRESHOLD: usize = 64;
const LDE_BATCH_MIN_DEGREE: usize = 1024;

/// All columns of a commitment must use the same FFT domain.
fn commitment_dimensions<F: RichField>(
    mut lengths: impl Iterator<Item = usize>,
    rate_bits: usize,
) -> anyhow::Result<(usize, usize)> {
    let degree = lengths.next().ok_or_else(|| anyhow::anyhow!("empty polynomial batch"))?;
    anyhow::ensure!(degree.is_power_of_two(), "invalid polynomial length {degree}");
    for (i, len) in lengths.enumerate() {
        anyhow::ensure!(
            len == degree,
            "polynomial column {} has length {len}, expected {degree}",
            i + 1
        );
    }
    // Checking only the shift count would still allow high bits of degree
    // to be shifted out. Validate the entire domain before any CPU or GPU FFT.
    let degree_bits = log2_strict(degree);
    anyhow::ensure!(
        rate_bits < usize::BITS as usize - degree_bits
            && degree_bits + rate_bits <= F::TWO_ADICITY,
        "invalid LDE domain for degree {degree} and rate_bits {rate_bits}"
    );
    Ok((degree, degree << rate_bits))
}

/// Append consecutive columns to each leaf in polynomial order. Bit reversal
/// is applied once to the complete rows, exactly as for the full transpose.
fn lde_leaves_in_batches<F: RichField>(
    polynomials: &[PolynomialCoeffs<F>],
    rows: usize,
    rate_bits: usize,
    fft_root_table: Option<&FftRootTable<F>>,
) -> Vec<Vec<F>> {
    let mut leaves = vec![Vec::new(); rows];
    let degree = rows >> rate_bits;
    let powers: Vec<_> = F::coset_shift().powers().take(degree).collect();
    let generated;
    let roots = match fft_root_table {
        Some(table) => table,
        None => {
            generated = crate::field::fft::fft_root_table(rows);
            &generated
        }
    };
    for batch in polynomials.chunks(LDE_BATCH_COLUMNS) {
        let columns: Vec<Vec<F>> = crate::util::stage_log::acc("lde", || {
            batch
                .par_iter()
                .map(|p| {
                    // Shift before padding: zero coefficients stay zero on the coset.
                    let mut coeffs = Vec::with_capacity(rows);
                    coeffs.extend_from_slice(&p.coeffs);
                    crate::field::batch_util::batch_multiply_inplace(&mut coeffs, &powers);
                    crate::field::fft::fft_with_padding(coeffs, rate_bits, roots).values
                })
                .collect()
        });
        crate::util::stage_log::acc("transpose_bitrev", || {
            leaves.par_iter_mut().enumerate().for_each(|(i, leaf)| {
                if leaf.is_empty() {
                    leaf.reserve_exact(polynomials.len());
                }
                leaf.extend(columns.iter().map(|column| column[i]));
            });
        });
    }
    crate::util::stage_log::acc("transpose_bitrev", || reverse_index_bits_in_place(&mut leaves));
    leaves
}

/// Default CPU implementation of `ProverCompute`.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct CpuProverCompute;
impl<F: RichField + Extendable<D>, C: GenericConfig<D, F = F>, const D: usize>
    ProverCompute<F, C, D> for CpuProverCompute
{
    fn compute_from_coeffs(
        timing: &mut TimingTree,
        polynomials: Vec<PolynomialCoeffs<F>>,
        cap_height: usize,
        rate_bits: usize,
        blinding: bool,
        fft_root_table: Option<&FftRootTable<F>>,
    ) -> anyhow::Result<PolynomialBatch<F, C, D>> {
        //println!("CPU ProverCompute::compute_from_coeffs called");
        let commit_start = crate::util::stage_log::generators_start();
        let (degree, rows) =
            commitment_dimensions::<F>(polynomials.iter().map(PolynomialCoeffs::len), rate_bits)?;
        let lg_n = log2_strict(degree);
        let cols = polynomials.len();
        #[cfg(feature = "cuda")]
        let cpu_reason = match crate::gpu::try_commit::<F, C::Hasher>(&polynomials, rate_bits, blinding, cap_height) {
            Ok(merkle_tree) => {
                return Ok(PolynomialBatch {
                    polynomials,
                    merkle_tree,
                    degree_log: lg_n,
                    rate_bits,
                    blinding,
                });
            }
            Err(reason) => reason,
        };
        #[cfg(not(feature = "cuda"))]
        let cpu_reason = "gpu_not_built";
        const SALT_SIZE: usize = 4;
        let salt_size = if blinding { SALT_SIZE } else { 0 };

        // Bound the temporary column storage for wide commitments. Leave blinded
        // batches on the original path, including salt generation and ordering.
        let leaves = if !blinding && cols > LDE_BATCH_COLUMN_THRESHOLD
            && degree >= LDE_BATCH_MIN_DEGREE
        {
            timed!(
                timing,
                "generate LDE leaves in batches",
                lde_leaves_in_batches(&polynomials, rows, rate_bits, fft_root_table)
            )
        } else {
            let lde_values: Vec<Vec<F>> = timed!(
                timing,
                "generate LDE values",
                crate::util::stage_log::acc("lde", || polynomials
                    .par_iter()
                    .map(|p| {
                        p.lde(rate_bits)
                            .coset_fft_with_options(F::coset_shift(), Some(rate_bits), fft_root_table)
                            .values
                    })
                    .chain(
                        (0..salt_size)
                            .into_par_iter()
                            .map(|_| F::rand_vec(rows)),
                    )
                    .collect())
            );

            crate::util::stage_log::acc("transpose_bitrev", || {
                let mut leaves = transpose(&lde_values);
                reverse_index_bits_in_place(&mut leaves);
                leaves
            })
        };

        let merkle_tree = timed!(
            timing,
            "Merkle tree",
            crate::util::stage_log::acc("merkle", || {
                <Self as ProverCompute<F, C, D>>::build_merkle_tree(timing, leaves, cap_height)
            })?
        );
        #[cfg(feature = "cuda")]
        crate::gpu::count_cpu_commit();
        crate::util::stage_log::commit_end(commit_start, "cpu", cpu_reason, lg_n, rate_bits, cols);
        Ok(PolynomialBatch {
            polynomials,
            merkle_tree,
            degree_log: lg_n,
            rate_bits,
            blinding,
        })
    }

    fn compute_from_values(
        timing: &mut TimingTree,
        values: Vec<PolynomialValues<F>>,
        rate_bits: usize,
        blinding: bool,
        cap_height: usize,
        fft_root_table: Option<&FftRootTable<F>>,
    ) -> anyhow::Result<PolynomialBatch<F, C, D>> {
        // Reject malformed columns before the GPU attempt or any CPU IFFT.
        commitment_dimensions::<F>(values.iter().map(PolynomialValues::len), rate_bits)?;
        #[cfg(feature = "cuda")]
        if let Ok((merkle_tree, polynomials)) =
            crate::gpu::try_commit_values::<F, C::Hasher>(&values, rate_bits, blinding, cap_height)
        {
            let degree_log = log2_strict(values[0].len());
            return Ok(PolynomialBatch { polynomials, merkle_tree, degree_log, rate_bits, blinding });
        }
        // All columns use the same interpolation domain (validated above).
        let roots = crate::field::fft::fft_root_table(values[0].len());
        let coeffs = timed!(
            timing,
            "IFFT",
            crate::util::stage_log::acc("ifft", || values
                .into_par_iter()
                .map(|v| crate::field::fft::ifft_with_options(v, None, Some(&roots)))
                .collect::<Vec<_>>())
        );
        Self::compute_from_coeffs(
            timing,
            coeffs,
            cap_height,
            rate_bits,
            blinding,
            fft_root_table,
        )
    }

    fn transpose_and_compute_from_coeffs(
        timing: &mut TimingTree,
        pre_transposed_quotient_polys: Vec<Vec<F>>,
        quotient_degree: usize,
        degree: usize,
        rate_bits: usize,
        blinding: bool,
        cap_height: usize,
        fft_root_table: Option<&FftRootTable<F>>,
    ) -> anyhow::Result<PolynomialBatch<F, C, D>> {
        //println!("CPU ProverCompute::transpose_and_compute_from_coeffs called");
        let quotient_polys: Vec<PolynomialCoeffs<F>> = timed!(
            timing,
            "coset IFFT quotient polys",
            crate::util::stage_log::acc("quotient_coset_ifft", || transpose(
                &pre_transposed_quotient_polys
            )
            .into_par_iter()
            .map(PolynomialValues::new)
            .map(|values| values.coset_ifft(F::coset_shift()))
            .collect::<Vec<_>>())
        );

        let all_quotient_poly_chunks: Vec<PolynomialCoeffs<F>> = timed!(
            timing,
            "split up quotient polys",
            quotient_polys
                .into_par_iter()
                .flat_map(|mut quotient_poly| {
                    quotient_poly.trim_to_len(quotient_degree).expect(
                        "Quotient has failed, the vanishing polynomial is not divisible by Z_H",
                    );
                    // Split quotient into degree-n chunks.
                    quotient_poly.chunks(degree)
                })
                .collect()
        );

        let quotient_polys_commitment = timed!(
            timing,
            "commit to quotient polys",
            Self::compute_from_coeffs(
                timing,
                all_quotient_poly_chunks,
                cap_height,
                rate_bits,
                blinding,
                fft_root_table,
            )?
        );
        Ok(quotient_polys_commitment)
    }

    fn build_merkle_tree(
        timing: &mut TimingTree,
        leaves: Vec<Vec<F>>,
        cap_height: usize,
    ) -> anyhow::Result<MerkleTree<F, C::Hasher>> {
        //println!("CPU ProverCompute::build_merkle_tree called");
        let merkle_tree = timed!(timing, "Merkle tree", MerkleTree::new(leaves, cap_height));
        Ok(merkle_tree)
    }
}

/// Generic configuration trait.
pub trait GenericConfig<const D: usize>:
    'static + Debug + Clone + Sync + Sized + Send + Eq + PartialEq
{
    /// Main field.
    type F: RichField + Extendable<D, Extension = Self::FE>;
    /// Field extension of degree D of the main field.
    type FE: FieldExtension<D, BaseField = Self::F>;
    /// Hash function used for building Merkle trees.
    type Hasher: Hasher<Self::F>;
    /// Algebraic hash function used for the challenger and hashing public inputs.
    type InnerHasher: AlgebraicHasher<Self::F>;
    /// The engine used for FFTs and Merkle Trees.
    type Compute: ProverCompute<Self::F, Self, D>;
}

/// Configuration using Poseidon over the Goldilocks field.
#[derive(Debug, Copy, Clone, Default, Eq, PartialEq, Serialize)]
pub struct PoseidonGoldilocksConfig;
impl GenericConfig<2> for PoseidonGoldilocksConfig {
    type F = GoldilocksField;
    type FE = QuadraticExtension<Self::F>;
    type Hasher = PoseidonHash;
    type InnerHasher = PoseidonHash;
    type Compute = CpuProverCompute;
}

/// Configuration using truncated Keccak over the Goldilocks field.
#[derive(Debug, Copy, Clone, Default, Eq, PartialEq)]
pub struct KeccakGoldilocksConfig;
impl GenericConfig<2> for KeccakGoldilocksConfig {
    type F = GoldilocksField;
    type FE = QuadraticExtension<Self::F>;
    type Hasher = KeccakHash<25>;
    type InnerHasher = PoseidonHash;
    type Compute = CpuProverCompute;
}

#[cfg(test)]
#[test]
fn batched_lde_leaves_match_full_transpose() {
    use crate::field::{fft::fft_root_table, types::Field};

    type F = GoldilocksField;
    for (cols, degree, rate_bits) in [
        (65, 1024, 0),
        (65, 1024, 1),
        (80, 1024, 2),
        (135, 1024, 3),
        (224, 1024, 3),
    ] {
        let polys: Vec<_> = (0..cols)
            .map(|i| PolynomialCoeffs::new((0..degree)
                .map(|j| F::from_canonical_usize(i * degree + j + 1))
                .collect()))
            .collect();
        let table = fft_root_table::<F>(degree << rate_bits);
        let columns: Vec<_> = polys.iter().map(|p| {
            p.lde(rate_bits)
                .coset_fft_with_options(F::coset_shift(), Some(rate_bits), Some(&table))
                .values
        }).collect();
        let mut expected = transpose(&columns);
        reverse_index_bits_in_place(&mut expected);
        for roots in [None, Some(&table)] {
            let actual = lde_leaves_in_batches(&polys, degree << rate_bits, rate_bits, roots);
            assert_eq!(actual.len(), expected.len());
            for (row, (a, b)) in actual.iter().zip(&expected).enumerate() {
                assert_eq!(a, b, "leaf {row} of {cols} columns");
            }
        }
    }
}

#[test]
fn commitments_reject_invalid_column_lengths() {
    type Batch = PolynomialBatch<GoldilocksField, PoseidonGoldilocksConfig, 2>;
    let mut timing = TimingTree::default();
    for columns in [
        vec![],
        vec![PolynomialCoeffs::empty()],
        vec![PolynomialCoeffs::zero(3)],
    ] {
        assert!(Batch::from_coeffs(columns, 1, false, 0, &mut timing, None).is_err());
    }
    // Exercise both sides of the batching threshold and the blinded path.
    for (width, len, blinded) in [(64, 512, false), (65, 2048, false), (65, 512, true)] {
        let mut columns = vec![PolynomialCoeffs::zero(1024); width];
        columns[width - 1] = PolynomialCoeffs::zero(len);
        assert!(Batch::from_coeffs(columns, 1, blinded, 0, &mut timing, None).is_err());
    }
    let values = vec![PolynomialValues::zero(8), PolynomialValues::zero(4)];
    assert!(Batch::from_values(values, 1, false, 0, &mut timing, None).is_err());
}

#[test]
fn commitments_reject_oversized_lde_domains() {
    type F = GoldilocksField;
    type Batch = PolynomialBatch<F, PoseidonGoldilocksConfig, 2>;
    let mut timing = TimingTree::default();
    // Include a shift smaller than the word width that would discard the
    // degree's leading bit, and a domain beyond the field's two-adicity.
    for rate in [usize::BITS as usize - 3, usize::MAX, 30] {
        let coeffs = vec![PolynomialCoeffs::zero(8)];
        assert!(Batch::from_coeffs(coeffs, rate, false, 0, &mut timing, None).is_err());
        let values = vec![PolynomialValues::zero(8)];
        assert!(Batch::from_values(values, rate, true, 0, &mut timing, None).is_err());
    }
}
