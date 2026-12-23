//! Opt-in differential tests on the actual runtime-selected vector types.
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use super::{x86, HashOut, G};
use crate::field::packed::PackedField;
use crate::field::runtime::{PackedOperation, Packing};
use crate::field::types::Field64;
use crate::hash::poseidon::{
    digest_from_values, hash_or_noop_batch_packed_with, two_to_one_batch_packed_with, PoseidonHash,
};
use crate::hash::poseidon_goldilocks::packed_tests::{
    check_packed_permutation, random_raw, random_raw_vec,
};
use crate::plonk::config::Hasher;

const STATES: usize = 1 << 18;
const PAIRS: usize = 1 << 20;

struct Arithmetic;

// Raw representative predicted by CpuMul.lean, independent of the
// vector carry schedule. The u128 remainder below checks field equality too.
fn reduced_word(product: u128) -> u64 {
    let hi = (product >> 64) as u64;
    let (diff, borrow) = (product as u64).overflowing_sub(hi >> 32);
    let corrected = if borrow {
        diff.wrapping_add(G::ORDER)
    } else {
        diff
    };
    let mask = u32::MAX as u64;
    let (sum, carry) = corrected.overflowing_add((hi & mask) * mask);
    if carry {
        sum.wrapping_sub(G::ORDER)
    } else {
        sum
    }
}

impl PackedOperation for Arithmetic {
    type Input = ();
    type Output = ();

    fn run<P: PackedField<Scalar = G>>(_: &()) {
        let mut rng = ChaCha8Rng::seed_from_u64(0xA11C_E512);
        let p = G::ORDER as u128;
        for start in (0..PAIRS).step_by(P::WIDTH) {
            let mut sample = || {
                let mut v = P::ZEROS;
                for x in v.as_slice_mut() {
                    *x = random_raw(&mut rng);
                }
                v
            };
            let a = sample();
            let b = sample();
            if start < 4096 {
                let mut block = 1;
                while block <= P::WIDTH {
                    let (left, right) = a.interleave(b, block);
                    for (side, output) in [left, right].iter().enumerate() {
                        for (lane, word) in output.as_slice().iter().enumerate() {
                            let (source, index) = if block == P::WIDTH {
                                (side, lane)
                            } else {
                                ((lane / block) % 2, (lane & !block) + side * block)
                            };
                            assert_eq!(word.0, [a, b][source].as_slice()[index].0);
                        }
                    }
                    block *= 2;
                }
            }
            let results = [a + b, a - b, a * b, a.square()];
            for i in 0..P::WIDTH {
                let x = a.as_slice()[i].0 as u128;
                let y = b.as_slice()[i].0 as u128;
                let expected = [(x + y) % p, (x + 2 * p - y) % p, (x * y) % p, (x * x) % p];
                assert_eq!(
                    results[2].as_slice()[i].0,
                    reduced_word(x * y),
                    "mul {}",
                    start + i
                );
                assert_eq!(
                    results[3].as_slice()[i].0,
                    reduced_word(x * x),
                    "square {}",
                    start + i
                );
                assert_eq!(
                    results.map(|v| v.as_slice()[i].0 as u128 % p),
                    expected,
                    "pair {}",
                    start + i
                );
            }
        }
        check_packed_permutation::<P>(STATES);

        // Force otherwise rare ambiguity on full groups as well as a scalar tail.
        let rows: Vec<_> = (0..2 * P::WIDTH + 1)
            .map(|_| random_raw_vec(&mut rng, 135))
            .collect();
        let leaves = hash_or_noop_batch_packed_with::<G, P>(&rows, u64::MAX);
        super::check(&leaves, rows.iter().map(|r| PoseidonHash::hash_or_noop(r)));
        let pairs = &leaves[..2 * P::WIDTH];
        let parents = two_to_one_batch_packed_with::<G, P>(pairs, u64::MAX);
        super::check(
            &parents,
            pairs
                .chunks_exact(2)
                .map(|d| PoseidonHash::two_to_one(d[0], d[1])),
        );
    }
}

#[test]
#[ignore = "release stress test on a SIMD host"]
fn boundary_sweep() {
    let backends = [Packing::avx2(), Packing::avx512()];
    assert!(backends.iter().any(Option::is_some), "requires AVX2");
    for backend in backends.into_iter().flatten() {
        backend.bind::<Arithmetic>().call(&());
        let kernels = x86::bind(backend);
        let mut rng = ChaCha8Rng::seed_from_u64(0xB0AD_2026);
        let mut outputs = 0;
        // Every residue modulo both vector widths, including empty batches.
        // Sweep the first 32 sponge blocks and longer rate boundaries.
        for len in (0..=257).chain([511, 512, 513, 1023, 1024, 1025]) {
            for n in 0..=33 {
                let mut rows: Vec<_> = (0..n).map(|_| random_raw_vec(&mut rng, len)).collect();
                let children: Vec<_> = (0..2 * n)
                    .map(|_| HashOut {
                        elements: core::array::from_fn(|_| random_raw(&mut rng)),
                    })
                    .collect();
                // Test builds check every result against the scalar path.
                kernels.leaves(&rows);
                kernels.parents(&children);
                if let Some(row) = rows.get_mut(n / 2) {
                    row.push(random_raw(&mut rng));
                }
                kernels.leaves(&rows);
                outputs += n;
            }
        }
        eprintln!(
            "{backend:?}: {PAIRS} arithmetic pairs, {STATES} states, {} leaves, {outputs} parents",
            2 * outputs
        );
    }
}

#[test]
fn digest_threshold_neighborhoods() {
    let bound = G::ORDER.wrapping_neg();
    for center in [0, bound, 1 << 63, G::ORDER] {
        for offset in -4096i64..=4096 {
            let raw = center.wrapping_add_signed(offset);
            for i in 0..4 {
                let mut words = [G(bound); 4];
                words[i] = G(raw);
                let got = digest_from_values(words, bound);
                let residue = raw % G::ORDER;
                assert_eq!(got.is_none(), residue < bound);
                if let Some(digest) = got {
                    assert_eq!(digest.elements.map(|x| x.0), words.map(|x| x.0));
                }
            }
        }
    }
}
