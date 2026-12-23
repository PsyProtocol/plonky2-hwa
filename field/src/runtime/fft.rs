//! Runtime selection after the shared bit reversal. The IFFT normalization
//! and the padding permutation remain in the original scalar code.
use super::{Avx2GoldilocksField, Avx512GoldilocksField, Backend, GoldilocksField as G, Packing};
use crate::fft::{fft_classic_simd, FftPair, FftRootTable};
use crate::packed::PackedField;
use crate::types::Field;

pub(crate) trait Dispatch: Field {
    fn try_fft(values: &mut [Self], r: usize, lg_n: usize, roots: &FftRootTable<Self>) -> bool;
}

impl<F: Field> Dispatch for F {
    #[inline]
    default fn try_fft(_: &mut [F], _: usize, _: usize, _: &FftRootTable<F>) -> bool {
        false
    }
}

impl Dispatch for G {
    #[inline]
    fn try_fft(values: &mut [G], r: usize, lg_n: usize, roots: &FftRootTable<G>) -> bool {
        // Preserve the existing packed representation in target-specific builds.
        if cfg!(target_feature = "avx2") || values.len() < 2 * Avx2GoldilocksField::WIDTH {
            return false;
        }
        run(Packing::detect(), values, r, lg_n, roots)
    }
}

pub(crate) fn run(
    packing: Packing,
    values: &mut [G],
    r: usize,
    lg_n: usize,
    roots: &FftRootTable<G>,
) -> bool {
    // Sub-width layers operate on pairs of vectors.
    if packing.width() == 1 || values.len() < 2 * packing.width() {
        return false;
    }
    #[cfg(feature = "runtime-simd-check")]
    let mut expected = values.to_vec();

    // SAFETY: Packing is constructed only after checking the target features.
    unsafe {
        match packing.0 {
            Backend::Avx512 => fft_avx512(values, r, lg_n, roots),
            Backend::Avx2 => fft_avx2(values, r, lg_n, roots),
            Backend::Scalar => unreachable!(),
        }
    }

    #[cfg(feature = "runtime-simd-check")]
    {
        fft_classic_simd::<G>(&mut expected, r, lg_n, roots);
        for (i, (a, b)) in values.iter().zip(expected).enumerate() {
            assert_eq!(a.0, b.0, "FFT mismatch at {i}, lg_n={lg_n}, r={r}");
        }
    }
    true
}

#[target_feature(enable = "avx2")]
unsafe fn fft_avx2(values: &mut [G], r: usize, lg_n: usize, roots: &FftRootTable<G>) {
    fft_classic_simd::<Avx2GoldilocksField>(values, r, lg_n, roots);
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512cd,avx512vl")]
unsafe fn fft_avx512(values: &mut [G], r: usize, lg_n: usize, roots: &FftRootTable<G>) {
    fft_classic_simd::<Avx512GoldilocksField>(values, r, lg_n, roots);
}

macro_rules! impl_fft_pair {
    ($ty:ty) => {
        impl FftPair for $ty {
            #[inline(always)]
            fn fft_pair(self, t: Self) -> (Self, Self) {
                if cfg!(target_feature = "avx2") {
                    return (self + t, self - t);
                }
                let (lo, hi) = super::fft_pair::raw_pair(self.0, t.0);
                (Self(lo), Self(hi))
            }
        }
    };
}
impl_fft_pair!(Avx2GoldilocksField);
impl_fft_pair!(Avx512GoldilocksField);
