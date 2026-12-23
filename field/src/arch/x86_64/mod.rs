#[cfg(any(
    feature = "runtime-simd",
    all(
        target_feature = "avx2",
        not(all(
            target_feature = "avx512bw",
            target_feature = "avx512cd",
            target_feature = "avx512dq",
            target_feature = "avx512f",
            target_feature = "avx512vl"
        ))
    )
))]
pub mod avx2_goldilocks_field;

#[cfg(any(
    feature = "runtime-simd",
    all(
        target_feature = "avx512bw",
        target_feature = "avx512cd",
        target_feature = "avx512dq",
        target_feature = "avx512f",
        target_feature = "avx512vl"
    )
))]
pub mod avx512_goldilocks_field;

// Iterator::reduce may call a baseline fold outside the target-feature
// function. Keep the same left-to-right product inside the vector kernel.
#[cfg(feature = "runtime-simd")]
#[inline(always)]
fn product<P: crate::packed::PackedField>(mut iter: impl Iterator<Item = P>) -> P {
    let mut value = iter.next().unwrap_or(P::ONES);
    for term in iter {
        value *= term;
    }
    value
}
