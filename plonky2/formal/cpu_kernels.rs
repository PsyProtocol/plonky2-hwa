//! Verification-only entry points. Compile the actual backend modules with
//! the same feature sets as field/src/runtime.rs, without exposing new APIs.
#![allow(incomplete_features)]
#![feature(specialization)]
use ops::Square;
use packed::PackedField;
pub use plonky2_field::{goldilocks_field, ops, packed, types};

#[path = "../../field/src/arch/x86_64/avx2_goldilocks_field.rs"]
mod avx2;
#[path = "../../field/src/arch/x86_64/avx512_goldilocks_field.rs"]
mod avx512;

#[path = "../../field/src/runtime/fft_pair.rs"]
mod fft_pair;

macro_rules! kernels {
    ($ty:ty, $features:literal, $add:ident, $sub:ident, $mul:ident, $square:ident, $pair:ident,
     $($shuffle:ident : $size:literal),+) => {
        #[no_mangle]
        #[target_feature(enable = $features)]
        pub unsafe extern "C" fn $add(x: &$ty, y: &$ty, out: &mut $ty) {
            *out = *x + *y;
        }
        #[no_mangle]
        #[target_feature(enable = $features)]
        pub unsafe extern "C" fn $sub(x: &$ty, y: &$ty, out: &mut $ty) {
            *out = *x - *y;
        }
        #[no_mangle]
        #[target_feature(enable = $features)]
        pub unsafe extern "C" fn $mul(x: &$ty, y: &$ty, out: &mut $ty) {
            *out = *x * *y;
        }
        #[no_mangle]
        #[target_feature(enable = $features)]
        pub unsafe extern "C" fn $square(x: &$ty, _y: &$ty, out: &mut $ty) {
            *out = x.square();
        }
        #[no_mangle]
        #[target_feature(enable = $features)]
        pub unsafe extern "C" fn $pair(x: &$ty, y: &$ty, out: &mut [$ty; 2]) {
            (out[0].0, out[1].0) = fft_pair::raw_pair(x.0, y.0);
        }
        $(
            #[no_mangle]
            #[target_feature(enable = $features)]
            pub unsafe extern "C" fn $shuffle(x: &$ty, y: &$ty, out: &mut [$ty; 2]) {
                let (a, b) = x.interleave(*y, $size);
                *out = [a, b];
            }
        )+
    };
}

kernels!(avx2::Avx2GoldilocksField, "avx2", add4, sub4, mul4, square4, pair4,
    zip4_1: 1, zip4_2: 2, zip4_4: 4);
kernels!(avx512::Avx512GoldilocksField, "avx512f,avx512dq,avx512bw,avx512cd,avx512vl",
    add8, sub8, mul8, square8, pair8, zip8_1: 1, zip8_2: 2, zip8_4: 4, zip8_8: 8);
