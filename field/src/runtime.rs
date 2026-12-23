//! Checked dispatch for operations on packed Goldilocks values. The concrete
//! SIMD types stay private: their arithmetic assumes the CPU supports them.

use std::sync::OnceLock;

#[cfg(not(feature = "cuda"))]
pub(crate) mod fft;
#[cfg(not(feature = "cuda"))]
mod fft_pair;

use crate::arch::x86_64::avx2_goldilocks_field::Avx2GoldilocksField;
use crate::arch::x86_64::avx512_goldilocks_field::Avx512GoldilocksField;
use crate::goldilocks_field::GoldilocksField;
use crate::packed::PackedField;
use crate::types::Field;

/// A batch of work that can run at any supported width. Inline `run` into
/// the target-feature entry point so arithmetic can use its instructions.
pub trait PackedOperation {
    type Input: ?Sized;
    type Output;
    fn run<P: PackedField<Scalar = GoldilocksField>>(input: &Self::Input) -> Self::Output;
}

#[derive(Clone, Copy, Debug)]
pub struct Packing(Backend);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Backend {
    Scalar,
    Avx2,
    Avx512,
}

// Keep the feature predicate independent of instruction execution. Synthetic
// capability sets used by tests cannot create a public Packing token.
fn select(avx2: bool, avx512: [bool; 5]) -> Backend {
    if !avx2 {
        Backend::Scalar
    } else if avx512.into_iter().all(|enabled| enabled) {
        Backend::Avx512
    } else {
        Backend::Avx2
    }
}

impl Packing {
    pub fn detect() -> Self {
        static PACKING: OnceLock<Packing> = OnceLock::new();
        *PACKING.get_or_init(|| {
            Self(select(
                is_x86_feature_detected!("avx2"),
                [
                    is_x86_feature_detected!("avx512f"),
                    is_x86_feature_detected!("avx512dq"),
                    is_x86_feature_detected!("avx512bw"),
                    is_x86_feature_detected!("avx512cd"),
                    is_x86_feature_detected!("avx512vl"),
                ],
            ))
        })
    }

    pub fn avx2() -> Option<Self> {
        is_x86_feature_detected!("avx2").then_some(Self(Backend::Avx2))
    }

    pub fn avx512() -> Option<Self> {
        let packing = Self::detect();
        (packing.0 == Backend::Avx512).then_some(packing)
    }

    pub fn width(self) -> usize {
        match self.0 {
            Backend::Scalar => 1,
            Backend::Avx2 => Avx2GoldilocksField::WIDTH,
            Backend::Avx512 => Avx512GoldilocksField::WIDTH,
        }
    }

    /// Resolve the feature check once and retain a callable entry point.
    pub fn bind<T: PackedOperation>(self) -> Kernel<T::Input, T::Output> {
        Kernel(match self.0 {
            Backend::Avx512 => run_avx512::<T>,
            Backend::Avx2 => run_avx2::<T>,
            Backend::Scalar => T::run::<GoldilocksField>,
        })
    }
}

/// A by-value operation may own mutable borrows for the duration of the
/// call. The caller never needs to name or cast a concrete vector type.
pub trait PackedTask<F: Field> {
    type Output;
    fn run<P: PackedField<Scalar = F>>(self) -> Self::Output;
}

trait Dispatch: Field {
    fn execute<T: PackedTask<Self>>(packing: Packing, task: T) -> T::Output;
}

impl<F: Field> Dispatch for F {
    #[inline]
    default fn execute<T: PackedTask<Self>>(_: Packing, task: T) -> T::Output {
        task.run::<Self>()
    }
}

impl Dispatch for GoldilocksField {
    #[inline]
    fn execute<T: PackedTask<Self>>(packing: Packing, task: T) -> T::Output {
        // SAFETY: Packing constructors check the features of the selected entry point.
        unsafe {
            match packing.0 {
                Backend::Scalar => task.run::<Self>(),
                Backend::Avx2 => task_avx2(task),
                Backend::Avx512 => task_avx512(task),
            }
        }
    }
}

impl Packing {
    /// Other fields have no runtime backend and execute in scalar form.
    #[inline]
    pub fn execute<F: Field, T: PackedTask<F>>(self, task: T) -> T::Output {
        F::execute(self, task)
    }
}

#[target_feature(enable = "avx2")]
unsafe fn task_avx2<T: PackedTask<GoldilocksField>>(task: T) -> T::Output {
    task.run::<Avx2GoldilocksField>()
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512cd,avx512vl")]
unsafe fn task_avx512<T: PackedTask<GoldilocksField>>(task: T) -> T::Output {
    task.run::<Avx512GoldilocksField>()
}

/// Only a checked Packing can construct a kernel. The function pointer stays private.
#[derive(Debug)]
pub struct Kernel<I: ?Sized, O>(unsafe fn(&I) -> O);

impl<I: ?Sized, O> Kernel<I, O> {
    #[inline]
    pub fn call(&self, input: &I) -> O {
        // SAFETY: bind selects an entry point only after checking its target features.
        unsafe { (self.0)(input) }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn run_avx2<T: PackedOperation>(input: &T::Input) -> T::Output {
    T::run::<Avx2GoldilocksField>(input)
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512cd,avx512vl")]
unsafe fn run_avx512<T: PackedOperation>(input: &T::Input) -> T::Output {
    T::run::<Avx512GoldilocksField>(input)
}

#[test]
fn dispatch_for_all_cpu_feature_combinations() {
    for mask in 0u8..64 {
        let flags = core::array::from_fn(|bit| (mask & (1 << bit)) != 0);
        let actual = select(mask & 32 != 0, flags);
        let expected = match mask {
            0..=31 => Backend::Scalar,
            63 => Backend::Avx512,
            _ => Backend::Avx2,
        };
        assert_eq!(actual, expected, "feature mask {mask:06b}");
    }
}

#[test]
fn packed_task_uses_requested_width() {
    struct Width;
    impl PackedTask<GoldilocksField> for Width {
        type Output = usize;

        #[inline(always)]
        fn run<P: PackedField<Scalar = GoldilocksField>>(self) -> usize {
            P::WIDTH
        }
    }
    for p in [Some(Packing::detect()), Packing::avx2(), Packing::avx512()]
        .into_iter()
        .flatten()
    {
        assert_eq!(p.execute::<GoldilocksField, _>(Width), p.width());
    }
}
