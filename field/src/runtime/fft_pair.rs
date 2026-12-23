use crate::goldilocks_field::GoldilocksField as G;

// Ordinary packed +/- first canonicalize t. For example, 0 + p would
// become 0 instead of the scalar word p. Use two carry/borrow corrections
// like scalar Goldilocks, written branch-free so LLVM can vectorize them.
#[inline(always)]
pub(super) fn raw_pair<const N: usize>(x: [G; N], t: [G; N]) -> ([G; N], [G; N]) {
    const EPSILON: u64 = 0xffff_ffff;
    let lo = core::array::from_fn(|i| {
        let (s, c) = x[i].0.overflowing_add(t[i].0);
        let (s, c) = s.overflowing_add(u64::from(c) * EPSILON);
        G(s.wrapping_add(u64::from(c) * EPSILON))
    });
    let hi = core::array::from_fn(|i| {
        let (d, b) = x[i].0.overflowing_sub(t[i].0);
        let (d, b) = d.overflowing_sub(u64::from(b) * EPSILON);
        G(d.wrapping_sub(u64::from(b) * EPSILON))
    });
    (lo, hi)
}

#[test]
fn raw_butterfly_extremes() {
    const P: u64 = 0xffff_ffff_0000_0001;
    let edge = [0, 1, 0xffff_fffe, 0xffff_ffff, P - 1, P, P + 1, u64::MAX].map(G);
    for x in edge {
        let (lo, hi) = raw_pair([x; 8], edge);
        for (i, t) in edge.into_iter().enumerate() {
            assert_eq!(lo[i].0, (x + t).0);
            assert_eq!(hi[i].0, (x - t).0);
        }
    }
}
