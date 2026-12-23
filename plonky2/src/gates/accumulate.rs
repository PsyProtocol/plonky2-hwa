//! Direct accumulation for built-in CPU gates. External gates retain the
//! default filtered evaluator, including any custom batch implementation.

use core::ops::Range;

use crate::field::extension::Extendable;
use crate::field::packable::Packable;
use crate::field::packed::PackedField;
use crate::gates::gate::{compute_filter, Gate};
use crate::gates::packed_util::PackedEvaluableBase;
use crate::gates::util::StridedConstraintConsumer;
use crate::hash::hash_types::RichField;
use crate::plonk::vars::EvaluationVarsBaseBatch;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Tail {
    Packed,
    Scalar,
}

pub(super) struct FilteredBatch<'a, F: RichField> {
    pub vars: EvaluationVarsBaseBatch<'a, F>,
    pub selectors: &'a [F],
    pub row: usize,
    pub group: Range<usize>,
    pub multiple: bool,
}

impl<F: RichField> FilteredBatch<'_, F> {
    #[cfg_attr(
        all(
            feature = "runtime-simd",
            target_arch = "x86_64",
            not(feature = "cuda")
        ),
        inline(always)
    )]
    #[cfg_attr(
        not(all(
            feature = "runtime-simd",
            target_arch = "x86_64",
            not(feature = "cuda")
        )),
        inline
    )]
    fn consumer<'b, P: PackedField<Scalar = F>>(
        &self,
        out: &'b mut [F],
        offset: usize,
    ) -> StridedConstraintConsumer<'b, P> {
        let selector = *P::from_slice(&self.selectors[offset..offset + P::WIDTH]);
        let weight = compute_filter(self.row, self.group.clone(), selector, self.multiple);
        StridedConstraintConsumer::accumulating(out, self.vars.len(), offset, weight)
    }

    pub fn scalar<const D: usize>(&self, gate: &impl Gate<F, D>, out: &mut [F])
    where
        F: Extendable<D>,
    {
        for (i, point) in self.vars.iter().enumerate() {
            gate.eval_unfiltered_base_one(point, self.consumer(out, i));
        }
    }

    #[inline]
    pub fn packed<const D: usize>(
        &self,
        gate: &impl PackedEvaluableBase<F, D>,
        out: &mut [F],
        tail_mode: Tail,
    ) where
        F: Extendable<D>,
    {
        #[cfg(all(
            feature = "runtime-simd",
            target_arch = "x86_64",
            not(feature = "cuda")
        ))]
        if let Some(packing) = self.vars.packing {
            return packing.execute::<F, _>(GateTask::<_, _, D> {
                batch: self,
                gate,
                out,
                tail_mode,
            });
        }
        self.packed_with::<<F as Packable>::Packing, D>(gate, out, tail_mode);
    }

    #[cfg_attr(
        all(
            feature = "runtime-simd",
            target_arch = "x86_64",
            not(feature = "cuda")
        ),
        inline(always)
    )]
    #[cfg_attr(
        not(all(
            feature = "runtime-simd",
            target_arch = "x86_64",
            not(feature = "cuda")
        )),
        inline
    )]
    fn packed_with<P: PackedField<Scalar = F>, const D: usize>(
        &self,
        gate: &impl PackedEvaluableBase<F, D>,
        out: &mut [F],
        tail_mode: Tail,
    ) where
        F: Extendable<D>,
    {
        let width = P::WIDTH;
        // Poseidon has a specialized scalar MDS. Other packed gates only
        // implement eval_unfiltered_base_packed, even for a single lane.
        if tail_mode == Tail::Scalar && width == 1 {
            return self.scalar(gate, out);
        }
        let (packs, tail) = self.vars.pack::<P>();
        let mut offset = 0;
        for pack in packs {
            gate.eval_unfiltered_base_packed(pack, self.consumer(out, offset));
            offset += width;
        }
        for point in tail {
            if tail_mode == Tail::Scalar {
                gate.eval_unfiltered_base_one(self.vars.view(offset), self.consumer(out, offset));
            } else {
                gate.eval_unfiltered_base_packed(point, self.consumer(out, offset));
            }
            offset += 1;
        }
    }
}

#[cfg(all(
    feature = "runtime-simd",
    target_arch = "x86_64",
    not(feature = "cuda")
))]
struct GateTask<'a, 'b, F: RichField, G, const D: usize> {
    batch: &'a FilteredBatch<'b, F>,
    gate: &'a G,
    out: &'a mut [F],
    tail_mode: Tail,
}

#[cfg(all(
    feature = "runtime-simd",
    target_arch = "x86_64",
    not(feature = "cuda")
))]
impl<F: RichField + Extendable<D>, G: PackedEvaluableBase<F, D>, const D: usize>
    crate::field::runtime::PackedTask<F> for GateTask<'_, '_, F, G, D>
{
    type Output = ();

    #[inline(always)]
    fn run<P: PackedField<Scalar = F>>(self) {
        self.batch
            .packed_with::<P, D>(self.gate, self.out, self.tail_mode);
    }
}

// Only opt in gates whose row/pack evaluator implements the full batch semantics.
macro_rules! impl_accumulate {
    ($method:ident $(, tail = $tail:ident)?) => {
        fn accumulate_filtered_base_batch(
            &self,
            mut vars: $crate::plonk::vars::EvaluationVarsBaseBatch<F>,
            row: usize,
            selector_index: usize,
            group_range: core::ops::Range<usize>,
            num_selectors: usize,
            num_lookup_selectors: usize,
            out: &mut [F],
        ) {
            let n = vars.len();
            let start = selector_index * n;
            let selectors = &vars.local_constants[start..start + n];
            vars.remove_prefix(num_selectors + num_lookup_selectors);
            $crate::gates::accumulate::FilteredBatch {
                vars,
                selectors,
                row,
                group: group_range,
                multiple: num_selectors > 1,
            }
            .$method::<D>(self, out $(, $crate::gates::accumulate::Tail::$tail)?);
        }
    };
}
pub(super) use impl_accumulate;
