use core::ops::{Add, Mul};
use std::sync::Arc;

use num_traits::{One, Zero};
use symtn_core::{
    multiplicity_free_permute_tree_pair_block_indexed, split_fusion_tree_generic_checked_into,
    split_fusion_tree_into, BlockKey, BlockStructure, CheckedFusionAlgebra,
    CheckedFusionSpaceError, CheckedGenericFusion, CheckedGenericPivotal,
    CheckedGenericSymbolError, FusionRule, FusionStyleKind, FusionTreeHomSpace, FusionTreePairKey,
    FusionTreePairRef, FusionTreeRef, MultiplicityFreeRigidSymbols, OrientedFusionTreeHomSpace,
    PreparedTreePairOperation, SectorLeg, TreeScratch, UniqueTreePairScratch,
};

use crate::contract::{
    BoundDynamicFusionMapSpace, DynamicFusionMapSpace, FusionOperand,
    PreparedCheckedGenericDynamicSpace,
};
use crate::lowering::lower_tensortrace_source_adjoint_axes_dyn;
use crate::strided::{offset_to_isize, stride_to_isize};
use crate::tree_transform::{
    lookup_trace, publish_staged_trace, CheckedGenericPlanError, CheckedPendingCoefficients,
    TraceKeyRef, TraceSplit, TransformerMode,
};
use std::any::TypeId;
use symtn_core::RuleIdentity;
use symtn_operations::structure_identity::validate_structure_identity;
use symtn_operations::tensortrace_raw_strided_kernel_add_with_coefficient_trusted;
use symtn_operations::transform_structure::validate_destination_layouts_injective;
use symtn_operations::TensorTraceAxisSpec;
use symtn_operations::{axpby_raw_strided_kernel_trusted, scale_raw_strided_kernel_trusted};
use symtn_operations::{try_tensortrace_owned_raw, OperationError, OwnedTraceTerm};
use symtn_operations::{ConjugateValue, RecouplingCoefficientAction};

#[cfg(feature = "cuda")]
mod cuda;
mod pipeline;
mod restrict;
#[cfg(feature = "cuda")]
#[doc(hidden)]
pub use cuda::tensortrace_fusion_structure_into_on_cuda;
use pipeline::{build_trace_terms, trace_preflight};
pub use restrict::TraceSubset;
use symtn_core::{CheckedGenericAdmissionMode, MultiplicityFreeAdmissionMode};

/// A compiled fusion-aware trace whose valid terms retain global source order.
///
/// Valid terms and their source accumulation follow global source-block order.
/// On the non-`Unique` grouped path
/// (`Simple` and checked `Generic` fusion), one external-sector group is transformed and
/// lowered atomically at its first member, so a symbol, tree-transform or
/// split error from a later member of that group can precede an earlier
/// member's destination [`OperationError::MissingBlockKey`].
///
/// This uses the same block-level lowering granularity as TensorKit and QSpace;
/// those references do not establish identical malformed-layout error
/// ordering. Why not recover per-source error precedence within a group: doing
/// so would replay the same F/R traversal for every source tree.
///
/// A compile over canonical source and destination contents is resident in
/// the process-global completed-transformer cache: a warm compile is one
/// lookup that rebinds the cached terms to the caller's structures, with no
/// per-group lookup, symbol query, split or descriptor assembly. Otherwise a
/// fusion group whose lowered terms are resident in the process-global
/// transformation-coefficient cache makes no symbol queries and no split;
/// only a whole successful compile publishes what it built.
#[derive(Clone, Debug)]
pub struct TensorTraceFusionStructure<C> {
    core: Arc<TraceCore<C>>,
    dst_structure: Arc<BlockStructure>,
    src_structure: Arc<BlockStructure>,
    /// Whether the core was resident in the completed-transformer cache
    /// when this handle was bound: a restriction is cached only then,
    /// since a refused core is rebuilt, with a new identity, on every call.
    cached: bool,
}

impl<C: PartialEq> PartialEq for TensorTraceFusionStructure<C> {
    fn eq(&self, other: &Self) -> bool {
        self.core == other.core
            && self.dst_structure == other.dst_structure
            && self.src_structure == other.src_structure
    }
}

/// The structure-free part of a compiled trace, as the completed-transformer
/// cache keeps it: everything but the two structures it is bound to.
#[derive(Debug, PartialEq)]
pub(crate) struct TraceCore<C> {
    /// Shared by every handle bound to this core; keys the core's
    /// restrictions without retaining it.
    identity: Arc<()>,
    dst_rank: usize,
    src_rank: usize,
    terms: Vec<TensorTraceFusionStructureTerm<C>>,
    descriptor: TensorTraceDescriptor,
}

impl<C> TraceCore<C> {
    /// Bytes this core retains. The term keys hold the tree arenas of the
    /// structures it was compiled over, so their contents are charged too:
    /// a resident core keeps them alive after their own entries leave.
    pub(crate) fn charged_bytes(&self, dst: &BlockStructure, src: &BlockStructure) -> usize {
        core::mem::size_of::<Self>()
            .saturating_add(core::mem::size_of::<[usize; 2]>())
            .saturating_add(
                self.terms
                    .capacity()
                    .saturating_mul(core::mem::size_of::<TensorTraceFusionStructureTerm<C>>()),
            )
            .saturating_add(self.descriptor.heap_bytes())
            .saturating_add(dst.charged_retained_bytes())
            .saturating_add(src.charged_retained_bytes())
    }
}

impl<C> TensorTraceFusionStructure<C> {
    /// The one multiplicity-free trace compile, over a destination selected
    /// from `src` by the preflight that derived `axis_plan`: braiding, axes,
    /// selection and pair duality are settled there, so this is the cache
    /// lookup, else the term build.
    fn compile_planned<R>(
        rule: &R,
        dst_structure: Arc<BlockStructure>,
        src: FusionOperand<'_>,
        dst_codomain_rank: usize,
        axis_plan: &TensorTraceAxisPlan,
    ) -> Result<Self, OperationError>
    where
        R: MultiplicityFreeRigidSymbols<Scalar = C>,
        C: Clone + Add<Output = C> + Mul<Output = C> + Zero + Send + Sync + 'static,
    {
        // Captured before any composed-coefficient cache lookup: a reset
        // during the compile leaves its built groups unpublished.
        let epoch = symtn_core::core_reset_epoch();
        let identity = rule.rule_identity();
        let completed = CompletedTrace::new(axis_plan, src, dst_codomain_rank);
        let key = completed.key::<C>(
            &identity,
            TransformerMode::MultiplicityFree,
            &dst_structure,
            src,
        );
        if let Some(core) = lookup_trace::<TraceCore<C>>(&key) {
            return Ok(Self::bind(core, dst_structure, src));
        }
        let (terms, pending) = build_trace_terms::<MultiplicityFreeAdmissionMode, R>(
            rule,
            &dst_structure,
            src,
            axis_plan,
            dst_codomain_rank,
        )?;
        let mut structure = Self::assemble(axis_plan, terms, dst_structure, src)?;
        pending.publish(epoch);
        if let Some(staged) = completed.staged::<C>(
            &identity,
            TransformerMode::MultiplicityFree,
            &structure,
            src,
        ) {
            structure.cached = publish_staged_trace(staged, epoch);
        }
        Ok(structure)
    }

    /// A resident core bound to the caller's structures. The key's content
    /// ids make them the structures the core was assembled over, value for
    /// value, so its pairing and layout checks still hold.
    fn bind(
        core: Arc<TraceCore<C>>,
        dst_structure: Arc<BlockStructure>,
        src: FusionOperand<'_>,
    ) -> Self {
        Self {
            core,
            dst_structure,
            src_structure: Arc::clone(src.storage_space().structure()),
            cached: true,
        }
    }

    /// The only builder of a core. The descriptor is compiled here from
    /// `terms` (one descriptor term per fusion term, in order, or an error),
    /// so `descriptor.terms()[i]` addresses `terms[i]`'s block pair for every
    /// `i`; the fields are private, so replay can pair them without checking.
    fn assemble(
        axis_plan: &TensorTraceAxisPlan,
        terms: Vec<TensorTraceFusionStructureTerm<C>>,
        dst_structure: Arc<BlockStructure>,
        src: FusionOperand<'_>,
    ) -> Result<Self, OperationError> {
        let descriptor = TensorTraceDescriptor::compile_oriented(
            axis_plan,
            terms.iter().map(|term| (term.dst_block, term.src_block)),
            &dst_structure,
            src,
        )?;
        validate_destination_layouts_injective(
            &dst_structure,
            "tensor trace destination layouts overlap",
        )?;

        Ok(Self {
            core: Arc::new(TraceCore {
                identity: Arc::new(()),
                dst_rank: dst_structure.rank(),
                src_rank: src.storage_space().structure().rank(),
                terms,
                descriptor,
            }),
            dst_structure,
            src_structure: Arc::clone(src.storage_space().structure()),
            cached: false,
        })
    }

    /// Each descriptor term with the fusion term it was compiled from.
    pub(crate) fn paired_terms(
        &self,
    ) -> impl ExactSizeIterator<
        Item = (
            &TensorTraceDescriptorTerm,
            &TensorTraceFusionStructureTerm<C>,
        ),
    > {
        self.core.descriptor.terms().iter().zip(&self.core.terms)
    }

    /// The `index`-th pair of [`Self::paired_terms`].
    pub(crate) fn paired_term(
        &self,
        index: usize,
    ) -> (
        &TensorTraceDescriptorTerm,
        &TensorTraceFusionStructureTerm<C>,
    ) {
        (
            &self.core.descriptor.terms()[index],
            &self.core.terms[index],
        )
    }

    #[inline]
    pub(crate) fn dst_rank(&self) -> usize {
        self.core.dst_rank
    }

    #[inline]
    pub fn src_rank(&self) -> usize {
        self.core.src_rank
    }

    #[inline]
    pub fn terms(&self) -> &[TensorTraceFusionStructureTerm<C>] {
        &self.core.terms
    }

    #[inline]
    pub(crate) fn descriptor(&self) -> &TensorTraceDescriptor {
        &self.core.descriptor
    }

    /// The destination block structure the terms were compiled for.
    #[doc(hidden)]
    #[inline]
    pub fn dst_structure(&self) -> &Arc<BlockStructure> {
        &self.dst_structure
    }

    pub(crate) fn validate_replay_structures(
        &self,
        dst_structure: &Arc<BlockStructure>,
        src_structure: &Arc<BlockStructure>,
    ) -> Result<(), OperationError> {
        validate_structure_identity("dst", &self.dst_structure, dst_structure)?;
        validate_structure_identity("src", &self.src_structure, src_structure)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TensorTraceFusionStructureTerm<C> {
    dst_key: FusionTreePairKey,
    src_key: FusionTreePairKey,
    dst_block: usize,
    src_block: usize,
    coefficient: C,
}

impl<C> TensorTraceFusionStructureTerm<C> {
    #[inline]
    pub fn dst_key(&self) -> &FusionTreePairKey {
        &self.dst_key
    }

    #[inline]
    pub fn src_key(&self) -> &FusionTreePairKey {
        &self.src_key
    }

    #[inline]
    pub fn dst_block(&self) -> usize {
        self.dst_block
    }

    #[inline]
    pub fn src_block(&self) -> usize {
        self.src_block
    }

    #[inline]
    pub fn coefficient(&self) -> &C {
        &self.coefficient
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct TensorTraceDescriptor {
    source_conjugate: bool,
    terms: Vec<TensorTraceDescriptorTerm>,
    destination_layouts: Vec<TensorTraceDestinationLayout>,
    destination_shape: Vec<usize>,
    destination_strides: Vec<isize>,
    destination_zero_strides: Vec<isize>,
    output_shape: Vec<usize>,
    trace_shape: Vec<usize>,
    dst_strides: Vec<isize>,
    src_output_strides: Vec<isize>,
    src_trace_strides: Vec<isize>,
    destination_producers: Vec<usize>,
}

impl TensorTraceDescriptor {
    /// Heap bytes of every buffer this descriptor owns.
    fn heap_bytes(&self) -> usize {
        let words = self.destination_shape.capacity()
            + self.destination_strides.capacity()
            + self.destination_zero_strides.capacity()
            + self.output_shape.capacity()
            + self.trace_shape.capacity()
            + self.dst_strides.capacity()
            + self.src_output_strides.capacity()
            + self.src_trace_strides.capacity()
            + self.destination_producers.capacity();
        words
            .saturating_mul(core::mem::size_of::<usize>())
            .saturating_add(
                self.terms
                    .capacity()
                    .saturating_mul(core::mem::size_of::<TensorTraceDescriptorTerm>()),
            )
            .saturating_add(
                self.destination_layouts
                    .capacity()
                    .saturating_mul(core::mem::size_of::<TensorTraceDestinationLayout>()),
            )
    }

    #[inline]
    pub(crate) fn terms(&self) -> &[TensorTraceDescriptorTerm] {
        &self.terms
    }

    #[inline]
    pub(crate) fn source_conjugate(&self) -> bool {
        self.source_conjugate
    }

    #[inline]
    fn destination_layouts(&self) -> &[TensorTraceDestinationLayout] {
        &self.destination_layouts
    }

    fn destination_shape(&self, layout: &TensorTraceDestinationLayout) -> &[usize] {
        &self.destination_shape[layout.layout_start..layout.layout_start + layout.rank]
    }

    fn destination_strides(&self, layout: &TensorTraceDestinationLayout) -> &[isize] {
        &self.destination_strides[layout.layout_start..layout.layout_start + layout.rank]
    }

    fn destination_zero_strides(&self, layout: &TensorTraceDestinationLayout) -> &[isize] {
        &self.destination_zero_strides[..layout.rank]
    }

    pub(crate) fn output_shape(&self, term: &TensorTraceDescriptorTerm) -> &[usize] {
        &self.output_shape[term.output_layout_start..term.output_layout_start + term.output_rank]
    }

    pub(crate) fn trace_shape(&self, term: &TensorTraceDescriptorTerm) -> &[usize] {
        &self.trace_shape[term.trace_layout_start..term.trace_layout_start + term.trace_rank]
    }

    pub(crate) fn dst_strides(&self, term: &TensorTraceDescriptorTerm) -> &[isize] {
        &self.dst_strides[term.output_layout_start..term.output_layout_start + term.output_rank]
    }

    pub(crate) fn src_output_strides(&self, term: &TensorTraceDescriptorTerm) -> &[isize] {
        &self.src_output_strides
            [term.output_layout_start..term.output_layout_start + term.output_rank]
    }

    pub(crate) fn src_trace_strides(&self, term: &TensorTraceDescriptorTerm) -> &[isize] {
        &self.src_trace_strides[term.trace_layout_start..term.trace_layout_start + term.trace_rank]
    }

    fn destination_producer_offsets(&self) -> &[usize] {
        &self.destination_producers[..self.destination_layouts.len() + 1]
    }

    fn destination_producer_indices(&self) -> &[usize] {
        &self.destination_producers[self.destination_layouts.len() + 1..]
    }

    fn compile_oriented<I>(
        axis_plan: &TensorTraceAxisPlan,
        terms: I,
        dst_structure: &BlockStructure,
        src: FusionOperand<'_>,
    ) -> Result<Self, OperationError>
    where
        I: ExactSizeIterator<Item = (usize, usize)>,
    {
        Self::compile_with_source_axis_map(
            axis_plan,
            terms,
            dst_structure,
            src.storage_space().structure(),
            |axis| src.storage_axis(axis),
        )
    }

    fn compile_with_source_axis_map<F, I>(
        axis_plan: &TensorTraceAxisPlan,
        terms: I,
        dst_structure: &BlockStructure,
        src_structure: &BlockStructure,
        source_axis: F,
    ) -> Result<Self, OperationError>
    where
        F: Fn(usize) -> Result<usize, OperationError>,
        I: ExactSizeIterator<Item = (usize, usize)>,
    {
        let mut descriptor = Self {
            source_conjugate: axis_plan.source_conjugate,
            ..Self::default()
        };
        descriptor.terms.reserve(terms.len());
        descriptor
            .output_shape
            .reserve(terms.len().saturating_mul(axis_plan.output_axes.len()));
        descriptor
            .trace_shape
            .reserve(terms.len().saturating_mul(axis_plan.trace_lhs_axes.len()));
        descriptor
            .dst_strides
            .reserve(terms.len().saturating_mul(axis_plan.output_axes.len()));
        descriptor
            .src_output_strides
            .reserve(terms.len().saturating_mul(axis_plan.output_axes.len()));
        descriptor
            .src_trace_strides
            .reserve(terms.len().saturating_mul(axis_plan.trace_lhs_axes.len()));
        descriptor
            .destination_layouts
            .reserve(dst_structure.block_count());
        let destination_layout_len = dst_structure
            .block_count()
            .saturating_mul(dst_structure.rank());
        descriptor
            .destination_shape
            .reserve_exact(destination_layout_len);
        descriptor
            .destination_strides
            .reserve_exact(destination_layout_len);
        descriptor
            .destination_zero_strides
            .resize(dst_structure.rank(), 0);

        for (dst_block_index, src_block_index) in terms {
            let dst_block = dst_structure.block(dst_block_index)?;
            let src_block = src_structure.block(src_block_index)?;
            let output_layout_start = descriptor.output_shape.len();
            for (dst_axis, &src_axis) in axis_plan.output_axes.iter().enumerate() {
                let src_axis = source_axis(src_axis)?;
                let dst_dim = dst_block.shape()[dst_axis];
                let src_dim = src_block.shape()[src_axis];
                if dst_dim != src_dim {
                    let src_shape = axis_plan
                        .output_axes
                        .iter()
                        .map(|&axis| Ok(src_block.shape()[source_axis(axis)?]))
                        .collect::<Result<Vec<_>, OperationError>>()?;
                    return Err(OperationError::ShapeMismatch {
                        dst: dst_block.shape().to_vec(),
                        src: src_shape,
                    });
                }
                descriptor.output_shape.push(dst_dim);
                descriptor
                    .dst_strides
                    .push(stride_to_isize(dst_block.strides()[dst_axis])?);
                descriptor
                    .src_output_strides
                    .push(stride_to_isize(src_block.strides()[src_axis])?);
            }

            let trace_layout_start = descriptor.trace_shape.len();
            for (&lhs_axis, &rhs_axis) in axis_plan
                .trace_lhs_axes
                .iter()
                .zip(axis_plan.trace_rhs_axes.iter())
            {
                let lhs_axis = source_axis(lhs_axis)?;
                let rhs_axis = source_axis(rhs_axis)?;
                let lhs_dim = src_block.shape()[lhs_axis];
                let rhs_dim = src_block.shape()[rhs_axis];
                if lhs_dim != rhs_dim {
                    return Err(OperationError::ShapeMismatch {
                        dst: vec![lhs_dim],
                        src: vec![rhs_dim],
                    });
                }
                descriptor.trace_shape.push(lhs_dim);
                let trace_stride = src_block.strides()[lhs_axis]
                    .checked_add(src_block.strides()[rhs_axis])
                    .ok_or(OperationError::ElementCountOverflow)?;
                descriptor
                    .src_trace_strides
                    .push(stride_to_isize(trace_stride)?);
            }

            descriptor.terms.push(TensorTraceDescriptorTerm {
                dst_block: dst_block_index,
                src_block: src_block_index,
                output_layout_start,
                trace_layout_start,
                output_rank: axis_plan.output_axes.len(),
                trace_rank: axis_plan.trace_lhs_axes.len(),
                dst_offset: offset_to_isize(dst_block.offset())?,
                src_offset: offset_to_isize(src_block.offset())?,
            });
        }

        descriptor.compile_destination_layouts(dst_structure)?;

        Ok(descriptor)
    }

    /// The layout table of every destination block, then the producer
    /// partition over those blocks.
    fn compile_destination_layouts(
        &mut self,
        dst_structure: &BlockStructure,
    ) -> Result<(), OperationError> {
        for dst_block in 0..dst_structure.block_count() {
            let block = dst_structure.block(dst_block)?;
            let layout_start = self.destination_shape.len();
            self.destination_shape.extend_from_slice(block.shape());
            for &stride in block.strides() {
                self.destination_strides.push(stride_to_isize(stride)?);
            }
            self.destination_layouts.push(TensorTraceDestinationLayout {
                layout_start,
                rank: block.shape().len(),
                offset: offset_to_isize(block.offset())?,
            });
        }
        self.compile_destination_producer_partition(dst_structure.block_count())
    }

    fn compile_destination_producer_partition(
        &mut self,
        block_count: usize,
    ) -> Result<(), OperationError> {
        let offsets_len = block_count
            .checked_add(1)
            .ok_or(OperationError::ElementCountOverflow)?;
        let total_len = offsets_len
            .checked_add(self.terms.len())
            .ok_or(OperationError::ElementCountOverflow)?;
        self.destination_producers.resize(total_len, 0);
        let (offsets, indices) = self.destination_producers.split_at_mut(offsets_len);
        for term in &self.terms {
            let end = offsets.get_mut(term.dst_block + 1).ok_or(
                OperationError::BlockIndexOutOfBounds {
                    tensor: "trace destination",
                    index: term.dst_block,
                    count: block_count,
                },
            )?;
            *end = end
                .checked_add(1)
                .ok_or(OperationError::ElementCountOverflow)?;
        }

        for block in 0..block_count {
            offsets[block + 1] = offsets[block]
                .checked_add(offsets[block + 1])
                .ok_or(OperationError::ElementCountOverflow)?;
        }
        for (term_index, term) in self.terms.iter().enumerate().rev() {
            let cursor = &mut offsets[term.dst_block + 1];
            *cursor = cursor
                .checked_sub(1)
                .ok_or(OperationError::ElementCountOverflow)?;
            indices[*cursor] = term_index;
        }
        for block in 0..block_count {
            offsets[block] = offsets[block + 1];
        }
        offsets[block_count] = self.terms.len();
        Ok(())
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct TensorTraceDestinationLayout {
    layout_start: usize,
    rank: usize,
    offset: isize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct TensorTraceDescriptorTerm {
    pub(crate) dst_block: usize,
    pub(crate) src_block: usize,
    pub(crate) output_layout_start: usize,
    pub(crate) trace_layout_start: usize,
    pub(crate) output_rank: usize,
    pub(crate) trace_rank: usize,
    pub(crate) dst_offset: isize,
    pub(crate) src_offset: isize,
}

/// The completed-transformer key of one compile, held across the lowering
/// that consumes its axis plan: the `(p…, q…)` permutation halves (inline
/// up to rank 12) and the split that recovers the plan from them.
struct CompletedTrace {
    codomain_permutation: smallvec::SmallVec<[usize; 12]>,
    domain_permutation: smallvec::SmallVec<[usize; 12]>,
    split: TraceSplit,
}

impl CompletedTrace {
    fn new(
        axis_plan: &TensorTraceAxisPlan,
        src: FusionOperand<'_>,
        dst_codomain_rank: usize,
    ) -> Self {
        Self::of(
            &axis_plan.output_axes,
            (&axis_plan.trace_lhs_axes, &axis_plan.trace_rhs_axes),
            src,
            dst_codomain_rank,
        )
    }

    /// The key of `output_axes` kept and `pairs` traced, the first
    /// `dst_codomain_rank` kept axes in the codomain.
    fn of(
        output_axes: &[usize],
        (trace_lhs, trace_rhs): (&[usize], &[usize]),
        src: FusionOperand<'_>,
        dst_codomain_rank: usize,
    ) -> Self {
        let (front, back) = output_axes.split_at(dst_codomain_rank);
        Self {
            codomain_permutation: front.iter().chain(trace_lhs).copied().collect(),
            domain_permutation: back.iter().chain(trace_rhs).copied().collect(),
            split: TraceSplit {
                open_codomain_rank: dst_codomain_rank,
                pairs: trace_lhs.len(),
                storage_nout: src.storage_space().nout(),
                storage_nin: src.storage_space().nin(),
            },
        }
    }

    fn key<'a, C: 'static>(
        &'a self,
        identity: &'a RuleIdentity,
        mode: TransformerMode,
        dst: &'a BlockStructure,
        src: FusionOperand<'a>,
    ) -> TraceKeyRef<'a> {
        TraceKeyRef {
            rule: identity,
            mode,
            coefficient: TypeId::of::<C>(),
            codomain_permutation: &self.codomain_permutation,
            domain_permutation: &self.domain_permutation,
            orientation: src.orientation(),
            split: self.split,
            dst,
            src: src.storage_space().structure(),
        }
    }

    /// The entry to publish for `structure`, or `None` when a keyed content
    /// is not canonical (an expert or staged structure gets a fresh id per
    /// call, so its entry could only evict live ones).
    fn staged<C>(
        &self,
        identity: &RuleIdentity,
        mode: TransformerMode,
        structure: &TensorTraceFusionStructure<C>,
        src: FusionOperand<'_>,
    ) -> Option<(
        crate::tree_transform::CompletedTransformerKey,
        Arc<dyn std::any::Any + Send + Sync>,
        u64,
    )>
    where
        C: 'static + Send + Sync,
    {
        let key = self.key::<C>(identity, mode, &structure.dst_structure, src);
        key.publishable()
            .then(|| self.entry(identity, mode, structure, src))
    }

    /// The entry of `structure` under this key, publishable or not.
    fn entry<C>(
        &self,
        identity: &RuleIdentity,
        mode: TransformerMode,
        structure: &TensorTraceFusionStructure<C>,
        src: FusionOperand<'_>,
    ) -> (
        crate::tree_transform::CompletedTransformerKey,
        Arc<dyn std::any::Any + Send + Sync>,
        u64,
    )
    where
        C: 'static + Send + Sync,
    {
        self.key::<C>(identity, mode, &structure.dst_structure, src)
            .staged_entry(
                Arc::clone(&structure.core),
                structure
                    .core
                    .charged_bytes(&structure.dst_structure, src.storage_space().structure()),
            )
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct TensorTraceAxisPlan {
    output_axes: Vec<usize>,
    trace_lhs_axes: Vec<usize>,
    trace_rhs_axes: Vec<usize>,
    source_conjugate: bool,
}

impl TensorTraceAxisPlan {
    /// `space` as this plan's source: a lazy adjoint when the plan traces
    /// the conjugated source.
    fn source<'a>(&self, space: &'a DynamicFusionMapSpace) -> FusionOperand<'a> {
        if self.source_conjugate {
            FusionOperand::adjoint(space)
        } else {
            FusionOperand::direct(space)
        }
    }

    fn compile(
        src_rank: usize,
        dst_rank: usize,
        axes: TensorTraceAxisSpec<'_>,
    ) -> Result<Self, OperationError> {
        #[cfg(test)]
        crate::probe::hit(crate::probe::Event::TraceAxisPlanDerivation);
        if axes.trace_lhs_axes().len() != axes.trace_rhs_axes().len() {
            return Err(OperationError::TraceAxisCountMismatch {
                lhs: axes.trace_lhs_axes().len(),
                rhs: axes.trace_rhs_axes().len(),
            });
        }
        if axes.output_axes().len() != dst_rank {
            return Err(OperationError::RankMismatch {
                expected: dst_rank,
                actual: axes.output_axes().len(),
            });
        }

        let mut seen = symtn_core::axes::AxisMask::new(src_rank);
        mark_axes("trace output", axes.output_axes(), src_rank, &mut seen)?;
        mark_axes("trace lhs", axes.trace_lhs_axes(), src_rank, &mut seen)?;
        mark_axes("trace rhs", axes.trace_rhs_axes(), src_rank, &mut seen)?;
        if !seen.is_full() {
            let mut all_axes = Vec::with_capacity(
                axes.output_axes().len()
                    + axes.trace_lhs_axes().len()
                    + axes.trace_rhs_axes().len(),
            );
            all_axes.extend_from_slice(axes.output_axes());
            all_axes.extend_from_slice(axes.trace_lhs_axes());
            all_axes.extend_from_slice(axes.trace_rhs_axes());
            return Err(OperationError::InvalidAxisSet {
                tensor: "trace source",
                axes: all_axes,
                rank: src_rank,
            });
        }

        Ok(Self {
            output_axes: axes.output_axes().to_vec(),
            trace_lhs_axes: axes.trace_lhs_axes().to_vec(),
            trace_rhs_axes: axes.trace_rhs_axes().to_vec(),
            source_conjugate: axes.source_conjugate(),
        })
    }
}

/// What the trace preflight decided: the selected output HomSpace, whether
/// every traced pair joins mutually dual legs, and the axis plan it derived,
/// which the compile of a staged trace reuses.
///
/// Why the duality is a check and not the preflight's own error: TensorKit
/// `trace_permute!` compares `space(tdst)` before the pair duality, so a
/// trace into a destination raises the destination's space error first; an
/// eager trace has no destination and raises it right away.
#[derive(Debug)]
pub(crate) struct TracePreflight {
    selected_homspace: FusionTreeHomSpace,
    trace_pairs_match: bool,
    axis_plan: TensorTraceAxisPlan,
}

/// A traced pair whose legs are not mutually dual.
const TRACE_PAIRS_NOT_DUAL: &str = "a traced pair joins legs that are not mutually dual";

impl TracePreflight {
    #[inline]
    pub(crate) fn selected_homspace(&self) -> &FusionTreeHomSpace {
        &self.selected_homspace
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn into_selected_homspace(self) -> FusionTreeHomSpace {
        self.selected_homspace
    }

    /// [`OperationError::SpaceMismatch`] when a traced pair joins legs that
    /// are not mutually dual (TensorKit `trace_permute!`'s `SpaceMismatch`
    /// for `space(tsrc, q₁) != dual(space(tsrc, q₂))`).
    #[inline]
    pub(crate) fn require_dual_pairs(&self) -> Result<(), OperationError> {
        if self.trace_pairs_match {
            Ok(())
        } else {
            Err(OperationError::SpaceMismatch {
                message: TRACE_PAIRS_NOT_DUAL,
            })
        }
    }
}

/// The checked Generic trace preflight (see
/// [`tensortrace_fusion_dyn_preflight_checked`]). No payload or destination
/// layout is allocated here.
pub(crate) fn tensortrace_fusion_dyn_preflight_generic_checked<R>(
    src: &BoundDynamicFusionMapSpace<R>,
    axes: TensorTraceAxisSpec<'_>,
    dst_nout: usize,
) -> Result<TracePreflight, CheckedGenericPlanError<R::Error>>
where
    R: CheckedGenericFusion,
{
    trace_preflight::<CheckedGenericAdmissionMode, R>(src, axes, dst_nout)
}

/// The one checked Generic trace compile, over a destination selected from
/// `src_space` by the preflight that derived `axis_plan` (see
/// [`TensorTraceFusionStructure::compile_planned`]).
fn compile_fusion_generic_checked_planned<R>(
    dst_structure: Arc<BlockStructure>,
    dst_nout: usize,
    src_space: &BoundDynamicFusionMapSpace<R>,
    axis_plan: &TensorTraceAxisPlan,
    pending: &mut CheckedPendingCoefficients,
) -> Result<TensorTraceFusionStructure<R::Scalar>, CheckedGenericPlanError<R::Error>>
where
    R: CheckedGenericPivotal,
    R::Scalar: Copy + Add<Output = R::Scalar> + Mul<Output = R::Scalar> + Zero + 'static,
{
    let source = axis_plan.source(src_space.space());
    let identity = src_space.provider().rule_identity();
    let completed = CompletedTrace::new(axis_plan, source, dst_nout);
    let key = completed.key::<R::Scalar>(
        &identity,
        TransformerMode::CheckedGeneric,
        &dst_structure,
        source,
    );
    if let Some(core) = lookup_trace::<TraceCore<R::Scalar>>(&key) {
        return Ok(TensorTraceFusionStructure::bind(
            core,
            dst_structure,
            source,
        ));
    }
    let (terms, built) = build_trace_terms::<CheckedGenericAdmissionMode, R>(
        src_space.provider(),
        &dst_structure,
        source,
        axis_plan,
        dst_nout,
    )?;
    let structure = TensorTraceFusionStructure::assemble(axis_plan, terms, dst_structure, source)
        .map_err(CheckedGenericPlanError::Operation)?;
    pending.stage(built);
    // Published with the groups, only after the destination commit, keyed
    // then on the committed destination (a cold call compiles on a preview).
    pending.stage_trace(
        completed.entry::<R::Scalar>(
            &identity,
            TransformerMode::CheckedGeneric,
            &structure,
            source,
        ),
        Arc::clone(&structure.dst_structure),
        Arc::clone(source.storage_space().structure()),
    );
    Ok(structure)
}

/// The destination steps of a staged trace: multiplicity-free derives and
/// publishes its destination when it stages; checked Generic prepares it and
/// commits after execution.
///
/// Why a crate-internal extension of [`crate::CoefficientAlgebra`] and not
/// more methods on it: the checked stage and pending coefficients are
/// crate-internal, and that trait is public.
pub(crate) trait TraceStaging<R>: crate::CoefficientAlgebra<R> {
    /// Multiplicity-free: the derived, already-published destination.
    /// Checked: the prepared, unpublished destination.
    type TraceStage<'a>
    where
        R: 'a;
    /// Multiplicity-free: nothing. Checked: the coefficients the compile
    /// built, published only after the commit.
    type TracePending;

    /// The braiding, axes and selected HomSpace, the duality left open; the
    /// axis plan it derives rides in the result.
    fn preflight_trace(
        src: &BoundDynamicFusionMapSpace<R>,
        axes: TensorTraceAxisSpec<'_>,
        dst_nout: usize,
    ) -> Result<TracePreflight, Self::Error>;

    /// The pair duality, then the destination of `preflight`.
    fn stage_preflighted_trace<'a>(
        src: &'a BoundDynamicFusionMapSpace<R>,
        preflight: TracePreflight,
    ) -> Result<Self::TraceStage<'a>, Self::Error>;

    /// Whether `dst` is the staged destination by value; provider-free and
    /// allocation-free.
    fn trace_destination_matches(stage: &Self::TraceStage<'_>, dst: &DynamicFusionMapSpace)
        -> bool;

    /// Preflight, then the pair duality (with no destination it follows at
    /// once, TensorKit `trace_permute!`), then the destination.
    fn stage_trace<'a>(
        src: &'a BoundDynamicFusionMapSpace<R>,
        axes: TensorTraceAxisSpec<'_>,
        dst_nout: usize,
    ) -> Result<Self::TraceStage<'a>, Self::Error> {
        let preflight = Self::preflight_trace(src, axes, dst_nout)?;
        Self::stage_preflighted_trace(src, preflight)
    }

    /// Opened before the compile, so a checked reset during it leaves the
    /// built groups unpublished.
    fn open_trace() -> Self::TracePending;

    fn trace_nout(stage: &Self::TraceStage<'_>) -> usize;

    /// The one compile of a staged trace, over the stage's source and the
    /// axis plan its preflight derived.
    fn compile_trace(
        stage: &Self::TraceStage<'_>,
        pending: &mut Self::TracePending,
    ) -> Result<TensorTraceFusionStructure<Self::Coeff>, Self::Error>;

    /// Publishes the destination and what the compile staged.
    fn commit_trace(
        stage: Self::TraceStage<'_>,
        pending: Self::TracePending,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Self::Error>;
}

impl<R> TraceStaging<R> for MultiplicityFreeAdmissionMode
where
    R: MultiplicityFreeRigidSymbols + CheckedFusionAlgebra,
    R::Scalar: Add<Output = R::Scalar> + Mul<Output = R::Scalar> + Zero + 'static,
{
    type TraceStage<'a>
        = TensorTraceStage<'a, R, BoundDynamicFusionMapSpace<R>>
    where
        R: 'a;
    type TracePending = ();

    fn preflight_trace(
        src: &BoundDynamicFusionMapSpace<R>,
        axes: TensorTraceAxisSpec<'_>,
        dst_nout: usize,
    ) -> Result<TracePreflight, OperationError> {
        tensortrace_fusion_dyn_preflight_checked(src, axes, dst_nout)
    }

    fn stage_preflighted_trace<'a>(
        src: &'a BoundDynamicFusionMapSpace<R>,
        preflight: TracePreflight,
    ) -> Result<TensorTraceStage<'a, R, BoundDynamicFusionMapSpace<R>>, OperationError> {
        preflight.require_dual_pairs()?;
        let TracePreflight {
            selected_homspace,
            axis_plan,
            ..
        } = preflight;
        let destination = src.derive_from_final_homspace(selected_homspace)?;
        Ok(TensorTraceStage {
            destination,
            src,
            axis_plan,
        })
    }

    fn trace_destination_matches(
        stage: &TensorTraceStage<'_, R, BoundDynamicFusionMapSpace<R>>,
        dst: &DynamicFusionMapSpace,
    ) -> bool {
        stage.destination.space() == dst
    }

    fn open_trace() {}

    fn trace_nout(stage: &TensorTraceStage<'_, R, BoundDynamicFusionMapSpace<R>>) -> usize {
        stage.destination.space().nout()
    }

    fn compile_trace(
        stage: &TensorTraceStage<'_, R, BoundDynamicFusionMapSpace<R>>,
        (): &mut (),
    ) -> Result<TensorTraceFusionStructure<R::Scalar>, OperationError> {
        let dst = stage.destination.space();
        TensorTraceFusionStructure::compile_planned(
            stage.src.provider(),
            Arc::clone(dst.structure()),
            stage.oriented_source(),
            dst.nout(),
            &stage.axis_plan,
        )
    }

    fn commit_trace(
        stage: TensorTraceStage<'_, R, BoundDynamicFusionMapSpace<R>>,
        (): (),
    ) -> Result<BoundDynamicFusionMapSpace<R>, OperationError> {
        Ok(stage.destination)
    }
}

impl<R> TraceStaging<R> for CheckedGenericAdmissionMode
where
    R: CheckedGenericPivotal<Scalar = f64>,
{
    type TraceStage<'a>
        = TensorTraceStage<'a, R, PreparedCheckedGenericDynamicSpace>
    where
        R: 'a;
    type TracePending = CheckedPendingCoefficients;

    fn preflight_trace(
        src: &BoundDynamicFusionMapSpace<R>,
        axes: TensorTraceAxisSpec<'_>,
        dst_nout: usize,
    ) -> Result<TracePreflight, CheckedGenericPlanError<R::Error>> {
        tensortrace_fusion_dyn_preflight_generic_checked(src, axes, dst_nout)
    }

    fn stage_preflighted_trace<'a>(
        src: &'a BoundDynamicFusionMapSpace<R>,
        preflight: TracePreflight,
    ) -> Result<
        TensorTraceStage<'a, R, PreparedCheckedGenericDynamicSpace>,
        CheckedGenericPlanError<R::Error>,
    > {
        preflight
            .require_dual_pairs()
            .map_err(CheckedGenericPlanError::Operation)?;
        let TracePreflight {
            selected_homspace,
            axis_plan,
            ..
        } = preflight;
        let destination = src
            .prepare_final_homspace_generic_with_checked(src.provider(), selected_homspace)
            .map_err(CheckedGenericPlanError::from)?;
        Ok(TensorTraceStage {
            destination,
            src,
            axis_plan,
        })
    }

    fn trace_destination_matches(
        stage: &TensorTraceStage<'_, R, PreparedCheckedGenericDynamicSpace>,
        dst: &DynamicFusionMapSpace,
    ) -> bool {
        stage.destination.matches(dst)
    }

    fn open_trace() -> CheckedPendingCoefficients {
        CheckedPendingCoefficients::new()
    }

    fn trace_nout(stage: &TensorTraceStage<'_, R, PreparedCheckedGenericDynamicSpace>) -> usize {
        stage.destination.nout()
    }

    /// A warm complete hit compiles against the live canonical wrapper, so
    /// the published coupled-region memo is reused rather than rebuilt.
    fn compile_trace(
        stage: &TensorTraceStage<'_, R, PreparedCheckedGenericDynamicSpace>,
        pending: &mut CheckedPendingCoefficients,
    ) -> Result<TensorTraceFusionStructure<f64>, CheckedGenericPlanError<R::Error>> {
        let destination = &stage.destination;
        stage
            .src
            .validate_prepared_final_homspace_generic_checked(destination)
            .map_err(CheckedGenericPlanError::Operation)?;
        compile_fusion_generic_checked_planned(
            destination.shared_structure(),
            destination.nout(),
            stage.src,
            &stage.axis_plan,
            pending,
        )
    }

    /// The final provider guard remains defensive.
    fn commit_trace(
        stage: TensorTraceStage<'_, R, PreparedCheckedGenericDynamicSpace>,
        pending: CheckedPendingCoefficients,
    ) -> Result<BoundDynamicFusionMapSpace<R>, CheckedGenericPlanError<R::Error>> {
        let src = stage.src;
        let preview = stage.destination.shared_structure();
        let space = src
            .commit_final_homspace_generic_bound_checked(stage.destination)
            .map_err(CheckedGenericPlanError::Operation)?;
        pending.flush_committed(&[(preview, Arc::clone(space.space().structure()))]);
        Ok(space)
    }
}

/// The skeleton every trace runs on a staged destination: open, compile,
/// then `execute` (given `read`'s answer for a single-scalar, unconjugated
/// destination), then commit — so the owned and the existing-destination
/// traces stage, compile and publish identically, and a failed compile or
/// execution commits nothing.
///
/// [TensorKit trace_permute!](https://github.com/Jutho/TensorKit.jl/blob/cfaa073e4d1e3eb2167edcbdc3be9872f41e7d91/src/tensors/tensoroperations.jl#L208-L302)
/// fixes pair selection, splitting and pivotal factors; [QSpace::trace](https://bitbucket.org/qspace4u/qspace-v4-pub/src/d2d3d7da6a59a2e8f2cb7dc8f33e7c345af59371/Source/QSpace.cc#lines-4501:4625)
/// and its [traceQS](https://bitbucket.org/qspace4u/qspace-v4-pub/src/d2d3d7da6a59a2e8f2cb7dc8f33e7c345af59371/Source/traceQS.cc)
/// entry retain grouped reduced-block execution. Neither reference has a
/// checked layout-publication transaction: deferring publication until
/// execution succeeds is a Rust ownership/error adaptation, not another
/// numerical path.
fn trace_staged_in<M, R, D, T, E>(
    stage: M::TraceStage<'_>,
    read: impl FnOnce(&TensorTraceFusionStructure<M::Coeff>) -> Option<D>,
    execute: impl FnOnce(&TensorTraceFusionStructure<M::Coeff>, Option<D>, usize) -> Result<T, E>,
) -> Result<(BoundDynamicFusionMapSpace<R>, T), E>
where
    M: TraceStaging<R>,
    E: From<M::Error>,
{
    let mut pending = M::open_trace();
    let structure = M::compile_trace(&stage, &mut pending)?;
    let scalar = structure.dst_rank() == 0
        && structure.dst_structure.block_count() == 1
        && !structure.descriptor().source_conjugate();
    let value = scalar.then(|| read(&structure)).flatten();
    let out = execute(&structure, value, M::trace_nout(&stage))?;
    Ok((M::commit_trace(stage, pending)?, out))
}

/// The skeleton of every trace into an existing destination, on any
/// storage: preflight, then in TensorKit's order the staged HomSpace against
/// `dst_space` before the pair duality and the staged layout after it (both
/// the caller's `SpaceMismatch` in every mode), then `dst` for the buffer,
/// then [`trace_staged_in`] with `execute` writing into it — so the checked
/// commit follows the write.
fn trace_into_staged_in<M, R, D, X, T, E>(
    src: &BoundDynamicFusionMapSpace<R>,
    read: impl FnOnce(&TensorTraceFusionStructure<M::Coeff>) -> Option<D>,
    axes: TensorTraceAxisSpec<'_>,
    dst_nout: usize,
    dst_space: &DynamicFusionMapSpace,
    dst: impl FnOnce() -> Result<X, E>,
    execute: impl FnOnce(&TensorTraceFusionStructure<M::Coeff>, Option<D>, X) -> Result<T, E>,
) -> Result<T, E>
where
    M: TraceStaging<R>,
    E: From<M::Error> + From<OperationError>,
{
    // Why `E` directly: a destination mismatch is the caller's argument
    // error in every mode, never a checked plan failure.
    let mismatch = || {
        E::from(OperationError::SpaceMismatch {
            message: "destination fusion space or block layout does not match the operation result",
        })
    };
    let preflight = M::preflight_trace(src, axes, dst_nout)?;
    if preflight.selected_homspace() != dst_space.homspace() {
        return Err(mismatch());
    }
    let stage = M::stage_preflighted_trace(src, preflight)?;
    if !M::trace_destination_matches(&stage, dst_space) {
        return Err(mismatch());
    }
    let dst = dst()?;
    trace_staged_in::<M, R, D, T, E>(stage, read, |structure, value, _| {
        execute(structure, value, dst)
    })
    .map(|(_, value)| value)
}

/// A trace destination (`S`: derived and published for multiplicity-free,
/// prepared and unpublished for checked Generic) with the source whose
/// preflight selected it and the axis plan that preflight derived.
///
/// Why it carries the source and the plan rather than taking them again at
/// the compile: the preflight already settled braiding, axes, selection and
/// pair duality for exactly this source and plan, so the compile has one
/// input and nothing left to re-derive or compare.
#[doc(hidden)]
pub struct TensorTraceStage<'a, R, S> {
    pub(crate) destination: S,
    src: &'a BoundDynamicFusionMapSpace<R>,
    axis_plan: TensorTraceAxisPlan,
}

impl<R, S> TensorTraceStage<'_, R, S> {
    fn oriented_source(&self) -> FusionOperand<'_> {
        self.axis_plan.source(self.src.space())
    }
}

/// The compiled multiplicity-free trace of `axes` from `src` resident for
/// the existing space `dst`, bound to their structures, read without the
/// preflight or the staging; `None` on a miss.
///
/// Why a hit needs neither: the completed-trace key fixes the rule, the
/// coefficient type, the `(p, q)` permutations of `axes` split at `dst`'s
/// codomain rank, the source orientation and `nout`/`nin` split, and both
/// block structures by content — everything the compile reads — so the
/// core it finds was compiled, after a successful preflight, over exactly
/// these structures. The preflight's checks of the spaces themselves
/// (braiding, axes, pair duality) are the caller's: it must have staged
/// `dst` from `src` and `axes` before.
///
/// Internal and unstable despite being public for `symtn`.
#[doc(hidden)]
pub fn resident_trace_multiplicity_free<R>(
    src: &BoundDynamicFusionMapSpace<R>,
    axes: TensorTraceAxisSpec<'_>,
    dst: &BoundDynamicFusionMapSpace<R>,
) -> Option<TensorTraceFusionStructure<R::Scalar>>
where
    R: MultiplicityFreeRigidSymbols + CheckedFusionAlgebra,
    R::Scalar: Add<Output = R::Scalar> + Mul<Output = R::Scalar> + Zero + 'static,
{
    resident_trace(
        &src.provider().rule_identity(),
        TransformerMode::MultiplicityFree,
        src.space(),
        axes,
        dst.space(),
    )
}

/// [`resident_trace_multiplicity_free`] in checked Generic, whose compiled
/// trace is resident only once its destination committed.
///
/// Internal and unstable despite being public for `symtn`.
#[doc(hidden)]
pub fn resident_trace_checked_generic<R>(
    src: &BoundDynamicFusionMapSpace<R>,
    axes: TensorTraceAxisSpec<'_>,
    dst: &BoundDynamicFusionMapSpace<R>,
) -> Option<TensorTraceFusionStructure<f64>>
where
    R: CheckedGenericPivotal<Scalar = f64>,
{
    resident_trace(
        &src.provider().rule_identity(),
        TransformerMode::CheckedGeneric,
        src.space(),
        axes,
        dst.space(),
    )
}

fn resident_trace<C: 'static + Send + Sync>(
    identity: &RuleIdentity,
    mode: TransformerMode,
    src: &DynamicFusionMapSpace,
    axes: TensorTraceAxisSpec<'_>,
    dst: &DynamicFusionMapSpace,
) -> Option<TensorTraceFusionStructure<C>> {
    if axes.output_axes().len() < dst.nout() {
        return None;
    }
    let source = if axes.source_conjugate() {
        FusionOperand::adjoint(src)
    } else {
        FusionOperand::direct(src)
    };
    let completed = CompletedTrace::of(
        axes.output_axes(),
        (axes.trace_lhs_axes(), axes.trace_rhs_axes()),
        source,
        dst.nout(),
    );
    let key = completed.key::<C>(identity, mode, dst.structure(), source);
    let core = lookup_trace::<TraceCore<C>>(&key)?;
    Some(TensorTraceFusionStructure::bind(
        core,
        Arc::clone(dst.structure()),
        source,
    ))
}

/// Stages a multiplicity-free trace destination, derived and published.
#[doc(hidden)]
pub fn tensortrace_stage_multiplicity_free<'a, R>(
    src: &'a BoundDynamicFusionMapSpace<R>,
    axes: TensorTraceAxisSpec<'_>,
    dst_nout: usize,
) -> Result<TensorTraceStage<'a, R, BoundDynamicFusionMapSpace<R>>, OperationError>
where
    R: MultiplicityFreeRigidSymbols + CheckedFusionAlgebra,
    R::Scalar: Add<Output = R::Scalar> + Mul<Output = R::Scalar> + Zero + 'static,
{
    MultiplicityFreeAdmissionMode::stage_trace(src, axes, dst_nout)
}

/// Stages a checked Generic trace destination, prepared and unpublished;
/// [`tensortrace_checked_generic_with`] commits it after execution.
#[doc(hidden)]
pub fn tensortrace_stage_checked_generic<'a, R>(
    src: &'a BoundDynamicFusionMapSpace<R>,
    axes: TensorTraceAxisSpec<'_>,
    dst_nout: usize,
) -> Result<
    TensorTraceStage<'a, R, PreparedCheckedGenericDynamicSpace>,
    CheckedGenericPlanError<R::Error>,
>
where
    R: CheckedGenericPivotal<Scalar = f64>,
{
    CheckedGenericAdmissionMode::stage_trace(src, axes, dst_nout)
}

/// The owned multiplicity-free trace into a
/// [`tensortrace_stage_multiplicity_free`] destination on any storage: the
/// compile, then `execute` (given `read`'s answer for a single-scalar,
/// unconjugated destination, and the destination codomain rank) writes the
/// payload, then the commit.
#[doc(hidden)]
pub fn tensortrace_multiplicity_free_with<R, D, T, E>(
    stage: TensorTraceStage<'_, R, BoundDynamicFusionMapSpace<R>>,
    read: impl FnOnce(&TensorTraceFusionStructure<R::Scalar>) -> Option<D>,
    execute: impl FnOnce(&TensorTraceFusionStructure<R::Scalar>, Option<D>, usize) -> Result<T, E>,
) -> Result<(BoundDynamicFusionMapSpace<R>, T), E>
where
    R: MultiplicityFreeRigidSymbols + CheckedFusionAlgebra,
    R::Scalar: Add<Output = R::Scalar> + Mul<Output = R::Scalar> + Zero + 'static,
    E: From<OperationError>,
{
    trace_staged_in::<MultiplicityFreeAdmissionMode, R, D, T, E>(stage, read, execute)
}

/// [`tensortrace_multiplicity_free_with`] for a
/// [`tensortrace_stage_checked_generic`] destination, committed and
/// published only after `execute` succeeds.
#[doc(hidden)]
pub fn tensortrace_checked_generic_with<R, D, T, E>(
    stage: TensorTraceStage<'_, R, PreparedCheckedGenericDynamicSpace>,
    read: impl FnOnce(&TensorTraceFusionStructure<f64>) -> Option<D>,
    execute: impl FnOnce(&TensorTraceFusionStructure<f64>, Option<D>, usize) -> Result<T, E>,
) -> Result<(BoundDynamicFusionMapSpace<R>, T), E>
where
    R: CheckedGenericPivotal<Scalar = f64>,
    E: From<CheckedGenericPlanError<R::Error>>,
{
    trace_staged_in::<CheckedGenericAdmissionMode, R, D, T, E>(stage, read, execute)
}

/// The multiplicity-free trace into an existing destination on any storage:
/// staging, `dst_space` against the staged destination (HomSpace before the
/// pair duality, then the layout), then `dst` for the destination, then
/// `execute` writes `alpha · trace + beta · dst` into it.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn tensortrace_into_multiplicity_free_with<R, D, X, T, E>(
    src: &BoundDynamicFusionMapSpace<R>,
    read: impl FnOnce(&TensorTraceFusionStructure<R::Scalar>) -> Option<D>,
    axes: TensorTraceAxisSpec<'_>,
    dst_nout: usize,
    dst_space: &DynamicFusionMapSpace,
    dst: impl FnOnce() -> Result<X, E>,
    execute: impl FnOnce(&TensorTraceFusionStructure<R::Scalar>, Option<D>, X) -> Result<T, E>,
) -> Result<T, E>
where
    R: MultiplicityFreeRigidSymbols + CheckedFusionAlgebra,
    R::Scalar: Add<Output = R::Scalar> + Mul<Output = R::Scalar> + Zero + 'static,
    E: From<OperationError>,
{
    trace_into_staged_in::<MultiplicityFreeAdmissionMode, R, D, X, T, E>(
        src, read, axes, dst_nout, dst_space, dst, execute,
    )
}

/// [`tensortrace_into_multiplicity_free_with`] in checked Generic: the same
/// commit and publication after the write.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn tensortrace_into_checked_generic_with<R, D, X, T, E>(
    src: &BoundDynamicFusionMapSpace<R>,
    read: impl FnOnce(&TensorTraceFusionStructure<f64>) -> Option<D>,
    axes: TensorTraceAxisSpec<'_>,
    dst_nout: usize,
    dst_space: &DynamicFusionMapSpace,
    dst: impl FnOnce() -> Result<X, E>,
    execute: impl FnOnce(&TensorTraceFusionStructure<f64>, Option<D>, X) -> Result<T, E>,
) -> Result<T, E>
where
    R: CheckedGenericPivotal<Scalar = f64>,
    E: From<CheckedGenericPlanError<R::Error>> + From<OperationError>,
{
    trace_into_staged_in::<CheckedGenericAdmissionMode, R, D, X, T, E>(
        src, read, axes, dst_nout, dst_space, dst, execute,
    )
}

fn map_checked_generic_trace_symbol_error<E>(
    error: CheckedGenericSymbolError<E>,
) -> CheckedGenericPlanError<E> {
    match error {
        CheckedGenericSymbolError::Provider(error) => CheckedGenericPlanError::Provider(error),
        CheckedGenericSymbolError::Shape {
            symbol,
            expected,
            actual,
        } => CheckedGenericPlanError::SymbolShape {
            symbol,
            expected,
            actual,
        },
        CheckedGenericSymbolError::Core(error) => CheckedGenericPlanError::Core(error),
    }
}

fn map_checked_generic_trace_structure_error<E>(
    error: symtn_core::CheckedGenericStructureError<E>,
) -> CheckedGenericPlanError<E> {
    match error {
        symtn_core::CheckedGenericStructureError::Provider(error) => {
            CheckedGenericPlanError::Provider(error)
        }
        symtn_core::CheckedGenericStructureError::Core(error) => {
            CheckedGenericPlanError::Core(error)
        }
    }
}

fn outward_axis_leg_checked<R>(
    rule: &R,
    homspace: OrientedFusionTreeHomSpace<'_>,
    axis: usize,
) -> Result<SectorLeg, OperationError>
where
    R: FusionRule + CheckedFusionAlgebra,
{
    homspace
        .try_external_axis_leg(rule, axis)
        .map_err(|error| OperationError::FusionAlgebra(Box::new(error)))?
        .ok_or_else(|| OperationError::InvalidAxisSet {
            tensor: "trace source",
            axes: vec![axis],
            rank: homspace.rank(),
        })
}

/// The one Host replay of a compiled fusion trace: structure identity and
/// data extents, the `beta` pass over every destination layout, then one
/// strided add per term.
#[allow(clippy::too_many_arguments)]
fn replay_fusion_trace_host<C, T>(
    exec: symtn_operations::host_pool::Exec<'_>,
    structure: &TensorTraceFusionStructure<C>,
    dst_structure: &Arc<BlockStructure>,
    dst_data: &mut [T],
    src_structure: &Arc<BlockStructure>,
    src_data: &[T],
    alpha: T,
    beta: T,
) -> Result<(), OperationError>
where
    C: Copy,
    T: Copy
        + Add<T, Output = T>
        + Mul<T, Output = T>
        + PartialEq
        + Zero
        + One
        + ConjugateValue
        + RecouplingCoefficientAction<C>
        + Send
        + Sync,
{
    structure.validate_replay_structures(dst_structure, src_structure)?;
    validate_trace_data_extents(dst_structure, dst_data.len(), src_structure, src_data.len())?;
    let descriptor = structure.descriptor();
    scale_trace_destination_layouts(exec, descriptor, dst_data, beta)?;
    for (term, fusion_term) in structure.paired_terms() {
        tensortrace_raw_strided_kernel_add_with_coefficient_trusted(
            dst_data,
            src_data,
            descriptor.output_shape(term),
            descriptor.trace_shape(term),
            descriptor.dst_strides(term),
            descriptor.src_output_strides(term),
            descriptor.src_trace_strides(term),
            term.dst_offset,
            term.src_offset,
            descriptor.source_conjugate(),
            alpha,
            fusion_term.coefficient,
        )?;
    }
    Ok(())
}

fn trace_structure_owned_parts<C, D>(
    exec: symtn_operations::host_pool::Exec<'_>,
    structure: &TensorTraceFusionStructure<C>,
    dst_structure: &Arc<BlockStructure>,
    dst_nout: usize,
    src_structure: &Arc<BlockStructure>,
    src_data: &[D],
    alpha: D,
) -> Result<Vec<D>, OperationError>
where
    C: Copy,
    D: Copy
        + Add<D, Output = D>
        + Mul<D, Output = D>
        + PartialEq
        + Zero
        + One
        + ConjugateValue
        + RecouplingCoefficientAction<C>
        + Send
        + Sync,
{
    // Why: a public executor must not replay terms compiled for other spaces;
    // the pointer-equality fast path keeps compiled-in-place callers free.
    structure.validate_replay_structures(dst_structure, src_structure)?;
    let descriptor = structure.descriptor();

    #[cfg(test)]
    if let Some(hook) = crate::probe::take_trace_raw_execution_hook() {
        hook()?;
    }
    if let Some(data) = try_tensortrace_owned_raw(
        dst_structure,
        dst_nout,
        src_structure,
        src_data,
        descriptor.source_conjugate(),
        descriptor.terms().len(),
        descriptor.destination_producer_indices(),
        descriptor.destination_producer_offsets(),
        |term_index| {
            let (term, fusion_term) = structure.paired_term(term_index);
            OwnedTraceTerm::new(
                term.dst_block,
                term.src_block,
                descriptor.output_shape(term),
                descriptor.trace_shape(term),
                descriptor.src_output_strides(term),
                descriptor.src_trace_strides(term),
                fusion_term.coefficient,
            )
        },
        alpha,
    )? {
        return Ok(data);
    }

    let required_len = dst_structure.required_len();
    let mut data = vec![D::zero(); required_len];
    // `beta = 1` over the zero-initialised payload: `beta = 0` would zero
    // every destination layout a second time.
    replay_fusion_trace_host(
        exec,
        structure,
        dst_structure,
        &mut data,
        src_structure,
        src_data,
        alpha,
        D::one(),
    )?;
    Ok(data)
}

/// The Host kernel of a staged owned trace: `alpha · trace(src)` into a new
/// payload of the compiled destination (`dst_nout` its codomain rank).
#[doc(hidden)]
pub fn tensortrace_fusion_structure_owned_host<C, D>(
    exec: symtn_operations::host_pool::Exec<'_>,
    structure: &TensorTraceFusionStructure<C>,
    dst_nout: usize,
    src_structure: &Arc<BlockStructure>,
    src_data: &[D],
    alpha: D,
) -> Result<Vec<D>, OperationError>
where
    C: Copy,
    D: Copy
        + Add<D, Output = D>
        + Mul<D, Output = D>
        + PartialEq
        + Zero
        + One
        + ConjugateValue
        + RecouplingCoefficientAction<C>
        + Send
        + Sync,
{
    trace_structure_owned_parts(
        exec,
        structure,
        &structure.dst_structure,
        dst_nout,
        src_structure,
        src_data,
        alpha,
    )
}

/// The Host kernel of a staged trace into an existing destination:
/// `dst = alpha · trace(src) + beta · dst` over the compiled destination.
#[doc(hidden)]
pub fn tensortrace_fusion_structure_into_host<C, D>(
    exec: symtn_operations::host_pool::Exec<'_>,
    structure: &TensorTraceFusionStructure<C>,
    dst_data: &mut [D],
    src_structure: &Arc<BlockStructure>,
    src_data: &[D],
    alpha: D,
    beta: D,
) -> Result<(), OperationError>
where
    C: Copy,
    D: Copy
        + Add<D, Output = D>
        + Mul<D, Output = D>
        + PartialEq
        + Zero
        + One
        + ConjugateValue
        + RecouplingCoefficientAction<C>
        + Send
        + Sync,
{
    replay_fusion_trace_host(
        exec,
        structure,
        &structure.dst_structure,
        dst_data,
        src_structure,
        src_data,
        alpha,
        beta,
    )
}

/// Preflights finite-label trace metadata: the braiding gate, the axes and
/// the selected result HomSpace, with the pair duality left to
/// [`TracePreflight::require_dual_pairs`].
///
/// The trace stage calls this before materializing source data or constructing
/// a result layout, so a checked algebra failure cannot publish either derived
/// state first.
pub(crate) fn tensortrace_fusion_dyn_preflight_checked<R>(
    src: &BoundDynamicFusionMapSpace<R>,
    axes: TensorTraceAxisSpec<'_>,
    dst_nout: usize,
) -> Result<TracePreflight, OperationError>
where
    R: FusionRule + CheckedFusionAlgebra,
{
    trace_preflight::<MultiplicityFreeAdmissionMode, R>(src, axes, dst_nout)
}

fn validate_trace_data_extents(
    dst_structure: &BlockStructure,
    dst_len: usize,
    src_structure: &BlockStructure,
    src_len: usize,
) -> Result<(), OperationError> {
    let expected_dst = dst_structure.required_len();
    if dst_len != expected_dst {
        return Err(OperationError::ElementCountMismatch {
            expected: expected_dst,
            actual: dst_len,
        });
    }
    let expected_src = src_structure.required_len();
    if src_len != expected_src {
        return Err(OperationError::ElementCountMismatch {
            expected: expected_src,
            actual: src_len,
        });
    }
    Ok(())
}

fn scale_trace_destination_layouts<T>(
    mut exec: symtn_operations::host_pool::Exec<'_>,
    descriptor: &TensorTraceDescriptor,
    dst: &mut [T],
    beta: T,
) -> Result<(), OperationError>
where
    T: Copy
        + Add<T, Output = T>
        + Mul<T, Output = T>
        + PartialEq
        + Zero
        + One
        + ConjugateValue
        + Send
        + Sync,
{
    if beta.is_one() {
        return Ok(());
    }
    if beta.is_zero() {
        let zero = [T::zero()];
        for layout in descriptor.destination_layouts() {
            axpby_raw_strided_kernel_trusted(
                exec.reborrow(),
                dst,
                &zero,
                descriptor.destination_shape(layout),
                descriptor.destination_strides(layout),
                descriptor.destination_zero_strides(layout),
                layout.offset,
                0,
                T::one(),
                beta,
            )?;
        }
        return Ok(());
    }
    for layout in descriptor.destination_layouts() {
        scale_raw_strided_kernel_trusted(
            dst,
            descriptor.destination_shape(layout),
            descriptor.destination_strides(layout),
            layout.offset,
            beta,
        )?;
    }
    Ok(())
}

fn mark_axes(
    tensor: &'static str,
    axes: &[usize],
    rank: usize,
    seen: &mut symtn_core::axes::AxisMask,
) -> Result<(), OperationError> {
    seen.insert_all(axes)
        .map_err(|_| OperationError::InvalidAxisSet {
            tensor,
            axes: axes.to_vec(),
            rank,
        })
}
