use std::ops::Range;
use std::sync::Arc;

use symtn_core::{validate_block_storage_injective, BlockStructure, CoreError};
use symtn_dense::DenseGemmBatchJob;

use crate::kernel_adapter::{normalize_fused_layout, BakedFusedLayout, FusedLayoutScratch};
use crate::strided::{offset_to_isize, stride_to_isize};
use crate::structure_identity::validate_structure_identity;
#[cfg(any(test, feature = "testing"))]
use crate::transform_plan::TreeTransformKeyBlockSpec;
use crate::transform_plan::{ResolvedTreeTransformBlockSpec, TreeTransformBlockSpec};
use crate::OperationError;

mod coefficients;
mod compile;
mod lane_geometry;
mod layout_table;
mod ownership;
mod restrict;
mod schedule;

pub(crate) use self::coefficients::*;
pub use self::compile::*;
pub(crate) use self::lane_geometry::{
    LaneBound, LaneCosts, LanePiece, LanePlan, TreeTransformLaneGeometry,
};
pub use self::layout_table::*;
use self::ownership::*;
pub use self::restrict::*;
pub use self::schedule::*;

/// Replay-ready tree-transform descriptor: a cheap shared handle. Clone
/// copies three `Arc`s.
///
/// This is the TensorKit-style transformer-build boundary: construction resolves
/// tree keys, block layouts, offsets, and pack/scatter descriptors against
/// concrete source and destination structures. Matrix-valued categorical
/// coefficients may be shared across compatible layout bindings. Hot paths
/// should build this once and replay it through
/// [`crate::TreeTransformBackend::tree_transform_structure_into_raw`] while reusing a
/// backend and workspace.
///
/// The compiled payload is a [`TreeTransformReplay`] core that holds no
/// structure: TensorKit 0.17.0 (cfaa073) `AbelianTreeTransformer`/`GenericTreeTransformer`
/// likewise keep only coefficients and `StridedStructure` tuples
/// (`treetransformers.jl:10-129`). The handle binds that core to the
/// caller's destination and source structures, so a process-global cache can
/// retain cores without retaining (or charging) structure content, and a hit
/// rebinds one to the caller's structures without allocating.
///
/// Why not expose mutable compiled fields: the recoupling plan, converted
/// coefficient cache, and threaded replay schedule all derive from the same
/// descriptors. Read them through [`Self::blocks`], [`Self::layouts`], and
/// [`Self::single_coefficient`] so those derived plans cannot go stale after
/// compilation.
///
/// Coefficient layout: `TreeTransformBlock::Single::coefficient` and
/// `TreeTransformBlock::Multi::coefficient_start` index one logical payload
/// holding every Single scalar (spec order) followed by every Multi matrix
/// (spec order). Only the scalars are stored contiguously; each Multi block
/// references its spec's shared matrix, and every binding of one categorical
/// plan shares that plan's payload, so binding never copies a coefficient.
///
/// Blocks and layouts are read through the [`Self::blocks`] and
/// [`Self::layouts`] accessors. Read a Single block's scalar with
/// [`Self::single_coefficient`], or copy the whole payload explicitly with
/// [`Self::gather_recoupling_coefficients_into`]. A compiled structure is
/// immutable.
#[derive(Clone, Debug)]
pub struct TreeTransformStructure<T> {
    core: Arc<TreeTransformReplay<T>>,
    dst_structure: Arc<BlockStructure>,
    src_structure: Arc<BlockStructure>,
    /// Whether the core was resident in the completed-transformer cache
    /// when this handle was bound: data derived from the core is cached
    /// only then, since a refused core gets a new identity on every call.
    cached: bool,
}

/// The structure-free compiled payload of a [`TreeTransformStructure`]:
/// what the completed-transformer cache retains.
///
/// Its identity marker keys device-side preparation, so every handle bound
/// to one core shares that preparation.
#[doc(hidden)]
#[derive(Debug)]
pub struct TreeTransformReplay<T> {
    rank: usize,
    storage_conjugate: bool,
    identity: Arc<()>,
    blocks: Vec<TreeTransformBlock>,
    layouts: TreeTransformLayoutTable,
    coefficients: Arc<TreeTransformCoefficients<T>>,
    inactive_dst_layouts: Vec<usize>,
    physical_overwrite_len: Option<usize>,
    recoupling_plan: TreeTransformRecouplingPlan,
    parallel_schedule: TreeTransformParallelSchedule,
    /// The lane cut of a canonical destination, `None` otherwise (the
    /// replay then runs at one lane), compiled on first use: by the first
    /// replay with a group, whose products are tiled only on a cut, or by
    /// the first lane-width decision.
    ///
    /// Why not compiled with the structure: the cut reads the destination's
    /// coupled-region memo, whose first build charges the structure cache,
    /// and a call refused after compiling its transform must publish
    /// nothing. Its bytes are charged up front ([`Self::charged_bytes`]).
    lane_geometry: std::sync::OnceLock<Option<TreeTransformLaneGeometry>>,
}

/// Why not compare `lane_geometry`: it is a pure function of the layouts
/// and destination the other fields compare, built on first use, so a
/// replayed core stays equal to an identical fresh one.
impl<T: PartialEq> PartialEq for TreeTransformReplay<T> {
    fn eq(&self, other: &Self) -> bool {
        self.rank == other.rank
            && self.storage_conjugate == other.storage_conjugate
            && self.identity == other.identity
            && self.blocks == other.blocks
            && self.layouts == other.layouts
            && self.coefficients == other.coefficients
            && self.inactive_dst_layouts == other.inactive_dst_layouts
            && self.physical_overwrite_len == other.physical_overwrite_len
            && self.recoupling_plan == other.recoupling_plan
            && self.parallel_schedule == other.parallel_schedule
    }
}

impl<T> TreeTransformReplay<T> {
    /// The destination blocks: every Single's, Multi's and inactive one.
    fn destination_blocks(&self) -> usize {
        self.blocks
            .iter()
            .map(|block| match *block {
                TreeTransformBlock::Single { .. } => 1,
                TreeTransformBlock::Multi { dst_count, .. } => dst_count,
            })
            .sum::<usize>()
            + self.inactive_dst_layouts.len()
    }

    /// Conservative retained-byte charge of this core: its own allocation
    /// (inline value and `Arc` control), every owned capacity and the
    /// identity control block. It retains no structure.
    ///
    /// Shared categorical recoupling matrices are conservatively charged in
    /// full for every bound core; aggregate unique-byte accounting belongs
    /// with a future retention policy, not this ownership split.
    pub fn charged_bytes(&self) -> usize {
        const ARC_CONTROL_BYTES: usize = 2 * core::mem::size_of::<usize>();

        let vector_bytes =
            |capacity: usize, element_size: usize| capacity.saturating_mul(element_size);
        core::mem::size_of::<Self>()
            .saturating_add(ARC_CONTROL_BYTES)
            // The identity marker's own allocation.
            .saturating_add(ARC_CONTROL_BYTES)
            .saturating_add(vector_bytes(
                self.blocks.capacity(),
                core::mem::size_of::<TreeTransformBlock>(),
            ))
            .saturating_add(vector_bytes(
                self.layouts.entries.capacity(),
                core::mem::size_of::<TreeTransformLayout>(),
            ))
            .saturating_add(vector_bytes(
                self.layouts.fused_dims.capacity(),
                core::mem::size_of::<usize>(),
            ))
            .saturating_add(vector_bytes(
                self.layouts.fused_dst_strides.capacity(),
                core::mem::size_of::<isize>(),
            ))
            .saturating_add(vector_bytes(
                self.layouts.fused_src_strides.capacity(),
                core::mem::size_of::<isize>(),
            ))
            .saturating_add(vector_bytes(
                self.layouts.zero_src_strides.capacity(),
                core::mem::size_of::<isize>(),
            ))
            .saturating_add(vector_bytes(
                self.layouts.plans.capacity(),
                core::mem::size_of::<strided_kernel::UpdatePlan>(),
            ))
            .saturating_add(self.coefficients.charged_bytes())
            .saturating_add(vector_bytes(
                self.inactive_dst_layouts.capacity(),
                core::mem::size_of::<usize>(),
            ))
            .saturating_add(vector_bytes(
                self.recoupling_plan.block_indices.capacity(),
                core::mem::size_of::<usize>(),
            ))
            .saturating_add(vector_bytes(
                self.recoupling_plan.jobs.capacity(),
                core::mem::size_of::<DenseGemmBatchJob>(),
            ))
            .saturating_add(self.parallel_schedule.retained_bytes())
            .saturating_add(TreeTransformLaneGeometry::bytes_bound(
                self.destination_blocks(),
                self.layouts.entries.len(),
            ))
    }
}

impl<T> TreeTransformStructure<T> {
    /// Conservative retained-byte charge of this handle and its core. The
    /// source and destination structures are separate canonical owners, so
    /// only the handle's inline `Arc`s are included through
    /// `size_of::<Self>()`.
    #[doc(hidden)]
    pub fn charged_payload_bytes(&self) -> usize {
        core::mem::size_of::<Self>().saturating_add(self.core.charged_bytes())
    }

    /// The shared structure-free core.
    #[doc(hidden)]
    #[inline]
    pub fn replay_core(&self) -> &Arc<TreeTransformReplay<T>> {
        &self.core
    }

    /// Binds a cached core to the caller's structures. O(1), no allocation.
    ///
    /// The caller proves that `dst_structure` and `src_structure` are the
    /// structures the core was compiled against (equal content); replay
    /// re-checks that identity against the structures it is given.
    #[doc(hidden)]
    #[inline]
    pub fn from_replay_core(
        core: Arc<TreeTransformReplay<T>>,
        dst_structure: Arc<BlockStructure>,
        src_structure: Arc<BlockStructure>,
    ) -> Self {
        Self {
            core,
            dst_structure,
            src_structure,
            cached: false,
        }
    }

    /// [`Self::from_replay_core`] for a core resident in the
    /// completed-transformer cache.
    #[doc(hidden)]
    #[inline]
    pub fn from_cached_core(
        core: Arc<TreeTransformReplay<T>>,
        dst_structure: Arc<BlockStructure>,
        src_structure: Arc<BlockStructure>,
    ) -> Self {
        Self {
            cached: true,
            ..Self::from_replay_core(core, dst_structure, src_structure)
        }
    }

    /// Whether the core was resident in the completed-transformer cache
    /// when this handle was bound.
    #[doc(hidden)]
    #[inline]
    pub fn is_cached(&self) -> bool {
        self.cached
    }

    /// Destination structure this handle is bound to.
    #[doc(hidden)]
    #[inline]
    pub fn dst_structure(&self) -> &Arc<BlockStructure> {
        &self.dst_structure
    }

    /// Source structure this handle is bound to.
    #[doc(hidden)]
    #[inline]
    pub fn src_structure(&self) -> &Arc<BlockStructure> {
        &self.src_structure
    }
}

// Why manual: the same core under content-equal structures is equal, and the
// shared core short-circuits the payload comparison.
impl<T: PartialEq> PartialEq for TreeTransformStructure<T> {
    fn eq(&self, other: &Self) -> bool {
        (Arc::ptr_eq(&self.core, &other.core) || self.core == other.core)
            && self.dst_structure == other.dst_structure
            && self.src_structure == other.src_structure
    }
}

impl<T: Copy> TreeTransformStructure<T> {
    #[inline]
    pub fn rank(&self) -> usize {
        self.core.rank
    }

    #[inline]
    pub fn block_count(&self) -> usize {
        self.core.blocks.len()
    }

    /// Immutable compiled block descriptors.
    #[inline]
    pub fn blocks(&self) -> &[TreeTransformBlock] {
        &self.core.blocks
    }

    /// Immutable compiled layout table: per entry its offset and element
    /// count.
    #[inline]
    pub fn layouts(&self) -> &TreeTransformLayoutTable {
        &self.core.layouts
    }

    /// Owned copy of every layout entry's role and compiled normalized
    /// geometry, for diagnostics and tests.
    ///
    /// Cost: four allocations and O(entries + Σf) copies per call, where f is
    /// an entry's normalized rank; replay never calls it. The raw
    /// (source-permuted, unnormalized) shapes and strides are not available:
    /// a completed transform retains only the geometry replay executes.
    ///
    /// The raw geometry is the destination and source `BlockStructure`
    /// blocks with the spec's `source_axes` applied to the source;
    /// [`Self::layouts`] gives each entry's offset and element count.
    #[doc(hidden)]
    #[cfg(any(test, feature = "testing"))]
    pub fn layout_diagnostics(&self) -> TreeTransformLayoutDiagnostics {
        self.core.layouts.diagnostics(&self.core.blocks)
    }

    #[inline]
    pub(crate) fn block_matrix(&self, block_index: usize) -> Option<&[T]> {
        match *self.core.blocks.get(block_index)? {
            TreeTransformBlock::Single { .. } => None,
            TreeTransformBlock::Multi { matrix, .. } => self.core.coefficients.matrix(matrix),
        }
    }

    /// Scalars of the Single blocks, indexed by their `coefficient`.
    #[inline]
    pub(crate) fn single_coefficients(&self) -> &[T] {
        &self.core.coefficients.singles
    }

    /// Length of the logical coefficient payload the block offsets index.
    #[inline]
    pub fn coefficient_len(&self) -> usize {
        self.core.coefficients.len
    }

    /// Copies the logical destination-by-source coefficient payload into
    /// `out`, replacing its contents.
    ///
    /// This is an O([`Self::coefficient_len`]) copy; replay reads
    /// the coefficients in place instead.
    pub fn gather_recoupling_coefficients_into(&self, out: &mut Vec<T>)
    where
        T: Copy,
    {
        self.gather_converted_coefficients_into(out, |coefficient| coefficient);
    }

    /// The logical payload, converted: the scalars, then the Multi matrices in
    /// `coefficient_start` (= spec) order. The CUDA executor calls this once
    /// per device structure upload.
    pub(crate) fn gather_converted_coefficients_into<U>(
        &self,
        out: &mut Vec<U>,
        mut convert: impl FnMut(T) -> U,
    ) where
        T: Copy,
    {
        let coefficients = &self.core.coefficients;
        out.clear();
        out.reserve(coefficients.len);
        out.extend(coefficients.singles.iter().map(|&value| convert(value)));
        for matrix in &coefficients.matrices {
            out.extend(matrix.iter().map(|&value| convert(value)));
        }
    }

    #[doc(hidden)]
    #[cfg(any(test, feature = "testing"))]
    pub fn has_pack_gemm_scatter_blocks(&self) -> bool {
        !self.core.recoupling_plan.is_empty()
    }

    /// The core's identity: shared by every handle bound to one core.
    #[doc(hidden)]
    #[inline]
    pub fn identity_marker(&self) -> &Arc<()> {
        &self.core.identity
    }

    /// Test seam: drops this unshared structure's last recoupling matrix, so a
    /// coefficient refill of it fails after packing the earlier blocks.
    #[cfg(test)]
    pub(crate) fn drop_last_recoupling_matrix(&mut self) {
        let core = Arc::get_mut(&mut self.core).expect("a freshly compiled core is unshared");
        Arc::get_mut(&mut core.coefficients)
            .expect("a freshly compiled payload is unshared")
            .matrices
            .pop();
    }

    /// The coefficient payload's identity: shared by every core bound to one
    /// payload.
    #[inline]
    #[cfg(feature = "cuda")]
    pub(crate) fn coefficient_identity_marker(&self) -> &Arc<()> {
        self.core.coefficients.identity()
    }

    /// Whether `self` and `other` share one coefficient payload allocation.
    #[doc(hidden)]
    #[cfg(any(test, feature = "testing"))]
    pub fn shares_coefficients_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.core.coefficients, &other.core.coefficients)
    }

    #[cfg(test)]
    pub(crate) fn gathered_coefficients(&self) -> Vec<T>
    where
        T: Copy,
    {
        let mut coefficients = Vec::new();
        self.gather_recoupling_coefficients_into(&mut coefficients);
        coefficients
    }

    #[cfg(test)]
    pub(crate) fn shares_recoupling_matrices_with(&self, other: &Self) -> bool {
        !self.core.coefficients.matrices.is_empty()
            && Arc::ptr_eq(&self.core.coefficients, &other.core.coefficients)
    }

    #[inline]
    pub fn recoupling_plan(&self) -> &TreeTransformRecouplingPlan {
        &self.core.recoupling_plan
    }

    /// Test helper: per-block replay weights.
    #[doc(hidden)]
    #[cfg(any(test, feature = "testing"))]
    pub fn replay_weights(&self) -> Vec<usize> {
        self.core
            .blocks
            .iter()
            .map(|block| tree_transform_block_weight(block, &self.core.layouts.entries))
            .collect()
    }

    #[inline]
    pub fn storage_conjugate(&self) -> bool {
        self.core.storage_conjugate
    }

    /// Scalar of a [`TreeTransformBlock::Single`] block: `index` is that
    /// block's `coefficient`. `None` when `index` is not a Single scalar
    /// (Multi matrices are part of the payload
    /// [`Self::gather_recoupling_coefficients_into`] copies).
    #[inline]
    pub fn single_coefficient(&self, index: usize) -> Option<T> {
        self.core.coefficients.singles.get(index).copied()
    }

    #[inline]
    pub(crate) fn inactive_destination_layouts(&self) -> &[usize] {
        &self.core.inactive_dst_layouts
    }

    #[inline]
    pub(crate) fn physical_overwrite_len(&self) -> Option<usize> {
        self.core.physical_overwrite_len
    }

    #[inline]
    pub(crate) fn parallel_schedule(&self) -> &TreeTransformParallelSchedule {
        &self.core.parallel_schedule
    }

    /// The lane cut of this canonical destination, `None` otherwise;
    /// compiled on the first call. O(B log B) once, then O(1).
    pub(crate) fn lane_geometry(
        &self,
    ) -> Result<Option<&TreeTransformLaneGeometry>, OperationError> {
        let core = &self.core;
        if let Some(geometry) = core.lane_geometry.get() {
            return Ok(geometry.as_ref());
        }
        let geometry = TreeTransformLaneGeometry::compile(
            &self.dst_structure,
            &core.blocks,
            &core.inactive_dst_layouts,
            &core.layouts,
            &core.recoupling_plan,
        )?;
        Ok(core.lane_geometry.get_or_init(|| geometry).as_ref())
    }

    pub fn validate_replay_structures(
        &self,
        dst_structure: &Arc<BlockStructure>,
        src_structure: &Arc<BlockStructure>,
    ) -> Result<(), OperationError> {
        validate_structure_identity("dst", &self.dst_structure, dst_structure)?;
        validate_structure_identity("src", &self.src_structure, src_structure)
    }

    pub(crate) fn replay_storage_lens(&self) -> (usize, usize) {
        (
            self.src_structure.required_len(),
            self.dst_structure.required_len(),
        )
    }

    /// Rebinds an already compiled descriptor to content-equal canonical
    /// structures without rebuilding its replay payload.
    #[doc(hidden)]
    #[cfg(any(test, feature = "testing"))]
    pub fn with_canonical_structures(
        mut self,
        dst_structure: Arc<BlockStructure>,
        src_structure: Arc<BlockStructure>,
    ) -> Result<Self, OperationError> {
        validate_structure_identity("dst", &self.dst_structure, &dst_structure)?;
        validate_structure_identity("src", &self.src_structure, &src_structure)?;
        self.dst_structure = dst_structure;
        self.src_structure = src_structure;
        Ok(self)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum TreeTransformBlock {
    Single {
        dst_layout: usize,
        src_layout: usize,
        coefficient: usize,
    },
    Multi {
        dst_layout_start: usize,
        dst_count: usize,
        src_layout_start: usize,
        src_count: usize,
        coefficient_start: usize,
        element_count: usize,
        /// Ordinal of this block's matrix among the plan's Multi matrices
        /// (the number of Multi blocks before it).
        matrix: u32,
    },
}

#[cfg(test)]
mod tests;
