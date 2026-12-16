//! One device's share of a compiled trace over a payload whose
//! coupled-sector regions are compacted into per-device parts: the twin of
//! [`symtn_operations::TreeTransformStructure::restrict`] for the term list
//! a trace compiles.
//!
//! Reference: TensorKit 0.17.5 (dc1e6b5) and QSpace dd2cc7e trace one tensor on
//! one device, so neither has a partition to follow. Each kept term is the
//! reference term (`(dst block, src block, coefficient)`, TensorKit
//! `_trace_permute!`), so per destination block the restricted replay is
//! the reference replay of that block, its `beta` pass included.
//!
//! Rust deviation: offsets are rebased per region onto compacted parts, and
//! block indices renumbered into the part's structures.

use symtn_core::CoupledSectorRegion;
use symtn_operations::{block_region, part_blocks, RegionContributions, SubsetSource};

use super::*;

/// One device's share of a compiled trace: the terms whose destination
/// block lives on that device and every destination layout there (the
/// `beta` pass), bound to that device's destination part and source buffer
/// ([`Self::source`]), so the Host and CUDA trace replays run it unchanged.
#[doc(hidden)]
#[derive(Debug)]
pub struct TraceSubset<C> {
    trace: TensorTraceFusionStructure<C>,
    source: SubsetSource,
}

impl<C> TraceSubset<C> {
    /// The restricted trace, bound to the part's destination and the
    /// source buffer's structures.
    pub fn trace(&self) -> &TensorTraceFusionStructure<C> {
        &self.trace
    }

    /// Where the replay reads its source.
    pub fn source(&self) -> &SubsetSource {
        &self.source
    }

    /// Conservative retained-byte charge: the restricted core, both bound
    /// structures and the view table.
    pub fn charged_bytes(&self) -> usize {
        core::mem::size_of::<Self>()
            .saturating_add(
                self.trace
                    .core
                    .charged_bytes(&self.trace.dst_structure, &self.trace.src_structure),
            )
            .saturating_add(self.source.charged_bytes())
    }
}

impl<C: Clone> TensorTraceFusionStructure<C> {
    /// The core's identity: shared by every handle bound to one core.
    #[doc(hidden)]
    pub fn identity_marker(&self) -> &Arc<()> {
        &self.core.identity
    }

    /// Whether the core was resident in the completed-transformer cache
    /// when this handle was bound.
    #[doc(hidden)]
    pub fn is_cached(&self) -> bool {
        self.cached
    }

    /// The source structure the terms were compiled for.
    #[doc(hidden)]
    pub fn src_structure(&self) -> &Arc<BlockStructure> {
        &self.src_structure
    }

    /// The [`RegionContributions`] of this trace: `dst_regions` and
    /// `src_regions` are the bound structures' canonical coupled-sector
    /// regions; each source block counts once per destination region its
    /// terms write. O(T log R + T log T) for `T` terms and `R` regions.
    ///
    /// # Errors
    ///
    /// `InvalidArgument` when a non-empty block lies outside the regions;
    /// `ElementCountOverflow` when a region index exceeds `u32` or a pair's
    /// elements overflow `usize`.
    pub(crate) fn region_contributions(
        &self,
        dst_regions: &[CoupledSectorRegion],
        src_regions: &[CoupledSectorRegion],
    ) -> Result<RegionContributions, OperationError> {
        let index =
            |region: usize| u32::try_from(region).map_err(|_| OperationError::ElementCountOverflow);
        // A source block counts once per destination region it feeds, however
        // many of its terms write there.
        let mut blocks = Vec::with_capacity(self.core.terms.len());
        for term in &self.core.terms {
            if let Some(dst) = block_region(&self.dst_structure, dst_regions, term.dst_block)? {
                blocks.push((dst, term.src_block));
            }
        }
        blocks.sort_unstable();
        blocks.dedup();
        let mut pairs = Vec::with_capacity(blocks.len());
        for (dst, block) in blocks {
            let Some(src) = block_region(&self.src_structure, src_regions, block)? else {
                continue;
            };
            let elements = self.src_structure.block(block)?.element_count()?;
            pairs.push((index(dst)?, index(src)?, elements));
        }
        RegionContributions::from_unsorted(pairs)
    }

    /// This trace restricted to one device of a mixed-residency payload:
    /// `dst_starts[r]` is destination region `r`'s offset in the device's
    /// part (`None` elsewhere), `src_starts` the same for the source part
    /// there, as [`symtn_operations::TreeTransformStructure::restrict`]
    /// takes them. Keeps the terms whose destination block is held, reading
    /// the local part when it holds every contributing source region, else a
    /// view of exactly the contributing regions in region order.
    /// O(terms + blocks · log regions).
    ///
    /// # Errors
    ///
    /// `InvalidArgument` when a non-empty block lies outside the regions;
    /// the block-structure errors of the part structures.
    #[doc(hidden)]
    pub fn restrict(
        &self,
        dst_regions: &[CoupledSectorRegion],
        dst_starts: &[Option<usize>],
        src_regions: &[CoupledSectorRegion],
        src_starts: &[Option<usize>],
    ) -> Result<TraceSubset<C>, OperationError> {
        let (dst_structure, dst_map) = part_blocks(&self.dst_structure, dst_regions, dst_starts)?;
        let descriptor = &self.core.descriptor;
        let kept: Vec<usize> = (0..self.core.terms.len())
            .filter(|&index| dst_map[self.core.terms[index].dst_block].is_some())
            .collect();
        let mut contributing = vec![false; src_regions.len()];
        for &index in &kept {
            let block = self.core.terms[index].src_block;
            if let Some(region) = block_region(&self.src_structure, src_regions, block)? {
                contributing[region] = true;
            }
        }
        let (source, view) = SubsetSource::for_contributing(
            &contributing,
            src_regions,
            src_starts.iter().map(Option::is_some),
        )?;
        let view_starts = view.as_deref().unwrap_or(src_starts);
        let (src_structure, src_map) = part_blocks(&self.src_structure, src_regions, view_starts)?;

        let mut restricted = TensorTraceDescriptor {
            source_conjugate: descriptor.source_conjugate,
            destination_zero_strides: descriptor.destination_zero_strides.clone(),
            ..TensorTraceDescriptor::default()
        };
        let mut terms = Vec::new();
        for &index in &kept {
            let (term, fusion) = (&descriptor.terms[index], &self.core.terms[index]);
            // An empty source block outside every region reads nothing.
            let Some(src_block) = src_map[term.src_block] else {
                continue;
            };
            let dst_block = dst_map[term.dst_block]
                .ok_or_else(|| internal("a kept term's destination is held"))?;
            let output_layout_start = restricted.output_shape.len();
            restricted
                .output_shape
                .extend_from_slice(descriptor.output_shape(term));
            restricted
                .dst_strides
                .extend_from_slice(descriptor.dst_strides(term));
            restricted
                .src_output_strides
                .extend_from_slice(descriptor.src_output_strides(term));
            let trace_layout_start = restricted.trace_shape.len();
            restricted
                .trace_shape
                .extend_from_slice(descriptor.trace_shape(term));
            restricted
                .src_trace_strides
                .extend_from_slice(descriptor.src_trace_strides(term));
            restricted.terms.push(TensorTraceDescriptorTerm {
                dst_block,
                src_block,
                output_layout_start,
                trace_layout_start,
                output_rank: term.output_rank,
                trace_rank: term.trace_rank,
                dst_offset: offset_to_isize(dst_structure.block(dst_block)?.offset())?,
                src_offset: offset_to_isize(src_structure.block(src_block)?.offset())?,
            });
            terms.push(TensorTraceFusionStructureTerm {
                dst_block,
                src_block,
                ..fusion.clone()
            });
        }
        for block in 0..dst_structure.block_count() {
            let block = dst_structure.block(block)?;
            let layout_start = restricted.destination_shape.len();
            restricted
                .destination_shape
                .extend_from_slice(block.shape());
            for &stride in block.strides() {
                restricted
                    .destination_strides
                    .push(stride_to_isize(stride)?);
            }
            restricted
                .destination_layouts
                .push(TensorTraceDestinationLayout {
                    layout_start,
                    rank: block.shape().len(),
                    offset: offset_to_isize(block.offset())?,
                });
        }
        restricted.compile_destination_producer_partition(dst_structure.block_count())?;
        let core = &self.core;
        Ok(TraceSubset {
            trace: Self {
                core: Arc::new(TraceCore {
                    identity: Arc::new(()),
                    dst_rank: core.dst_rank,
                    src_rank: core.src_rank,
                    output_axes: core.output_axes.clone(),
                    trace_lhs_axes: core.trace_lhs_axes.clone(),
                    trace_rhs_axes: core.trace_rhs_axes.clone(),
                    terms,
                    descriptor: restricted,
                }),
                dst_structure: Arc::new(dst_structure),
                src_structure: Arc::new(src_structure),
                cached: false,
            },
            source,
        })
    }
}

fn internal(message: &'static str) -> OperationError {
    OperationError::InvalidArgument { message }
}
