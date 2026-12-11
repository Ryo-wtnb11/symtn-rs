//! Device replay of tree transforms on [`CudaStorage`].
//!
//! This is the second executor of the *same* `TreeTransformTaskView` the host
//! path consumes: everything above the completed `TreeTransformStructure` —
//! the operation descriptor, rule validation, the categorical group plan with
//! its F/R moves, the cache keyed by `RuleIdentity` — is reused unchanged, and
//! nothing categorical happens during replay. What is left below the structure
//! is exactly one scalar coefficient per block, a baked
//! `(dims, dst_strides, src_strides)` triple per block, a storage-conjugation
//! flag, and the destination mode.
//!
//! A Multi block is the one place where a block pair is not a single move: the
//! host packs each source layout into a compact column, multiplies the column
//! block by the transposed recoupling matrix, and scatters the result columns
//! back out. This executor runs that block in one of two routes, chosen per
//! block when the structure is prepared: recoupled inside symtn's
//! descriptor-table move kernel ([`cuda_move_launch`]), each destination
//! element summing its source trees with the workspace column removed
//! (TensorKit's GPU `generic_batched_permute_kernel!`), or packed, multiplied
//! by one GEMM and scattered when the price of the GEMM route is lower
//! (TensorKit's `use_buffered_transform` rule, with device prices,
//! [`symtn_dense::cost::CudaRecoupleCosts`]). The first wave is one launch
//! of the kernel's recouple entry for every in-kernel recoupling and one of
//! its move entry for every Single move, zero fill and pack; one GEMM per
//! buffered block follows, and a second wave does every scatter. Every
//! destination element has exactly one writer within a wave — the
//! structure's compile rejected aliased destination layouts and duplicate
//! block owners, the buffered blocks' pack columns are laid out disjointly,
//! and the table builder proves each item injective — so the waves need no
//! order beyond the stream's.
//!
//! Reference record for the replayed dataflow: TensorKit
//! `add_transform!` / `add_transform_kernel!`
//! (src/tensors/indexmanipulations.jl:547/:579/:648/:660 @cfaa073), whose
//! recoupling step is `mul!(dst, src, transpose(U))`
//! (indexmanipulations.jl:629/:701 @cfaa073), and QSpace `Permute`/`permute`
//! (Source/QSpace.hh:2837/:2890 @dd2cc7e). Host authority for the lowering is
//! `host_scratch.rs`: `PackColumnWriter::write_column`, and
//! `transform_replay/kernels.rs`: `recoupling_gemm_batch`,
//! `scatter_column_into_layout`.

use core::any::TypeId;
use std::sync::{Arc, Weak};

use symtn_core::{BlockStructure, Placement, TensorStorage};
use symtn_dense::cost::CudaRecoupleCosts;
use symtn_dense::{
    cuda_grouped_gemm_launch, cuda_matmul_region_into, cuda_move_launch, cuda_region_axpby,
    cuda_region_scale, CudaDenseContext, CudaDenseStorage, CudaGemmJob, CudaGemmOperands,
    CudaGemmTable, CudaGemmTableHost, CudaMoveItem, CudaMoveOperands, CudaMoveSecond,
    CudaMoveTable, CudaMoveTableError, CudaMoveTableHost, CudaRecoupleSources, CudaRegion,
    CudaRegionBeta, CudaRegionCoefficient, CudaScalar, DenseError, DenseGemmBatchJob, MatrixOp,
};

use crate::cuda::CudaStorage;
use crate::cuda_transform_plan::{
    compile_device_plan, destinations_disjoint, move_waves, DeviceMoveSpec, DeviceRegionSpec,
    DeviceTransformPlan, PreparedDeviceCache, SharedPayload, SingleCoefficient, StructureKey,
    DEFAULT_STRUCTURE_CACHE_ENTRIES,
};
use crate::fusion_replay::{FusionScaleBlockLayout, FusionStridedBlockLayout};
use crate::opaque_admission::{
    validate_stage_a, validate_stage_c, AllocationIdentity, CoefficientReadiness, ContextIdentity,
    ExecutorSnapshot, StorageDomain, StorageRegion, StorageSnapshot, WorkspaceSnapshot,
};
use crate::task_view::TreeTransformTaskView;
use crate::{
    OperationError, RecouplingCoefficientAction, TreeTransformBlock, TreeTransformStructure,
};

/// A direct core's inactive destination blocks as device zero regions: the
/// one conversion from host block layouts that the eager, member and
/// prepared CUDA contractions share. A device region's strides and
/// offset are unsigned, so a negatively strided block is rejected.
#[doc(hidden)]
pub struct CudaMemberZeroRegions {
    regions: Vec<CudaRegion>,
    max_zero_len: usize,
}

impl CudaMemberZeroRegions {
    /// The blocks over a `members`-member stack: each region gains a trailing
    /// member axis of stride `member_len` and is validated within the stack
    /// and as a destination.
    pub fn prepare(
        layouts: &[FusionScaleBlockLayout],
        member_len: usize,
        members: usize,
    ) -> Result<Self, OperationError> {
        let total = member_len
            .checked_mul(members)
            .ok_or(OperationError::ElementCountOverflow)?;
        let mut regions = Vec::with_capacity(layouts.len());
        let mut max_zero_len = 0;
        for layout in layouts {
            let block = &layout.block;
            let (strides, offset) = unsigned_zero_layout(block)?;
            let mut dims = block.shape.clone();
            dims.push(members);
            let mut strides: Vec<usize> = strides.collect();
            strides.push(member_len);
            let region = CudaRegion::new(dims, strides, offset).map_err(OperationError::Dense)?;
            region
                .validate_within(total)
                .map_err(OperationError::Dense)?;
            region
                .validate_as_destination("CUDA member contraction zero fill")
                .map_err(OperationError::Dense)?;
            max_zero_len = max_zero_len.max(block.shape.iter().product::<usize>());
            regions.push(region);
        }
        Ok(Self {
            regions,
            max_zero_len,
        })
    }

    /// Checks, without building them, that every block has a device region:
    /// the admission a CUDA replay runs before any device work.
    pub fn admit(layouts: &[FusionScaleBlockLayout]) -> Result<(), OperationError> {
        for layout in layouts {
            let _ = unsigned_zero_layout(&layout.block)?;
        }
        Ok(())
    }

    /// The single-tensor (B = 1) case of [`Self::prepare`], without the
    /// member axis, written into `regions` in place. Why not `prepare`: an
    /// eager replay re-derives its regions every call, so it reuses one
    /// vector's allocations instead of building a new one.
    pub fn fill_single<'a>(
        regions: &'a mut Vec<CudaRegion>,
        layouts: &[FusionScaleBlockLayout],
    ) -> Result<&'a [CudaRegion], OperationError> {
        regions.truncate(layouts.len());
        for (index, layout) in layouts.iter().enumerate() {
            let block = &layout.block;
            let (strides, offset) = unsigned_zero_layout(block)?;
            match regions.get_mut(index) {
                Some(region) => region
                    .assign(&block.shape, strides, offset)
                    .map_err(OperationError::Dense)?,
                None => regions.push(
                    CudaRegion::new(block.shape.clone(), strides.collect(), offset)
                        .map_err(OperationError::Dense)?,
                ),
            }
        }
        Ok(regions)
    }

    pub fn regions(&self) -> &[CudaRegion] {
        &self.regions
    }

    pub fn into_regions(self) -> Vec<CudaRegion> {
        self.regions
    }

    /// Elements of the largest block, before the member axis.
    pub fn max_zero_len(&self) -> usize {
        self.max_zero_len
    }
}

/// A block's strides and offset as a device region's unsigned ones.
fn unsigned_zero_layout(
    block: &FusionStridedBlockLayout,
) -> Result<(impl Iterator<Item = usize> + '_, usize), OperationError> {
    if block.offset < 0 || block.strides.iter().any(|&stride| stride < 0) {
        return Err(OperationError::Internal {
            message: "device contraction cannot zero a negatively strided destination block",
        });
    }
    // Checked non-negative just above, so the casts are exact.
    Ok((
        block.strides.iter().map(|&stride| stride as usize),
        block.offset as usize,
    ))
}

const MEMBER_REPLAY_UNSUPPORTED: &str =
    "CUDA member replay requires unconjugated nonzero Single moves";

/// The validated B-appended views of a nonzero-Single CopyC output transform,
/// lowered by the same region construction as [`CudaTreeTransformExecutor`]
/// and submitted per move through the region primitive. No tensor payload or
/// backend handle is retained here.
#[doc(hidden)]
pub struct CudaSingleMemberRegions {
    moves: Vec<DeviceMove>,
    zeros: Vec<CudaRegion>,
    /// The structural coefficient times θ of every scaled move, in the order
    /// of their [`MoveCoefficient::Buffer`] offsets.
    scaled: Vec<f64>,
    max_zero_len: usize,
    max_write_len: usize,
}

impl CudaSingleMemberRegions {
    /// Checks the entire completed task class before the temporary core runs.
    pub fn admit(structure: &TreeTransformStructure<f64>) -> Result<(), OperationError> {
        Self::admit_scaled(structure, &[])
    }

    /// [`Self::admit`] with each move writing destination block offset `b`
    /// scaled by θ_b from `destination_scales` (strictly increasing offsets),
    /// the fermionic source twist folded as in
    /// [`CudaTreeTransformExecutor::replay_with_destination_scales`].
    ///
    /// Returns [`OperationError::UnsupportedDeviceTreeTransform`] for a
    /// conjugated task, a recoupling (Multi) block or a zero-coefficient move;
    /// the host executor replays them.
    pub fn admit_scaled(
        structure: &TreeTransformStructure<f64>,
        destination_scales: &[(usize, f64)],
    ) -> Result<(), OperationError> {
        if destination_scales
            .windows(2)
            .any(|pair| pair[0].0 >= pair[1].0)
        {
            return Err(OperationError::InvalidArgument {
                message: "CUDA member transform scales must have strictly increasing offsets",
            });
        }
        let task = structure.task_view()?;
        if task.storage_conjugate()
            || task.blocks().iter().any(|block| match *block {
                TreeTransformBlock::Single { coefficient, .. } => task
                    .single_coefficients()
                    .get(coefficient)
                    .is_none_or(|&coefficient| coefficient == 0.0),
                TreeTransformBlock::Multi { .. } => true,
            })
        {
            return Err(OperationError::UnsupportedDeviceTreeTransform {
                message: MEMBER_REPLAY_UNSUPPORTED,
            });
        }
        // Multi blocks were refused above, so no recoupling route is priced.
        let device = compile_device_plan(task, |blocks| vec![true; blocks.len()])?;
        for entry in &device.moves {
            if scaled_coefficient(task, entry, destination_scales)? == 0.0 {
                return Err(OperationError::UnsupportedDeviceTreeTransform {
                    message: MEMBER_REPLAY_UNSUPPORTED,
                });
            }
        }
        Ok(())
    }

    /// Validates every source, destination and inactive output region for B members.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        structure: &TreeTransformStructure<f64>,
        dst_structure: &Arc<BlockStructure>,
        src_structure: &Arc<BlockStructure>,
        dst_member_len: usize,
        src_member_len: usize,
        dst_len: usize,
        src_len: usize,
        members: usize,
    ) -> Result<Self, OperationError> {
        Self::prepare_scaled(
            structure,
            dst_structure,
            src_structure,
            dst_member_len,
            src_member_len,
            dst_len,
            src_len,
            members,
            &[],
        )
    }

    /// [`Self::prepare`] with the destination-block scales of [`Self::admit_scaled`].
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_scaled(
        structure: &TreeTransformStructure<f64>,
        dst_structure: &Arc<BlockStructure>,
        src_structure: &Arc<BlockStructure>,
        dst_member_len: usize,
        src_member_len: usize,
        dst_len: usize,
        src_len: usize,
        members: usize,
        destination_scales: &[(usize, f64)],
    ) -> Result<Self, OperationError> {
        Self::admit_scaled(structure, destination_scales)?;
        let task = structure.task_view()?;
        task.validate_structures_and_lengths(
            dst_structure,
            src_structure,
            dst_member_len,
            src_member_len,
        )?;
        // `admit_scaled` refused every Multi block.
        let device = compile_device_plan(task, |blocks| vec![true; blocks.len()])?;
        let source = MemberAxis {
            members,
            member_len: src_member_len,
            stack_len: src_len,
        };
        let destination = MemberAxis {
            members,
            member_len: dst_member_len,
            stack_len: dst_len,
        };
        let mut moves = Vec::with_capacity(device.moves.len());
        let mut scaled = Vec::new();
        for entry in &device.moves {
            let value = scaled_coefficient(task, entry, destination_scales)?;
            let coefficient = if value == 1.0 {
                MoveCoefficient::One
            } else {
                scaled.push(value);
                MoveCoefficient::Buffer(scaled.len() - 1)
            };
            moves.push(lower_move(
                entry,
                coefficient,
                Some(source),
                Some(destination),
            )?);
        }
        let zeros = device
            .zeros
            .iter()
            .map(|entry| lower_zero(entry, Some(destination)))
            .collect::<Result<Vec<_>, _>>()?;
        let max_write_len = device
            .moves
            .iter()
            .map(|entry| entry.dims.iter().product::<usize>())
            .max()
            .unwrap_or(0);
        Ok(Self {
            moves,
            zeros,
            scaled,
            max_zero_len: device.max_zero_len,
            max_write_len,
        })
    }

    /// Moves, after the zero-extent blocks are dropped.
    pub fn move_count(&self) -> usize {
        self.moves.len()
    }
    pub fn zeros(&self) -> &[CudaRegion] {
        &self.zeros
    }
    pub fn max_zero_len(&self) -> usize {
        self.max_zero_len
    }
    /// The largest per-member move destination: the zero template a
    /// zero-`alpha` call scales every written region with.
    pub fn max_write_len(&self) -> usize {
        self.max_write_len
    }
    pub fn has_scaled_moves(&self) -> bool {
        !self.scaled.is_empty()
    }
    /// The device coefficient vector [`Self::execute`] reads the scaled moves
    /// from, in the payload dtype.
    pub fn scaled_coefficients<D: RecouplingCoefficientAction<f64>>(&self) -> Vec<D> {
        self.scaled
            .iter()
            .map(|&coefficient| D::coefficient_as_data(coefficient))
            .collect()
    }

    /// `destination = alpha · transform(source) + beta · destination` per
    /// member, one region submission per move; each inactive layout becomes
    /// `beta · destination` (a
    /// zero fill for `beta = 0`, nothing for `beta = 1`). `beta = 0` never
    /// reads the destination. `alpha = 0` does not read the source either, as
    /// VectorInterface's `scale(x, 0)`: every written layout becomes
    /// `beta · destination`, so a non-finite source does not survive. With a
    /// `beta` other than 0 and 1, reserve the context's zero template
    /// ([`Self::max_zero_len`], and [`Self::max_write_len`] for `alpha = 0`)
    /// first so the call uploads nothing.
    pub fn execute<D: CudaScalar + RecouplingCoefficientAction<f64>>(
        &self,
        ctx: &mut CudaDenseContext,
        source: &CudaStorage<D>,
        coefficients: Option<&CudaDenseStorage>,
        alpha: D,
        beta: D,
        destination: &mut CudaStorage<D>,
    ) -> Result<(), OperationError> {
        // Every operand belongs to this engine before the first write: the
        // inactive-layout fills below would otherwise land in the destination
        // ahead of the refusal of a foreign source or coefficient buffer.
        const OP: &str = "cuda_single_member_transform";
        ctx.ensure_owns(OP, &[&source.0, &destination.0])
            .and_then(|()| coefficients.map_or(Ok(()), |c| ctx.ensure_owns(OP, &[c])))
            .map_err(OperationError::Dense)?;
        for region in &self.zeros {
            cuda_region_scale::<D>(ctx, &mut destination.0, region, beta)
                .map_err(OperationError::Dense)?;
        }
        if alpha == D::ZERO {
            for entry in &self.moves {
                cuda_region_scale::<D>(ctx, &mut destination.0, &entry.destination, beta)
                    .map_err(OperationError::Dense)?;
            }
            return Ok(());
        }
        let beta = region_beta(beta);
        for entry in &self.moves {
            submit_move::<D>(
                ctx,
                &source.0,
                coefficients,
                entry,
                false,
                alpha,
                beta,
                &mut destination.0,
            )?;
        }
        Ok(())
    }

    pub fn retained_bytes(&self) -> usize {
        let inline = self
            .moves
            .capacity()
            .saturating_mul(std::mem::size_of::<DeviceMove>())
            .saturating_add(
                self.zeros
                    .capacity()
                    .saturating_mul(std::mem::size_of::<CudaRegion>()),
            )
            .saturating_add(
                self.scaled
                    .capacity()
                    .saturating_mul(std::mem::size_of::<f64>()),
            );
        let metadata = self
            .moves
            .iter()
            .flat_map(|entry| [&entry.source, &entry.destination])
            .chain(self.zeros.iter());
        inline.saturating_add(
            metadata
                .map(CudaRegion::retained_heap_bytes)
                .fold(0usize, usize::saturating_add),
        )
    }
}

/// A Single move's coefficient times θ of the destination block it writes
/// (a binary search of the sorted θ list).
fn scaled_coefficient(
    task: TreeTransformTaskView<'_, f64>,
    entry: &DeviceMoveSpec,
    destination_scales: &[(usize, f64)],
) -> Result<f64, OperationError> {
    let coefficient = entry
        .coefficient
        .and_then(|index| task.single_coefficients().get(index))
        .copied()
        .ok_or(OperationError::InvalidArgument {
            message: "CUDA CopyC Single move has no coefficient",
        })?;
    Ok(
        match destination_scales.binary_search_by_key(&entry.dst_offset, |&(offset, _)| offset) {
            Ok(index) => coefficient * destination_scales[index].1,
            Err(_) => coefficient,
        },
    )
}

/// The member axis a member replay appends to every region of one side, with
/// the lengths each region is checked inside.
#[derive(Clone, Copy)]
struct MemberAxis {
    members: usize,
    member_len: usize,
    stack_len: usize,
}

/// What a member move multiplies its source by, besides the caller scale.
#[derive(Clone, Copy, Debug, PartialEq)]
enum MoveCoefficient {
    /// Unscaled, a member move whose coefficient is 1: an overwriting replay
    /// copies it bit for bit, and any other replay contracts against the
    /// context's `1`.
    One,
    /// The one-element operand at this index of the device coefficient vector.
    Buffer(usize),
}

/// One member move as the region pair the device primitive takes, built when
/// the member replay is prepared so a replay allocates nothing on the host.
/// The eager executor validates its moves through the same lowering.
struct DeviceMove {
    source: CudaRegion,
    destination: CudaRegion,
    coefficient: MoveCoefficient,
}

/// One device region of this geometry, with a trailing member axis when `axis`
/// is given. Over members, the single-member view is checked inside its
/// member first: a full-stack bounds check alone could accept a block
/// spilling into the next member.
fn lower_region(
    dims: &[usize],
    strides: &[usize],
    offset: usize,
    axis: Option<MemberAxis>,
) -> Result<CudaRegion, OperationError> {
    let single =
        CudaRegion::new(dims.to_vec(), strides.to_vec(), offset).map_err(unsupported_layout)?;
    let Some(axis) = axis else {
        return Ok(single);
    };
    single
        .validate_within(axis.member_len)
        .map_err(OperationError::Dense)?;
    let mut dims = dims.to_vec();
    dims.push(axis.members);
    let mut strides = strides.to_vec();
    strides.push(axis.member_len);
    let stacked = CudaRegion::new(dims, strides, offset).map_err(unsupported_layout)?;
    stacked
        .validate_within(axis.stack_len)
        .map_err(OperationError::Dense)?;
    Ok(stacked)
}

/// Lowers one move, rejecting a destination the device cannot write before
/// anything has cost a device submission.
fn lower_move(
    entry: &DeviceMoveSpec,
    coefficient: MoveCoefficient,
    source: Option<MemberAxis>,
    destination: Option<MemberAxis>,
) -> Result<DeviceMove, OperationError> {
    let destination = lower_region(
        &entry.dims,
        &entry.dst_strides,
        entry.dst_offset,
        destination,
    )?;
    validate_destination(&destination)?;
    Ok(DeviceMove {
        source: lower_region(&entry.dims, &entry.src_strides, entry.src_offset, source)?,
        destination,
        coefficient,
    })
}

fn lower_zero(
    entry: &DeviceRegionSpec,
    axis: Option<MemberAxis>,
) -> Result<CudaRegion, OperationError> {
    let region = lower_region(&entry.dims, &entry.strides, entry.offset, axis)?;
    validate_destination(&region)?;
    Ok(region)
}

/// The recoupling route prices of payload `D` on the context's device: the
/// sm_80 constants, which other device classes use too until measured
/// ([`CudaRecoupleCosts::SM80`]). Prices are read when a structure is
/// prepared and fixed with it: they depend only on the dtype and the device,
/// both already in its key.
fn recouple_costs<D: CudaScalar>(ctx: &mut CudaDenseContext) -> CudaRecoupleCosts {
    #[cfg(any(test, feature = "testing"))]
    if let Some(costs) = recouple_costs_override(ctx.engine_mut()) {
        return costs;
    }
    #[cfg(not(any(test, feature = "testing")))]
    let _ = ctx;
    CudaRecoupleCosts::SM80[D::OPERAND_SLOT]
}

/// Prices an engine uses in place of [`CudaRecoupleCosts::SM80`].
#[cfg(any(test, feature = "testing"))]
struct RecoupleCostsOverride(CudaRecoupleCosts);

#[cfg(any(test, feature = "testing"))]
fn recouple_costs_override(engine: &mut dyn symtn_dense::Engine) -> Option<CudaRecoupleCosts> {
    let kept = symtn_dense::engine_slot::checkout::<RecoupleCostsOverride>(engine)?;
    let costs = kept.0;
    symtn_dense::engine_slot::checkin(engine, kept, |_| 0);
    Some(costs)
}

/// Makes structures that `engine` prepares from now on price their
/// recoupling routes with `costs` (`None`: the device's own constants), so a
/// test or a measurement can force every block direct, every block buffered,
/// or a chosen mix. A structure the engine already prepared keeps its
/// routes; use a fresh engine. The override lives in the engine's extension
/// store, so clearing that store (`scratch::trim`) removes it.
#[cfg(any(test, feature = "testing"))]
#[doc(hidden)]
pub fn set_cuda_recouple_costs(
    engine: &mut dyn symtn_dense::Engine,
    costs: Option<CudaRecoupleCosts>,
) {
    let _ = symtn_dense::engine_slot::checkout::<RecoupleCostsOverride>(engine);
    if let Some(costs) = costs {
        symtn_dense::engine_slot::checkin(engine, RecoupleCostsOverride(costs), |_| 0);
    }
}

/// A structure's device plan and the move items of its two waves, under
/// payload `D`'s recoupling prices and the θ list `scales` (offset, payload
/// bits). Everything here is host work and decides nothing per call.
fn host_waves<D, C>(
    ctx: &mut CudaDenseContext,
    task: TreeTransformTaskView<'_, C>,
    scales: &[(usize, [u64; 2])],
) -> Result<(DeviceTransformPlan, [Vec<CudaMoveItem>; 2]), OperationError>
where
    D: CudaScalar + RecouplingCoefficientAction<C> + PartialEq + 'static,
    C: Copy,
{
    let costs = recouple_costs::<D>(ctx);
    // The GEMMs are priced by the split that will run them
    // (`split_recouplings`), the engine's override included.
    let gemm = crate::cuda_core_gemm::grouped_gemm_costs::<D>(ctx);
    let plan = compile_device_plan(task, |blocks| {
        costs.buffered_blocks(&gemm, blocks, core::mem::size_of::<D>())
    })?;
    task.validate_workspace_requirements::<D>()?;
    validate_plan_layouts(&plan)?;
    // A Single block's coefficient index is a Single scalar's, and the
    // scalars lead the payload, so this reads the host scalars, not the
    // upload. The class is the payload dtype's: a coefficient that
    // converts to exactly 1 is the host's bit-exact unscaled copy.
    let singles = task.single_coefficients();
    let waves = move_waves(
        &plan,
        task.storage_conjugate(),
        |index| match singles
            .get(index)
            .map(|&value| D::coefficient_as_data(value))
        {
            Some(value) if value == D::ZERO => SingleCoefficient::Zero,
            Some(value) if value == D::ONE => SingleCoefficient::Unit,
            _ => SingleCoefficient::Scaled,
        },
        |offset| {
            scales
                .binary_search_by_key(&offset, |&(offset, _)| offset)
                .ok()
                .map(|index| scales[index].1[0])
        },
    );
    Ok((plan, waves))
}

/// Splits a stage's buffered GEMMs as a core step's are
/// (`CudaGroupedGemmCosts::individual_jobs`, the engine's grouped-GEMM
/// prices): the grouped ones go into one table, uploaded here, the rest stay
/// vendor GEMMs in plan order. Every job is non-empty. Each recoupling GEMM
/// is `workspace_destination = workspace_source · Uᵀ` unscaled (the caller
/// scale rides the scatters), so the table holds identity operands and unit
/// coefficients and launches with `α = 1`, `β = 0`.
///
/// The launch requires disjoint destination ranges. The plan lays the
/// buffered blocks' columns out cumulatively, so they are; the check here
/// proves it in `O(B log B)` once, before the upload, rather than trusting
/// the layout.
fn split_recouplings<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    jobs: Vec<RecouplingJob>,
) -> Result<(Vec<RecouplingJob>, Option<CudaGemmTable>), OperationError> {
    let shapes: Vec<[usize; 3]> = jobs
        .iter()
        .map(|job| [job.rows, job.contracted, job.cols])
        .collect();
    let alone = crate::cuda_core_gemm::grouped_gemm_costs::<D>(ctx).individual_jobs(&shapes);
    let mut individual = Vec::new();
    let mut grouped = Vec::new();
    for (job, alone) in jobs.into_iter().zip(alone) {
        if alone {
            individual.push(job);
        } else {
            grouped.push(CudaGemmJob {
                job: DenseGemmBatchJob {
                    dst_offset: job.dst_offset,
                    lhs_offset: job.lhs_offset,
                    rhs_offset: job.matrix_offset,
                    rows: job.rows,
                    contracted: job.contracted,
                    cols: job.cols,
                },
                coefficient_bits: None,
            });
        }
    }
    if grouped.is_empty() {
        return Ok((individual, None));
    }
    if !destinations_disjoint(grouped.iter().map(|job| &job.job))? {
        return Err(OperationError::Internal {
            message: "device tree transform buffered GEMMs overlap in the workspace",
        });
    }
    // Longest panel chain first, as the core step orders its table: the
    // order the split priced the launch.
    grouped.sort_by_key(|job| std::cmp::Reverse(job.job.contracted.div_ceil(16)));
    let host = CudaGemmTableHost::build([MatrixOp::Identity; 2], D::IS_COMPLEX, &grouped).map_err(
        |_| OperationError::Internal {
            message: "device tree transform buffered GEMM table was refused",
        },
    )?;
    let table = CudaGemmTable::upload(ctx, &host).map_err(OperationError::Dense)?;
    Ok((individual, table))
}

fn region_beta<D: CudaScalar>(beta: D) -> CudaRegionBeta<D> {
    if beta == D::ZERO {
        CudaRegionBeta::Overwrite
    } else if beta == D::ONE {
        CudaRegionBeta::Accumulate
    } else {
        CudaRegionBeta::Scale(beta)
    }
}

/// How a device replay treats the destination it writes.
///
/// [`Self::Overwrite`] is the destination-independent mode: every inactive
/// destination layout is zeroed and every active one is assigned, so a
/// destination holding NaN comes back clean. [`Self::Axpby`] is
/// `dst = alpha * T(src) + beta * dst` for any `beta`, the mode the typed
/// `*_into` APIs run in; `Axpby(0)` is `Overwrite` — see
/// [`CudaTreeTransformExecutor::replay`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CudaTreeTransformDestination<D> {
    Overwrite,
    Axpby(D),
}

/// One recoupling job's GEMM between the two move waves, with every offset
/// already resolved against the structure-wide device workspace.
struct RecouplingJob {
    /// Workspace destination offset, workspace source offset, and the offset of
    /// this block's recoupling matrix inside the uploaded coefficient vector —
    /// the block's own `coefficient_start`, because the device holds the whole
    /// converted payload and needs no re-pack.
    dst_offset: usize,
    lhs_offset: usize,
    matrix_offset: usize,
    rows: usize,
    contracted: usize,
    cols: usize,
}

/// Device state prepared once per completed structure, payload dtype, engine
/// and θ list.
struct PreparedStructure {
    /// Every Single move, zero fill and pack (wave 0) and every scatter
    /// (wave 1) of the structure, uploaded once. `None` for a structure that
    /// writes nothing.
    table: Option<CudaMoveTable>,
    /// The table's items and source lists, kept for a structure that can be
    /// paired (it writes something and recouples no block by GEMM, so all of
    /// it is wave 0): a pair table is built from exactly what this entry
    /// launches, never from a fresh compile.
    pair_items: Option<Arc<PairItems>>,
    /// The buffered GEMMs the stage's split groups, uploaded once: one
    /// launch over the workspace source, the coefficient vector and the
    /// workspace destination. `recouplings` holds the rest, each its own
    /// vendor GEMM.
    gemm_table: Option<CudaGemmTable>,
    recouplings: Vec<RecouplingJob>,
    /// Whether the recouplings address any workspace element at all. A Multi
    /// block of zero element count submits nothing, so no workspace is grown
    /// for it and none is looked up.
    needs_workspace: bool,
    /// The `(source, destination)` element counts the recouplings address in
    /// the transform workspace. Kept with the entry, not reserved once at
    /// preparation: the workspace is owned apart from the prepared
    /// structures and may have been dropped or replaced since, so every
    /// replay sizes it from these.
    workspace_len: (usize, usize),
    /// The structure's whole coefficient payload converted to the payload dtype
    /// and uploaded as one device vector. Block `b`'s scalar is the element
    /// at its own index and Multi block `b`'s recoupling matrix is the
    /// `S_b x D_b` run at its own `coefficient_start`, both addressed exactly as
    /// the structure indexes them. `None` only for a structure with no
    /// coefficients at all.
    ///
    /// Shared by every entry of this dtype and context whose structure is bound
    /// to the same host payload (`coefficient_identity`): the vector is a
    /// function of that payload and the dtype alone, never of a layout or θ,
    /// so structures differing only in degeneracies or θ upload it once.
    coefficients: Option<Arc<CudaDenseStorage>>,
    /// The host payload `coefficients` was converted from. The `Weak` pins the
    /// payload's identity marker, so a live payload at the same address is
    /// this one, never a successor.
    coefficient_identity: Weak<()>,
    /// How many elements of the payload the recoupling matrices occupy, which
    /// is what Stage C requires of the converted-coefficient slot.
    recoupling_len: usize,
    /// The coefficient-readiness fact, recorded when the upload happened rather
    /// than rebuilt from the lookup key at replay time: Stage C then checks
    /// something this executor observed, not something it restated.
    readiness: CoefficientReadiness,
}

/// The merged wave-0 table of two structures replayed together, under the
/// first's key; `second` is the other's.
struct PairedTable {
    second: StructureKey,
    table: CudaMoveTable,
}

impl SharedPayload for PairedTable {
    fn host_bytes(&self) -> usize {
        self.second
            .scales
            .capacity()
            .saturating_mul(size_of::<(usize, [u64; 2])>())
    }

    fn own_device_bytes(&self) -> usize {
        self.table.device_bytes()
    }
}

/// A pairable structure's wave-0 move items and the source lists they read.
struct PairItems {
    items: Vec<CudaMoveItem>,
    sources: Vec<CudaRecoupleSources>,
}

impl PairItems {
    fn host_bytes(&self) -> usize {
        let words = |values: &Vec<usize>| values.capacity();
        let items = self.items.iter().fold(
            self.items
                .capacity()
                .saturating_mul(size_of::<CudaMoveItem>()),
            |total, item| {
                total.saturating_add(
                    (words(&item.dims) + words(&item.dst_strides) + words(&item.src_strides))
                        .saturating_mul(size_of::<usize>()),
                )
            },
        );
        self.sources.iter().fold(
            items.saturating_add(
                self.sources
                    .capacity()
                    .saturating_mul(size_of::<CudaRecoupleSources>()),
            ),
            |total, list| {
                total.saturating_add(
                    (words(&list.offsets) + words(&list.strides))
                        .saturating_mul(size_of::<usize>()),
                )
            },
        )
    }
}

/// One side of [`CudaTreeTransformExecutor::replay_pair_with_destination_scales`]:
/// the arguments of [`CudaTreeTransformExecutor::replay_with_destination_scales`]
/// that differ per transform.
#[doc(hidden)]
pub struct CudaTransformSide<'a, D: CudaScalar, C> {
    pub structure: &'a TreeTransformStructure<C>,
    pub dst_structure: &'a Arc<BlockStructure>,
    pub src_structure: &'a Arc<BlockStructure>,
    pub dst: &'a mut CudaStorage<D>,
    pub src: &'a CudaStorage<D>,
    pub destination_scales: &'a [(usize, C)],
}

/// An admitted replay: its entry's index (most-recently-used), its workspace
/// slot, its beta and its key (whose θ list is empty unless it was prepared
/// by this call).
struct Admitted<D> {
    index: usize,
    scratch: Option<usize>,
    beta: CudaRegionBeta<D>,
    key: StructureKey,
}

/// Whether `stored` is `key` with the θ list `scales`, compared in place.
fn key_matches<D, C>(stored: &StructureKey, key: &StructureKey, scales: &[(usize, C)]) -> bool
where
    D: CudaScalar + RecouplingCoefficientAction<C>,
    C: Copy,
{
    stored.matches_unscaled(key)
        && stored.scales.len() == scales.len()
        && stored
            .scales
            .iter()
            .zip(scales)
            .all(|(stored, &(offset, theta))| {
                *stored == (offset, D::coefficient_as_data(theta).bit_pattern())
            })
}

fn scale_list<D, C>(scales: &[(usize, C)]) -> Vec<(usize, [u64; 2])>
where
    D: CudaScalar + RecouplingCoefficientAction<C>,
    C: Copy,
{
    scales
        .iter()
        .map(|&(offset, theta)| (offset, D::coefficient_as_data(theta).bit_pattern()))
        .collect()
}

impl SharedPayload for PreparedStructure {
    fn shared_payload(&self) -> Option<*const ()> {
        self.coefficients
            .as_ref()
            .map(|payload| Arc::as_ptr(payload).cast())
    }

    fn host_bytes(&self) -> usize {
        self.recouplings
            .capacity()
            .saturating_mul(size_of::<RecouplingJob>())
            .saturating_add(self.pair_items.as_deref().map_or(0, PairItems::host_bytes))
    }

    fn own_device_bytes(&self) -> usize {
        self.table
            .as_ref()
            .map_or(0, CudaMoveTable::device_bytes)
            .saturating_add(
                self.gemm_table
                    .as_ref()
                    .map_or(0, CudaGemmTable::device_bytes),
            )
    }
}

/// The device scratch a Multi replay packs into and scatters out of, held per
/// payload dtype and context and grown monotonically.
///
/// It is execution scratch, not a semantic cache: every column it holds is
/// fully written before it is read, so its contents never carry meaning across
/// replays and dropping it changes nothing but the cost of the next one. It is
/// two buffers rather than one because the GEMM borrows its source shared and
/// its destination exclusively.
struct DeviceWorkspace {
    scalar: TypeId,
    context: u64,
    source: CudaDenseStorage,
    destination: CudaDenseStorage,
    bytes: usize,
}

/// The pack/scatter device scratch of Multi replays: one source and one
/// destination buffer per (payload dtype, context) actually replayed, in
/// practice one or two pairs, grown monotonically.
///
/// It is keyed rather than shared because a device buffer carries its payload
/// dtype, and it is owned apart from any structure so that two structures of
/// the same dtype reuse one allocation. It is a type of its own, apart from the
/// prepared structures, because its owner retains scratch and structure-derived
/// state under separate bounds: an oversized workspace is dropped while the
/// small prepared structures stay warm.
#[derive(Default)]
pub struct CudaTransformWorkspace {
    workspaces: Vec<DeviceWorkspace>,
}

impl CudaTransformWorkspace {
    /// Device bytes the workspace buffers hold.
    pub fn device_bytes(&self) -> usize {
        self.workspaces.iter().fold(0usize, |total, workspace| {
            total.saturating_add(workspace.bytes)
        })
    }

    /// Host bytes of the workspace list itself.
    pub fn host_bytes(&self) -> usize {
        self.workspaces
            .capacity()
            .saturating_mul(size_of::<DeviceWorkspace>())
    }
}

/// Placement-aware executor replaying tree transforms on device buffers.
///
/// It owns the per-structure device state that makes a warm replay free of
/// host↔device traffic: one uploaded coefficient-and-recoupling-matrix vector
/// per (structure, payload dtype, engine) and one uploaded move table per
/// (structure, payload dtype, engine, θ list), bounded together by a byte
/// budget and an entry count and purged when the structure itself is
/// dropped. During a replay it also holds the pack/scatter workspace
/// ([`CudaTransformWorkspace`]), which its owner may lend in and take back
/// with [`Self::swap_workspace`]. None of it is a semantic cache — the vector
/// is a dtype conversion of data the structure already owns, the table an
/// encoding of its baked layouts, and the workspace is fully rewritten before
/// it is read — so dropping them changes nothing but the cost of the next
/// replay.
///
/// Entries of another engine can never be read back, because the engine
/// identity ([`CudaDenseContext::identity`], its allocation domain) is part of
/// every key. The owner is whoever holds the device state between operations:
/// for symtn's eager operations, the caller's CUDA engine, which keeps the
/// executor in its extension store between calls. A replay needs `&mut self`
/// and `&mut CudaDenseContext` at once. It is deliberately not global and not
/// owned by any structure.
pub struct CudaTreeTransformExecutor {
    prepared: PreparedDeviceCache<PreparedStructure>,
    /// One merged wave-0 table per ordered pair of prepared structures that
    /// [`Self::replay_pair_with_destination_scales`] launches together, keyed
    /// by the first. Unbounded on its own: `trim_pairs` holds it and
    /// `prepared` together to one byte budget and one entry bound.
    pairs: PreparedDeviceCache<PairedTable>,
    workspace: CudaTransformWorkspace,
    coefficient_budget_bytes: usize,
    structure_entries: usize,
}

/// Default device budget for uploaded coefficient vectors and move tables:
/// 16 MiB, i.e. two million f64 coefficients held for reuse. A structure larger than the whole
/// budget is still prepared; the budget bounds what is *retained* for other
/// structures, and evicting the structure under replay would only re-upload it.
pub const DEFAULT_COEFFICIENT_BUDGET_BYTES: usize = 16 * 1024 * 1024;

impl Default for CudaTreeTransformExecutor {
    fn default() -> Self {
        Self::new(DEFAULT_COEFFICIENT_BUDGET_BYTES)
    }
}

impl CudaTreeTransformExecutor {
    /// An executor whose prepared-structure cache keeps at most 256 structures
    /// (the host completed-transformer cache is byte-bounded only, so this is
    /// a device-side bound of its own). Use [`Self::with_structure_entries`]
    /// for another bound.
    pub fn new(coefficient_budget_bytes: usize) -> Self {
        Self::with_structure_entries(coefficient_budget_bytes, DEFAULT_STRUCTURE_CACHE_ENTRIES)
    }

    /// An executor whose prepared-structure cache keeps at most
    /// `structure_entries` structures.
    ///
    /// The bound belongs to the caller: a workload alternating more
    /// transformers than it re-uploads the excess per replay, so sizing it is
    /// a memory decision, never a correctness one.
    pub fn with_structure_entries(
        coefficient_budget_bytes: usize,
        structure_entries: usize,
    ) -> Self {
        Self {
            prepared: PreparedDeviceCache::new(coefficient_budget_bytes, structure_entries),
            pairs: PreparedDeviceCache::new(usize::MAX, usize::MAX),
            workspace: CudaTransformWorkspace::default(),
            coefficient_budget_bytes,
            structure_entries,
        }
    }

    /// Device bytes this executor retains for reuse: the uploaded coefficient
    /// and recoupling vectors, the move tables, the transform workspaces, and
    /// the bytes the
    /// context's shared scalar operands (the ones and zero templates) pin on
    /// its behalf. This is the number the device workspace budget charges.
    pub fn retained_device_bytes(&self, ctx: &CudaDenseContext) -> usize {
        self.executor_device_bytes()
            .saturating_add(ctx.scalar_operand_bytes())
    }

    /// Device bytes the executor itself retains: the uploaded coefficient and
    /// recoupling vectors and move tables plus the transform workspaces, and
    /// nothing the
    /// context owns. This is [`Self::retained_device_bytes`] without the shared
    /// context operands, so a caller reporting both can count each once.
    pub fn executor_device_bytes(&self) -> usize {
        self.prepared
            .retained_bytes()
            .saturating_add(self.pairs.retained_bytes())
            .saturating_add(self.workspace_device_bytes())
    }

    /// Device bytes the transform workspaces hold. Separate from
    /// [`Self::retained_device_bytes`] so a test can pin that the workspace
    /// does not grow on a warm replay.
    pub fn workspace_device_bytes(&self) -> usize {
        self.workspace.device_bytes()
    }

    /// Host bytes the prepared structures and pair tables retain beside
    /// their device state: their recoupling job lists, a pairable
    /// structure's wave-0 items, the pair keys and the entry lists.
    #[doc(hidden)]
    pub fn prepared_host_bytes(&self) -> usize {
        self.prepared
            .retained_host_bytes()
            .saturating_add(self.pairs.retained_host_bytes())
    }

    /// Exchanges the transform workspace with `held`: lent in before a replay
    /// and taken back after it, so the owner can keep the workspace under a
    /// bound of its own. Any workspace may be lent, an empty one included: a
    /// replay grows it to what its prepared structure needs.
    #[doc(hidden)]
    pub fn swap_workspace(&mut self, held: &mut CudaTransformWorkspace) {
        std::mem::swap(&mut self.workspace, held);
    }

    /// Entries with device state currently held: prepared structures plus
    /// the pair tables of structures replayed together.
    pub fn prepared_structures(&self) -> usize {
        self.prepared.entry_count() + self.pairs.entry_count()
    }

    /// Drops every prepared structure and workspace. The next replay
    /// re-prepares whatever it needs, so this is a memory decision, never a
    /// correctness one.
    pub fn clear(&mut self) {
        self.prepared =
            PreparedDeviceCache::new(self.coefficient_budget_bytes, self.structure_entries);
        self.pairs = PreparedDeviceCache::new(usize::MAX, usize::MAX);
        self.workspace = CudaTransformWorkspace::default();
    }

    /// Replays `structure` from `src` into `dst` on `ctx`'s device.
    ///
    /// Semantics are the host executor's, for the same structure: each Single
    /// block writes `coefficient * [conj] src_block` into its destination
    /// layout, each Multi block writes `Σ_j U[i, j] · [conj] src_j` into its
    /// destination layout `i` (recoupled in the kernel, or packed into compact
    /// columns, multiplied by the transposed recoupling matrix and scattered,
    /// as its route prices), and `Overwrite`
    /// additionally zeroes every inactive destination layout. The source
    /// conjugation baked into the structure (`storage_conjugate`) is honoured
    /// as a flag on the read, never as a materialized buffer.
    ///
    /// # Caller scale
    ///
    /// `alpha` is the caller's scale on the transformed source, the host's own
    /// `alpha` argument (`dst = alpha * T(src)` under [`Overwrite`], plus
    /// `beta * dst` under [`Axpby(beta)`]). It reaches exactly where the host applies
    /// it: every Single-block move and every Multi-block *scatter* (the
    /// recoupled sum, on the in-kernel route), never the pack columns, the
    /// recoupling GEMM or a recoupling product, which the host runs with `1`. The inactive destination layouts ignore it, as they do on the
    /// host: they become `beta * dst` (zeros for `beta = 0`, so [`Overwrite`]
    /// still cleans a poisoned destination, and nothing for `beta = 1`).
    ///
    /// `beta` rides the move or scatter that writes each active layout; every
    /// destination element is written by exactly one of them, so `beta` is
    /// applied once per element and never as a separate pass. `beta = 0`
    /// never reads the destination.
    ///
    /// `alpha == 0` (IEEE comparison, so `-0.0` is a zero scale) follows
    /// VectorInterface's `scale(x, 0) = zero(x) * 0`, as the host does:
    /// whatever the source holds, every written and inactive layout
    /// becomes `beta * dst` (zeros under `Overwrite`, nothing at all under
    /// `Axpby(1)`; no pack, GEMM or source read). A Single block whose
    /// structural coefficient is zero in the payload dtype is treated the
    /// same way.
    ///
    /// # Arithmetic
    ///
    /// The device follows the host's order of operations: the structural
    /// coefficient `c` stays in the real lane (a complex payload is scaled
    /// componentwise, as `num_complex`'s `Complex * T`), and a move writes
    /// `c · x` when `alpha · θ_b = 1` and `(alpha · θ_b · c) · x` otherwise,
    /// the host's `TransformScale`. The kernel is compiled without FMA
    /// contraction or fast math, so copies, packs, scatters with a unit scale
    /// and overwriting scaled Single blocks agree with the host bit for bit,
    /// non-finite payloads included. What may still differ, within dtype
    /// tolerance:
    ///
    /// - `Axpby` with `beta` other than 0 and 1 rounds as `beta * dst + y`,
    ///   which a vectorized host kernel may round differently;
    /// - a recoupled sum's order is the vendor GEMM's on the buffered route
    ///   and the source-tree order on the in-kernel route, either of which
    ///   may differ from the host's GEMM; the in-kernel sum multiplies by
    ///   `U` as the payload scalar `(u, 0)`, as both GEMMs do, so every route
    ///   treats non-finite data alike (zero entries of `U` are multiplied,
    ///   never skipped);
    /// - a zero scale writes `+0` under `Overwrite` and leaves a `-0` under
    ///   `Axpby(1)`, where the host writes `0 * α′` and `dst + 0 * α′`: only
    ///   the sign of a zero may differ.
    ///
    /// [`Overwrite`]: CudaTreeTransformDestination::Overwrite
    /// [`Axpby(beta)`]: CudaTreeTransformDestination::Axpby
    ///
    /// # Capability boundaries
    ///
    /// All of these are reported before any device work — no upload, no
    /// allocation, no plan-cache change:
    ///
    /// - a layout the device cannot express (a negative stride or offset, a
    ///   destination that is not proven injective, a geometry of rank above
    ///   255, more than `u32::MAX` items, or more than `i32::MAX` tiles in one wave):
    ///   [`OperationError::UnsupportedDeviceTreeTransform`].
    ///
    /// # Cost
    ///
    /// Symtn's move kernel ([`cuda_move_launch`]) has two entries: one
    /// launch of the recouple entry for every in-kernel recoupling and one
    /// launch of the move entry for every Single block, inactive destination
    /// layout and pack column, each skipped when it has nothing to do. The
    /// buffered recoupling GEMMs follow, split as a core step's are: at most
    /// one grouped launch for the jobs the split groups and one vendor GEMM
    /// (`cuda_matmul_region_into`) for each of the rest. Then one launch of
    /// the move entry for every scatter column. A structure without buffered
    /// blocks is therefore at most two launches, one per entry with work. A
    /// zero `alpha` skips the GEMMs, and under `Axpby(1)` submits nothing.
    ///
    /// Which Multi blocks are buffered is decided for the structure as a
    /// whole by [`symtn_dense::cost::CudaRecoupleCosts::buffered_blocks`],
    /// with the GEMMs priced by that same split; a block is buffered always when its
    /// trees share no column radix (their baked roles share no divisor chain
    /// of the workspace column) or need more than
    /// [`symtn_dense::RECOUPLE_MAX_RANK`] axes. The
    /// prices are sm_80 constants fitted on an A100, which other device
    /// classes use too until they are measured; they decide speed and summation order only,
    /// and are fixed with the prepared structure.
    ///
    /// Transfers and allocations below are those [`symtn_dense::cuda_transfer_stats`]
    /// sees. The first replay of a structure on a context, dtype and θ list
    /// uploads its move table (an `i64` descriptor per item, kept with the
    /// prepared structure and charged to the same byte budget), and the first
    /// on a context and dtype also uploads its coefficient vector, which
    /// every θ list of the structure shares. Every replay grows the transform
    /// workspace to at least `Σ_b element_count_b × (src_count_b +
    /// dst_count_b)` elements over the buffered blocks `b` (none when every
    /// block is recoupled in the kernel) if it is shorter: on the first replay, and
    /// again after the workspace was dropped or replaced while the structure
    /// stayed prepared. After that, replays of the same structure transfer
    /// nothing and allocate no device buffer, as long as the executor and
    /// its workspace are kept. symtn's eager operations keep both in the
    /// caller's CUDA engine (`symtn::scratch`), so the contract holds across
    /// calls on the same engine while that state fits the engine's
    /// extension-store limits; an engine that cannot keep it, or one that was
    /// trimmed, pays the first replay's transfers again. The kernel itself is
    /// compiled once per process and loaded once per engine
    /// ([`CudaDenseContext::warm_up`] does both).
    #[expect(
        clippy::too_many_arguments,
        reason = "the device replay boundary keeps context, structure, replay structures, buffers and destination mode explicit, exactly as the host raw entry points do"
    )]
    pub fn replay<D, C>(
        &mut self,
        ctx: &mut CudaDenseContext,
        structure: &TreeTransformStructure<C>,
        dst_structure: &Arc<BlockStructure>,
        src_structure: &Arc<BlockStructure>,
        dst: &mut CudaStorage<D>,
        src: &CudaStorage<D>,
        alpha: D,
        mode: CudaTreeTransformDestination<D>,
    ) -> Result<(), OperationError>
    where
        D: CudaScalar + RecouplingCoefficientAction<C> + PartialEq + 'static,
        C: Copy,
    {
        self.replay_with_destination_scales(
            ctx,
            structure,
            dst_structure,
            src_structure,
            dst,
            src,
            alpha,
            mode,
            &[],
        )
    }

    /// [`Self::replay`] with the caller scale of destination block `b`
    /// multiplied by `θ_b`: block `b` receives `alpha * θ_b * T(src)_b` —
    /// under [`Overwrite`], the plain replay followed by scaling block `b` by
    /// `θ_b` (up to the sign of the zeros it writes to inactive layouts); under
    /// [`Axpby(1)`], `dst_b + alpha * θ_b * T(src)_b`. `destination_scales`
    /// lists `(destination block offset, θ_b)` sorted by strictly increasing
    /// offset; a block it does not list has `θ_b = 1`. This is the fermionic
    /// contraction twist of a general contraction on whichever operand is
    /// materialized for it — TensorKit's `twist!` after `tensoradd!` in
    /// `blas_contract!` (tensoroperations.jl:419/429 @cfaa073), which QSpace
    /// folds into its per-block GEMM scalar (QSpace_aux.cc:105-115 @dd2cc7e)
    /// and the host folds into the same moves
    /// (`tree_transform_structure_overwrite_with_structural_recoupling_raw`).
    ///
    /// The θ reaches only the Single move, Multi scatter or in-kernel
    /// recoupling that writes block `b`, whose caller scale becomes
    /// `alpha.scale_by_coefficient(θ_b)` as on the host. Packs, the
    /// recoupling GEMM and the inactive-layout zero fills stay unscaled, so the write pass also applies the twist: one pass fewer
    /// than TensorKit. A Multi block's GEMM is shared by its destination
    /// layouts, and scaling each scatter by its own θ is exact either way; the
    /// contraction compiler additionally asserts θ is uniform per Multi
    /// block, which is what makes this TensorKit's "scale after the
    /// transform".
    ///
    /// θ is baked into the move table, so the θ list (in the payload's real
    /// lane) is part of the prepared structure's key: its first replay
    /// uploads a table of its own, while the coefficient vector stays shared
    /// with every other θ list of the structure. The list's only producer is
    /// a compiled contraction artifact, so it is fixed per artifact and a
    /// warm contraction transfers nothing.
    ///
    /// `alpha == 0` takes the zero route of [`Self::replay`] and ignores θ:
    /// `beta * dst` everywhere — zeros under `Overwrite`, the destination
    /// unchanged under `Axpby(1)` — as on the host. A fermionic twist is `±1`, so `alpha * θ_b` is
    /// non-zero for every non-zero `alpha`; a θ that would make it zero is
    /// rejected.
    ///
    /// [`Overwrite`]: CudaTreeTransformDestination::Overwrite
    /// [`Axpby(1)`]: CudaTreeTransformDestination::Axpby
    ///
    /// # Errors
    ///
    /// Those of [`Self::replay`], and `InvalidArgument` — before any device
    /// work — for offsets that are not strictly increasing or, with a
    /// non-zero `alpha`, a θ for which `alpha * θ` is zero.
    #[doc(hidden)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the replay boundary plus the per-destination-block scale list"
    )]
    pub fn replay_with_destination_scales<D, C>(
        &mut self,
        ctx: &mut CudaDenseContext,
        structure: &TreeTransformStructure<C>,
        dst_structure: &Arc<BlockStructure>,
        src_structure: &Arc<BlockStructure>,
        dst: &mut CudaStorage<D>,
        src: &CudaStorage<D>,
        alpha: D,
        mode: CudaTreeTransformDestination<D>,
        destination_scales: &[(usize, C)],
    ) -> Result<(), OperationError>
    where
        D: CudaScalar + RecouplingCoefficientAction<C> + PartialEq + 'static,
        C: Copy,
    {
        let admitted = self.admit(
            ctx,
            structure,
            dst_structure,
            src_structure,
            dst,
            src,
            alpha,
            mode,
            destination_scales,
        )?;
        self.launch_admitted(ctx, &admitted, dst, src, alpha)
    }

    /// [`Self::replay_with_destination_scales`] of two independent transforms
    /// under one `alpha` and `mode`, with the result of the two replays in
    /// sequence (bit for bit: every element is computed by the same item).
    ///
    /// Two source stages of a contraction are such a pair. Replayed apart they
    /// launch the move kernel's two entries once each per transform; when
    /// neither transform has a buffered recoupling (no workspace, no GEMM, no
    /// wave 1), this launches each entry once for both, from one table that
    /// merges the two prepared entries' wave-0 items with an operand-set flag
    /// per item ([`CudaMoveTableHost::build_pair`]). That table is uploaded
    /// once per ordered pair of prepared entries and kept beside them, both
    /// under the executor's one byte budget and entry bound. A pair with a
    /// buffered recoupling, or `alpha == 0`, takes the two replays.
    ///
    /// The two transforms' destinations must not be a buffer the other reads
    /// or writes; Rust's borrows give that for distinct handles, and the
    /// launch refuses one device buffer passed twice.
    ///
    /// # Errors
    ///
    /// Those of [`Self::replay_with_destination_scales`] for either side,
    /// before any device work.
    #[doc(hidden)]
    pub fn replay_pair_with_destination_scales<D, C>(
        &mut self,
        ctx: &mut CudaDenseContext,
        sides: [CudaTransformSide<'_, D, C>; 2],
        alpha: D,
        mode: CudaTreeTransformDestination<D>,
    ) -> Result<(), OperationError>
    where
        D: CudaScalar + RecouplingCoefficientAction<C> + PartialEq + 'static,
        C: Copy,
    {
        let [first, second] = sides;
        let mut admitted = Vec::with_capacity(2);
        let mut ready = Vec::with_capacity(2);
        for side in [&first, &second] {
            let side_admitted = self.admit(
                ctx,
                side.structure,
                side.dst_structure,
                side.src_structure,
                side.dst,
                side.src,
                alpha,
                mode,
                side.destination_scales,
            )?;
            // Read now: admitting the other side may move this entry.
            ready.push(self.prepared.at(side_admitted.index).and_then(|prepared| {
                let items = prepared.pair_items.clone()?;
                Some((prepared.coefficients.clone(), items))
            }));
            admitted.push(side_admitted);
        }
        let (Some((first_coefficients, first_items)), Some((second_coefficients, second_items))) =
            (ready[0].clone(), ready[1].clone())
        else {
            return self.replay_sides_apart(ctx, first, second, &admitted[1], alpha, mode);
        };
        if alpha == D::ZERO {
            return self.replay_sides_apart(ctx, first, second, &admitted[1], alpha, mode);
        }
        let found = self.pairs.position_by_entry(|key, paired| {
            key_matches::<D, C>(key, &admitted[0].key, first.destination_scales)
                && key_matches::<D, C>(&paired.second, &admitted[1].key, second.destination_scales)
        });
        let index = match found {
            Some(index) => index,
            None => {
                // Built from what the two entries launch, so a table the
                // builder refuses only means the pair takes its two replays.
                let table = match CudaMoveTableHost::build_pair(
                    (&first_items.items, &first_items.sources),
                    (&second_items.items, &second_items.sources),
                ) {
                    Ok(host) => CudaMoveTable::upload(ctx, &host).map_err(OperationError::Dense)?,
                    Err(_) => None,
                };
                let Some(table) = table else {
                    return self.replay_sides_apart(ctx, first, second, &admitted[1], alpha, mode);
                };
                let mut keys = [admitted[0].key.clone(), admitted[1].key.clone()];
                for (key, side) in keys.iter_mut().zip([&first, &second]) {
                    key.scales = scale_list::<D, C>(side.destination_scales);
                }
                let [first_key, second_key] = keys;
                self.pairs.insert(
                    first_key,
                    PairedTable {
                        second: second_key,
                        table,
                    },
                    0,
                );
                self.trim_pairs();
                self.pairs
                    .entry_count()
                    .checked_sub(1)
                    .ok_or(OperationError::InvalidArgument {
                        message: "a paired device tree transform table was not kept",
                    })?
            }
        };
        let table = &self
            .pairs
            .touch(index)
            .ok_or(OperationError::InvalidArgument {
                message: "a paired device tree transform table disappeared",
            })?
            .table;
        cuda_move_launch::<D>(
            ctx,
            table,
            0,
            CudaMoveOperands {
                source: &first.src.0,
                destination: &mut first.dst.0,
                workspace: None,
                coefficients: first_coefficients.as_deref(),
                second: Some(CudaMoveSecond {
                    source: &second.src.0,
                    destination: &mut second.dst.0,
                    coefficients: second_coefficients.as_deref(),
                }),
            },
            alpha,
            admitted[0].beta,
        )
        .map_err(OperationError::Dense)
    }

    /// The two replays of a pair that does not merge: `second` was admitted
    /// last, so its entry still sits at `second_admitted.index`; `first` is
    /// admitted again, its entry having possibly moved.
    fn replay_sides_apart<D, C>(
        &mut self,
        ctx: &mut CudaDenseContext,
        first: CudaTransformSide<'_, D, C>,
        second: CudaTransformSide<'_, D, C>,
        second_admitted: &Admitted<D>,
        alpha: D,
        mode: CudaTreeTransformDestination<D>,
    ) -> Result<(), OperationError>
    where
        D: CudaScalar + RecouplingCoefficientAction<C> + PartialEq + 'static,
        C: Copy,
    {
        self.launch_admitted(ctx, second_admitted, second.dst, second.src, alpha)?;
        self.replay_with_destination_scales(
            ctx,
            first.structure,
            first.dst_structure,
            first.src_structure,
            first.dst,
            first.src,
            alpha,
            mode,
            first.destination_scales,
        )
    }

    /// Every check of a replay and the preparation of its entry, leaving the
    /// entry most-recently-used at [`Admitted::index`] and the workspace grown.
    #[expect(
        clippy::too_many_arguments,
        reason = "the replay boundary plus the per-destination-block scale list"
    )]
    fn admit<D, C>(
        &mut self,
        ctx: &mut CudaDenseContext,
        structure: &TreeTransformStructure<C>,
        dst_structure: &Arc<BlockStructure>,
        src_structure: &Arc<BlockStructure>,
        dst: &CudaStorage<D>,
        src: &CudaStorage<D>,
        alpha: D,
        mode: CudaTreeTransformDestination<D>,
        destination_scales: &[(usize, C)],
    ) -> Result<Admitted<D>, OperationError>
    where
        D: CudaScalar + RecouplingCoefficientAction<C> + PartialEq + 'static,
        C: Copy,
    {
        if destination_scales
            .windows(2)
            .any(|pair| pair[0].0 >= pair[1].0)
        {
            return Err(OperationError::InvalidArgument {
                message: "device tree transform destination scales must have strictly \
                          increasing offsets",
            });
        }
        if alpha != D::ZERO
            && destination_scales
                .iter()
                .any(|&(_, theta)| alpha.scale_by_coefficient(theta) == D::ZERO)
        {
            return Err(OperationError::InvalidArgument {
                message: "device tree transform destination scale must not vanish",
            });
        }
        let beta = match mode {
            CudaTreeTransformDestination::Overwrite => CudaRegionBeta::Overwrite,
            CudaTreeTransformDestination::Axpby(beta) if beta == D::ZERO => {
                CudaRegionBeta::Overwrite
            }
            CudaTreeTransformDestination::Axpby(beta) if beta == D::ONE => {
                CudaRegionBeta::Accumulate
            }
            CudaTreeTransformDestination::Axpby(beta) => CudaRegionBeta::Scale(beta),
        };
        let task = structure.task_view()?;
        let context = ContextIdentity(ctx.identity());
        let executor = ExecutorSnapshot {
            placement: Placement::Cuda(ctx.device()),
            context,
            supports_strided: true,
            // Recoupling GEMMs are submitted through the region GEMM adapter.
            supports_matrix: true,
            scalar: TypeId::of::<D>(),
            // No host fused-index scratch: the device reads the structure's
            // baked fused layout directly, so it declares zero workers.
            fused_index_workers: 0,
        };
        let dst_snapshot = storage_snapshot::<D>(ctx, dst, executor);
        let src_snapshot = storage_snapshot::<D>(ctx, src, executor);
        let admission = validate_stage_a::<D, C>(
            task,
            dst_structure,
            src_structure,
            dst_snapshot,
            src_snapshot,
            executor,
        )?;

        // The θ list is compared in place, so a warm replay builds no key list;
        // only a miss materializes it.
        let mut key = StructureKey {
            structure: task.admission_identity(),
            scalar: TypeId::of::<D>(),
            context: ctx.identity(),
            scales: Vec::new(),
        };
        // One key scan per replay: the entry is resolved to an index here and
        // everything below reads it through that index.
        let found = self
            .prepared
            .position_by(|stored| key_matches::<D, C>(stored, &key, destination_scales));
        let index = match found {
            Some(index) => index,
            None => {
                key.scales = scale_list::<D, C>(destination_scales);
                self.prepare::<D, C>(ctx, task, &key)?;
                self.prepared
                    .position(&key)
                    .ok_or(OperationError::InvalidArgument {
                        message: "device tree transform state was not prepared",
                    })?
            }
        };
        let (source_len, destination_len) = self
            .prepared
            .at(index)
            .map(|prepared| prepared.workspace_len)
            .ok_or(OperationError::InvalidArgument {
                message: "device tree transform state disappeared after preparation",
            })?;
        self.grow_workspace::<D>(ctx, key.context, source_len, destination_len)?;
        let Self {
            prepared,
            workspace: CudaTransformWorkspace { workspaces },
            ..
        } = self;
        let prepared_index = prepared.entry_count().saturating_sub(1);
        let prepared = prepared
            .touch(index)
            .ok_or(OperationError::InvalidArgument {
                message: "device tree transform state disappeared between preparation and replay",
            })?;
        let scratch = workspaces.iter().position(|workspace| {
            workspace.scalar == TypeId::of::<D>() && workspace.context == key.context
        });
        let workspace =
            workspace_snapshot::<D>(prepared, scratch.map(|index| &workspaces[index]), executor);
        validate_stage_c::<D, C>(
            task,
            dst_snapshot,
            src_snapshot,
            &workspace,
            executor,
            &admission,
            (source_len, destination_len),
        )?;
        Ok(Admitted {
            index: prepared_index,
            scratch,
            beta,
            key,
        })
    }

    /// Launches the replay `admitted` describes; nothing may touch the
    /// prepared entries between its admission and this call.
    fn launch_admitted<D: CudaScalar + PartialEq + 'static>(
        &mut self,
        ctx: &mut CudaDenseContext,
        admitted: &Admitted<D>,
        dst: &mut CudaStorage<D>,
        src: &CudaStorage<D>,
        alpha: D,
    ) -> Result<(), OperationError> {
        let Self {
            prepared,
            workspace: CudaTransformWorkspace { workspaces },
            ..
        } = self;
        let prepared = prepared
            .at(admitted.index)
            .ok_or(OperationError::InvalidArgument {
                message: "device tree transform state disappeared between admission and replay",
            })?;
        let (scratch, beta) = (admitted.scratch, admitted.beta);
        // VectorInterface's `scale(x, 0) = zero(x) * 0`, as on the host: a
        // zero caller scale leaves `beta * dst` over every written layout —
        // zeros under Overwrite, the destination as it is under Axpby(1) —
        // without reading the source. `-0.0 == 0.0` under IEEE comparison, so
        // `-0.0` is zero too. The kernel's zero mode does exactly that, so a
        // zero scale under Axpby(1), which writes nothing, launches nothing.
        let zero_scale = alpha == D::ZERO;
        let Some(table) = prepared.table.as_ref() else {
            return Ok(());
        };
        if zero_scale && matches!(beta, CudaRegionBeta::Accumulate) {
            return Ok(());
        }
        let mut scratch = match (prepared.needs_workspace, scratch) {
            (false, _) => None,
            (true, Some(index)) => Some(&mut workspaces[index]),
            (true, None) => {
                return Err(OperationError::InvalidArgument {
                    message: "device tree transform workspace disappeared between preparation \
                              and replay",
                })
            }
        };
        let coefficients = prepared.coefficients.as_deref();
        for wave in 0..2 {
            if wave == 1 && !zero_scale {
                // `dst[rows x cols] = lhs[rows x contracted] * rhs[contracted
                // x cols]` with the row-major `U[dst, src]` buffer read as the
                // column-major `(src_count x dst_count)` matrix `Uᵀ`: leading
                // dimension `contracted` makes element `(s, d)` of the operand
                // the host's `U[d][s]`. This is the host's
                // `recoupling_gemm_batch` contract and TensorKit's
                // `mul!(dst, src, transpose(U))`.
                if let Some(gemm_table) = &prepared.gemm_table {
                    let (Some(scratch), Some(coefficients)) = (scratch.as_mut(), coefficients)
                    else {
                        return Err(OperationError::InvalidArgument {
                            message: "device tree transform recoupling block has no workspace \
                                      or uploaded matrix",
                        });
                    };
                    cuda_grouped_gemm_launch::<D>(
                        ctx,
                        gemm_table,
                        CudaGemmOperands {
                            lhs: &scratch.source,
                            rhs: coefficients,
                            dst: &mut scratch.destination,
                            members: None,
                        },
                        D::ONE,
                        CudaRegionBeta::Overwrite,
                    )
                    .map_err(OperationError::Dense)?;
                }
                for job in &prepared.recouplings {
                    let (Some(scratch), Some(coefficients)) = (scratch.as_mut(), coefficients)
                    else {
                        return Err(OperationError::InvalidArgument {
                            message: "device tree transform recoupling block has no workspace \
                                      or uploaded matrix",
                        });
                    };
                    cuda_matmul_region_into::<D>(
                        ctx,
                        &mut scratch.destination,
                        job.dst_offset,
                        &scratch.source,
                        job.lhs_offset,
                        coefficients,
                        job.matrix_offset,
                        job.rows,
                        job.contracted,
                        job.cols,
                    )
                    .map_err(OperationError::Dense)?;
                }
            }
            cuda_move_launch::<D>(
                ctx,
                table,
                wave,
                CudaMoveOperands {
                    source: &src.0,
                    destination: &mut dst.0,
                    workspace: scratch
                        .as_mut()
                        .map(|scratch| (&mut scratch.source, &scratch.destination)),
                    coefficients,
                    second: None,
                },
                alpha,
                beta,
            )
            .map_err(OperationError::Dense)?;
        }
        Ok(())
    }

    fn prepare<D, C>(
        &mut self,
        ctx: &mut CudaDenseContext,
        task: TreeTransformTaskView<'_, C>,
        key: &StructureKey,
    ) -> Result<(), OperationError>
    where
        D: CudaScalar + RecouplingCoefficientAction<C> + PartialEq + 'static,
        C: Copy,
    {
        // Everything that can reject the structure runs here, before the first
        // byte crosses to the device: every region's expressibility and
        // destination-writability, the recoupling plan's agreement with its
        // blocks, the table's encoding limits and pack-column disjointness,
        // and the workspace size arithmetic.
        let (plan, waves) = host_waves::<D, C>(ctx, task, &key.scales)?;
        let host = CudaMoveTableHost::build([&waves[0], &waves[1]], &plan.direct_sources)
            .map_err(table_error)?;
        let recouplings: Vec<RecouplingJob> = plan
            .recouplings
            .iter()
            .map(|entry| RecouplingJob {
                dst_offset: entry.job.dst_offset,
                lhs_offset: entry.job.lhs_offset,
                matrix_offset: entry.matrix_offset,
                rows: entry.job.rows,
                contracted: entry.job.contracted,
                cols: entry.job.cols,
            })
            .filter(|job| job.rows > 0 && job.contracted > 0 && job.cols > 0)
            .collect();
        let (recouplings, gemm_table) = split_recouplings::<D>(ctx, recouplings)?;
        let coefficient_identity = task.coefficient_identity();
        let device_bytes = task
            .coefficient_len()
            .saturating_mul(core::mem::size_of::<D>());
        let resident = self
            .prepared
            .values_on(key.context)
            .find(|entry| {
                entry.readiness.scalar == key.scalar
                    && Weak::ptr_eq(&entry.coefficient_identity, &coefficient_identity)
            })
            .and_then(|entry| entry.coefficients.clone());
        let coefficients = match resident {
            Some(payload) => Some(payload),
            None => {
                // The whole payload, converted once, indexed exactly as the
                // structure indexes it: a Single block's scalar at its own
                // coefficient index and a Multi block's matrix as the run at its
                // own `coefficient_start`. This gathers the shared per-group
                // matrices into the one upload; the gather is the conversion
                // copy the upload already needed.
                let mut values: Vec<D> = Vec::new();
                task.gather_converted_coefficients_into(&mut values, D::coefficient_as_data);
                if values.is_empty() {
                    None
                } else {
                    Some(Arc::new(
                        CudaDenseStorage::upload_owned::<D>(ctx, values)
                            .map_err(OperationError::Dense)?,
                    ))
                }
            }
        };
        let table = CudaMoveTable::upload(ctx, &host).map_err(OperationError::Dense)?;
        let [wave0, _] = waves;
        let pair_items = (table.is_some() && plan.recouplings.is_empty()).then(|| {
            Arc::new(PairItems {
                items: wave0,
                sources: plan.direct_sources,
            })
        });
        let prepared = PreparedStructure {
            gemm_table,
            table,
            pair_items,
            recouplings,
            needs_workspace: plan.workspace_source_len + plan.workspace_destination_len > 0,
            workspace_len: (plan.workspace_source_len, plan.workspace_destination_len),
            coefficients,
            coefficient_identity,
            recoupling_len: task.workspace_requirements().converted_coefficient_len,
            readiness: CoefficientReadiness {
                structure_and_layout: key.structure.clone(),
                scalar: TypeId::of::<D>(),
                context: ContextIdentity(key.context),
            },
        };
        self.prepared.insert(key.clone(), prepared, device_bytes);
        self.trim_pairs();
        Ok(())
    }

    /// Evicts least-recently-used pair tables while the prepared structures
    /// and pair tables together exceed the byte budget or the entry bound.
    /// Pair tables go first, as the derived state; the newest is kept, as
    /// `PreparedDeviceCache::insert` keeps its newest entry.
    fn trim_pairs(&mut self) {
        while self.pairs.entry_count() > 1
            && (self
                .prepared
                .retained_bytes()
                .saturating_add(self.pairs.retained_bytes())
                > self.coefficient_budget_bytes
                || self.prepared.entry_count() + self.pairs.entry_count() > self.structure_entries)
        {
            self.pairs.evict_oldest();
        }
    }

    /// Makes this (dtype, context)'s transform workspace hold at least
    /// `source_len` and `destination_len` elements.
    ///
    /// Growth is monotonic: a shorter requirement reuses the resident buffers,
    /// so a replay sequence pays at most one allocation per high-water mark and
    /// a warm replay pays none. A workspace is not shrunk, because the next
    /// structure of the same dtype would only have to allocate again.
    fn grow_workspace<D: CudaScalar + 'static>(
        &mut self,
        ctx: &mut CudaDenseContext,
        context: u64,
        source_len: usize,
        destination_len: usize,
    ) -> Result<(), OperationError> {
        if source_len == 0 && destination_len == 0 {
            return Ok(());
        }
        let scalar = TypeId::of::<D>();
        let workspaces = &mut self.workspace.workspaces;
        let resident = workspaces
            .iter()
            .position(|workspace| workspace.scalar == scalar && workspace.context == context);
        let (have_source, have_destination) = resident.map_or((0, 0), |index| {
            let workspace = &workspaces[index];
            (workspace.source.len(), workspace.destination.len())
        });
        if have_source >= source_len && have_destination >= destination_len {
            return Ok(());
        }
        let source_len = source_len.max(have_source);
        let destination_len = destination_len.max(have_destination);
        let bytes = source_len
            .checked_add(destination_len)
            .and_then(|len| len.checked_mul(core::mem::size_of::<D>()))
            .ok_or(OperationError::ElementCountOverflow)?;
        // Why zeroed although every column is fully written before it is
        // read: Tenferro exposes no uninitialized device allocation, so
        // growth pays one device memset per buffer; a warm replay pays none.
        let source =
            CudaDenseStorage::zeros::<D>(ctx, source_len).map_err(OperationError::Dense)?;
        let destination =
            CudaDenseStorage::zeros::<D>(ctx, destination_len).map_err(OperationError::Dense)?;
        let grown = DeviceWorkspace {
            scalar,
            context,
            source,
            destination,
            bytes,
        };
        match resident {
            Some(index) => workspaces[index] = grown,
            None => workspaces.push(grown),
        }
        Ok(())
    }
}

/// Rejects every layout the device cannot address before the caller's
/// structure has cost anything on device: each Single move, pack and scatter
/// as a region pair and each inactive layout as a destination region, through
/// the same construction the member replay submits.
///
/// The layout verdict depends on the region alone, so checking it here is an
/// all-or-nothing capability boundary instead of a partial overwrite. Pack
/// columns are checked too: they write the workspace, and a source layout the
/// device cannot read is caught by the same region construction.
fn validate_plan_layouts(plan: &DeviceTransformPlan) -> Result<(), OperationError> {
    let columns = plan
        .recouplings
        .iter()
        .flat_map(|recoupling| recoupling.packs.iter().chain(&recoupling.scatters));
    for entry in plan.moves.iter().chain(columns) {
        lower_move(entry, MoveCoefficient::One, None, None)?;
    }
    // In-kernel recoupling: each destination tree is written and each source
    // tree read over the block's radix.
    for block in &plan.direct {
        for (offset, strides) in &block.destinations {
            validate_destination(&lower_region(&block.dims, strides, *offset, None)?)?;
        }
        let sources = &plan.direct_sources[block.sources];
        let rank = block.dims.len();
        for (j, &offset) in sources.offsets.iter().enumerate() {
            lower_region(
                &block.dims,
                &sources.strides[j * rank..(j + 1) * rank],
                offset,
                None,
            )?;
        }
    }
    for zero in &plan.zeros {
        lower_zero(zero, None)?;
    }
    Ok(())
}

/// A table the encoding cannot hold is this executor's capability boundary;
/// overlapping pack columns and a non-injective destination are rejected
/// earlier (the recoupling plan, [`validate_plan_layouts`]), so they are
/// internal.
fn table_error(error: CudaMoveTableError) -> OperationError {
    match error {
        CudaMoveTableError::OverlappingDestinations => OperationError::Internal {
            message: "device tree transform pack columns overlap",
        },
        CudaMoveTableError::NotInjective => OperationError::Internal {
            message: "device tree transform item writes a destination element twice",
        },
        CudaMoveTableError::TooLarge => OperationError::UnsupportedDeviceTreeTransform {
            message: "device tree transform exceeds the move table's rank or count limits",
        },
        CudaMoveTableError::Overflow => OperationError::ElementCountOverflow,
        CudaMoveTableError::Malformed => OperationError::Internal {
            message: "device tree transform item has mismatched geometry ranks",
        },
    }
}

fn validate_destination(region: &CudaRegion) -> Result<(), OperationError> {
    region
        .validate_as_destination(OP)
        .map_err(unsupported_layout)
}

const OP: &str = "cuda_tree_transform";

/// A layout the device region primitive cannot express is a capability
/// boundary of *this* executor, not a dense-backend failure: the host replays
/// it, so the caller needs the typed device-transform error to decide to stay
/// on the host rather than a `Dense` error it cannot classify.
fn unsupported_layout(error: DenseError) -> OperationError {
    match error {
        DenseError::Unsupported { .. } => OperationError::UnsupportedDeviceTreeTransform {
            message: "device tree transform cannot write this destination layout",
        },
        DenseError::RankMismatch { .. } => OperationError::UnsupportedDeviceTreeTransform {
            message: "device tree transform requires equal layout and stride ranks",
        },
        error => OperationError::Dense(error),
    }
}

/// Submits one member move with a non-zero caller scale `alpha`:
/// `dst = alpha * c * src + beta * dst`, `c` the move's coefficient.
///
/// The primitive is [`cuda_region_axpby`]'s choice: an unscaled overwriting
/// move is an exact copy, a scaled one with `alpha = 1` multiplies by its
/// resident coefficient in place, and every other move is one contraction
/// against it.
#[allow(clippy::too_many_arguments)]
fn submit_move<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    src: &CudaDenseStorage,
    coefficients: Option<&CudaDenseStorage>,
    entry: &DeviceMove,
    conjugate: bool,
    alpha: D,
    beta: CudaRegionBeta<D>,
    dst: &mut CudaDenseStorage,
) -> Result<(), OperationError> {
    let coefficient = match entry.coefficient {
        MoveCoefficient::One => CudaRegionCoefficient::One,
        MoveCoefficient::Buffer(index) => {
            let Some(coefficients) = coefficients else {
                return Err(OperationError::InvalidArgument {
                    message: "device tree transform block has no uploaded coefficient",
                });
            };
            CudaRegionCoefficient::Buffer(coefficients, index)
        }
    };
    cuda_region_axpby::<D>(
        ctx,
        src,
        &entry.source,
        conjugate,
        alpha,
        coefficient,
        beta,
        dst,
        &entry.destination,
    )
    .map_err(OperationError::Dense)
}

/// Admission facts of one device buffer.
///
/// Placement is read from the buffer itself, so a buffer resident on another
/// device is rejected by Stage A rather than by the first primitive call —
/// after the coefficient upload.
///
/// The allocation identity is the address of the storage handle. That is a
/// sound identity for the duration of the call: `CudaDenseStorage` is neither
/// `Clone` nor refcounted and owns its device allocation exclusively, so two
/// live handles at the same address cannot exist, and the snapshot never
/// outlives the borrows it is taken from.
///
/// Context is the executor's: a device buffer carries no context tag, and the
/// device ordinal is what distinguishes the resources a wrong context would
/// reach. Tenferro re-checks the operand's device at submission either way.
/// The storage's context is the executor's only when the context's engine
/// owns the buffer ([`CudaDenseContext::ensure_owns`], allocation domain, not
/// ordinal); a buffer of another engine reports a context no engine has, so
/// Stage A refuses it in its documented order, before any preparation,
/// template upload or write.
fn storage_snapshot<D: CudaScalar>(
    ctx: &CudaDenseContext,
    storage: &CudaStorage<D>,
    executor: ExecutorSnapshot,
) -> StorageSnapshot {
    let len = TensorStorage::<D>::len(storage);
    let region = if len == 0 {
        StorageRegion::Empty
    } else {
        StorageRegion::Bytes {
            domain: StorageDomain(storage.0.device() as u64),
            allocation: AllocationIdentity(std::ptr::from_ref(&storage.0) as u64),
            start: 0,
            len: len.saturating_mul(core::mem::size_of::<D>()),
        }
    };
    StorageSnapshot {
        active_len: len,
        usable_capacity: len,
        placement: TensorStorage::<D>::placement(storage),
        context: if ctx
            .ensure_owns("cuda_tree_transform", &[&storage.0])
            .is_ok()
        {
            executor.context
        } else {
            // Identities start at one, so zero is never an engine's.
            ContextIdentity(0)
        },
        region,
    }
}

/// Describes the device workspace and the uploaded recoupling matrices for
/// Stage C, exactly as they exist at that point.
///
/// The whole resident workspace buffer is the slot's capacity: Stage C compares
/// it with what this structure requires, so reporting the high-water mark a
/// wider structure grew it to is the honest number. The coefficient slot is the
/// whole uploaded payload, of which the recoupling matrices are the part Stage C
/// counts.
fn workspace_snapshot<D: CudaScalar>(
    prepared: &PreparedStructure,
    scratch: Option<&DeviceWorkspace>,
    executor: ExecutorSnapshot,
) -> WorkspaceSnapshot {
    let slot = |storage: Option<&CudaDenseStorage>| {
        storage.map_or_else(
            || empty_workspace_snapshot(executor),
            |storage| device_slot_snapshot::<D>(storage, executor),
        )
    };
    WorkspaceSnapshot {
        packed_source: slot(scratch.map(|scratch| &scratch.source)),
        packed_destination: slot(scratch.map(|scratch| &scratch.destination)),
        converted_coefficients: if prepared.recoupling_len == 0 {
            empty_workspace_snapshot(executor)
        } else {
            slot(prepared.coefficients.as_deref())
        },
        fused_index_capacity: 0,
        fused_index_placement: executor.placement,
        coefficient_readiness: Some(prepared.readiness.clone()),
    }
}

/// Admission facts of a device buffer this executor owns: a transform workspace
/// buffer, or the uploaded coefficient payload.
fn device_slot_snapshot<D: CudaScalar>(
    storage: &CudaDenseStorage,
    executor: ExecutorSnapshot,
) -> StorageSnapshot {
    let capacity = storage.len();
    StorageSnapshot {
        active_len: capacity,
        usable_capacity: capacity,
        placement: executor.placement,
        context: executor.context,
        region: if capacity == 0 {
            StorageRegion::Empty
        } else {
            StorageRegion::Bytes {
                domain: StorageDomain(storage.device() as u64),
                allocation: AllocationIdentity(std::ptr::from_ref(storage) as u64),
                start: 0,
                len: capacity.saturating_mul(core::mem::size_of::<D>()),
            }
        },
    }
}

/// The workspace slots a Single-block replay does not use. Their required
/// lengths are zero, so an empty region is the honest description rather than
/// a dummy buffer.
fn empty_workspace_snapshot(executor: ExecutorSnapshot) -> StorageSnapshot {
    StorageSnapshot {
        active_len: 0,
        usable_capacity: 0,
        placement: executor.placement,
        context: executor.context,
        region: StorageRegion::Empty,
    }
}

#[cfg(test)]
mod zero_region_tests;
