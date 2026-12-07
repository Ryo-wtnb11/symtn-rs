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
//! back out. This executor submits exactly that sequence, in the compile-time
//! recoupling plan's own job order.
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
use symtn_dense::{
    cuda_matmul_region_into, cuda_region_axpby, cuda_region_scale, CudaDenseContext,
    CudaDenseStorage, CudaRegion, CudaRegionBeta, CudaRegionCoefficient, CudaScalar, DenseError,
};

use crate::cuda::CudaStorage;
use crate::cuda_transform_plan::{
    compile_device_plan, DeviceMoveSpec, DeviceRegionSpec, DeviceTransformPlan,
    PreparedDeviceCache, SharedPayload, StructureKey, DEFAULT_STRUCTURE_CACHE_ENTRIES,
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
/// lowered by the same region construction and move submission as
/// [`CudaTreeTransformExecutor`]. No tensor payload or backend handle is
/// retained here.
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
        let device = compile_device_plan(task)?;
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
        let device = compile_device_plan(task)?;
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
    /// member, each move submitted as [`CudaTreeTransformExecutor`] submits
    /// its Single blocks; each inactive layout becomes `beta · destination` (a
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
/// (the lookup of [`destination_scaled`]).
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

/// What a move multiplies its source by, besides the caller scale.
#[derive(Clone, Copy, Debug, PartialEq)]
enum MoveCoefficient {
    /// Unscaled, as the host copies a pack or scatter column or a member
    /// move whose coefficient is 1: an overwriting replay copies it bit for
    /// bit, and any other replay contracts against the context's `1`.
    One,
    /// A Single block whose coefficient is 1 in the payload dtype, resident
    /// at this index of the device coefficient vector: copied bit for bit
    /// like [`Self::One`] where that is a copy, and otherwise contracted
    /// against its own resident `1`, so it needs no context template.
    Unit(usize),
    /// A Single block whose coefficient is zero in the payload dtype: like
    /// the host (VectorInterface's `scale(x, 0) = 0`) it leaves `beta * dst`
    /// (zeros under `Overwrite`), without reading the source.
    Zero,
    /// The one-element operand at this index of the device coefficient vector.
    Buffer(usize),
}

/// One block, pack column or scatter column as the region pair the device
/// primitive takes: the one lowering both device replays submit, built when
/// the structure is prepared so a replay allocates nothing on the host.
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

/// One Multi block's pack → `Uᵀ` GEMM → scatter sequence, with every offset
/// already resolved against the structure-wide device workspace.
struct PreparedRecoupling {
    packs: Vec<DeviceMove>,
    scatters: Vec<DeviceMove>,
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

/// Device state prepared once per completed structure.
struct PreparedStructure {
    moves: Vec<DeviceMove>,
    recouplings: Vec<PreparedRecoupling>,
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
    zeros: Vec<CudaRegion>,
    max_zero_len: usize,
    /// The largest Single or scatter destination, the zero template a zero
    /// caller scale needs to write zeros over every written layout.
    max_write_len: usize,
    /// The structure's whole coefficient payload converted to the payload dtype
    /// and uploaded as one device vector. Block `b`'s scalar is the 1x1 operand
    /// at its own index and Multi block `b`'s recoupling matrix is the
    /// `S_b x D_b` run at its own `coefficient_start`, both addressed exactly as
    /// the structure indexes them. `None` only for a structure with no
    /// coefficients at all.
    ///
    /// Shared by every entry of this dtype and context whose structure is bound
    /// to the same host payload (`coefficient_identity`): the vector is a
    /// function of that payload and the dtype alone, never of a layout, so
    /// structures differing only in degeneracies upload it once.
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

impl SharedPayload for PreparedStructure {
    fn shared_payload(&self) -> Option<*const ()> {
        self.coefficients
            .as_ref()
            .map(|payload| Arc::as_ptr(payload).cast())
    }

    fn host_bytes(&self) -> usize {
        fn moves(moves: &Vec<DeviceMove>) -> usize {
            moves.iter().fold(
                moves.capacity().saturating_mul(size_of::<DeviceMove>()),
                |total, entry| {
                    total
                        .saturating_add(entry.source.retained_heap_bytes())
                        .saturating_add(entry.destination.retained_heap_bytes())
                },
            )
        }
        let recouplings = self.recouplings.iter().fold(
            self.recouplings
                .capacity()
                .saturating_mul(size_of::<PreparedRecoupling>()),
            |total, entry| {
                total
                    .saturating_add(moves(&entry.packs))
                    .saturating_add(moves(&entry.scatters))
            },
        );
        let zeros = self.zeros.iter().fold(
            self.zeros
                .capacity()
                .saturating_mul(size_of::<CudaRegion>()),
            |total, zero| total.saturating_add(zero.retained_heap_bytes()),
        );
        moves(&self.moves)
            .saturating_add(recouplings)
            .saturating_add(zeros)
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
/// per (structure, payload dtype, engine), bounded by a byte budget and an
/// entry count and purged when the structure itself is dropped, together with
/// the structure's device lowering. During a replay it also holds the pack/
/// scatter workspace ([`CudaTransformWorkspace`]), which its owner may lend in
/// and take back with [`Self::swap_workspace`]. Neither is a semantic cache —
/// the vector is a dtype conversion of data the structure already owns and the
/// workspace is fully rewritten before it is read — so dropping them changes
/// nothing but the cost of the next replay.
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
    workspace: CudaTransformWorkspace,
    coefficient_budget_bytes: usize,
    structure_entries: usize,
}

/// Default device budget for uploaded coefficient vectors: 16 MiB, i.e. two
/// million f64 coefficients held for reuse. A structure larger than the whole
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
            workspace: CudaTransformWorkspace::default(),
            coefficient_budget_bytes,
            structure_entries,
        }
    }

    /// Device bytes this executor retains for reuse: the uploaded coefficient
    /// and recoupling vectors, the transform workspaces, and the bytes the
    /// context's shared scalar operands (the ones and zero templates) pin on
    /// its behalf. This is the number the device workspace budget charges.
    pub fn retained_device_bytes(&self, ctx: &CudaDenseContext) -> usize {
        self.executor_device_bytes()
            .saturating_add(ctx.scalar_operand_bytes())
    }

    /// Device bytes the executor itself retains: the uploaded coefficient and
    /// recoupling vectors plus the transform workspaces, and nothing the
    /// context owns. This is [`Self::retained_device_bytes`] without the shared
    /// context operands, so a caller reporting both can count each once.
    pub fn executor_device_bytes(&self) -> usize {
        self.prepared
            .retained_bytes()
            .saturating_add(self.workspace_device_bytes())
    }

    /// Device bytes the transform workspaces hold. Separate from
    /// [`Self::retained_device_bytes`] so a test can pin that the workspace
    /// does not grow on a warm replay.
    pub fn workspace_device_bytes(&self) -> usize {
        self.workspace.device_bytes()
    }

    /// Host bytes the prepared structures retain beside their device state:
    /// their device lowering (moves, recouplings, zero regions) and the entry
    /// list.
    #[doc(hidden)]
    pub fn prepared_host_bytes(&self) -> usize {
        self.prepared.retained_host_bytes()
    }

    /// Exchanges the transform workspace with `held`: lent in before a replay
    /// and taken back after it, so the owner can keep the workspace under a
    /// bound of its own. Any workspace may be lent, an empty one included: a
    /// replay grows it to what its prepared structure needs.
    #[doc(hidden)]
    pub fn swap_workspace(&mut self, held: &mut CudaTransformWorkspace) {
        std::mem::swap(&mut self.workspace, held);
    }

    /// Structures with device state currently held.
    pub fn prepared_structures(&self) -> usize {
        self.prepared.entry_count()
    }

    /// Drops every prepared structure and workspace. The next replay
    /// re-prepares whatever it needs, so this is a memory decision, never a
    /// correctness one.
    pub fn clear(&mut self) {
        self.prepared =
            PreparedDeviceCache::new(self.coefficient_budget_bytes, self.structure_entries);
        self.workspace = CudaTransformWorkspace::default();
    }

    /// Replays `structure` from `src` into `dst` on `ctx`'s device.
    ///
    /// Semantics are the host executor's, for the same structure: each Single
    /// block writes `coefficient * [conj] src_block` into its destination
    /// layout, each Multi block packs its source layouts into compact columns,
    /// multiplies them by the transposed recoupling matrix and scatters the
    /// result columns into its destination layouts, `Overwrite` additionally
    /// zeroes every inactive destination layout, and the order is the
    /// structure's own block order followed by the recoupling plan's job order.
    /// The source conjugation baked into the structure (`storage_conjugate`) is
    /// honoured as a flag on the read, never as a materialized buffer.
    ///
    /// # Caller scale
    ///
    /// `alpha` is the caller's scale on the transformed source, the host's own
    /// `alpha` argument (`dst = alpha * T(src)` under [`Overwrite`], plus
    /// `beta * dst` under [`Axpby(beta)`]). It reaches exactly where the host applies
    /// it: every Single-block move and every Multi-block *scatter*, never the
    /// pack columns and never the recoupling GEMM, which the host runs with
    /// `1`. The inactive destination layouts ignore it, as they do on the
    /// host: they become `beta * dst` ([`cuda_region_scale`]: a zero fill for
    /// `beta = 0`, so [`Overwrite`] still cleans a poisoned destination, and
    /// nothing for `beta = 1`).
    ///
    /// `beta` rides the move or scatter that writes each active layout; every destination layout is written by exactly one of
    /// them, so `beta` is applied once per element and never as a separate
    /// pass.
    ///
    /// `alpha == 0` (IEEE comparison, so `-0.0` is a zero scale) follows
    /// VectorInterface's `scale(x, 0) = zero(x) * 0`, as the host does:
    /// whatever the source holds, every written and inactive layout
    /// becomes `beta * dst` (region zero fills under `Overwrite`, nothing under
    /// `Axpby(1)`; no pack, GEMM or source read). A Single block whose
    /// structural coefficient is zero is treated the same way.
    ///
    /// Disclosed differences from the host's arithmetic, all within dtype
    /// tolerance and none of them a change of the written block set:
    ///
    /// - a Single block rounds as `alpha * (c * x)` where the host folds the
    ///   scales first and rounds as `(alpha * c) * x`; the overflow position
    ///   moves with it. Multi blocks agree exactly in order (`alpha * (U x)`);
    /// - a zero scale writes `+0` under `Overwrite` and leaves a `-0` under
    ///   `Axpby(1)`, where the host writes `0 * α′` and `dst + 0 * α′`: only
    ///   the sign of a zero may differ;
    /// - the caller scale is not part of any cache or plan key, so an
    ///   `alpha == 0` replay adds no prepared-structure entry, and its zero
    ///   fills reuse the region-zero plan signatures.
    ///
    /// [`Overwrite`]: CudaTreeTransformDestination::Overwrite
    /// [`Axpby(1)`]: CudaTreeTransformDestination::Axpby
    /// [`Axpby(beta)`]: CudaTreeTransformDestination::Axpby
    ///
    /// # Capability boundaries
    ///
    /// All of these are reported before any device work — no upload, no
    /// allocation, no plan-cache change:
    ///
    /// - a layout the device region primitive cannot express (a negative
    ///   stride or offset, or a destination that is not proven injective).
    ///
    /// # Cost
    ///
    /// One submission per non-empty Single block, per pack and scatter column
    /// and per inactive destination layout, plus one GEMM per recoupling job —
    /// the same counts as the host's strided passes and its
    /// `matmul_batch_axpby_into` jobs. Which primitive a move is depends on
    /// its case (see [`cuda_region_axpby`]):
    ///
    /// | Case | Primitive |
    /// |---|---|
    /// | unscaled, unconjugated, `Overwrite`, `alpha · θ_b = 1` (packs, and Single blocks whose coefficient is 1 in the payload dtype) | `copy_read_into` in place; bit-exact for regions of rank ≤ 8 |
    /// | scaled Single block, unconjugated, `Overwrite`, `alpha · θ_b = 1` | `mul_read_into` in place against the resident coefficient (rank ≤ 8; a wider region is staged inside Tenferro) |
    /// | any other move (a conjugated complex read, a caller scale or twist, `Axpby`) | `dot_general` against the one-element coefficient (Tenferro stages offset operands and the destination view in scratch it allocates) |
    /// | inactive layout, a zero coefficient or a zero `alpha`, `beta = 0` | `copy_read_into` of a zero read through zero strides |
    /// | the same with `beta` other than 0 and 1 | `dot_general` of the zero template (staged as above) |
    /// | recoupling job | one GEMM (`cuda_matmul_region_into`; Tenferro allocates its scratch internally) |
    ///
    /// Transfers and allocations below are those [`symtn_dense::cuda_transfer_stats`]
    /// sees; Tenferro's own staging, its per-call geometry uploads for regions
    /// wider than rank 8 and the GEMM scratch are not counted there. A zero
    /// `alpha` submits only the zero fills or scalings over the written
    /// layouts and nothing under `Axpby(1)`. The first replay of a structure
    /// on a context and dtype uploads its coefficient vector, and every replay
    /// grows the transform workspace to at least
    /// `Σ_b element_count_b × (src_count_b + dst_count_b)` elements if it is
    /// shorter: on the first replay, and again after the workspace was
    /// dropped or replaced while the structure stayed prepared. The context's scalar templates are uploaded by the first
    /// replay that reads each of them: the one-element zero by the first zero
    /// fill, the zero template of the longest scaled layout by the first
    /// replay with a `beta` other than 0 and 1, and the one-element `1` by the
    /// first contraction-route move or scaling against it. After the first
    /// replay that needs each template on a context and dtype, replays of the
    /// same structure transfer nothing and allocate no device buffer, as long
    /// as the executor, its workspace and the context's templates are kept.
    /// symtn's eager operations keep all three in the caller's CUDA engine
    /// (`symtn::scratch`), so the contract holds across calls on the same
    /// engine while that state fits the engine's extension-store limits; an
    /// engine that cannot keep it, or one that was trimmed, pays the first
    /// replay's transfers again.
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
    /// The θ reaches only the descriptor alpha of the Single move or Multi
    /// scatter that writes block `b`, which becomes `alpha * θ_b`. Packs, the
    /// recoupling GEMM and the inactive-layout zero fills stay unscaled, so the
    /// write pass also applies the twist: one pass fewer than TensorKit. A
    /// Multi block's GEMM is shared by its destination layouts, and scaling
    /// each scatter by its own θ is exact either way; the contraction
    /// compiler additionally asserts θ is uniform per Multi block, which is
    /// what makes this TensorKit's "scale after the transform".
    ///
    /// The prepared structure, its uploaded coefficient vector and its cache
    /// key are those of the unscaled replay — θ is in no key — and a scaled
    /// replay uploads nothing more: θ is a descriptor scalar, not an operand.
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

        let key = StructureKey {
            structure: task.admission_identity(),
            scalar: TypeId::of::<D>(),
            context: ctx.identity(),
        };
        // One key scan per replay: the entry is resolved to an index here and
        // everything below reads it through that index.
        let index = match self.prepared.position(&key) {
            Some(index) => index,
            None => {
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
        )?;

        // VectorInterface's `scale(x, 0) = zero(x) * 0`, as on the host: a
        // zero caller scale leaves `beta * dst` over every written layout —
        // zeros under Overwrite, the destination as it is under Axpby(1) —
        // without reading the source. `-0.0 == 0.0` under IEEE comparison, so
        // `-0.0` is zero too.
        let zero_scale = alpha == D::ZERO;
        let destination_beta = match beta {
            CudaRegionBeta::Overwrite => D::ZERO,
            CudaRegionBeta::Accumulate => D::ONE,
            CudaRegionBeta::Scale(beta) => beta,
        };

        // Only a `beta` other than 0 and 1 reads the zero template packed over
        // a region (a zero fill reads one element). Sized from the
        // structure's longest scaled layout rather than grown one region at a
        // time; idempotent once long enough. After Stage C, so no admission
        // verdict is still outstanding when it uploads (the rejection-order
        // contract); still before every submission. The context `1` is not
        // reserved: the first contraction-route move or scaling that reads
        // it on this context and dtype uploads it once.
        if matches!(beta, CudaRegionBeta::Scale(_)) {
            let template_len = if zero_scale {
                prepared.max_zero_len.max(prepared.max_write_len)
            } else {
                prepared.max_zero_len
            };
            ctx.reserve_zero_template::<D>(template_len)
                .map_err(OperationError::Dense)?;
        }

        let conjugate = task.storage_conjugate();
        // Inactive layouts receive no move to carry `beta`, so they become
        // `beta * dst` on their own (a zero fill for `beta = 0`, nothing for
        // `beta = 1`).
        for zero in &prepared.zeros {
            cuda_region_scale::<D>(ctx, &mut dst.0, zero, destination_beta)
                .map_err(OperationError::Dense)?;
        }
        if zero_scale {
            let written = prepared.moves.iter().chain(
                prepared
                    .recouplings
                    .iter()
                    .flat_map(|recoupling| &recoupling.scatters),
            );
            for entry in written {
                cuda_region_scale::<D>(ctx, &mut dst.0, &entry.destination, destination_beta)
                    .map_err(OperationError::Dense)?;
            }
            return Ok(());
        }
        for entry in &prepared.moves {
            submit_move::<D>(
                ctx,
                &src.0,
                prepared.coefficients.as_deref(),
                entry,
                conjugate,
                destination_scaled(alpha, destination_scales, entry),
                beta,
                &mut dst.0,
            )?;
        }
        if !prepared.needs_workspace {
            return Ok(());
        }
        let scratch = scratch.map(|index| &mut workspaces[index]).ok_or(
            OperationError::InvalidArgument {
                message:
                    "device tree transform workspace disappeared between preparation and replay",
            },
        )?;
        let coefficients =
            prepared
                .coefficients
                .as_deref()
                .ok_or(OperationError::InvalidArgument {
                    message: "device tree transform recoupling block has no uploaded matrix",
                })?;
        // Host order exactly: pack every source column of one job, multiply,
        // scatter every destination column, then move to the next job
        // (`transform_replay/batched.rs`, the serial `recoupling_plan.entries()` loop).
        for recoupling in &prepared.recouplings {
            for pack in &recoupling.packs {
                submit_move::<D>(
                    ctx,
                    &src.0,
                    None,
                    pack,
                    conjugate,
                    // The host packs and multiplies unscaled and applies the
                    // caller scale at the scatter alone.
                    D::ONE,
                    CudaRegionBeta::Overwrite,
                    &mut scratch.source,
                )?;
            }
            if recoupling.rows != 0 && recoupling.contracted != 0 && recoupling.cols != 0 {
                // `dst[rows x cols] = lhs[rows x contracted] * rhs[contracted x
                // cols]` with the row-major `U[dst, src]` buffer read as the
                // column-major `(src_count x dst_count)` matrix `Uᵀ`: leading
                // dimension `contracted` makes element `(s, d)` of the operand
                // the host's `U[d][s]`. This is the host's
                // `recoupling_gemm_batch` contract and TensorKit's
                // `mul!(dst, src, transpose(U))`.
                cuda_matmul_region_into::<D>(
                    ctx,
                    &mut scratch.destination,
                    recoupling.dst_offset,
                    &scratch.source,
                    recoupling.lhs_offset,
                    coefficients,
                    recoupling.matrix_offset,
                    recoupling.rows,
                    recoupling.contracted,
                    recoupling.cols,
                )
                .map_err(OperationError::Dense)?;
            }
            for scatter in &recoupling.scatters {
                submit_move::<D>(
                    ctx,
                    &scratch.destination,
                    None,
                    scatter,
                    // The host scatter copies the packed column unconjugated:
                    // the conjugation was already applied on the pack.
                    false,
                    destination_scaled(alpha, destination_scales, scatter),
                    beta,
                    &mut dst.0,
                )?;
            }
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
        // blocks, and the workspace size arithmetic.
        let plan = compile_device_plan(task)?;
        task.validate_workspace_requirements::<D>()?;
        let mut prepared = prepared_structure(
            &plan,
            CoefficientReadiness {
                structure_and_layout: key.structure.clone(),
                scalar: TypeId::of::<D>(),
                context: ContextIdentity(key.context),
            },
            task.workspace_requirements().converted_coefficient_len,
        )?;

        // A move's coefficient index is a Single scalar's, and the scalars
        // lead the payload, so this reads the host scalars, not the upload.
        // The class is the payload dtype's: a coefficient that converts to
        // exactly 1 is the host's bit-exact unscaled copy.
        let singles = task.single_coefficients();
        for entry in &mut prepared.moves {
            if let MoveCoefficient::Buffer(index) = entry.coefficient {
                match singles
                    .get(index)
                    .map(|&value| D::coefficient_as_data(value))
                {
                    Some(value) if value == D::ZERO => entry.coefficient = MoveCoefficient::Zero,
                    Some(value) if value == D::ONE => {
                        entry.coefficient = MoveCoefficient::Unit(index)
                    }
                    _ => {}
                }
            }
        }
        let device_bytes = task
            .coefficient_len()
            .saturating_mul(core::mem::size_of::<D>());
        prepared.coefficient_identity = task.coefficient_identity();
        let resident = self
            .prepared
            .values_on(key.context)
            .find(|entry| {
                entry.readiness.scalar == key.scalar
                    && Weak::ptr_eq(&entry.coefficient_identity, &prepared.coefficient_identity)
            })
            .and_then(|entry| entry.coefficients.clone());
        prepared.coefficients = match resident {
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
        self.prepared.insert(key.clone(), prepared, device_bytes);
        Ok(())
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
        ctx: &CudaDenseContext,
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
        // Growth costs one host↔device transfer of zeros per buffer, the same
        // way every other device allocation in symtn is made: Tenferro's
        // `Engine` surface has no device allocation entry. The values are
        // irrelevant — every column is fully written before it is read — and a
        // warm replay pays none of it.
        let source = CudaDenseStorage::upload_owned::<D>(ctx, vec![D::ZERO; source_len])
            .map_err(OperationError::Dense)?;
        let destination = CudaDenseStorage::upload_owned::<D>(ctx, vec![D::ZERO; destination_len])
            .map_err(OperationError::Dense)?;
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

/// Turns the host plan into the device regions the primitive takes, rejecting
/// every destination layout the device cannot write before the caller's
/// structure has cost anything on device.
///
/// The layout verdict depends on the region alone, so checking it here is the
/// same answer the submission would give — only early enough to be an
/// all-or-nothing capability boundary instead of a partial overwrite. Pack
/// columns are checked too: they write the workspace, and a source layout the
/// device cannot read is caught by the same region construction.
fn prepared_structure(
    plan: &DeviceTransformPlan,
    readiness: CoefficientReadiness,
    recoupling_len: usize,
) -> Result<PreparedStructure, OperationError> {
    let mut moves = Vec::with_capacity(plan.moves.len());
    for entry in &plan.moves {
        moves.push(prepared_move(entry)?);
    }
    // Pack and scatter columns are unscaled, as on the host.
    let mut recouplings = Vec::with_capacity(plan.recouplings.len());
    for entry in &plan.recouplings {
        let mut packs = Vec::with_capacity(entry.packs.len());
        for pack in &entry.packs {
            packs.push(lower_move(pack, MoveCoefficient::One, None, None)?);
        }
        let mut scatters = Vec::with_capacity(entry.scatters.len());
        for scatter in &entry.scatters {
            scatters.push(lower_move(scatter, MoveCoefficient::One, None, None)?);
        }
        recouplings.push(PreparedRecoupling {
            packs,
            scatters,
            dst_offset: entry.job.dst_offset,
            lhs_offset: entry.job.lhs_offset,
            matrix_offset: entry.matrix_offset,
            rows: entry.job.rows,
            contracted: entry.job.contracted,
            cols: entry.job.cols,
        });
    }
    let max_write_len = moves
        .iter()
        .chain(
            recouplings
                .iter()
                .flat_map(|recoupling| &recoupling.scatters),
        )
        .map(|entry| entry.destination.element_count())
        .try_fold(0usize, |largest, count| {
            count.map(|count| largest.max(count))
        })
        .map_err(OperationError::Dense)?;
    let zeros = plan
        .zeros
        .iter()
        .map(|zero| lower_zero(zero, None))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(PreparedStructure {
        moves,
        recouplings,
        needs_workspace: plan.workspace_source_len + plan.workspace_destination_len > 0,
        workspace_len: (plan.workspace_source_len, plan.workspace_destination_len),
        zeros,
        max_zero_len: plan.max_zero_len,
        max_write_len,
        coefficients: None,
        coefficient_identity: Weak::new(),
        recoupling_len,
        readiness,
    })
}

/// A Single block's move, its coefficient classified per payload dtype in
/// `prepare`.
fn prepared_move(entry: &DeviceMoveSpec) -> Result<DeviceMove, OperationError> {
    let coefficient = entry
        .coefficient
        .map_or(MoveCoefficient::One, MoveCoefficient::Buffer);
    lower_move(entry, coefficient, None, None)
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

/// The caller scale of the submission writing `entry`'s destination block:
/// `alpha * θ_b` where `scales` lists that block. A non-zero `alpha` times θ
/// is non-zero, which the replay checked before any device work; a zero
/// `alpha` never reaches a submission.
fn destination_scaled<D, C>(alpha: D, scales: &[(usize, C)], entry: &DeviceMove) -> D
where
    D: RecouplingCoefficientAction<C>,
    C: Copy,
{
    match scales.binary_search_by_key(&entry.destination.offset(), |&(offset, _)| offset) {
        Ok(index) => alpha.scale_by_coefficient(scales[index].1),
        Err(_) => alpha,
    }
}

/// Submits one move with a non-zero caller scale `alpha`:
/// `dst = alpha * c * [conj] src + beta * dst`, `c` the move's coefficient.
///
/// The one move submission both device replays use. The primitive is
/// [`cuda_region_axpby`]'s choice: an unscaled, unconjugated overwriting move
/// is an exact copy, a scaled one with `alpha = 1` multiplies by its resident
/// coefficient in place, and every other move is one contraction against it. A
/// zero coefficient leaves `beta * dst` without reading the source.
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
        // `cuda_region_axpby`'s copy condition: there `One` is the exact copy;
        // on every other route the resident `1` keeps the context's `1`
        // template unneeded.
        MoveCoefficient::Unit(_)
            if matches!(beta, CudaRegionBeta::Overwrite)
                && alpha == D::ONE
                && !(conjugate && D::IS_COMPLEX) =>
        {
            CudaRegionCoefficient::One
        }
        MoveCoefficient::Unit(index) | MoveCoefficient::Buffer(index) => {
            let Some(coefficients) = coefficients else {
                return Err(OperationError::InvalidArgument {
                    message: "device tree transform block has no uploaded coefficient",
                });
            };
            CudaRegionCoefficient::Buffer(coefficients, index)
        }
        MoveCoefficient::Zero => {
            let beta = match beta {
                CudaRegionBeta::Overwrite => D::ZERO,
                CudaRegionBeta::Accumulate => D::ONE,
                CudaRegionBeta::Scale(beta) => beta,
            };
            return cuda_region_scale::<D>(ctx, dst, &entry.destination, beta)
                .map_err(OperationError::Dense);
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
