use core::ops::{Add, Mul, Range};

use num_traits::{One, Zero};
use smallvec::SmallVec;
use symtn_core::{
    AllRegions, BlockKey, BlockRef, BlockStructure, FusionTreePairKey, RegionSubset, SectorId,
};
use symtn_operations::{
    bilinear_raw_strided_kernel_mapped, check_axis_runs, for_each_run_piece, linear_offset,
    overwrite_owned_blocks, overwrite_owned_member_blocks, validate_raw_strided_bounds, AxisRuns,
    BlockOverwrite, ConjugateValue, OperationError, RecouplingCoefficientAction,
    StridedHostKernelAdapter, WideScalar,
};

use crate::strided::{offset_to_isize, stride_to_isize};
use crate::FusionOperand;

fn validate_logical_block_shape(
    operand: FusionOperand<'_>,
    logical_shape: &[usize],
    storage_shape: &[usize],
) -> Result<(), OperationError> {
    if logical_shape.len() != storage_shape.len() {
        return Err(OperationError::StructureMismatch {
            tensor: "oriented elementwise block",
        });
    }
    for (axis, &extent) in logical_shape.iter().enumerate() {
        if storage_shape[operand.storage_axis(axis)?] != extent {
            return Err(OperationError::StructureMismatch {
                tensor: "oriented elementwise block",
            });
        }
    }
    Ok(())
}

#[doc(hidden)]
pub fn validate_oriented_fusion_layout(
    logical: &BlockStructure,
    operand: FusionOperand<'_>,
) -> Result<(), OperationError> {
    if logical.block_count() != operand.storage_space().structure().block_count() {
        return Err(OperationError::StructureMismatch {
            tensor: "oriented elementwise layout",
        });
    }
    for logical_index in 0..logical.block_count() {
        let logical_block = logical.block(logical_index)?;
        let BlockKey::FusionTree(logical_key) = logical_block.key() else {
            return Err(OperationError::StructureMismatch {
                tensor: "oriented elementwise logical layout",
            });
        };
        let storage_block = operand
            .storage_space()
            .structure()
            .block(operand.storage_block_index(logical_key)?)?;
        validate_logical_block_shape(operand, logical_block.shape(), storage_block.shape())?;
    }
    Ok(())
}

/// The uncoupled sector a fusion-tree pair key carries on one logical axis.
///
/// Codomain axes index the codomain tree, the remaining axes the domain tree,
/// which is the same split the block shape uses.
fn logical_axis_sector(key: &FusionTreePairKey, axis: usize) -> Result<SectorId, OperationError> {
    let codomain = key.codomain_uncoupled();
    if let Some(&sector) = codomain.get(axis) {
        return Ok(sector);
    }
    key.domain_uncoupled()
        .get(axis - codomain.len())
        .copied()
        .ok_or_else(|| OperationError::StructureMismatch {
            tensor: "oriented elementwise axis sector",
        })
}

/// Looks a block's sector up in a per-axis selection table.
///
/// Tables are sorted by [`SectorId`]; an unsorted table can only make this
/// miss, which every caller turns into `StructureMismatch`, never into a
/// different sector's entry.
fn selected_for_sector<T>(table: &[(SectorId, T)], sector: SectorId) -> Option<&T> {
    table
        .binary_search_by_key(&sector, |(candidate, _)| *candidate)
        .ok()
        .map(|index| &table[index].1)
}

/// The kept degeneracy positions of one sector, as sorted, disjoint,
/// nonempty runs. A contiguous selection is one run, held inline.
#[doc(hidden)]
pub type SelectedRuns = SmallVec<[Range<usize>; 1]>;

/// One axis' selected positions per sector, keyed by the sector a block
/// carries on that axis and sorted by [`SectorId`], or `None` when the axis
/// is not selected (every position, in order).
///
/// The positions are on the parent leg's side: the source of a restriction,
/// the destination of a scatter. The other side holds them consecutively.
#[doc(hidden)]
pub type SectorRunTable<'a> = Option<&'a [(SectorId, SelectedRuns)]>;

/// One block's per-axis runs out of the per-axis tables: `None` for an
/// unselected axis, the runs of the block's own sector otherwise. A block
/// whose sector is absent from a `Some` table is a `StructureMismatch`
/// rather than an implicit whole axis, so a caller that forgot a sector
/// cannot get a silently misaligned copy. The selected positions (all of
/// `0..packed[axis]` for `None`) must end within `sparse_extent(axis)`, the
/// parent-side extent; their count against `packed` is checked by the
/// writer that consumes them.
fn block_axis_runs<'a>(
    key: &FusionTreePairKey,
    packed: &[usize],
    tables: &[SectorRunTable<'a>],
    mut sparse_extent: impl FnMut(usize) -> Result<usize, OperationError>,
    tensor: &'static str,
) -> Result<SmallVec<[AxisRuns<'a>; 8]>, OperationError> {
    if packed.len() != tables.len() {
        return Err(OperationError::StructureMismatch { tensor });
    }
    let mut runs = SmallVec::with_capacity(tables.len());
    for (axis, (&extent, table)) in packed.iter().zip(tables).enumerate() {
        let selected = match table {
            None => None,
            Some(table) => Some(
                selected_for_sector(table, logical_axis_sector(key, axis)?)
                    .ok_or(OperationError::StructureMismatch { tensor })?
                    .as_slice(),
            ),
        };
        let end = match selected {
            None => extent,
            Some(selected) => selected.last().map_or(0, |run| run.end),
        };
        if end > sparse_extent(axis)? {
            return Err(OperationError::StructureMismatch { tensor });
        }
        runs.push(selected);
    }
    Ok(runs)
}

/// Gathers the selected degeneracy positions of every block from an owned
/// or lazy-adjoint fusion tensor into a newly allocated `destination`
/// payload, in order.
///
/// `logical_runs` holds one entry per logical axis: `None` keeps the axis
/// whole, `Some(table)` gives the source positions per uncoupled sector of
/// the destination block's own key ([`SectorRunTable`]). The runs must end
/// within the source extent and cover the destination block's extent
/// exactly, both checked per block and axis before the block is written.
#[doc(hidden)]
pub fn oriented_fusion_restrict_owned<D>(
    destination: &BlockStructure,
    source: FusionOperand<'_>,
    source_data: &[D],
    logical_runs: &[SectorRunTable<'_>],
) -> Result<Vec<D>, OperationError>
where
    D: Copy
        + Add<D, Output = D>
        + Mul<D, Output = D>
        + PartialEq
        + Zero
        + One
        + ConjugateValue
        + Send
        + Sync,
{
    check_len(source.storage_space().required_len(), source_data.len())?;
    if logical_runs.len() != destination.rank() {
        return Err(OperationError::StructureMismatch {
            tensor: "oriented degeneracy restriction runs",
        });
    }
    overwrite_owned_blocks(destination, AllRegions, |destination_block, writer| {
        restrict_block(destination_block, writer, source, source_data, logical_runs)
    })
}

/// [`oriented_fusion_restrict_owned`] for `members` source payloads of one
/// structure stacked end to end in `source_data`: the output stacks the
/// `members` restrictions at stride `destination.required_len()`.
///
/// Each piece of a destination block is one strided copy for every member at
/// once (the member axis is a trailing dimension of the copy), from the same
/// per-block plan as the single-payload form.
#[doc(hidden)]
pub fn stacked_fusion_restrict_owned<D>(
    destination: &BlockStructure,
    source: FusionOperand<'_>,
    source_data: &[D],
    members: usize,
    logical_runs: &[SectorRunTable<'_>],
) -> Result<Vec<D>, OperationError>
where
    D: Copy
        + Add<D, Output = D>
        + Mul<D, Output = D>
        + PartialEq
        + Zero
        + One
        + ConjugateValue
        + Send
        + Sync,
{
    let member_len = source.storage_space().required_len();
    check_len(
        member_len
            .checked_mul(members)
            .ok_or(OperationError::ElementCountOverflow)?,
        source_data.len(),
    )?;
    if logical_runs.len() != destination.rank() {
        return Err(OperationError::StructureMismatch {
            tensor: "oriented degeneracy restriction runs",
        });
    }
    overwrite_owned_member_blocks(
        destination,
        members,
        member_len,
        |destination_block, writer| {
            restrict_block(destination_block, writer, source, source_data, logical_runs)
        },
    )
}

/// The strided moves of [`oriented_fusion_restrict_owned`], without the
/// payload: `emit(dims, dst_strides, dst_offset, src_strides, src_offset)`
/// once per destination block and piece, for a device or other executor
/// that moves the elements itself.
///
/// Each block gets the Host kernel's checks before its pieces are emitted:
/// the source block of the same key, per-axis runs that end within the
/// source extent (`StructureMismatch` for a sector absent from a table) and
/// cover the destination block exactly. The pieces of one block partition
/// it, so the emitted moves write every destination element once when the
/// destination blocks tile their payload. The moves read `source`
/// unconjugated, so a lazy-adjoint operand is refused.
#[doc(hidden)]
pub fn fusion_restrict_moves(
    destination: &BlockStructure,
    source: FusionOperand<'_>,
    logical_runs: &[SectorRunTable<'_>],
    mut emit: impl FnMut(&[usize], &[usize], usize, &[usize], usize) -> Result<(), OperationError>,
) -> Result<(), OperationError> {
    if source.storage_conjugate() {
        return Err(OperationError::InvalidArgument {
            message: "restriction moves read a direct operand",
        });
    }
    if logical_runs.len() != destination.rank() {
        return Err(OperationError::StructureMismatch {
            tensor: "oriented degeneracy restriction runs",
        });
    }
    for index in 0..destination.block_count() {
        let destination_block = destination.block(index)?;
        let (source_block, runs) = restrict_source(destination_block, source, logical_runs)?;
        let shape = destination_block.shape();
        check_axis_runs(shape, &runs)?;
        let source_strides = (0..shape.len())
            .map(|axis| Ok(source_block.strides()[source.storage_axis(axis)?]))
            .collect::<Result<SmallVec<[usize; 8]>, OperationError>>()?;
        let strides = destination_block.strides();
        for_each_run_piece(shape, &runs, |piece, packed, sparse| {
            emit(
                piece,
                strides,
                linear_offset(destination_block.offset(), packed, strides)?,
                &source_strides,
                linear_offset(source_block.offset(), sparse, &source_strides)?,
            )
        })?;
    }
    Ok(())
}

/// The source block a restriction reads for `destination_block` (the same
/// key) and the destination block's per-axis runs into it.
fn restrict_source<'s, 'a>(
    destination_block: BlockRef<'_>,
    source: FusionOperand<'s>,
    logical_runs: &[SectorRunTable<'a>],
) -> Result<(BlockRef<'s>, SmallVec<[AxisRuns<'a>; 8]>), OperationError> {
    let BlockKey::FusionTree(logical_key) = destination_block.key() else {
        return Err(OperationError::StructureMismatch {
            tensor: "oriented degeneracy restriction destination",
        });
    };
    let source_block = source
        .storage_space()
        .structure()
        .block(source.storage_block_index(logical_key)?)?;
    let runs = block_axis_runs(
        logical_key,
        destination_block.shape(),
        logical_runs,
        |axis| Ok(source_block.shape()[source.storage_axis(axis)?]),
        "oriented degeneracy restriction rectangle",
    )?;
    Ok((source_block, runs))
}

/// Writes one destination block of a restriction: the source block of the
/// same key, read at the selected positions on every axis.
fn restrict_block<D>(
    destination_block: BlockRef<'_>,
    writer: &mut BlockOverwrite<'_, D>,
    source: FusionOperand<'_>,
    source_data: &[D],
    logical_runs: &[SectorRunTable<'_>],
) -> Result<(), OperationError>
where
    D: Copy + Add<D, Output = D> + Mul<D, Output = D> + PartialEq + Zero + One + ConjugateValue,
{
    let (source_block, runs) = restrict_source(destination_block, source, logical_runs)?;
    writer.copy_runs(
        |axis| Ok(source_block.strides()[source.storage_axis(axis)?]),
        source_data,
        source_block.offset(),
        source.storage_conjugate(),
        D::one(),
        &runs,
    )
}

struct ScatterBlock {
    shape: Vec<usize>,
    destination_strides: Vec<isize>,
    source_strides: Vec<isize>,
    destination_offset: isize,
    source_offset: isize,
}

fn preflight_scatter_bounds(
    len: usize,
    shape: &[usize],
    strides: &[isize],
    offset: isize,
) -> Result<(), OperationError> {
    shape.iter().try_fold(1usize, |count, &extent| {
        count
            .checked_mul(extent)
            .ok_or_else(|| OperationError::ElementCountOverflow)
    })?;
    validate_raw_strided_bounds(len, shape, strides, offset)
}

/// One block of a scatter: one stride record for the block and its per-axis
/// destination runs; the pieces are walked from the runs at write time, so a
/// `k`-run selection costs no allocation per piece.
struct ScatterRunsBlock<'a> {
    block: ScatterBlock,
    runs: SmallVec<[AxisRuns<'a>; 8]>,
}

/// `origin + sum_a position[a] * stride[a]` in signed offsets, checked.
fn piece_offset(origin: isize, position: &[usize], strides: &[isize]) -> Option<isize> {
    position
        .iter()
        .zip(strides)
        .try_fold(origin, |offset, (&position, &stride)| {
            isize::try_from(position)
                .ok()?
                .checked_mul(stride)
                .and_then(|step| offset.checked_add(step))
        })
}

/// Writes source fusion-tree blocks into the selected degeneracy positions
/// of a full destination, in order: the adjoint of
/// [`oriented_fusion_restrict_owned`].
///
/// With `accumulate` the pieces are added (`beta = 1`, the scalar kernels'
/// `Axpy`, which scales the source by `alpha = 1`). Without it they are
/// stored (`alpha = 1, beta = 0`, a bit-exact copy, conjugated for a lazy
/// adjoint source) and every other destination element is left as it is:
/// the structural embedding into a zero destination. Why not accumulate into
/// zeros for that: `1 * (inf + y i)` has a NaN imaginary part and
/// `0 + (-0)` is `+0`, so the embedding would change values it only moves.
///
/// All keys, ranks, shapes, runs, strides, offsets, and storage bounds are
/// preflighted for every block before the first destination element is changed.
///
/// `runs` holds one entry per logical axis: `None` requires the source and
/// destination extents to be equal, `Some(table)` gives the destination
/// positions per uncoupled sector of the source block's own key
/// ([`SectorRunTable`]); they must cover the source extent exactly and end
/// within the destination extent. A block whose sector is absent from a
/// `Some` table is a preflight `StructureMismatch`. One strided copy or add
/// per piece of the per-axis runs' product.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn fusion_scatter_into<D>(
    mut exec: symtn_operations::host_pool::Exec<'_>,
    destination: &BlockStructure,
    destination_data: &mut [D],
    logical_source: &BlockStructure,
    source: FusionOperand<'_>,
    source_data: &[D],
    runs: &[SectorRunTable<'_>],
    accumulate: bool,
) -> Result<(), OperationError>
where
    D: Copy
        + Add<D, Output = D>
        + Mul<D, Output = D>
        + PartialEq
        + Zero
        + One
        + ConjugateValue
        + Send
        + Sync,
{
    check_len(destination.required_len(), destination_data.len())?;
    check_len(source.storage_space().required_len(), source_data.len())?;
    if destination.rank() != logical_source.rank() || runs.len() != destination.rank() {
        return Err(OperationError::StructureMismatch {
            tensor: "fusion scatter accumulation rank",
        });
    }
    let mut blocks = Vec::with_capacity(logical_source.block_count());
    for source_index in 0..logical_source.block_count() {
        let logical_block = logical_source.block(source_index)?;
        let BlockKey::FusionTree(logical_key) = logical_block.key() else {
            return Err(OperationError::StructureMismatch {
                tensor: "fusion scatter accumulation source key",
            });
        };
        let destination_index = destination
            .find_block_index_by_key(logical_block.key())
            .ok_or_else(|| OperationError::MissingBlockKey {
                key: Box::new(logical_block.key().clone()),
            })?;
        let destination_block = destination.block(destination_index)?;
        let storage_block = source
            .storage_space()
            .structure()
            .block(source.storage_block_index(logical_key)?)?;
        validate_logical_block_shape(source, logical_block.shape(), storage_block.shape())?;
        if logical_block.shape().len() != destination.rank()
            || destination_block.shape().len() != destination.rank()
        {
            return Err(OperationError::StructureMismatch {
                tensor: "fusion scatter accumulation block rank",
            });
        }
        let block_runs = block_axis_runs(
            logical_key,
            logical_block.shape(),
            runs,
            |axis| Ok(destination_block.shape()[axis]),
            "fusion scatter sliced extent",
        )?;
        for (axis, selected) in block_runs.iter().enumerate() {
            if selected.is_none() && logical_block.shape()[axis] != destination_block.shape()[axis]
            {
                return Err(OperationError::StructureMismatch {
                    tensor: "fusion scatter unsliced extent",
                });
            }
        }
        check_axis_runs(logical_block.shape(), &block_runs).map_err(|_| {
            OperationError::StructureMismatch {
                tensor: "fusion scatter sliced extent",
            }
        })?;
        let destination_strides = destination_block
            .strides()
            .iter()
            .map(|&stride| stride_to_isize(stride))
            .collect::<Result<Vec<_>, _>>()?;
        let source_strides = (0..destination.rank())
            .map(|axis| stride_to_isize(storage_block.strides()[source.storage_axis(axis)?]))
            .collect::<Result<Vec<_>, _>>()?;
        let destination_offset = offset_to_isize(destination_block.offset())?;
        let source_offset = offset_to_isize(storage_block.offset())?;
        // Strides are non-negative, so the pieces' destination envelope is
        // the block origin up to every axis' last selected position.
        let envelope: SmallVec<[usize; 8]> = block_runs
            .iter()
            .zip(logical_block.shape())
            .map(|(selected, &extent)| match selected {
                None => extent,
                Some(selected) => selected.last().map_or(0, |run| run.end),
            })
            .collect();
        preflight_scatter_bounds(
            destination_data.len(),
            &envelope,
            &destination_strides,
            destination_offset,
        )?;
        preflight_scatter_bounds(
            source_data.len(),
            logical_block.shape(),
            &source_strides,
            source_offset,
        )?;
        blocks.push(ScatterRunsBlock {
            block: ScatterBlock {
                shape: logical_block.shape().to_vec(),
                destination_strides,
                source_strides,
                destination_offset,
                source_offset,
            },
            runs: block_runs,
        });
    }
    let mut kernels = StridedHostKernelAdapter::default();
    for ScatterRunsBlock { block, runs } in &blocks {
        for_each_run_piece(&block.shape, runs, |piece, packed, sparse| {
            // Within the preflighted envelopes, so neither can overflow.
            let (Some(destination_offset), Some(source_offset)) = (
                piece_offset(block.destination_offset, sparse, &block.destination_strides),
                piece_offset(block.source_offset, packed, &block.source_strides),
            ) else {
                return Err(OperationError::ElementCountOverflow);
            };
            kernels.tensoradd_strided_checked(
                exec.reborrow(),
                destination_data,
                source_data,
                piece,
                &block.destination_strides,
                &block.source_strides,
                destination_offset,
                source_offset,
                source.storage_conjugate(),
                D::one(),
                if accumulate { D::one() } else { D::zero() },
            )
        })?;
    }
    Ok(())
}

/// Every piece of an operand's stored payload holds exactly its subset's
/// length of the stored layout.
///
/// An operand's stored payload is held in pieces `&[(&[D], S)]`: each
/// buffer holds the stored regions its subset holds, at the subset's
/// offsets. A whole payload is one piece with [`AllRegions`]; a part of a
/// mixed-residency payload may read some of its blocks from its own buffer
/// and others from a buffer staged to it.
fn check_pieces<D, S: RegionSubset>(
    operand: FusionOperand<'_>,
    pieces: &[(&[D], S)],
) -> Result<(), OperationError> {
    let required = operand.storage_space().required_len();
    pieces
        .iter()
        .try_for_each(|(data, subset)| check_len(subset.len(required), data.len()))
}

/// A payload holds exactly the `expected` elements its layout requires.
fn check_len(expected: usize, actual: usize) -> Result<(), OperationError> {
    if actual != expected {
        return Err(OperationError::ElementCountMismatch { expected, actual });
    }
    Ok(())
}

/// The piece holding the stored block `block` and the block's offset there.
fn locate_piece<'a, D, S: RegionSubset>(
    pieces: &'a [(&'a [D], S)],
    block: BlockRef<'_>,
    tensor: &'static str,
) -> Result<(&'a [D], usize), OperationError> {
    pieces
        .iter()
        .find_map(|(data, subset)| {
            subset
                .locate_block(block.key(), block.offset())
                .map(|offset| (*data, offset))
        })
        .ok_or(OperationError::StructureMismatch { tensor })
}

/// `alpha * op(lhs) + beta * op(rhs)` per logical block of `destination`
/// that `out` holds, from owned or lazy-adjoint operands, into a newly
/// allocated payload laid out as `out` (the whole payload for
/// [`AllRegions`], one part of it for a [`symtn_core::PartRegions`]). Each
/// operand's stored blocks are read from its pieces, one `(buffer, subset)` each.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn oriented_fusion_add_owned<D, O, L, R>(
    destination: &BlockStructure,
    out: O,
    lhs: FusionOperand<'_>,
    lhs_data: &[(&[D], L)],
    rhs: FusionOperand<'_>,
    rhs_data: &[(&[D], R)],
    alpha: D,
    beta: D,
) -> Result<Vec<D>, OperationError>
where
    D: Copy
        + Add<D, Output = D>
        + Mul<D, Output = D>
        + PartialEq
        + Zero
        + One
        + ConjugateValue
        + Send
        + Sync,
    O: RegionSubset,
    L: RegionSubset,
    R: RegionSubset,
{
    check_pieces(lhs, lhs_data)?;
    check_pieces(rhs, rhs_data)?;
    validate_oriented_fusion_layout(destination, lhs)?;
    validate_oriented_fusion_layout(destination, rhs)?;
    overwrite_owned_blocks(destination, out, |destination_block, writer| {
        let BlockKey::FusionTree(logical_key) = destination_block.key() else {
            return Err(OperationError::StructureMismatch {
                tensor: "oriented elementwise destination",
            });
        };
        let lhs_block = lhs
            .storage_space()
            .structure()
            .block(lhs.storage_block_index(logical_key)?)?;
        let rhs_block = rhs
            .storage_space()
            .structure()
            .block(rhs.storage_block_index(logical_key)?)?;
        let (lhs_piece, lhs_offset) =
            locate_piece(lhs_data, lhs_block, "oriented elementwise operand piece")?;
        let (rhs_piece, rhs_offset) =
            locate_piece(rhs_data, rhs_block, "oriented elementwise operand piece")?;
        writer.add(
            |axis| {
                Ok((
                    lhs_block.strides()[lhs.storage_axis(axis)?],
                    rhs_block.strides()[rhs.storage_axis(axis)?],
                ))
            },
            (lhs_piece, lhs_offset, lhs.storage_conjugate()),
            (rhs_piece, rhs_offset, rhs.storage_conjugate()),
            alpha,
            beta,
        )
    })
}

/// `destination = alpha * op(source) + beta * destination` per logical block
/// that `out` holds, in place, for an owned or lazy-adjoint `source` on the
/// destination's own logical space: BLAS `axpby` / VectorInterface
/// `add!(y, x, α, β)`. `destination_data` is laid out as `out` (the whole
/// payload for [`AllRegions`], one part for a [`symtn_core::PartRegions`]);
/// the source's stored blocks are read from its pieces, one `(buffer, subset)` each.
///
/// Every block is validated before the first element is written. Each block
/// is one strided pass carrying both coefficients, so `beta` is applied once
/// per element; `beta == 0` assigns without reading the destination. A zero
/// `alpha` does not read the source: VectorInterface's `scale(x, 0) =
/// zero(x)`, the destination becoming `beta * destination`.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn oriented_fusion_axpby_into<D, O, S>(
    mut exec: symtn_operations::host_pool::Exec<'_>,
    destination: &BlockStructure,
    out: O,
    destination_data: &mut [D],
    source: FusionOperand<'_>,
    source_data: &[(&[D], S)],
    alpha: D,
    beta: D,
) -> Result<(), OperationError>
where
    D: Copy
        + Add<D, Output = D>
        + Mul<D, Output = D>
        + PartialEq
        + Zero
        + One
        + ConjugateValue
        + Send
        + Sync,
    O: RegionSubset,
    S: RegionSubset,
{
    check_len(out.len(destination.required_len()), destination_data.len())?;
    check_pieces(source, source_data)?;
    validate_oriented_fusion_layout(destination, source)?;
    let mut blocks = Vec::with_capacity(destination.block_count());
    for index in 0..destination.block_count() {
        let destination_block = destination.block(index)?;
        let BlockKey::FusionTree(logical_key) = destination_block.key() else {
            return Err(OperationError::StructureMismatch {
                tensor: "oriented axpby destination",
            });
        };
        let Some(destination_offset) =
            out.locate_block(destination_block.key(), destination_block.offset())
        else {
            continue;
        };
        let storage_block = source
            .storage_space()
            .structure()
            .block(source.storage_block_index(logical_key)?)?;
        let (piece, source_offset) =
            locate_piece(source_data, storage_block, "oriented axpby source piece")?;
        let destination_strides = destination_block
            .strides()
            .iter()
            .map(|&stride| stride_to_isize(stride))
            .collect::<Result<Vec<_>, _>>()?;
        let source_strides = (0..destination_block.shape().len())
            .map(|axis| stride_to_isize(storage_block.strides()[source.storage_axis(axis)?]))
            .collect::<Result<Vec<_>, _>>()?;
        validate_logical_block_shape(source, destination_block.shape(), storage_block.shape())?;
        let destination_offset = offset_to_isize(destination_offset)?;
        let source_offset = offset_to_isize(source_offset)?;
        preflight_scatter_bounds(
            destination_data.len(),
            destination_block.shape(),
            &destination_strides,
            destination_offset,
        )?;
        preflight_scatter_bounds(
            piece.len(),
            destination_block.shape(),
            &source_strides,
            source_offset,
        )?;
        blocks.push((
            piece,
            ScatterBlock {
                shape: destination_block.shape().to_vec(),
                destination_strides,
                source_strides,
                destination_offset,
                source_offset,
            },
        ));
    }
    let mut kernels = StridedHostKernelAdapter::default();
    for (piece, block) in &blocks {
        if alpha.is_zero() {
            symtn_operations::scale_raw_strided_kernel_trusted(
                destination_data,
                &block.shape,
                &block.destination_strides,
                block.destination_offset,
                beta,
            )?;
            continue;
        }
        kernels.tensoradd_strided_checked(
            exec.reborrow(),
            destination_data,
            piece,
            &block.shape,
            &block.destination_strides,
            &block.source_strides,
            block.destination_offset,
            block.source_offset,
            source.storage_conjugate(),
            alpha,
            beta,
        )?;
    }
    Ok(())
}

#[cfg(test)]
/// Quantum-dimension-weighted oriented inner product.
///
/// `sector_weight` supplies `dim(c)` per logical block, as the provider's own
/// `f64` scalar: both the per-block sums and the weighted total accumulate in
/// [`WideScalar::Wide`], so a single-precision payload neither narrows the
/// weight nor sums the products in single precision. The result is narrowed to
/// the payload type once, at the end. For `f64`/`Complex64` `Wide` is the
/// payload type and every step is plain payload arithmetic.
#[doc(hidden)]
pub fn oriented_fusion_inner<D>(
    logical: &BlockStructure,
    lhs: FusionOperand<'_>,
    lhs_data: &[D],
    rhs: FusionOperand<'_>,
    rhs_data: &[D],
    mut sector_weight: impl FnMut(SectorId) -> f64,
) -> Result<D, OperationError>
where
    D: WideScalar,
{
    oriented_fusion_inner_with(logical, lhs, lhs_data, rhs, rhs_data, |sector| {
        Ok::<_, OperationError>(sector_weight(sector))
    })
}

/// Fallible variant of [`oriented_fusion_inner`] for checked providers.
#[doc(hidden)]
pub fn oriented_fusion_inner_with<D, E>(
    logical: &BlockStructure,
    lhs: FusionOperand<'_>,
    lhs_data: &[D],
    rhs: FusionOperand<'_>,
    rhs_data: &[D],
    mut sector_weight: impl FnMut(SectorId) -> Result<f64, E>,
) -> Result<D, E>
where
    D: WideScalar,
    E: From<OperationError>,
{
    check_len(lhs.storage_space().required_len(), lhs_data.len())?;
    check_len(rhs.storage_space().required_len(), rhs_data.len())?;
    validate_oriented_fusion_layout(logical, lhs)?;
    validate_oriented_fusion_layout(logical, rhs)?;
    let mut total = D::Wide::zero();
    for logical_index in 0..logical.block_count() {
        let logical_block = logical.block(logical_index).map_err(OperationError::from)?;
        let BlockKey::FusionTree(logical_key) = logical_block.key() else {
            return Err(OperationError::StructureMismatch {
                tensor: "oriented inner logical layout",
            }
            .into());
        };
        let lhs_block = lhs
            .storage_space()
            .structure()
            .block(lhs.storage_block_index(logical_key)?)
            .map_err(OperationError::from)?;
        let rhs_block = rhs
            .storage_space()
            .structure()
            .block(rhs.storage_block_index(logical_key)?)
            .map_err(OperationError::from)?;
        let lhs_stride = |axis| {
            let storage_axis = lhs.storage_axis(axis)?;
            stride_to_isize(lhs_block.strides()[storage_axis])
        };
        let rhs_stride = |axis| {
            let storage_axis = rhs.storage_axis(axis)?;
            stride_to_isize(rhs_block.strides()[storage_axis])
        };
        let partial = bilinear_raw_strided_kernel_mapped(
            lhs_data,
            rhs_data,
            logical_block.shape(),
            lhs_stride,
            rhs_stride,
            offset_to_isize(lhs_block.offset())?,
            offset_to_isize(rhs_block.offset())?,
            !lhs.storage_conjugate(),
            rhs.storage_conjugate(),
        )?;
        // `coefficient_as_data` then `*`, not `scale_by_coefficient`: for a
        // complex accumulator the former is `partial * (w + 0i)`, the same
        // expression as unwidened `Complex64` arithmetic, so `Complex64`
        // results match it bit for bit — including the signed zeros and
        // non-finite cases where the two forms differ.
        let weight = <D::Wide as RecouplingCoefficientAction<f64>>::coefficient_as_data(
            sector_weight(logical_key.codomain_tree().coupled())?,
        );
        total = total + partial * weight;
    }
    Ok(D::narrow(total))
}

#[cfg(test)]
mod tests;
