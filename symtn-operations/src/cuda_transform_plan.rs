//! Host-side planning for device tree-transform replay: the region triples a
//! Single block lowers to, the two lowerings of a Multi (recoupling) block —
//! recoupled inside the move kernel, or pack → GEMM → scatter — the
//! move-kernel items they lower to, and the keyed
//! cache that owns one uploaded coefficient vector and move table per
//! structure.
//!
//! Pure metadata and bookkeeping: no device, no backend and no tenferro type
//! appears here, so this module compiles — and its tests run — in a CPU-only
//! build. It is kept out of `cuda_transform` precisely so the rules the device
//! executor depends on are executed by CI, which only *checks* the `cuda`
//! feature (the same split `symtn-dense`'s `cuda_region` makes).

use core::any::TypeId;
use std::sync::Weak;

use symtn_dense::{
    CudaMoveItem, CudaMoveKind, CudaRecoupleSources, DenseGemmBatchJob, RECOUPLE_MAX_RANK,
};

use crate::task_view::TreeTransformTaskView;
use crate::{OperationError, TreeTransformBlock};

/// A strided, offset region of a flat device buffer, in element units.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct DeviceRegionSpec {
    pub(crate) dims: Vec<usize>,
    pub(crate) strides: Vec<usize>,
    pub(crate) offset: usize,
}

/// One block, pack column or scatter column lowered to a device region move:
/// the same `dims` on both sides, the axis permutation carried by the
/// destination strides, and the coefficient the move is scaled by.
///
/// `coefficient` is the index of the block's scalar in the structure's
/// coefficient payload for a Single block, and `None` for a pack or scatter
/// column, which the host copies unscaled and the device therefore submits
/// against the context's shared `1`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct DeviceMoveSpec {
    pub(crate) dims: Vec<usize>,
    pub(crate) dst_strides: Vec<usize>,
    pub(crate) src_strides: Vec<usize>,
    pub(crate) dst_offset: usize,
    pub(crate) src_offset: usize,
    pub(crate) coefficient: Option<usize>,
}

/// One Multi block lowered to the host's pack → `Uᵀ` GEMM → scatter sequence.
///
/// `packs` read the source storage into the workspace source column of `job`,
/// `job` multiplies that column block by the transposed recoupling matrix into
/// the workspace destination, and `scatters` write the result columns out.
/// Every offset in `job` addresses the structure-wide workspace the compile-time
/// recoupling plan sized, so the device reuses the plan's own arithmetic
/// instead of re-deriving per-block offsets.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct DeviceRecouplingSpec {
    pub(crate) packs: Vec<DeviceMoveSpec>,
    pub(crate) scatters: Vec<DeviceMoveSpec>,
    pub(crate) job: DenseGemmBatchJob,
    /// Where this block's recoupling matrix starts in the structure's own
    /// coefficient payload.
    ///
    /// The host re-packs the matrices into a dense scratch vector in plan order
    /// and addresses them through `job.rhs_offset`, because its scratch holds
    /// only the converted matrices. The device uploads the *whole* converted
    /// payload — it needs the Single blocks' scalars from it anyway — so the
    /// block's own `coefficient_start` already names its matrix, with its
    /// row-major interior untouched. Re-packing would upload `Σ_b S_b·D_b`
    /// elements a second time for no addressing gain.
    pub(crate) matrix_offset: usize,
}

/// One Multi block recoupled inside the move kernel: every destination tree
/// is one item, `α′·Σ_j U[i, j]·x_j` over the block's source trees.
///
/// Every tree of the block indexes one compact workspace column the same way
/// (the Host's GEMM combines column positions across trees), so `dims` is one
/// mixed radix over that column, the common refinement of every tree's baked
/// pack or scatter role, and each tree keeps its own strides over it: trees
/// of one block live in different coupled blocks, whose strides differ.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct DeviceDirectSpec {
    pub(crate) dims: Vec<usize>,
    /// `(offset, strides)` of each destination tree, row `i` of `U`.
    pub(crate) destinations: Vec<(usize, Vec<usize>)>,
    /// This block's source trees in `DeviceTransformPlan::direct_sources`.
    pub(crate) sources: usize,
    /// Where row 0 of the block's row-major `U[dst][src]` starts in the
    /// structure's coefficient payload.
    pub(crate) matrix_offset: usize,
}

/// The device lowering of one completed structure: its Single blocks, its Multi
/// blocks, and — for the Overwrite destination mode — its inactive destination
/// layouts.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub(crate) struct DeviceTransformPlan {
    pub(crate) moves: Vec<DeviceMoveSpec>,
    /// Multi blocks recoupled inside the move kernel.
    pub(crate) direct: Vec<DeviceDirectSpec>,
    /// The source trees of each `direct` block, by its `sources` index.
    pub(crate) direct_sources: Vec<CudaRecoupleSources>,
    /// Multi blocks recoupled by a GEMM, their workspace columns packed in
    /// order from offset 0.
    pub(crate) recouplings: Vec<DeviceRecouplingSpec>,
    pub(crate) zeros: Vec<DeviceRegionSpec>,
    /// Workspace elements the packs write and the GEMMs read: the buffered
    /// blocks' columns only.
    pub(crate) workspace_source_len: usize,
    /// Workspace elements the GEMMs write and the scatters read.
    pub(crate) workspace_destination_len: usize,
    /// Longest inactive layout, so the zero template is sized once.
    pub(crate) max_zero_len: usize,
}

fn unsupported(message: &'static str) -> OperationError {
    OperationError::UnsupportedDeviceTreeTransform { message }
}

/// Device regions are unsigned: Tenferro's CUDA dot-general rejects a negative
/// view stride, and a baked tree layout never produces one (block strides
/// originate as `usize`). A negative value is therefore a capability boundary,
/// not an expected input.
fn non_negative(values: &[isize], what: &'static str) -> Result<Vec<usize>, OperationError> {
    values
        .iter()
        .map(|value| usize::try_from(*value).map_err(|_| unsupported(what)))
        .collect()
}

fn offset_to_usize(offset: isize) -> Result<usize, OperationError> {
    usize::try_from(offset).map_err(|_| unsupported("device replay requires a non-negative offset"))
}

/// Lowers every Single block of `task` to a device region move and every Multi
/// block either to in-kernel recoupling or, when `buffered` routes it there,
/// to the host's pack → `Uᵀ` → scatter sequence, skipping the
/// zero-extent ones, plus every inactive destination layout to a region the
/// Overwrite destination mode fills with zeros. A block is buffered whatever
/// the price when its trees' baked roles share no divisor chain of the
/// workspace column (so no one radix indexes every tree), or when that radix
/// needs more than `RECOUPLE_MAX_RANK` axes.
///
/// Both modes share one plan: the Accumulate mode simply does not execute the
/// zero fills, exactly as host replay returns before touching inactive layouts
/// when `beta == 1`.
///
/// Every move's `(dims, dst_strides, src_strides)` is the structure's own baked
/// fused layout, which is the canonical stride signature the host normalizer
/// produced at compile time: using it keeps the device's plan-key diversity at
/// the structural minimum instead of one plan per raw block rank. The host
/// bakes a Multi source entry with the packed column as its destination and a
/// Multi destination entry with the packed column as its source
/// (`RawLayoutTable::finish`), so pack and scatter read the same arena the host
/// kernels do rather than a device-local re-derivation.
///
/// `buffered` decides the route of the transform's non-empty Multi blocks at
/// once, from their `[rows, cols, n]` (destination trees, source trees,
/// elements per tree) in plan order, whether each is forced buffered (its
/// trees share no column radix the kernel can walk) and whether every
/// source tree reads the radix's leading axis, the one a warp walks,
/// contiguously: a block's price depends on that and on what else the
/// transform buffers (`CudaRecoupleCosts::buffered_blocks`). A forced block
/// is buffered whatever `buffered` returns for it.
pub(crate) fn compile_device_plan<C: Copy>(
    task: TreeTransformTaskView<'_, C>,
    buffered: impl FnOnce(&[[usize; 3]], &[bool], &[bool]) -> Vec<bool>,
) -> Result<DeviceTransformPlan, OperationError> {
    let layouts = task.layouts();
    let mut moves = Vec::new();
    for block in task.blocks() {
        let TreeTransformBlock::Single {
            dst_layout,
            src_layout,
            coefficient,
        } = *block
        else {
            continue;
        };
        let baked = layouts.role(dst_layout).map_err(|_| {
            unsupported("device tree transform requires a baked fused layout per Single block")
        })?;
        if baked.dims.contains(&0) {
            continue;
        }
        moves.push(DeviceMoveSpec {
            dims: baked.dims.to_vec(),
            dst_strides: non_negative(
                baked.dst_strides,
                "device replay requires non-negative destination strides",
            )?,
            src_strides: non_negative(
                baked.src_strides,
                "device replay requires non-negative source strides",
            )?,
            dst_offset: offset_to_usize(layouts.entry(dst_layout).offset)?,
            src_offset: offset_to_usize(layouts.entry(src_layout).offset)?,
            coefficient: Some(coefficient),
        });
    }

    let recoupling_plan = task.recoupling_plan();
    // The blocks the loop below routes, in its order, with the kernel's
    // column radix of their trees (`None`: buffered whatever the price); a
    // block the loop rejects fails the compile before its route is read.
    let mut shapes: Vec<[usize; 3]> = Vec::new();
    let mut radices: Vec<Option<RadixTrees>> = Vec::new();
    for (block_index, _) in recoupling_plan.entries() {
        let Some(&TreeTransformBlock::Multi {
            dst_layout_start,
            dst_count,
            src_layout_start,
            src_count,
            element_count,
            ..
        }) = task.blocks().get(block_index)
        else {
            continue;
        };
        if element_count == 0 {
            continue;
        }
        let trees = (dst_layout_start..dst_layout_start + dst_count)
            .chain(src_layout_start..src_layout_start + src_count);
        shapes.push([dst_count, src_count, element_count]);
        radices.push(common_radix(task, trees, dst_count, element_count)?);
    }
    let forced: Vec<bool> = radices.iter().map(Option::is_none).collect();
    // Known limit: the flag reads only the leading axis's stride, not its
    // extent, so a contiguous leading axis shorter than a warp still counts
    // as coalesced. The fit tooling records that extent per block (`d0` in
    // `reviews/symtn-2683/fit.py`'s layout log) should a short-axis price be
    // needed; the strided price is fitted without it.
    let contiguous: Vec<bool> = shapes
        .iter()
        .zip(&radices)
        .map(|(&[rows, _, _], radix)| {
            radix.as_ref().is_none_or(|(_, placed)| {
                placed[rows..]
                    .iter()
                    .all(|(_, strides)| strides.first().is_none_or(|&stride| stride == 1))
            })
        })
        .collect();
    let decisions = buffered(&shapes, &forced, &contiguous);
    if decisions.len() != shapes.len() {
        return Err(OperationError::Internal {
            message: "device tree transform route decision has the wrong length",
        });
    }
    let mut routes = decisions.into_iter().zip(radices);
    let mut recouplings = Vec::new();
    let mut direct = Vec::new();
    let mut direct_sources = Vec::new();
    // The buffered blocks' workspace, packed in plan order.
    let (mut source_len, mut destination_len) = (0usize, 0usize);
    for (block_index, job) in recoupling_plan.entries() {
        let block = task
            .blocks()
            .get(block_index)
            .ok_or_else(|| unsupported("device tree transform recoupling plan is out of range"))?;
        let TreeTransformBlock::Multi {
            dst_layout_start,
            dst_count,
            src_layout_start,
            src_count,
            coefficient_start,
            element_count,
            ..
        } = *block
        else {
            return Err(unsupported(
                "device tree transform recoupling plan names a Single block",
            ));
        };
        // The device reuses the plan's offsets, so a plan that disagrees with
        // the block it names would silently read another block's column.
        if job.rows != element_count || job.contracted != src_count || job.cols != dst_count {
            return Err(unsupported(
                "device tree transform recoupling job disagrees with its block",
            ));
        }
        let coefficient_end = src_count
            .checked_mul(dst_count)
            .and_then(|len| coefficient_start.checked_add(len))
            .ok_or(OperationError::ElementCountOverflow)?;
        if coefficient_end > task.coefficient_len() {
            return Err(OperationError::CoefficientCountMismatch {
                expected: coefficient_end,
                actual: task.coefficient_len(),
            });
        }
        if element_count == 0 {
            continue;
        }
        let (buffer, radix) = routes.next().unwrap_or((true, None));
        if !buffer {
            if let Some((dims, mut placed)) = radix {
                let sources = placed.split_off(dst_count);
                direct_sources.push(CudaRecoupleSources {
                    offsets: sources.iter().map(|(offset, _)| *offset).collect(),
                    strides: sources
                        .into_iter()
                        .flat_map(|(_, strides)| strides)
                        .collect(),
                });
                direct.push(DeviceDirectSpec {
                    dims,
                    destinations: placed,
                    sources: direct_sources.len() - 1,
                    matrix_offset: coefficient_start,
                });
                continue;
            }
        }
        let job = DenseGemmBatchJob {
            lhs_offset: source_len,
            dst_offset: destination_len,
            ..*job
        };
        let grow = |len: usize, count: usize| {
            element_count
                .checked_mul(count)
                .and_then(|columns| len.checked_add(columns))
                .ok_or(OperationError::ElementCountOverflow)
        };
        source_len = grow(source_len, src_count)?;
        destination_len = grow(destination_len, dst_count)?;
        let mut packs = Vec::with_capacity(src_count);
        for src_index in 0..src_count {
            let entry = src_layout_start + src_index;
            let column = element_count
                .checked_mul(src_index)
                .and_then(|start| job.lhs_offset.checked_add(start))
                .ok_or(OperationError::ElementCountOverflow)?;
            if let Some(pack) = column_move(task, entry, column, PackDirection::IntoColumn)? {
                packs.push(pack);
            }
        }
        let mut scatters = Vec::with_capacity(dst_count);
        for dst_index in 0..dst_count {
            let entry = dst_layout_start + dst_index;
            let column = element_count
                .checked_mul(dst_index)
                .and_then(|start| job.dst_offset.checked_add(start))
                .ok_or(OperationError::ElementCountOverflow)?;
            if let Some(scatter) = column_move(task, entry, column, PackDirection::OutOfColumn)? {
                scatters.push(scatter);
            }
        }
        recouplings.push(DeviceRecouplingSpec {
            packs,
            scatters,
            job,
            matrix_offset: coefficient_start,
        });
    }

    let mut zeros = Vec::new();
    let mut max_zero_len = 0usize;
    // Each zero region is the inactive entry's compiled one-sided role: the
    // block's element set with extent-1 axes dropped and contiguous runs
    // fused, so equivalent blocks share one zero-fill plan signature.
    for &layout_index in task.inactive_destination_layouts() {
        let (dims, strides) = layouts.inactive_role(layout_index).map_err(|_| {
            unsupported("device tree transform requires a compiled role per inactive layout")
        })?;
        if dims.contains(&0) {
            continue;
        }
        let count = crate::strided::element_count(dims)?;
        max_zero_len = max_zero_len.max(count);
        zeros.push(DeviceRegionSpec {
            dims: dims.to_vec(),
            strides: non_negative(
                strides,
                "device replay requires non-negative destination strides",
            )?,
            offset: offset_to_usize(layouts.entry(layout_index).offset)?,
        });
    }

    Ok(DeviceTransformPlan {
        moves,
        direct,
        direct_sources,
        recouplings,
        zeros,
        workspace_source_len: source_len,
        workspace_destination_len: destination_len,
        max_zero_len,
    })
}

/// The trees `entries` of one Multi block (its `destinations` destination
/// trees first, then its source trees) over one radix of their shared
/// `n`-element workspace column: the radix `dims`, and each tree's
/// `(offset, strides)` over it. The first destination tree's fastest axis
/// leads, so a warp's writes coalesce.
///
/// Each tree's baked role (a scatter's source side, a pack's destination
/// side) addresses the compact column with fused axes; each fused axis is a
/// run of the column's own axes, so the column strides at which any role's
/// axes begin and end all lie on one chain of divisors of `n`, and the chain
/// refines every role at once. `None` when that does not hold or the radix
/// is wider than the kernel indexes; the block is then buffered.
fn common_radix<C: Copy>(
    task: TreeTransformTaskView<'_, C>,
    entries: impl Iterator<Item = usize>,
    destinations: usize,
    n: usize,
) -> Result<Option<RadixTrees>, OperationError> {
    let layouts = task.layouts();
    // Per tree: its offset and its axes in increasing column stride.
    let mut trees: Vec<(usize, Vec<ColumnAxis>)> = Vec::new();
    let mut bounds = vec![1usize, n];
    for (index, entry) in entries.enumerate() {
        let baked = layouts.role(entry).map_err(|_| {
            unsupported("device tree transform requires a baked fused layout per recoupling column")
        })?;
        let what = "device replay requires non-negative strides";
        let (memory, column) = if index < destinations {
            (
                non_negative(baked.dst_strides, what)?,
                non_negative(baked.src_strides, what)?,
            )
        } else {
            (
                non_negative(baked.src_strides, what)?,
                non_negative(baked.dst_strides, what)?,
            )
        };
        let mut axes: Vec<ColumnAxis> = (0..baked.dims.len())
            .filter(|&r| baked.dims[r] > 1)
            .map(|r| (column[r], baked.dims[r], memory[r]))
            .collect();
        axes.sort_unstable();
        let mut expect = 1usize;
        for &(stride, extent, _) in &axes {
            if stride != expect {
                return Ok(None);
            }
            expect = expect
                .checked_mul(extent)
                .ok_or(OperationError::ElementCountOverflow)?;
            bounds.push(stride);
        }
        if expect != n {
            return Ok(None);
        }
        trees.push((offset_to_usize(layouts.entry(entry).offset)?, axes));
    }
    bounds.sort_unstable();
    bounds.dedup();
    if bounds.windows(2).any(|pair| pair[1] % pair[0] != 0) {
        return Ok(None);
    }
    // The refined axes `[bounds[m], bounds[m + 1])` of the column, and each
    // tree's memory stride along them.
    let refined = bounds.len() - 1;
    let dims: Vec<usize> = bounds.windows(2).map(|pair| pair[1] / pair[0]).collect();
    // Each refined axis lies inside the tree's axis starting at or below it;
    // a compact role starts at column stride 1, so one always does.
    let strides: Option<Vec<Vec<usize>>> = trees
        .iter()
        .map(|(_, axes)| {
            (0..refined)
                .map(|m| {
                    let at = bounds[m];
                    let &(start, _, memory) =
                        axes.iter().rev().find(|(start, _, _)| *start <= at)?;
                    memory.checked_mul(at / start)
                })
                .collect()
        })
        .collect();
    let Some(strides) = strides else {
        return Ok(None);
    };
    // Destination-fastest first, then fuse neighbours every tree steps
    // through contiguously.
    let mut order: Vec<usize> = (0..refined).collect();
    if let Some(first) = strides.first() {
        order.sort_by_key(|&m| first[m]);
    }
    let mut kept: Vec<usize> = Vec::with_capacity(refined);
    let mut fused_dims: Vec<usize> = Vec::with_capacity(refined);
    for &m in &order {
        if let (Some(&last), Some(extent)) = (kept.last(), fused_dims.last_mut()) {
            if strides
                .iter()
                .all(|tree| tree[last].checked_mul(*extent) == Some(tree[m]))
            {
                *extent *= dims[m];
                continue;
            }
        }
        kept.push(m);
        fused_dims.push(dims[m]);
    }
    if kept.len() > RECOUPLE_MAX_RANK {
        return Ok(None);
    }
    let placed = trees
        .iter()
        .zip(&strides)
        .map(|((offset, _), tree)| (*offset, kept.iter().map(|&m| tree[m]).collect()))
        .collect();
    Ok(Some((fused_dims, placed)))
}

/// One axis of a tree's role: (column stride, extent, memory stride).
type ColumnAxis = (usize, usize, usize);

/// A radix over a block's workspace column and every tree's
/// `(offset, strides)` over it.
type RadixTrees = (Vec<usize>, Vec<(usize, Vec<usize>)>);

/// Which side of a pack/scatter move the compact workspace column is on.
#[derive(Clone, Copy, Eq, PartialEq)]
enum PackDirection {
    /// Pack: block storage → workspace column.
    IntoColumn,
    /// Scatter: workspace column → block storage.
    OutOfColumn,
}

/// Lowers one Multi layout entry to the region move between its block storage
/// and its compact workspace column at `column`.
///
/// `None` for a zero-extent entry, which addresses nothing and is never
/// submitted — the host's `shape.contains(&0)` rule.
fn column_move<C: Copy>(
    task: TreeTransformTaskView<'_, C>,
    entry: usize,
    column: usize,
    direction: PackDirection,
) -> Result<Option<DeviceMoveSpec>, OperationError> {
    let layouts = task.layouts();
    let baked = layouts.role(entry).map_err(|_| {
        unsupported("device tree transform requires a baked fused layout per recoupling column")
    })?;
    if baked.dims.contains(&0) {
        return Ok(None);
    }
    let dims = baked.dims.to_vec();
    let dst_strides = non_negative(
        baked.dst_strides,
        "device replay requires non-negative destination strides",
    )?;
    let src_strides = non_negative(
        baked.src_strides,
        "device replay requires non-negative source strides",
    )?;
    let block_offset = offset_to_usize(layouts.entry(entry).offset)?;
    let (dst_offset, src_offset) = match direction {
        PackDirection::IntoColumn => (column, block_offset),
        PackDirection::OutOfColumn => (block_offset, column),
    };
    Ok(Some(DeviceMoveSpec {
        dims,
        dst_strides,
        src_strides,
        dst_offset,
        src_offset,
        // Host packs and scatters copy unscaled (`T::one()`); the block's own
        // coefficients are the recoupling matrix the GEMM applies.
        coefficient: None,
    }))
}

/// How a Single block's structural coefficient acts in the payload dtype.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum SingleCoefficient {
    /// Zero in the payload dtype: the block becomes `β·dst` without reading
    /// its source, as the Host's `scale(x, 0)`.
    Zero,
    /// Exactly one in the payload dtype: the Host's bit-exact unscaled copy.
    Unit,
    /// Any other value, read from the uploaded coefficient payload.
    Scaled,
}

/// The move-kernel items of `plan`, in two waves: every in-kernel
/// recoupling (first: each element reads every source tree of its block, the
/// heaviest work of the launch), Single move, zero fill and recoupling pack,
/// then every recoupling scatter, which must wait for the recoupling GEMMs
/// between the waves. Recouple items index `plan.direct_sources`.
///
/// `single` classifies a Single block's coefficient (by its payload index)
/// in the payload dtype; `theta` gives the real-lane bits of θ for the
/// destination block at an offset, if the caller scales it. Packs copy
/// unscaled, as the Host packs; scatters carry the caller scale and θ, as
/// the Host scatters, and so do in-kernel recouplings; the storage
/// conjugation rides the source read of every Single move, pack and
/// in-kernel recoupling, never a scatter (the pack already applied it).
pub(crate) fn move_waves(
    plan: &DeviceTransformPlan,
    conjugate: bool,
    single: impl Fn(usize) -> SingleCoefficient,
    theta: impl Fn(usize) -> Option<u64>,
) -> [Vec<CudaMoveItem>; 2] {
    let item = |spec: &DeviceMoveSpec, kind, coefficient, theta_bits, conjugate| CudaMoveItem {
        kind,
        dims: spec.dims.clone(),
        dst_strides: spec.dst_strides.clone(),
        src_strides: spec.src_strides.clone(),
        dst_offset: spec.dst_offset,
        src_offset: spec.src_offset,
        coefficient,
        theta_bits,
        conjugate,
        sources: None,
    };
    let rows: usize = plan
        .direct
        .iter()
        .map(|block| block.destinations.len())
        .sum();
    let mut first = Vec::with_capacity(rows + plan.moves.len() + plan.zeros.len());
    for block in &plan.direct {
        let cols = plan.direct_sources[block.sources].offsets.len();
        for (row, (offset, strides)) in block.destinations.iter().enumerate() {
            first.push(CudaMoveItem {
                kind: CudaMoveKind::Recouple,
                dims: block.dims.clone(),
                dst_strides: strides.clone(),
                src_strides: Vec::new(),
                dst_offset: *offset,
                src_offset: 0,
                coefficient: Some(block.matrix_offset + row * cols),
                theta_bits: theta(*offset),
                conjugate,
                sources: Some(block.sources),
            });
        }
    }
    for spec in &plan.moves {
        let class = spec.coefficient.map_or(SingleCoefficient::Unit, &single);
        first.push(match class {
            SingleCoefficient::Zero => item(spec, CudaMoveKind::Zero, None, None, false),
            SingleCoefficient::Unit => item(
                spec,
                CudaMoveKind::Move,
                None,
                theta(spec.dst_offset),
                conjugate,
            ),
            SingleCoefficient::Scaled => item(
                spec,
                CudaMoveKind::Move,
                spec.coefficient,
                theta(spec.dst_offset),
                conjugate,
            ),
        });
    }
    for zero in &plan.zeros {
        first.push(CudaMoveItem {
            kind: CudaMoveKind::Zero,
            dims: zero.dims.clone(),
            dst_strides: zero.strides.clone(),
            src_strides: vec![0; zero.dims.len()],
            dst_offset: zero.offset,
            src_offset: 0,
            coefficient: None,
            theta_bits: None,
            conjugate: false,
            sources: None,
        });
    }
    let mut second = Vec::new();
    for recoupling in &plan.recouplings {
        for pack in &recoupling.packs {
            first.push(item(pack, CudaMoveKind::Pack, None, None, conjugate));
        }
        for scatter in &recoupling.scatters {
            second.push(item(
                scatter,
                CudaMoveKind::Scatter,
                None,
                theta(scatter.dst_offset),
                false,
            ));
        }
    }
    [first, second]
}

/// Identity of device state prepared for one completed structure.
///
/// The `Weak` is the replay core's identity marker, shared by every handle
/// bound to that core, so all Runtimes replaying one process-global
/// transformer reuse one preparation each. An entry whose core has been
/// evicted from the completed-transformer cache and dropped by every holder
/// is unreachable rather than stale: the key can never match a different
/// core, and the dead entry is purged on the next miss.
///
/// `scales` is the θ list of the replay, as `(destination block offset,
/// payload bit pattern of θ)`: θ is baked into the move table per item, so
/// replays with different θ lists are different entries. The plain transform
/// has an empty list.
#[derive(Clone, Debug)]
pub(crate) struct StructureKey {
    pub(crate) structure: Weak<()>,
    pub(crate) scalar: TypeId,
    pub(crate) context: u64,
    pub(crate) scales: Vec<(usize, [u64; 2])>,
}

impl StructureKey {
    fn matches(&self, other: &Self) -> bool {
        self.matches_unscaled(other) && self.scales == other.scales
    }

    /// Equal structure, dtype and context, whatever the θ lists.
    pub(crate) fn matches_unscaled(&self, other: &Self) -> bool {
        self.scalar == other.scalar
            && self.context == other.context
            && Weak::ptr_eq(&self.structure, &other.structure)
    }
}

struct CacheEntry<V> {
    key: StructureKey,
    bytes: usize,
    own_bytes: usize,
    host_bytes: usize,
    value: V,
}

/// Entries a [`PreparedDeviceCache`] keeps by default, whatever the byte budget
/// allows.
///
/// A byte budget alone bounds the device memory but not the entry count, so a
/// replay alternating thousands of tiny structures would grow the cache without
/// limit. The host completed-transformer cache is byte-bounded only, so this
/// count is a device-side bound of its own. A workload alternating more than 256 transformers on one device
/// re-uploads the excess per replay; for large transformers the byte budget,
/// not this count, is the binding limit.
pub(crate) const DEFAULT_STRUCTURE_CACHE_ENTRIES: usize = 256;

/// A cached value's payload that other entries may hold too, charged once.
pub(crate) trait SharedPayload {
    /// The address of the payload this value holds, if any. Every holder keeps
    /// the payload alive, so two live values report equal addresses exactly
    /// when they hold one payload.
    fn shared_payload(&self) -> Option<*const ()> {
        None
    }

    /// Host heap the value keeps beside its device state (its lowering),
    /// recorded once at insertion. Reported, never budgeted: the budget bounds
    /// device bytes.
    fn host_bytes(&self) -> usize {
        0
    }

    /// Device bytes the value holds alone (its move table), recorded once at
    /// insertion and always charged to its own entry.
    fn own_device_bytes(&self) -> usize {
        0
    }
}

/// Small LRU cache of per-structure device state, bounded by retained bytes and
/// by an entry count (see [`DEFAULT_STRUCTURE_CACHE_ENTRIES`]).
///
/// Ownership is singular: the cached values are the only holders of that
/// device state, and dropping the last entry holding a payload frees it. A
/// payload held by several entries ([`SharedPayload`]) is charged to exactly
/// one of them, so the reported bytes are unique device bytes and the budget
/// binds on them; the charge moves to a remaining holder when its entry
/// leaves. Bytes are reported so the owner of the device memory budget can
/// charge them.
pub(crate) struct PreparedDeviceCache<V> {
    entries: Vec<CacheEntry<V>>,
    budget_bytes: usize,
    max_entries: usize,
    bytes: usize,
    host_bytes: usize,
}

impl<V: SharedPayload> PreparedDeviceCache<V> {
    pub(crate) fn new(budget_bytes: usize, max_entries: usize) -> Self {
        Self {
            entries: Vec::new(),
            budget_bytes,
            max_entries,
            bytes: 0,
            host_bytes: 0,
        }
    }

    pub(crate) fn retained_bytes(&self) -> usize {
        self.bytes
    }

    /// Host heap of every held value, as [`SharedPayload::host_bytes`]
    /// reported it at insertion, plus the entry list itself.
    pub(crate) fn retained_host_bytes(&self) -> usize {
        self.entries
            .capacity()
            .saturating_mul(std::mem::size_of::<CacheEntry<V>>())
            .saturating_add(self.host_bytes)
    }

    pub(crate) fn entry_count(&self) -> usize {
        self.entries.len()
    }

    /// Where `key` sits, without changing the recency order.
    ///
    /// A replay resolves its entry once through this and then holds the index,
    /// so the key scan happens at most once per replay rather than once per
    /// thing the replay needs from the entry. The scan is bounded by the entry
    /// cap; a map keyed on `Weak::as_ptr` would be sound too — a live `Weak`
    /// pins its allocation, so the address cannot be reused while the entry
    /// exists — and is the shape to reach for if the cap ever grows enough for
    /// the scan to matter.
    pub(crate) fn position(&self, key: &StructureKey) -> Option<usize> {
        self.position_by(|stored| stored.matches(key))
    }

    /// The first entry whose key satisfies `matches`, without changing the
    /// recency order: a lookup that compares a borrowed θ list in place
    /// rather than building a key for it.
    pub(crate) fn position_by(&self, matches: impl Fn(&StructureKey) -> bool) -> Option<usize> {
        self.entries.iter().position(|entry| matches(&entry.key))
    }

    /// The first entry whose key and value satisfy `matches`, without
    /// changing the recency order.
    pub(crate) fn position_by_entry(
        &self,
        matches: impl Fn(&StructureKey, &V) -> bool,
    ) -> Option<usize> {
        self.entries
            .iter()
            .position(|entry| matches(&entry.key, &entry.value))
    }

    /// Drops the least-recently-used entry, if any.
    pub(crate) fn evict_oldest(&mut self) {
        if !self.entries.is_empty() {
            self.remove(0);
        }
    }

    /// The entry at `index`, without changing the recency order.
    pub(crate) fn at(&self, index: usize) -> Option<&V> {
        self.entries.get(index).map(|entry| &entry.value)
    }

    /// The entry at `index`, promoted to most-recently-used.
    pub(crate) fn touch(&mut self, index: usize) -> Option<&V> {
        if index >= self.entries.len() {
            return None;
        }
        let entry = self.entries.remove(index);
        self.entries.push(entry);
        self.entries.last().map(|entry| &entry.value)
    }

    /// The entry for `key`, promoted to most-recently-used.
    #[cfg(test)]
    pub(crate) fn get(&mut self, key: &StructureKey) -> Option<&V> {
        let index = self.position(key)?;
        self.touch(index)
    }

    /// Drops every entry whose structure no longer exists.
    pub(crate) fn purge_dead(&mut self) {
        let mut index = 0;
        while index < self.entries.len() {
            if self.entries[index].key.structure.strong_count() > 0 {
                index += 1;
            } else {
                self.remove(index);
            }
        }
    }

    /// Removes the entry at `index`. Its charge moves to another holder of
    /// its payload if one remains, and is released otherwise.
    fn remove(&mut self, index: usize) {
        let removed = self.entries.remove(index);
        self.host_bytes = self.host_bytes.saturating_sub(removed.host_bytes);
        self.bytes = self.bytes.saturating_sub(removed.own_bytes);
        if removed.bytes == 0 {
            return;
        }
        let payload = removed.value.shared_payload();
        match self
            .entries
            .iter_mut()
            .find(|entry| payload.is_some() && entry.value.shared_payload() == payload)
        {
            Some(holder) => holder.bytes = removed.bytes,
            None => self.bytes = self.bytes.saturating_sub(removed.bytes),
        }
    }

    /// Inserts `value` as most-recently-used, evicting least-recently-used
    /// entries while the cache is over budget. `bytes` is the size of the
    /// value's shared payload, charged unless another entry already holds the
    /// same payload; [`SharedPayload::own_device_bytes`] is always charged.
    ///
    /// The new entry is never evicted, even when it alone exceeds the budget:
    /// the budget bounds *reuse*, and refusing to keep the structure currently
    /// being replayed would only force an upload per replay.
    pub(crate) fn insert(&mut self, key: StructureKey, value: V, bytes: usize) {
        self.purge_dead();
        let payload = value.shared_payload();
        let held = payload.is_some()
            && self
                .entries
                .iter()
                .any(|entry| entry.value.shared_payload() == payload);
        let bytes = if held { 0 } else { bytes };
        let host_bytes = value.host_bytes();
        let own_bytes = value.own_device_bytes();
        self.entries.push(CacheEntry {
            key,
            bytes,
            own_bytes,
            host_bytes,
            value,
        });
        self.bytes = self.bytes.saturating_add(bytes).saturating_add(own_bytes);
        self.host_bytes = self.host_bytes.saturating_add(host_bytes);
        while (self.bytes > self.budget_bytes || self.entries.len() > self.max_entries)
            && self.entries.len() > 1
        {
            self.remove(0);
        }
    }

    /// Every value prepared on context `context`.
    pub(crate) fn values_on(&self, context: u64) -> impl Iterator<Item = &V> {
        self.entries
            .iter()
            .filter(move |entry| entry.key.context == context)
            .map(|entry| &entry.value)
    }
}

#[cfg(test)]
mod tests;
