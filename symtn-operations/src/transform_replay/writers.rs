//! The destination writes of a replay, one per item kind, for the
//! initialized destination (`T = D`) and the owned uninitialized one
//! (`T = MaybeUninit<D>`): every replay phase writes through these.

use super::lanes::for_each_box;
use super::*;
use crate::transform_structure::TreeTransformDirectItem;

/// The parts of a completed transform every writer and worker reads: shared
/// by reference only, so workers need no bound on the coefficient type beyond
/// `Sync`.
#[derive(Clone, Copy)]
pub(super) struct ReplayParts<'a, C> {
    pub layouts: &'a TreeTransformLayoutTable,
    pub blocks: &'a [TreeTransformBlock],
    pub single_coefficients: &'a [C],
    pub storage_conjugate: bool,
}

impl<'a, C: Copy> ReplayParts<'a, C> {
    pub fn new(task: TreeTransformTaskView<'a, C>) -> Self {
        Self {
            layouts: task.layouts(),
            blocks: task.blocks(),
            single_coefficients: task.single_coefficients(),
            storage_conjugate: task.storage_conjugate(),
        }
    }
}

/// The `(dst_layout, src_layout, coefficient)` of the Single block `item`
/// names.
pub(super) fn scheduled_single(
    blocks: &[TreeTransformBlock],
    item: u32,
) -> Result<(usize, usize, usize), OperationError> {
    match blocks.get(item as usize) {
        Some(&TreeTransformBlock::Single {
            dst_layout,
            src_layout,
            coefficient,
        }) => Ok((dst_layout, src_layout, coefficient)),
        _ => Err(OperationError::InvalidArgument {
            message: "tree transform direct item names a non-Single block",
        }),
    }
}

/// An inactive layout's one-sided role, as a baked layout against the
/// compiled zero source strides (its source is one zero element).
pub(super) fn inactive_role(
    layouts: &TreeTransformLayoutTable,
    layout: usize,
) -> Result<crate::BakedFusedLayout<'_>, OperationError> {
    let (dims, strides) = layouts.inactive_role(layout)?;
    let zeros = layouts.zero_src_strides(dims.len())?;
    Ok(crate::BakedFusedLayout::from_compiled_normalized_slices(
        dims, strides, zeros, None,
    ))
}

/// One tile of a lane's rows of a scatter role: the role's index rows
/// `rows`, and the destination's scale, resolved once per lane and group.
pub(super) struct TileRows<D> {
    pub rows: core::ops::Range<usize>,
    pub alpha: D,
}

/// Writes the destination items of a replay into a destination of `T`.
/// `dst` starts at destination element `dst_start`; each item is written
/// whole on its compiled path (its plan when `gate` admits it on `exec`). A writer is
/// shared by every worker of a replay split; each worker brings its own
/// [`Self::Kernels`], traversal scratch and gate.
pub(super) trait DestinationWriter<T, D>: Sync {
    /// One worker's kernel adapter state.
    type Kernels: Send + Sync;

    /// Whether the destination is uninitialized memory this replay writes
    /// for the first time (an owned output), not a caller-provided one.
    const FIRST_TOUCH: bool;

    /// Whether this call logically reads each output before updating it.
    fn reads_destination(&self) -> bool {
        false
    }

    fn replays_plans(&self) -> bool {
        false
    }

    /// A fresh worker's kernel state.
    fn kernels(&self) -> Self::Kernels;

    /// The write of direct item `item` from the replayed source `src` (one
    /// member's, in a member replay): the whole item on its compiled path
    /// when `rows` is `None`, else only the index rows `rows` of its role,
    /// box by box ([`super::lanes::for_each_box`]) on the strided kernel,
    /// without consulting `gate`.
    ///
    /// Each writer forces inlining into the item loops in `batched.rs` and
    /// `chunk.rs`: measured owned permutes pay visible per-item call overhead
    /// when the compiler leaves the writer out of line.
    #[allow(clippy::too_many_arguments)]
    fn direct(
        &self,
        kernels: &mut Self::Kernels,
        zero_strides: &mut Vec<isize>,
        item: TreeTransformDirectItem,
        src: &[D],
        dst: &mut [T],
        dst_start: isize,
        exec: Exec<'_>,
        gate: &mut LeafGate<'_>,
        index: &mut [usize],
        rows: Option<core::ops::Range<usize>>,
    ) -> Result<(), OperationError>;

    /// The scale of destination layout `dst_layout`'s scatter.
    fn alpha(&self, dst_layout: usize) -> D;

    /// The scatter of destination layout `dst_layout` from `packed`, whose
    /// column starts at `packed_offset`: the whole role on its compiled
    /// path when `tile` is `None`, else only the tile's rows, whose first is
    /// at `packed_offset`, box by box on the strided kernel at the tile's
    /// scale, without consulting `gate`.
    #[allow(clippy::too_many_arguments)]
    fn scatter(
        &self,
        kernels: &mut Self::Kernels,
        zero_strides: &mut Vec<isize>,
        dst_layout: usize,
        packed: &[D],
        packed_offset: usize,
        dst: &mut [T],
        dst_start: isize,
        exec: Exec<'_>,
        gate: &mut LeafGate<'_>,
        index: &mut [usize],
        tile: Option<TileRows<D>>,
    ) -> Result<(), OperationError>;
}

/// The initialized replay's writes: `alpha` (with its destination scales)
/// and the destination mode.
pub(super) struct InitializedWriter<'a, A, D, C> {
    pub prototype: A,
    pub task: ReplayParts<'a, C>,
    pub alpha: DestinationAlpha<'a, D, C>,
    pub mode: DestinationMode<D>,
}

impl<A, D, C> DestinationWriter<D, D> for InitializedWriter<'_, A, D, C>
where
    A: HostKernelAdapter<D> + Clone + Send + Sync,
    D: DenseRecouplingScalar + RecouplingCoefficientAction<C> + ConjugateValue,
    C: Copy + Sync,
{
    type Kernels = A;
    const FIRST_TOUCH: bool = false;

    fn reads_destination(&self) -> bool {
        matches!(self.mode, DestinationMode::Axpby(beta) if !beta.is_zero())
    }

    fn replays_plans(&self) -> bool {
        self.mode.overwrites() && self.prototype.replays_plans()
    }

    fn kernels(&self) -> A {
        self.prototype.clone()
    }

    // Measured per-item call overhead requires inlining into serial and leaf loops.
    #[inline(always)]
    fn direct(
        &self,
        kernels: &mut A,
        zero_strides: &mut Vec<isize>,
        item: TreeTransformDirectItem,
        src: &[D],
        dst: &mut [D],
        dst_start: isize,
        exec: Exec<'_>,
        gate: &mut LeafGate<'_>,
        index: &mut [usize],
        rows: Option<core::ops::Range<usize>>,
    ) -> Result<(), OperationError> {
        if let Some(rows) = rows {
            return self.direct_rows(
                kernels,
                zero_strides,
                item,
                src,
                dst,
                dst_start,
                exec,
                index,
                rows,
            );
        }
        let layouts = self.task.layouts;
        match item {
            TreeTransformDirectItem::Inactive { layout, .. } => {
                let role = inactive_role(layouts, layout)?;
                let offset = layouts.entry(layout).offset - dst_start;
                match self.mode {
                    DestinationMode::Axpby(beta) if beta.is_one() => Ok(()),
                    DestinationMode::Axpby(beta) => kernels.scale_strided(
                        exec,
                        dst,
                        role.dims(),
                        role.dst_strides(),
                        offset,
                        beta,
                    ),
                    DestinationMode::Overwrite => kernels.copy_scale_strided_baked(
                        exec,
                        dst,
                        &[D::zero()],
                        role.dims(),
                        role.dst_strides(),
                        role.src_strides(),
                        offset,
                        0,
                        false,
                        D::one(),
                        Some(role),
                        Some(index),
                    ),
                }
            }
            TreeTransformDirectItem::Single { block, .. } => {
                let (dst_layout, src_layout, coefficient) =
                    scheduled_single(self.task.blocks, block)?;
                let coefficient = self.task.single_coefficients[coefficient];
                let alpha = self.alpha.at(layouts.entry(dst_layout).offset);
                tree_transform_single_on_token(
                    exec,
                    gate,
                    kernels,
                    zero_strides,
                    Some(index),
                    layouts,
                    dst_layout,
                    src_layout,
                    coefficient,
                    self.task.storage_conjugate,
                    dst,
                    dst_start,
                    src,
                    alpha,
                    self.mode,
                )
            }
        }
    }

    fn alpha(&self, dst_layout: usize) -> D {
        self.alpha.at(self.task.layouts.entry(dst_layout).offset)
    }

    fn scatter(
        &self,
        kernels: &mut A,
        zero_strides: &mut Vec<isize>,
        dst_layout: usize,
        packed: &[D],
        packed_offset: usize,
        dst: &mut [D],
        dst_start: isize,
        mut exec: Exec<'_>,
        gate: &mut LeafGate<'_>,
        index: &mut [usize],
        tile: Option<TileRows<D>>,
    ) -> Result<(), OperationError> {
        let layouts = self.task.layouts;
        let offset = layouts.entry(dst_layout).offset;
        if let Some(TileRows { rows, alpha }) = tile {
            let base = offset_to_isize(packed_offset)? - rows.start as isize;
            return for_each_box(layouts.role(dst_layout)?, rows, |part, dst_shift, shift| {
                scatter_role(
                    exec.reborrow(),
                    kernels,
                    zero_strides,
                    Some(&mut *index),
                    part,
                    offset - dst_start + dst_shift,
                    packed,
                    base + shift,
                    dst,
                    alpha,
                    self.mode,
                )
            });
        }
        let alpha = self.alpha.at(offset);
        scatter_column_on_token(
            exec,
            gate,
            kernels,
            zero_strides,
            Some(index),
            layouts,
            dst_layout,
            packed,
            packed_offset,
            dst,
            dst_start,
            alpha,
            self.mode,
        )
    }
}

/// The owned writer's writes into uninitialized memory: `alpha` and the
/// overwrite mode; every element its items address is written once.
pub(super) struct OwnedWriter<'a, D, C> {
    pub task: ReplayParts<'a, C>,
    pub alpha: D,
}

impl<D, C> DestinationWriter<MaybeUninit<D>, D> for OwnedWriter<'_, D, C>
where
    D: DenseRecouplingScalar + RecouplingCoefficientAction<C> + ConjugateValue,
    C: Copy + Sync,
{
    type Kernels = ();
    const FIRST_TOUCH: bool = true;

    fn replays_plans(&self) -> bool {
        true
    }

    fn kernels(&self) {}

    // Measured per-item call overhead requires inlining into serial and leaf loops.
    #[inline(always)]
    fn direct(
        &self,
        _: &mut (),
        _: &mut Vec<isize>,
        item: TreeTransformDirectItem,
        src: &[D],
        dst: &mut [MaybeUninit<D>],
        dst_start: isize,
        exec: Exec<'_>,
        gate: &mut LeafGate<'_>,
        index: &mut [usize],
        rows: Option<core::ops::Range<usize>>,
    ) -> Result<(), OperationError> {
        if let Some(rows) = rows {
            return self.direct_rows(item, src, dst, dst_start, index, rows);
        }
        let layouts = self.task.layouts;
        match item {
            TreeTransformDirectItem::Inactive { layout, .. } => {
                let role = inactive_role(layouts, layout)?;
                let index =
                    index
                        .get_mut(..role.dims().len())
                        .ok_or(OperationError::InvalidArgument {
                            message: "fused traversal scratch is shorter than the normalized rank",
                        })?;
                span::<Uninit, _, D>(
                    dst,
                    &[D::zero()],
                    role,
                    layouts.entry(layout).offset - dst_start,
                    0,
                    index,
                    &Write(|value: D| value),
                );
                Ok(())
            }
            TreeTransformDirectItem::Single { block, .. } => {
                let (dst_layout, src_layout, coefficient) =
                    scheduled_single(self.task.blocks, block)?;
                let role = layouts.role(dst_layout)?;
                let elements = layouts.entry(dst_layout).element_count;
                let scale =
                    TransformScale::new(self.alpha, self.task.single_coefficients[coefficient]);
                with_transform_map!(D, scale, self.task.storage_conjugate, |map| {
                    write_role_uninit(
                        exec,
                        gate,
                        role,
                        elements,
                        dst,
                        src,
                        layouts.entry(dst_layout).offset - dst_start,
                        layouts.entry(src_layout).offset,
                        index,
                        map,
                    )
                })
            }
        }
    }

    fn alpha(&self, _: usize) -> D {
        self.alpha
    }

    fn scatter(
        &self,
        _: &mut (),
        _: &mut Vec<isize>,
        dst_layout: usize,
        packed: &[D],
        packed_offset: usize,
        dst: &mut [MaybeUninit<D>],
        dst_start: isize,
        exec: Exec<'_>,
        gate: &mut LeafGate<'_>,
        index: &mut [usize],
        tile: Option<TileRows<D>>,
    ) -> Result<(), OperationError> {
        let layouts = self.task.layouts;
        let role = layouts.role(dst_layout)?;
        if let Some(TileRows { rows, alpha }) = tile {
            let offset = layouts.entry(dst_layout).offset - dst_start;
            let base = offset_to_isize(packed_offset)? - rows.start as isize;
            // As below: a zero scale writes exact zeros.
            return with_payload_map!(D, alpha, false, |map| {
                for_each_box(role, rows, |part, dst_shift, shift| {
                    span::<Uninit, _, D>(
                        dst,
                        packed,
                        part,
                        offset + dst_shift,
                        base + shift,
                        box_index(index, &part)?,
                        &Write(&map),
                    );
                    Ok(())
                })
            });
        }
        let elements = layouts.entry(dst_layout).element_count;
        // A zero alpha gives an exact zero even where the recoupling GEMM
        // left a NaN in `packed`, as TensorKit's scatter `tensoradd!` does.
        with_payload_map!(D, self.alpha, false, |map| {
            write_role_uninit(
                exec,
                gate,
                role,
                elements,
                dst,
                packed,
                layouts.entry(dst_layout).offset - dst_start,
                offset_to_isize(packed_offset)?,
                index,
                map,
            )
        })
    }
}

/// The fused-index scratch of `layout`'s rank.
pub(super) fn box_index<'i>(
    index: &'i mut [usize],
    layout: &crate::BakedFusedLayout<'_>,
) -> Result<&'i mut [usize], OperationError> {
    index
        .get_mut(..layout.dims().len())
        .ok_or(OperationError::InvalidArgument {
            message: "fused traversal scratch is shorter than the normalized rank",
        })
}

impl<A, D, C> InitializedWriter<'_, A, D, C>
where
    A: HostKernelAdapter<D> + Clone + Send + Sync,
    D: DenseRecouplingScalar + RecouplingCoefficientAction<C> + ConjugateValue,
    C: Copy + Sync,
{
    /// [`DestinationWriter::direct`] of the index rows `rows` of `item`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn direct_rows(
        &self,
        kernels: &mut A,
        zero_strides: &mut Vec<isize>,
        item: TreeTransformDirectItem,
        src: &[D],
        dst: &mut [D],
        dst_start: isize,
        mut exec: Exec<'_>,
        index: &mut [usize],
        rows: core::ops::Range<usize>,
    ) -> Result<(), OperationError> {
        let layouts = self.task.layouts;
        match item {
            TreeTransformDirectItem::Inactive { layout, .. } => {
                let role = inactive_role(layouts, layout)?;
                let offset = layouts.entry(layout).offset - dst_start;
                match self.mode {
                    DestinationMode::Axpby(beta) if beta.is_one() => Ok(()),
                    DestinationMode::Axpby(beta) => for_each_box(role, rows, |part, shift, _| {
                        kernels.scale_strided(
                            exec.reborrow(),
                            dst,
                            part.dims(),
                            part.dst_strides(),
                            offset + shift,
                            beta,
                        )
                    }),
                    DestinationMode::Overwrite => for_each_box(role, rows, |part, shift, _| {
                        kernels.copy_scale_strided_baked(
                            exec.reborrow(),
                            dst,
                            &[D::zero()],
                            part.dims(),
                            part.dst_strides(),
                            part.src_strides(),
                            offset + shift,
                            0,
                            false,
                            D::one(),
                            Some(part),
                            Some(&mut *index),
                        )
                    }),
                }
            }
            TreeTransformDirectItem::Single { block, .. } => {
                let (dst_layout, src_layout, coefficient) =
                    scheduled_single(self.task.blocks, block)?;
                let coefficient = self.task.single_coefficients[coefficient];
                let dst_offset = layouts.entry(dst_layout).offset;
                let scale = TransformScale::new(self.alpha.at(dst_offset), coefficient);
                let (dst_offset, src_offset) =
                    (dst_offset - dst_start, layouts.entry(src_layout).offset);
                let beta = match self.mode {
                    DestinationMode::Axpby(beta) => Some(beta),
                    DestinationMode::Overwrite => None,
                };
                for_each_box(
                    layouts.role(dst_layout)?,
                    rows,
                    |part, dst_shift, src_shift| {
                        kernels.transform_strided_baked(
                            exec.reborrow(),
                            zero_strides,
                            dst,
                            src,
                            part.dims(),
                            part.dst_strides(),
                            part.src_strides(),
                            dst_offset + dst_shift,
                            src_offset + src_shift,
                            self.task.storage_conjugate,
                            scale,
                            beta,
                            Some(part),
                            Some(&mut *index),
                        )
                    },
                )
            }
        }
    }
}

impl<D, C> OwnedWriter<'_, D, C>
where
    D: DenseRecouplingScalar + RecouplingCoefficientAction<C> + ConjugateValue,
    C: Copy + Sync,
{
    /// [`DestinationWriter::direct`] of the index rows `rows` of `item`.
    #[inline]
    fn direct_rows(
        &self,
        item: TreeTransformDirectItem,
        src: &[D],
        dst: &mut [MaybeUninit<D>],
        dst_start: isize,
        index: &mut [usize],
        rows: core::ops::Range<usize>,
    ) -> Result<(), OperationError> {
        let layouts = self.task.layouts;
        match item {
            TreeTransformDirectItem::Inactive { layout, .. } => {
                let offset = layouts.entry(layout).offset - dst_start;
                for_each_box(inactive_role(layouts, layout)?, rows, |part, shift, _| {
                    span::<Uninit, _, D>(
                        dst,
                        &[D::zero()],
                        part,
                        offset + shift,
                        0,
                        box_index(index, &part)?,
                        &Write(|value: D| value),
                    );
                    Ok(())
                })
            }
            TreeTransformDirectItem::Single { block, .. } => {
                let (dst_layout, src_layout, coefficient) =
                    scheduled_single(self.task.blocks, block)?;
                let role = layouts.role(dst_layout)?;
                let (dst_offset, src_offset) = (
                    layouts.entry(dst_layout).offset - dst_start,
                    layouts.entry(src_layout).offset,
                );
                let scale =
                    TransformScale::new(self.alpha, self.task.single_coefficients[coefficient]);
                with_transform_map!(D, scale, self.task.storage_conjugate, |map| {
                    for_each_box(role, rows, |part, dst_shift, src_shift| {
                        span::<Uninit, _, D>(
                            dst,
                            src,
                            part,
                            dst_offset + dst_shift,
                            src_offset + src_shift,
                            box_index(index, &part)?,
                            &Write(&map),
                        );
                        Ok(())
                    })
                })
            }
        }
    }
}
