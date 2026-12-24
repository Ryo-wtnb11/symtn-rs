//! Member-strided storage views and the Host replay of one fully-direct
//! coupled-block plan over `B` stacked members.
//!
//! The member axis exists only here, as a dense stride: the plan's jobs
//! address one member, and a member `i` of an operand sits `i` strides later.
//! The dense kernel runs the jobs over the members; nothing here lists them
//! per member. No categorical decision is made in this module.

use std::ops::Range;
use std::sync::Arc;

use num_traits::{One, Zero};
use symtn_core::{HostReadableStorage, HostWritableStorage, Placement, TensorStorage};
use symtn_dense::{strided_batch_runs, Engine, MatrixOp};

use crate::fusion_replay::{
    FusionBlockContractPlan, FusionScaleBlockLayout, Rank2Gemm, Rank2GemmBatchJob,
};
use crate::OperationError;
use crate::RecouplingCoefficientAction;

fn check_extent(
    storage_len: usize,
    member_len: usize,
    members: usize,
    member_stride: usize,
) -> Result<(), OperationError> {
    if members == 0 {
        return Err(OperationError::InvalidArgument {
            message: "a stacked view needs at least one member",
        });
    }
    if member_stride < member_len {
        return Err(OperationError::InvalidArgument {
            message: "a stacked view's member stride is shorter than a member, so members overlap",
        });
    }
    let end = (members - 1)
        .checked_mul(member_stride)
        .and_then(|start| start.checked_add(member_len))
        .ok_or(OperationError::ElementCountOverflow)?;
    if end > storage_len {
        return Err(OperationError::ElementCountMismatch {
            expected: end,
            actual: storage_len,
        });
    }
    Ok(())
}

/// `B` members of `member_len` elements at `member_stride` inside one
/// storage. Its [`TensorStorage::len`] is one member's length, so a plan's
/// per-job range checks bound one member; only stacked GEMM seams accept it.
#[doc(hidden)]
pub struct StackedStorageView<'a, S> {
    storage: &'a S,
    member_len: usize,
    members: usize,
    member_stride: usize,
}

impl<'a, S> StackedStorageView<'a, S> {
    /// Rejects no members, overlapping members and a last member past the
    /// end of `storage`.
    pub fn new<D>(
        storage: &'a S,
        member_len: usize,
        members: usize,
        member_stride: usize,
    ) -> Result<Self, OperationError>
    where
        S: TensorStorage<D>,
    {
        check_extent(storage.len(), member_len, members, member_stride)?;
        Ok(Self {
            storage,
            member_len,
            members,
            member_stride,
        })
    }

    pub fn storage(&self) -> &'a S {
        self.storage
    }

    pub fn members(&self) -> usize {
        self.members
    }

    pub fn member_stride(&self) -> usize {
        self.member_stride
    }
}

impl<D, S: TensorStorage<D>> TensorStorage<D> for StackedStorageView<'_, S> {
    fn len(&self) -> usize {
        self.member_len
    }

    fn placement(&self) -> Placement {
        self.storage.placement()
    }
}

/// The destination form of [`StackedStorageView`].
#[doc(hidden)]
pub struct StackedStorageViewMut<'a, S> {
    storage: &'a mut S,
    member_len: usize,
    members: usize,
    member_stride: usize,
}

impl<'a, S> StackedStorageViewMut<'a, S> {
    /// The same checks as [`StackedStorageView::new`].
    pub fn new<D>(
        storage: &'a mut S,
        member_len: usize,
        members: usize,
        member_stride: usize,
    ) -> Result<Self, OperationError>
    where
        S: TensorStorage<D>,
    {
        check_extent(storage.len(), member_len, members, member_stride)?;
        Ok(Self {
            storage,
            member_len,
            members,
            member_stride,
        })
    }

    pub fn members(&self) -> usize {
        self.members
    }

    pub fn member_stride(&self) -> usize {
        self.member_stride
    }
}

impl<D, S: TensorStorage<D>> TensorStorage<D> for StackedStorageViewMut<'_, S> {
    fn len(&self) -> usize {
        self.member_len
    }

    fn placement(&self) -> Placement {
        self.storage.placement()
    }
}

/// A fully-direct, identity-orientation, unit- or signed-coefficient plan replayed
/// over `B` unpadded members: the plan's own jobs, by coefficient sign, each
/// sign one submission of one member's jobs and the member count.
#[doc(hidden)]
pub struct StackedDirectReplay<C = f64> {
    plan: Arc<FusionBlockContractPlan<C>>,
    members: usize,
    /// `[dst, lhs, rhs]` member lengths, which are also the member strides.
    member_lens: [usize; 3],
    positive: SignClass,
    negative: SignClass,
}

/// The jobs of one coefficient sign, then the inactive destination ranges
/// this class writes, each a job without a contracted extent: `beta · dst`.
/// The runs partition each part on its own, so either prefix is a batch.
#[derive(Default)]
struct SignClass {
    jobs: Vec<Rank2GemmBatchJob>,
    runs: Vec<usize>,
    /// The products: the lengths of `jobs` and `runs` without the ranges.
    products: [usize; 2],
}

impl SignClass {
    fn new(
        products: impl Iterator<Item = Rank2GemmBatchJob> + Clone,
        inactive: &[Rank2GemmBatchJob],
    ) -> Self {
        let mut jobs = Vec::with_capacity(products.clone().count() + inactive.len());
        jobs.extend(products);
        let mut runs = strided_batch_runs(&jobs);
        let products = [jobs.len(), runs.len()];
        jobs.extend_from_slice(inactive);
        runs.extend(strided_batch_runs(inactive));
        Self {
            jobs,
            runs,
            products,
        }
    }

    /// The jobs and runs to submit, with or without the inactive ranges.
    fn batch(&self, inactive: bool) -> (&[Rank2GemmBatchJob], &[usize]) {
        if inactive {
            return (&self.jobs, &self.runs);
        }
        let [jobs, runs] = self.products;
        (&self.jobs[..jobs], &self.runs[..runs])
    }

    fn retained_bytes(&self) -> usize {
        self.jobs.capacity() * std::mem::size_of::<Rank2GemmBatchJob>()
            + self.runs.capacity() * std::mem::size_of::<usize>()
    }
}

impl<C> StackedDirectReplay<C>
where
    C: Copy + PartialEq + One,
{
    /// Rejects a plan that is not fully direct, has a transformed operand or
    /// a job coefficient other than exact +1 or -1, or `members == 0`.
    #[doc(hidden)]
    pub fn new_signed(
        plan: Arc<FusionBlockContractPlan<C>>,
        members: usize,
    ) -> Result<Self, OperationError>
    where
        C: std::ops::Neg<Output = C>,
    {
        plan.require_identity_signed_direct_replay()?;
        Self::from_admitted(plan, members)
    }

    fn from_admitted(
        plan: Arc<FusionBlockContractPlan<C>>,
        members: usize,
    ) -> Result<Self, OperationError> {
        if members == 0 {
            return Err(OperationError::InvalidArgument {
                message: "a stacked replay needs at least one member",
            });
        }
        if plan.direct_batch().len() != plan.direct_batch_alphas().len() {
            return Err(OperationError::Internal {
                message: "storage-direct plan has misaligned GEMM coefficients",
            });
        }
        let member_lens = plan.member_lens();
        // Compilation validates active/inactive destinations as a disjoint
        // tiling. Stable sign partitioning cannot reorder writes to one block.
        let batch = plan.direct_batch().iter().zip(plan.direct_batch_alphas());
        let class = |positive: bool| {
            let of_class = batch.clone();
            let of_class = of_class.filter(move |(_, &alpha)| (alpha == C::one()) == positive);
            of_class.map(|(job, _)| *job)
        };
        let inactive: Vec<_> = contiguous_ranges(plan.inactive_destination_regions())?
            .into_iter()
            .map(|range| Rank2GemmBatchJob {
                dst_offset: range.start,
                lhs_offset: 0,
                rhs_offset: 0,
                rows: range.len(),
                contracted: 0,
                cols: 1,
            })
            .collect();
        Ok(Self {
            positive: SignClass::new(class(true), &inactive),
            negative: SignClass::new(class(false), &[]),
            plan,
            members,
            member_lens,
        })
    }

    pub fn plan(&self) -> &Arc<FusionBlockContractPlan<C>> {
        &self.plan
    }

    /// Per-member destination, left and right lengths admitted by the plan.
    pub fn member_lens(&self) -> [usize; 3] {
        self.member_lens
    }

    pub fn members(&self) -> usize {
        self.members
    }

    /// Host bytes this replay holds beyond the shared plan.
    pub fn retained_bytes(&self) -> usize {
        self.positive.retained_bytes() + self.negative.retained_bytes()
    }

    /// `dst[i] = lhs[i] · rhs[i]` for every member, as one batch submission.
    ///
    /// With `zero_inactive`, the same submission zero-fills each inactive
    /// destination layout, so the result does not depend on what `dst` held;
    /// without it the caller guarantees those layouts are already zero.
    /// Active blocks are overwritten (`beta = 0`).
    pub fn execute_host<G, D, SD, SL, SR>(
        &self,
        engine: &mut dyn Engine,
        gemm: &mut G,
        dst: &mut StackedStorageViewMut<'_, SD>,
        lhs: &StackedStorageView<'_, SL>,
        rhs: &StackedStorageView<'_, SR>,
        zero_inactive: bool,
    ) -> Result<(), OperationError>
    where
        G: Rank2Gemm<D>,
        D: Copy + Zero + One + PartialEq,
        SD: HostWritableStorage<D>,
        SL: HostReadableStorage<D>,
        SR: HostReadableStorage<D>,
    {
        self.execute_host_with_alpha(
            engine,
            gemm,
            dst,
            lhs,
            rhs,
            zero_inactive,
            None,
            D::one(),
            D::zero(),
        )
    }

    /// Replays exact +1 and -1 classes in at most two batch submissions:
    /// `dst[i] = alpha · lhs[i] · rhs[i] + beta · dst[i]`. The GEMMs carry
    /// `alpha` and `beta`; with `scale_inactive` the first submission also
    /// leaves `beta · dst` in each inactive layout (a zero fill for
    /// `beta = 0`, nothing for `beta = 1`), else the caller proves them zero.
    /// `beta = 0` never reads `dst`.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn execute_signed_host<G, D, SD, SL, SR>(
        &self,
        engine: &mut dyn Engine,
        gemm: &mut G,
        dst: &mut StackedStorageViewMut<'_, SD>,
        lhs: &StackedStorageView<'_, SL>,
        rhs: &StackedStorageView<'_, SR>,
        scale_inactive: bool,
        alpha: D,
        beta: D,
    ) -> Result<(), OperationError>
    where
        G: Rank2Gemm<D>,
        D: Copy + Zero + One + PartialEq + RecouplingCoefficientAction<C>,
        C: std::ops::Neg<Output = C>,
        SD: HostWritableStorage<D>,
        SL: HostReadableStorage<D>,
        SR: HostReadableStorage<D>,
    {
        self.execute_host_with_alpha(
            engine,
            gemm,
            dst,
            lhs,
            rhs,
            scale_inactive,
            Some(D::coefficient_as_data(-C::one())),
            alpha,
            beta,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_host_with_alpha<G, D, SD, SL, SR>(
        &self,
        engine: &mut dyn Engine,
        gemm: &mut G,
        dst: &mut StackedStorageViewMut<'_, SD>,
        lhs: &StackedStorageView<'_, SL>,
        rhs: &StackedStorageView<'_, SR>,
        scale_inactive: bool,
        negative_alpha: Option<D>,
        alpha: D,
        beta: D,
    ) -> Result<(), OperationError>
    where
        G: Rank2Gemm<D>,
        D: Copy + Zero + One + PartialEq,
        SD: HostWritableStorage<D>,
        SL: HostReadableStorage<D>,
        SR: HostReadableStorage<D>,
    {
        if !self.negative.jobs.is_empty() && negative_alpha.is_none() {
            return Err(OperationError::Internal {
                message: "signed stacked replay requires signed Host execution",
            });
        }
        let [dst_len, lhs_len, rhs_len] = self.member_lens;
        for (members, len, stride, expected) in [
            (dst.members, dst.member_len, dst.member_stride, dst_len),
            (lhs.members, lhs.member_len, lhs.member_stride, lhs_len),
            (rhs.members, rhs.member_len, rhs.member_stride, rhs_len),
        ] {
            if members != self.members || len != expected || stride != expected {
                return Err(OperationError::InvalidArgument {
                    message: "stacked operand does not match the replay's members or layout",
                });
            }
        }
        // A replay without a job must still refuse a broken or foreign engine.
        crate::host_pool::admit(engine)?;
        let dst_data = dst.storage.as_mut_slice();
        // `beta = 1` keeps the inactive layouts as they are.
        let positive = self.positive.batch(scale_inactive && beta != D::one());
        let negative = self.negative.batch(true);
        for ((jobs, runs), sign) in [(positive, Some(D::one())), (negative, negative_alpha)] {
            let Some(sign) = sign.filter(|_| !jobs.is_empty()) else {
                continue;
            };
            gemm.matmul_rank2_batch_axpby_into(
                engine,
                dst_data,
                lhs.storage.as_slice(),
                rhs.storage.as_slice(),
                jobs,
                runs,
                self.members,
                self.member_lens,
                [MatrixOp::Identity; 2],
                sign * alpha,
                beta,
            )?;
        }
        Ok(())
    }
}

/// The elements of `layouts` as maximal contiguous ranges, ascending. The
/// layouts are disjoint, as the plan that lists them has checked.
///
/// Why merge: a plan over fusion-tree blocks lists an inactive sector block by
/// block, each strided by the sector's matrix; together they tile the sector.
fn contiguous_ranges(
    layouts: &[FusionScaleBlockLayout],
) -> Result<Vec<Range<usize>>, OperationError> {
    let overflow = |_| OperationError::OffsetOverflow { value: usize::MAX };
    let mut pieces: Vec<Range<usize>> = Vec::with_capacity(layouts.len());
    for FusionScaleBlockLayout { block } in layouts {
        if block.shape.contains(&0) {
            continue;
        }
        let first = pieces.len();
        let start = usize::try_from(block.offset).map_err(overflow)?;
        pieces.push(start..start + 1);
        for (&dim, &stride) in block.shape.iter().zip(&block.strides) {
            let stride = usize::try_from(stride).map_err(overflow)?;
            let len = pieces[first].len();
            if stride == len {
                for piece in &mut pieces[first..] {
                    piece.end = piece.start + len * dim;
                }
                continue;
            }
            let repeated = first..pieces.len();
            for step in (1..dim).map(|i| i * stride) {
                for at in repeated.clone() {
                    let Range { start, end } = pieces[at];
                    pieces.push(start + step..end + step);
                }
            }
        }
    }
    pieces.sort_unstable_by_key(|piece| piece.start);
    pieces.dedup_by(|next, last| {
        let adjacent = last.end == next.start;
        if adjacent {
            last.end = next.end;
        }
        adjacent
    });
    Ok(pieces)
}

#[cfg(test)]
mod tests;
