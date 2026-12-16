use num_traits::One;

use crate::OperationError;
use symtn_operations::{permutation_axes_inline, AxisVec, TensorContractSpec};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TensorContractBlockSpec<C = f64> {
    dst_block: usize,
    lhs_block: usize,
    rhs_block: usize,
    coefficient: C,
}

impl<C> TensorContractBlockSpec<C>
where
    C: One,
{
    pub fn new(dst_block: usize, lhs_block: usize, rhs_block: usize) -> Self {
        Self::with_coefficient(dst_block, lhs_block, rhs_block, C::one())
    }
}

impl<C> TensorContractBlockSpec<C> {
    pub(crate) const fn with_coefficient(
        dst_block: usize,
        lhs_block: usize,
        rhs_block: usize,
        coefficient: C,
    ) -> Self {
        Self {
            dst_block,
            lhs_block,
            rhs_block,
            coefficient,
        }
    }

    #[inline]
    pub fn dst_block(&self) -> usize {
        self.dst_block
    }

    #[inline]
    pub fn lhs_block(&self) -> usize {
        self.lhs_block
    }

    #[inline]
    pub fn rhs_block(&self) -> usize {
        self.rhs_block
    }

    #[inline]
    pub fn coefficient(&self) -> C
    where
        C: Copy,
    {
        self.coefficient
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct TensorContractAxisPlan {
    pub(super) lhs_contracting_axes: AxisVec,
    pub(super) rhs_contracting_axes: AxisVec,
    pub(super) lhs_open_axes: AxisVec,
    pub(super) rhs_open_axes: AxisVec,
    pub(super) output_axes: AxisVec,
}

impl TensorContractAxisPlan {
    pub(super) fn compile(
        lhs_rank: usize,
        rhs_rank: usize,
        dst_rank: usize,
        axes: TensorContractSpec<'_>,
    ) -> Result<Self, OperationError> {
        #[cfg(test)]
        crate::probe::hit(crate::probe::Event::ContractAxisPlanCompile);
        Self::compile_unobserved(lhs_rank, rhs_rank, dst_rank, axes)
    }

    /// [`Self::compile`] without the test compile count, for the debug
    /// re-check of a plan production already compiled.
    pub(super) fn compile_unobserved(
        lhs_rank: usize,
        rhs_rank: usize,
        dst_rank: usize,
        axes: TensorContractSpec<'_>,
    ) -> Result<Self, OperationError> {
        if axes.lhs_contracting_axes().len() != axes.rhs_contracting_axes().len() {
            return Err(OperationError::ContractAxisCountMismatch {
                lhs: axes.lhs_contracting_axes().len(),
                rhs: axes.rhs_contracting_axes().len(),
            });
        }
        let lhs_seen = validate_axis_subset("lhs", axes.lhs_contracting_axes(), lhs_rank)?;
        let rhs_seen = validate_axis_subset("rhs", axes.rhs_contracting_axes(), rhs_rank)?;

        let lhs_open_axes = lhs_seen.complement().collect::<AxisVec>();
        let rhs_open_axes = rhs_seen.complement().collect::<AxisVec>();
        let core_output_rank = lhs_open_axes.len() + rhs_open_axes.len();

        let output_axes = permutation_axes_inline(axes.output_permutation(), core_output_rank)?;
        if output_axes.len() != dst_rank {
            return Err(OperationError::StructureRankMismatch {
                expected: output_axes.len(),
                actual: dst_rank,
            });
        }

        Ok(Self {
            lhs_contracting_axes: AxisVec::from_slice(axes.lhs_contracting_axes()),
            rhs_contracting_axes: AxisVec::from_slice(axes.rhs_contracting_axes()),
            lhs_open_axes,
            rhs_open_axes,
            output_axes,
        })
    }
}

fn validate_axis_subset(
    tensor: &'static str,
    axes: &[usize],
    rank: usize,
) -> Result<symtn_core::axes::AxisMask, OperationError> {
    symtn_core::axes::validate_axis_subset(axes, rank).map_err(|_| OperationError::InvalidAxisSet {
        tensor,
        axes: axes.to_vec(),
        rank,
    })
}
