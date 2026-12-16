use crate::OperationError;
use symtn_operations::{permutation_axes_inline, AxisVec, TensorContractSpec};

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

    /// [`Self::compile`] for a destination of the open rank, the remaining
    /// lhs axes then the remaining rhs axes.
    pub(super) fn compile_open(
        lhs_rank: usize,
        rhs_rank: usize,
        axes: TensorContractSpec<'_>,
    ) -> Result<Self, OperationError> {
        // Why saturating: more contracted axes than the rank is an invalid
        // axis set, which `compile` reports before it reads `dst_rank`.
        let open = lhs_rank.saturating_sub(axes.lhs_contracting_axes().len())
            + rhs_rank.saturating_sub(axes.rhs_contracting_axes().len());
        Self::compile(lhs_rank, rhs_rank, open, axes)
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
