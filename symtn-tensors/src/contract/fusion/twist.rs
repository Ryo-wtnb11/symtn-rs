use symtn_core::{FusionTreeKey, OrientedFusionTreeHomSpace, SectorId};

use crate::{DenseBlockScalar, OperationError};

pub(crate) fn contract_twist_factor<C: DenseBlockScalar, E: From<OperationError>>(
    rhs: OrientedFusionTreeHomSpace<'_>,
    rhs_contracting_axes: &[usize],
    rhs_core_codomain: &FusionTreeKey,
    mut theta: impl FnMut(SectorId) -> Result<C, E>,
) -> Result<C, E> {
    if rhs_contracting_axes.len() != rhs_core_codomain.uncoupled().len() {
        return Err(OperationError::StructureRankMismatch {
            expected: rhs_contracting_axes.len(),
            actual: rhs_core_codomain.uncoupled().len(),
        }
        .into());
    }
    let mut factor = C::one();
    for (position, &axis) in rhs_contracting_axes.iter().enumerate() {
        if rhs_axis_is_dual(rhs, axis)? {
            factor = factor * theta(rhs_core_codomain.uncoupled()[position])?;
        }
    }
    Ok(factor)
}

pub(crate) fn uniform_contract_twist<'t, C: DenseBlockScalar, E: From<OperationError>>(
    rhs: OrientedFusionTreeHomSpace<'_>,
    rhs_contracting_axes: &[usize],
    row_trees: impl IntoIterator<Item = &'t FusionTreeKey>,
    mut theta: impl FnMut(SectorId) -> Result<C, E>,
) -> Result<Option<C>, E> {
    let mut row_trees = row_trees.into_iter();
    let Some(first) = row_trees.next() else {
        return Err(OperationError::Internal {
            message: "canonical RHS coupled region has no row fusion tree",
        }
        .into());
    };
    let alpha = contract_twist_factor(rhs, rhs_contracting_axes, first, &mut theta)?;
    for tree in row_trees {
        if contract_twist_factor(rhs, rhs_contracting_axes, tree, &mut theta)? != alpha {
            return Ok(None);
        }
    }
    Ok(Some(alpha))
}

/// Whether the core-right contracted legs `rhs_contracting_axes` of `rhs`
/// carry the fermionic supertrace twist of TensorKit 0.17.0 (cfaa073)
/// `blas_contract!` (`tensoroperations.jl:398-410`): the rule can twist
/// (`twist_possible`) and one of them is dual.
pub(crate) fn contracted_legs_twist(
    twist_possible: bool,
    rhs: OrientedFusionTreeHomSpace<'_>,
    rhs_contracting_axes: &[usize],
) -> Result<bool, OperationError> {
    if !twist_possible {
        return Ok(false);
    }
    for &axis in rhs_contracting_axes {
        if rhs_axis_is_dual(rhs, axis)? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn rhs_axis_is_dual(
    rhs: OrientedFusionTreeHomSpace<'_>,
    axis: usize,
) -> Result<bool, OperationError> {
    rhs.external_axis_is_dual(axis)
        .ok_or_else(|| OperationError::InvalidAxisSet {
            tensor: "rhs",
            axes: vec![axis],
            rank: rhs.rank(),
        })
}
