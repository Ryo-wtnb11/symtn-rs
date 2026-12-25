//! The device body of the inverse and the left solve.

use super::super::cuda_factor::factor_members;
use super::super::cuda_ops::device_error;
use super::super::cuda_storage::CudaAdmission;
use super::factor::{missing_factor, StackRoutes};
use super::matrix_functions::{inverse_routes, LeftSolve, SolveExec};
use super::*;
use crate::typed::dispatch::TypedTensorTransformDispatch;
use crate::typed::factorize::{admit_solve, require_isomorphic, INV_NOT_ISOMORPHIC};
use crate::typed::{ensure_cuda_owns, ExecToken};
use symtn_dense::{cuda_batched_lu, CudaLuBlock, CudaLuPlan, DenseBackend, DenseError};
use symtn_matrixalgebra::seam::MemberBlock;

/// The divisors of a solve: the payload of every member, the length of one,
/// and where each solved block's divisor lies in it.
pub(super) type Divisors<'a, D> = (&'a CudaStorage<D>, usize, &'a [MemberBlock]);

/// `a x = b` for every block of `routes` and each of `members` members, with
/// `b` the blocks of `rhs`, or the identity without one: the payload of the
/// solutions, or every `(member, block)` whose `a` is singular.
#[allow(clippy::type_complexity)]
pub(super) fn solve_blocks<R, D: CudaFactorizationPayload>(
    engines: &mut Engines<'_>,
    name: &'static str,
    (divisor, divisor_len, divisors): Divisors<'_, D>,
    rhs: Option<&CudaStorage<D>>,
    routes: &StackRoutes<R>,
    members: usize,
) -> Result<Result<CudaStorage<D>, Vec<(usize, usize)>>, Error> {
    let output = routes.payload.first().ok_or_else(missing_factor)?;
    let place = |block: &MemberBlock| (block.offset, block.strides);
    let mut blocks = Vec::with_capacity(routes.shapes.len());
    for (((&[order, nrhs], source), divisor), target) in routes
        .shapes
        .iter()
        .zip(&routes.sources)
        .zip(divisors)
        .zip(&output.blocks)
    {
        let compact = [1, order];
        let fits = match rhs {
            // The right-hand sides are copied whole to become the solutions.
            Some(_) => place(source) == place(target),
            None => place(source) == place(divisor) && order == nrhs,
        };
        if !fits || divisor.strides != compact || target.strides != compact {
            return Err(internal_layout_error(
                "a CUDA left solve has a block that is not compact or not in place",
            ));
        }
        blocks.push(CudaLuBlock {
            order,
            nrhs,
            divisor_offset: divisor.offset,
            target_offset: target.offset,
        });
    }
    if [divisors.len(), output.blocks.len()] != [routes.shapes.len(); 2] {
        return Err(missing_factor());
    }
    let len = output.member_len();
    let plan = CudaLuPlan::new::<D>(&blocks, members, divisor_len, len, rhs.is_none());
    let plan = plan.map_err(dense_err)?;
    // An inverse is solved against the identity.
    let identities: Vec<_> = match rhs {
        Some(_) => Vec::new(),
        None => {
            let place = |block: &CudaLuBlock| (block.target_offset, block.order);
            blocks.iter().map(place).collect()
        }
    };
    let mut lease = crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, divisor))?;
    ensure_cuda_owns(&lease, name, &[&divisor.0])?;
    if let Some(rhs) = rhs {
        ensure_cuda_owns(&lease, name, &[&rhs.0])?;
    }
    let (cuda, _, scratch, _) = lease.split_contract();
    let mut solution = factor_members::<D>(cuda, len, members, &identities)?;
    if blocks.is_empty() {
        return Ok(Ok(solution));
    }
    let scratch_len = plan.scratch_len::<D>().map_err(dense_err)?;
    let scratch = scratch.buffer::<D>(cuda, scratch_len)?;
    let singular = cuda_batched_lu::<D>(
        cuda,
        &plan,
        &divisor.0,
        rhs.map(|rhs| &rhs.0),
        &mut scratch.0,
        &mut solution.0,
    )
    .map_err(dense_err)?;
    Ok(match singular.is_empty() {
        true => Ok(solution),
        false => Err(singular),
    })
}

/// Every member with a singular block, once.
fn rejected(singular: Vec<(usize, usize)>) -> BatchError {
    let mut members: Vec<_> = singular
        .into_iter()
        .map(|(member, _)| (member, MemberFault::Singular))
        .collect();
    members.dedup();
    BatchError::MemberRejected { members }
}

/// One tensor's singular block, classified as the Host solve's.
fn singular_block<R>(op: &'static str) -> Error
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
{
    device_error::<R>(singular_error(op))
}

pub(super) fn singular_error(op: &'static str) -> Error {
    dense_err(DenseError::NumericalFailure {
        backend: DenseBackend::Cuda,
        op,
        message: "a coupled-sector block is singular".to_string(),
    })
}

impl<R, D> SolveExec<R, D> for CudaStorage<D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + CudaAdmission<R> + TypedTensorTransformDispatch<R, D>,
    D: CudaFactorizationPayload,
{
    fn inv(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &TensorMap<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<TensorMap<R, D, Self>, Error> {
        t.with_leg_roles(engines, rows, cols, |t, engines| {
            require_isomorphic(t.logical_space(), INV_NOT_ISOMORPHIC)?;
            let source = t.cuda_factor_source(engines, "inv", None)?;
            let routes = inverse_routes(t.logical_space()).map_err(device_error::<R>)?;
            let divisor = (source, source.len(), &routes.sources[..]);
            let solved = solve_blocks(engines, "inv", divisor, None, &routes, 1)?;
            let data = solved.map_err(|_| singular_block::<R>("inv"))?;
            let output = routes.payload.into_iter().next();
            let space = output.ok_or_else(missing_factor)?.space;
            Ok(TensorMap::published(space, data))
        })
    }

    fn solve(
        _: ExecToken,
        engines: &mut Engines<'_>,
        (divisor, rows, cols): (&TensorMap<R, D, Self>, &[usize], &[usize]),
        (rhs, rhs_rows, rhs_cols): (&TensorMap<R, D, Self>, &[usize], &[usize]),
    ) -> Result<TensorMap<R, D, Self>, Error> {
        divisor.with_leg_roles(engines, rows, cols, |divisor, engines| {
            rhs.with_leg_roles(engines, rhs_rows, rhs_cols, |rhs, engines| {
                let (space, rhs_space) = (divisor.logical_space(), rhs.logical_space());
                admit_solve(space, rhs_space)?;
                let source = divisor.cuda_factor_source(engines, "solve", None)?;
                let rhs = rhs.cuda_factor_source(engines, "solve", None)?;
                let op = LeftSolve::new(space, (source, source.len()), rhs_space)?;
                let routes = op.rhs_routes(rhs_space).map_err(device_error::<R>)?;
                let source = (source, op.member_len, &op.blocks[..]);
                let solved = solve_blocks(engines, "solve", source, Some(rhs), &routes, 1)?;
                let data = solved.map_err(|_| singular_block::<R>("solve"))?;
                Ok(TensorMap::published(op.solution_space(space)?, data))
            })
        })
    }

    fn stack_inv(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &StackedTensorMap<R, D, Self>,
        routes: &StackRoutes<R>,
    ) -> Result<Self, BatchError> {
        let divisor = (&source.storage, source.member_len, &routes.sources[..]);
        solve_blocks(engines, "inv", divisor, None, routes, source.members)?.map_err(rejected)
    }

    fn stack_solve(
        _: ExecToken,
        engines: &mut Engines<'_>,
        op: &LeftSolve<'_, Self>,
        rhs: &StackedTensorMap<R, D, Self>,
        routes: &StackRoutes<R>,
    ) -> Result<Self, BatchError> {
        let divisor = (op.divisor, op.member_len, &op.blocks[..]);
        let rhs_payload = Some(&rhs.storage);
        solve_blocks(engines, "solve", divisor, rhs_payload, routes, rhs.members)?.map_err(rejected)
    }
}
