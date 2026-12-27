//! The pseudo-inverse `t⁺ = vh† s⁺ u†`: a compact SVD of the tensor or stack,
//! the cutoff of each member on the Host, and one list of products for all
//! members.

use super::factor::{missing_factor, StackFactorExec, StackOutput, StackPayloads, StackRoutes};
use super::routes::{regions_of, routed_op, FactorSpaces, ModeError, Read, RoutedOp};
use super::*;
use crate::typed::dispatch::{TypedAdjointSpace, TypedTensorTransformDispatch};
use crate::typed::factorize::{admit_rcond, products, swapped_space};
use crate::typed::{AdvancedLinalgScalar, ExecContext, ExecToken, Svd, EXEC};
use symtn_core::MultiplicityFreeAdmissionMode;
use symtn_dense::{DenseFactorization, DenseGemmBatchJob, FactorGauge, MatrixOp};
use symtn_matrixalgebra::seam::{
    op::SvdCompact, pinv_cutoff, pinv_reciprocal, scale_rows, FactorFamily, MemberBlock,
};

/// The compact SVD a pseudo-inverse reads: no gauge is asked for, because the
/// result does not depend on it.
#[doc(hidden)]
pub struct PinvSvd;

routed_op!(
    PinvSvd,
    "pinv",
    Pinv,
    Svd,
    AsSolved,
    Block,
    |source| SvdCompact::spaces(source)?,
    Svd<T, V>,
    |next, spectrum| Svd {
        u: next()?,
        s: spectrum()?,
        vh: next()?
    },
);

/// What the products of a pseudo-inverse read and write in one member, for
/// each of `members` members.
#[doc(hidden)]
pub struct PinvPlan<R> {
    pub(super) members: usize,
    /// `(s⁺ vh)† u†` of every coupled sector with entries, in sector order.
    pub(super) jobs: Vec<DenseGemmBatchJob>,
    /// Where the singular values of every job lie in `s`.
    pub(super) s: StackOutput<R>,
    /// The elements between two members of `u`, `vh` and the result.
    pub(super) u_len: usize,
    pub(super) vh_len: usize,
    pub(super) len: usize,
}

/// The space of the pseudo-inverse of a tensor on `source` and its products
/// on the factors that `routes` ([`PinvSvd`]'s) place.
pub(super) fn pinv_plan<R>(
    source: &BoundDynamicFusionMapSpace<R>,
    routes: StackRoutes<R>,
    members: usize,
) -> Result<(BoundDynamicFusionMapSpace<R>, PinvPlan<R>), Error>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
{
    let ([u, vh], Some(s)) = (&routes.payload[..], routes.spectrum) else {
        return Err(missing_factor());
    };

    // Solved blocks and nonempty output blocks are both all sectors with
    // entries, in sector order.
    let space = swapped_space(source)?;
    let targets = regions_of(&space)?;
    let nonempty = |region: &&CoupledSectorRegion| !region.range().is_empty();
    let mut jobs = Vec::with_capacity(routes.shapes.len());
    for ((target, source), (u, vh)) in targets
        .iter()
        .filter(nonempty)
        .zip(routes.source_regions.iter().filter(nonempty))
        .zip(u.blocks.iter().zip(&vh.blocks))
    {
        if target.coupled() != source.coupled()
            || target.row_trees() != source.col_trees()
            || target.col_trees() != source.row_trees()
        {
            break;
        }
        jobs.push(DenseGemmBatchJob {
            dst_offset: target.range().start,
            lhs_offset: vh.offset,
            rhs_offset: u.offset,
            rows: source.cols(),
            contracted: source.rows().min(source.cols()),
            cols: source.rows(),
        });
    }
    if jobs.len() != routes.shapes.len()
        || jobs.len() != s.blocks.len()
        || jobs.len() != targets.iter().filter(nonempty).count()
    {
        return Err(internal_layout_error(
            "a pseudo-inverse block does not reproduce its source layout",
        ));
    }
    let plan = PinvPlan {
        members,
        jobs,
        s,
        u_len: u.member_len(),
        vh_len: vh.member_len(),
        len: space.space().required_len(),
    };
    Ok((space, plan))
}

/// The pseudo-inverse of tensors and stacks on one storage.
#[doc(hidden)]
pub trait PinvExec<R, D>: StackFactorExec<R, D, PinvSvd>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: FactorScalar,
{
    /// [`TensorMap::pinv`].
    fn pinv(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &TensorMap<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
        rcond: f64,
    ) -> Result<TensorMap<R, D, Self>, Error>;

    /// The payload `plan` describes, from the factors of the SVD.
    fn pinv_products(
        _: ExecToken,
        engines: &mut Engines<'_>,
        plan: &PinvPlan<R>,
        factors: StackPayloads<Self, Self::Spectrum>,
        rcond: f64,
    ) -> Result<Self, Error>;
}

impl<R, D> PinvExec<R, D> for Vec<D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + TypedAdjointSpace<R> + TypedTensorTransformDispatch<R, D>,
    D: AdvancedLinalgScalar,
{
    fn pinv(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &TensorMap<R, D>,
        rows: &[usize],
        cols: &[usize],
        rcond: f64,
    ) -> Result<TensorMap<R, D>, Error> {
        t.with_leg_roles(engines, rows, cols, |t, engines| {
            t.factor_pinv(engines, rcond)
        })
    }

    fn pinv_products(
        _: ExecToken,
        engines: &mut Engines<'_>,
        plan: &PinvPlan<R>,
        factors: StackPayloads<Self, Self::Spectrum>,
        rcond: f64,
    ) -> Result<Self, Error> {
        let (Ok([u, mut vh]), Some(s)) = (<[Self; 2]>::try_from(factors.payload), factors.spectrum)
        else {
            return Err(missing_factor());
        };
        let members = plan.members;
        let s_len = plan.s.member_len();
        for member in 0..members {
            let s = &s[member * s_len..][..s_len];
            let values = |(job, block): (&DenseGemmBatchJob, &MemberBlock)| {
                let entries = s[block.offset..].iter().step_by(block.strides[0]);
                entries.take(job.contracted).copied()
            };
            let blocks = || plan.jobs.iter().zip(&plan.s.blocks);
            let cutoff = pinv_cutoff(blocks().flat_map(values).map(Into::into), rcond)?;
            let vh = &mut vh[member * plan.vh_len..][..plan.vh_len];
            for (job, block) in blocks() {
                let vh = &mut vh[job.lhs_offset..][..job.contracted * job.rows];
                let values = values((job, block));
                scale_rows(vh, values.map(|value| pinv_reciprocal(value, cutoff)));
            }
        }
        drop(s);
        let mut output = symtn_tensors::zeroed_payload(plan.len * members);
        products(
            crate::typed::host_engine(engines),
            crate::engine_lease::lease_dense().dense(),
            (&vh, &u),
            [MatrixOp::Adjoint; 2],
            &plan.jobs,
            (members, [plan.len, plan.vh_len, plan.u_len]),
            &mut output,
        )
        .map_err(OperationError::Dense)?;
        Ok(output)
    }
}

impl<R, D, S> StackedTensorMap<R, D, S>
where
    R: TypedSectorAdmission<
            Sector = <R as SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra
        + SectorCodec,
    D: AdvancedLinalgScalar,
    S: PinvExec<R, D>,
{
    /// The pseudo-inverse `t⁺ = vh† s⁺ u†` of every member:
    /// [`TensorMap::pinv`] of member `i`, on its space. The cutoff is that
    /// method's, `rcond` times the largest singular value of the member over
    /// all its coupled sectors, so no member's cutoff depends on another.
    ///
    /// Leg roles are [`Self::svd_compact`]'s. The result agrees with the eager one to
    /// rounding.
    ///
    /// ```
    /// use symtn::sector::{charge, U1FusionRule};
    /// use symtn::{GradedSpace, StackedTensorMap, TensorMap};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let leg = GradedSpace::new(U1FusionRule, [(charge(0), 2)])?;
    /// let mut member = |values: [f64; 2]| {
    ///     TensorMap::from_subblock_fn(engine, [&leg], [&leg], |_, at| {
    ///         if at[0] == at[1] { values[at[0]] } else { 0.0 }
    ///     })
    /// };
    /// let stack = StackedTensorMap::pack(&[member([8.0, 0.5])?, member([1.0, 0.5])?])?;
    ///
    /// // `0.5` is below a tenth of `8`, but not below a tenth of `1`.
    /// let inverse = stack.pinv(engine, &[0], &[1], 0.1)?;
    /// let expected: [f64; 4] = [0.125, 0.0, 1.0, 2.0];
    /// for (got, want) in inverse.diagview(engine)?[0].values.iter().zip(expected) {
    ///     assert!((got - want).abs() < 1e-12);
    /// }
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// # Cost
    ///
    /// The solve of [`Self::svd_compact`], then one GEMM batch over all
    /// coupled sectors and members on the engine's lanes. The factors of all
    /// members, `s` as dense blocks, exist until the products are done.
    ///
    /// # Errors
    ///
    /// The call fails as a whole with [`BatchError::Operation`], for the
    /// reasons of [`TensorMap::pinv`] and, on CUDA, for a stack too large for
    /// the permute of its leg roles, as [`Self::qr_compact`]'s *Errors* state.
    ///
    /// # CUDA storage
    ///
    /// Each member is the device tensor's pseudo-inverse, by one body with it:
    /// see [`TensorMap::pinv`]. Its SVD is routed as [`Self::svd_compact`]'s; on
    /// given routes the member count changes no launch, transfer or solver call.
    pub fn pinv(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
        rcond: f64,
    ) -> Result<Self, BatchError> {
        self.with_leg_roles(&mut cx.engines(), rows, cols, |t, engines| {
            admit_rcond(rcond)?;
            let (routes, factors) = t.solve_blocks(engines, &PinvSvd)?;
            let (space, plan) = pinv_plan(&t.space, routes, t.members)?;
            let storage = S::pinv_products(EXEC, engines, &plan, factors, rcond)?;
            Ok(t.with_space(space, storage)?)
        })
    }
}
