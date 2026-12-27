//! The stacked inverse, left solve and exponential.

use super::contract_batch::common_members;
use super::factor::{factor_stack_host, missing_factor, StackOp, StackRoutes};
use super::routes::{block_routes, regions_of};
use super::*;
use crate::typed::dispatch::{TypedAdjointSpace, TypedTensorTransformDispatch};
use crate::typed::factorize::{
    admit_solve, output_space, require_isomorphic, solve_homspace, swapped_space,
    INV_NOT_ISOMORPHIC,
};
use crate::typed::{AdvancedLinalgScalar, ExecContext, ExecToken, EXEC};
use symtn_core::FusionTreeHomSpace;
use symtn_dense::{DenseError, DenseFactorization, FactorGauge};
use symtn_matrixalgebra::seam::{
    exp_error, exp_hermitian_regions, exp_route, validate_endomorphism_region_stacking,
    EndomorphismFamily, FactorFamily, MemberBlock, StackSource,
};

/// The inverse of every block.
struct Inverse;

/// The routes of the inverse of every block of a member over `source`.
pub(super) fn inverse_routes<R>(
    source: &BoundDynamicFusionMapSpace<R>,
) -> Result<StackRoutes<R>, Error>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
{
    block_routes(source, swapped_space(source)?, |from, to| {
        to.row_trees() == from.col_trees() && to.col_trees() == from.row_trees()
    })
}

/// The routes of the exponential of every block of a member over `source`.
pub(super) fn exp_routes<R>(
    source: &BoundDynamicFusionMapSpace<R>,
) -> Result<StackRoutes<R>, Error> {
    block_routes(source, source.clone(), |from, to| from == to)
}

/// The left solve of every block of the right-hand sides by the divisor of
/// the same sector.
#[doc(hidden)]
pub struct LeftSolve<'a, S> {
    pub(super) divisor: &'a S,
    /// The payload length of one divisor.
    pub(super) member_len: usize,
    regions: Arc<[CoupledSectorRegion]>,
    /// Per solved block of the right-hand side, its divisor in `regions`.
    of_block: Vec<usize>,
    /// Per solved block, where its divisor lies in a member.
    pub(super) blocks: Vec<MemberBlock>,
    /// The space of the solution.
    homspace: FusionTreeHomSpace,
}

impl<'a, S> LeftSolve<'a, S> {
    /// The solve of right-hand sides on `rhs` by the divisors on `space` in
    /// `divisor`, `member_len` elements each, on admitted spaces. A sector the
    /// right-hand side does not have is not solved.
    pub(super) fn new<R>(
        space: &BoundDynamicFusionMapSpace<R>,
        (divisor, member_len): (&'a S, usize),
        rhs: &BoundDynamicFusionMapSpace<R>,
    ) -> Result<Self, Error> {
        let regions = regions_of(space)?;
        let of_block: Vec<_> = regions_of(rhs)?
            .iter()
            .filter_map(|region| {
                let sector = region.coupled();
                let at = regions.binary_search_by_key(&sector, CoupledSectorRegion::coupled);
                at.ok()
            })
            .collect();
        let blocks = of_block
            .iter()
            .map(|&at| MemberBlock {
                offset: regions[at].range().start,
                strides: [1, regions[at].rows()],
            })
            .collect();
        Ok(Self {
            divisor,
            member_len,
            of_block,
            blocks,
            regions,
            homspace: solve_homspace(space, rhs),
        })
    }

    /// The space of the solution, on the provider of `space`.
    pub(super) fn solution_space<R>(
        &self,
        space: &BoundDynamicFusionMapSpace<R>,
    ) -> Result<BoundDynamicFusionMapSpace<R>, Error>
    where
        R: TypedSectorAdmission,
        R::Mode: FusionMode<R>,
    {
        output_space(space, self.homspace.clone())
    }

    /// The routes of the solve on a right-hand side over `rhs`.
    pub(super) fn rhs_routes<R>(
        &self,
        rhs: &BoundDynamicFusionMapSpace<R>,
    ) -> Result<StackRoutes<R>, Error>
    where
        R: TypedSectorAdmission,
        R::Mode: FusionMode<R>,
    {
        let mut divisors = self.of_block.iter().map(|&at| &self.regions[at]);
        block_routes(rhs, self.solution_space(rhs)?, |from, to| {
            to.col_trees() == from.col_trees()
                && divisors.next().is_some_and(|divisor| {
                    divisor.coupled() == from.coupled()
                        && divisor.row_trees() == from.row_trees()
                        && divisor.col_trees() == to.row_trees()
                })
        })
    }
}

/// The exponential of every block of members whose blocks are all Hermitian,
/// or of members of which this is not known.
struct Exponential<const HERMITIAN: bool>;

/// A failed LU solve: a singular block is its member's fault.
fn singular(error: OperationError) -> Result<MemberFault, OperationError> {
    match error {
        OperationError::Dense(DenseError::NumericalFailure { .. }) => Ok(MemberFault::Singular),
        error => Err(error),
    }
}

impl<R, D> StackOp<R, D> for Inverse
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: FactorScalar,
{
    const NAME: &'static str = "inv";
    const KERNEL: (DenseFactorization, FactorGauge) =
        (DenseFactorization::Inv, FactorGauge::AsSolved);
    // As in eager, a non-finite entry goes through the solve.
    const FAMILY: Option<FactorFamily> = None;
    type Factor = D;
    type Spectrum = RealOf<D>;

    fn routes(&self, source: &BoundDynamicFusionMapSpace<R>) -> Result<StackRoutes<R>, Error> {
        inverse_routes(source)
    }

    fn failure(&self, error: OperationError) -> Result<MemberFault, OperationError> {
        singular(error)
    }
}

impl<R, D> StackOp<R, D> for LeftSolve<'_, Vec<D>>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: FactorScalar,
{
    const NAME: &'static str = "solve";
    const KERNEL: (DenseFactorization, FactorGauge) =
        (DenseFactorization::Solve, FactorGauge::AsSolved);
    // As in eager, a non-finite entry goes through the solve.
    const FAMILY: Option<FactorFamily> = None;
    type Factor = D;
    type Spectrum = RealOf<D>;

    fn routes(&self, rhs: &BoundDynamicFusionMapSpace<R>) -> Result<StackRoutes<R>, Error> {
        self.rhs_routes(rhs)
    }

    fn divisor(&self) -> Option<StackSource<'_, D>> {
        Some(StackSource {
            storage: self.divisor,
            member_len: self.member_len,
            blocks: &self.blocks,
        })
    }

    fn failure(&self, error: OperationError) -> Result<MemberFault, OperationError> {
        singular(error)
    }
}

impl<R, D, const HERMITIAN: bool> StackOp<R, D> for Exponential<HERMITIAN>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: FactorScalar,
{
    const NAME: &'static str = "exp";
    const KERNEL: (DenseFactorization, FactorGauge) = (exp_route(HERMITIAN), FactorGauge::AsSolved);
    const FAMILY: Option<FactorFamily> = Some(FactorFamily::Exp);
    type Factor = D;
    type Spectrum = RealOf<D>;

    fn routes(&self, source: &BoundDynamicFusionMapSpace<R>) -> Result<StackRoutes<R>, Error> {
        exp_routes(source)
    }

    fn failure(&self, error: OperationError) -> Result<MemberFault, OperationError> {
        Err(match error {
            OperationError::Dense(error) => exp_error(error),
            error => error,
        })
    }
}

/// The inverse and the left solve of tensors and stacks on one storage.
#[doc(hidden)]
pub trait SolveExec<R, D>: FactorExec<R, D> + StackExec<D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: FactorScalar,
{
    /// [`TensorMap::inv`].
    fn inv(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &TensorMap<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<TensorMap<R, D, Self>, Error>;

    /// The dense route of [`TensorMap::solve`] on operands of one rule, each
    /// with its leg roles.
    fn solve(
        _: ExecToken,
        engines: &mut Engines<'_>,
        divisor: (&TensorMap<R, D, Self>, &[usize], &[usize]),
        rhs: (&TensorMap<R, D, Self>, &[usize], &[usize]),
    ) -> Result<TensorMap<R, D, Self>, Error>;

    /// The payload of the inverse of every member of `source`, whose
    /// structure `routes` ([`inverse_routes`]) admitted.
    fn stack_inv(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &StackedTensorMap<R, D, Self>,
        routes: &StackRoutes<R>,
    ) -> Result<Self, BatchError>;

    /// The payload of `op` on every member of `rhs`, whose structure `routes`
    /// ([`LeftSolve::rhs_routes`]) admitted.
    fn stack_solve(
        _: ExecToken,
        engines: &mut Engines<'_>,
        op: &LeftSolve<'_, Self>,
        rhs: &StackedTensorMap<R, D, Self>,
        routes: &StackRoutes<R>,
    ) -> Result<Self, BatchError>;
}

impl<R, D> SolveExec<R, D> for Vec<D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + TypedAdjointSpace<R> + TypedTensorTransformDispatch<R, D>,
    D: AdvancedLinalgScalar,
{
    fn inv(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &TensorMap<R, D>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<TensorMap<R, D>, Error> {
        t.with_leg_roles(engines, rows, cols, |t, engines| t.factor_inv(engines))
    }

    fn solve(
        _: ExecToken,
        engines: &mut Engines<'_>,
        (divisor, rows, cols): (&TensorMap<R, D>, &[usize], &[usize]),
        (rhs, rhs_rows, rhs_cols): (&TensorMap<R, D>, &[usize], &[usize]),
    ) -> Result<TensorMap<R, D>, Error> {
        divisor.with_leg_roles(engines, rows, cols, |divisor, engines| {
            rhs.with_leg_roles(engines, rhs_rows, rhs_cols, |rhs, engines| {
                divisor.factor_solve(engines, rhs)
            })
        })
    }

    fn stack_inv(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &StackedTensorMap<R, D>,
        routes: &StackRoutes<R>,
    ) -> Result<Self, BatchError> {
        let mut solved = factor_stack_host(engines, source, routes, &Inverse)?;
        Ok(solved.payload.pop().ok_or_else(missing_factor)?)
    }

    fn stack_solve(
        _: ExecToken,
        engines: &mut Engines<'_>,
        op: &LeftSolve<'_, Self>,
        rhs: &StackedTensorMap<R, D>,
        routes: &StackRoutes<R>,
    ) -> Result<Self, BatchError> {
        let mut solved = factor_stack_host(engines, rhs, routes, op)?;
        Ok(solved.payload.pop().ok_or_else(missing_factor)?)
    }
}

impl<R, D, S> StackedTensorMap<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: AdvancedLinalgScalar,
    S: SolveExec<R, D>,
{
    /// The inverse of every member: member `i` of the result is
    /// [`TensorMap::inv`] of member `i`, on its space `domain <- codomain`.
    ///
    /// `rows` and `cols` are that method's: the current split is read in
    /// place, and any other first permutes all members in one replay. On the
    /// current split of a serial engine the result is the eager one bit for
    /// bit.
    ///
    /// ```
    /// use symtn::sector::{charge, U1FusionRule};
    /// use symtn::error::{BatchError, MemberFault};
    /// use symtn::{GradedSpace, StackedTensorMap, TensorMap};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let leg = GradedSpace::new(U1FusionRule, [(charge(0), 1)])?;
    /// let mut member =
    ///     |value: f64| TensorMap::from_subblock_fn(engine, [&leg], [&leg], |_, _| value);
    /// let (two, zero, four) = (member(2.0)?, member(0.0)?, member(4.0)?);
    ///
    /// let inverse = StackedTensorMap::pack(&[two.clone(), four])?.inv(engine, &[0], &[1])?;
    /// assert_eq!(inverse.diagview(engine)?[0].values, [0.5, 0.25]);
    ///
    /// let failed = StackedTensorMap::pack(&[two, zero])?.inv(engine, &[0], &[1]);
    /// let members = vec![(1, MemberFault::Singular)];
    /// assert_eq!(failed.err(), Some(BatchError::MemberRejected { members }));
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// # Cost
    ///
    /// One batch over all coupled sectors and members on the engine's lanes,
    /// one LU solve per block. The solutions of all members are written once
    /// to the engine's scratch and once to the result.
    ///
    /// # Errors
    ///
    /// The call fails as a whole:
    ///
    /// - [`BatchError::MemberRejected`] lists every singular member as
    ///   [`MemberFault::Singular`]. To name them, a coupled sector whose batch
    ///   failed is solved again member by member;
    /// - [`BatchError::Operation`] for codomain and domain that are not
    ///   isomorphic and for leg roles the permute of a member refuses; on
    ///   CUDA also for a stack too large for that permute, as
    ///   [`Self::qr_compact`]'s *Errors* state.
    ///
    /// As for one tensor, a non-finite entry is not refused.
    ///
    /// # CUDA storage
    ///
    /// Each member is the device tensor's inverse, by one body with it: see
    /// [`TensorMap::inv`]. Which blocks are batched depends on the member count,
    /// so a member can differ from its own inverse by rounding; where the choice
    /// is the same, the count changes no copy, transfer or batched call. The
    /// singular members are named from the statuses of the factorizations.
    pub fn inv(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Self, BatchError> {
        self.with_leg_roles(&mut cx.engines(), rows, cols, |t, engines| {
            require_isomorphic(&t.space, INV_NOT_ISOMORPHIC)?;
            let routes = inverse_routes(&t.space)?;
            let storage = S::stack_inv(EXEC, engines, t, &routes)?;
            let output = routes.payload.into_iter().next();
            Ok(t.with_space(output.ok_or_else(missing_factor)?.space, storage)?)
        })
    }

    /// Solves `self * x = rhs` for every member: member `i` of the result is
    /// [`TensorMap::solve`] of member `i` of `self` and member `i` of `rhs`,
    /// on the space `domain(self) <- domain(rhs)`.
    ///
    /// `rows`, `cols` and `rhs_rows`, `rhs_cols` are the leg roles of the two
    /// stacks, as for [`Self::inv`]. On the current splits of a serial engine
    /// the result is the eager one bit for bit.
    ///
    /// ```
    /// use symtn::sector::{charge, U1FusionRule};
    /// use symtn::{GradedSpace, StackedTensorMap, TensorMap};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let leg = GradedSpace::new(U1FusionRule, [(charge(0), 1)])?;
    /// let mut stack = |values: [f64; 2]| {
    ///     let [a, b] = values
    ///         .map(|value| TensorMap::from_subblock_fn(engine, [&leg], [&leg], |_, _| value));
    ///     StackedTensorMap::pack(&[a?, b?])
    /// };
    /// let (a, b) = (stack([2.0, 4.0])?, stack([6.0, 2.0])?);
    ///
    /// let x = a.solve(engine, &[0], &[1], &b, &[0], &[1])?;
    /// assert_eq!(x.diagview(engine)?[0].values, [3.0, 0.5]);
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// # Cost
    ///
    /// As for [`Self::inv`]. A stack on its current split is read in place.
    ///
    /// # Errors
    ///
    /// The call fails as a whole:
    ///
    /// - [`BatchError::MemberRejected`] lists every member with a singular
    ///   divisor as [`MemberFault::Singular`], as [`Self::inv`] does;
    /// - [`BatchError::Operation`] with [`Error::RuleMismatch`] for stacks of
    ///   different rules, then for leg roles a permute refuses, different
    ///   member counts, unequal codomains and a divisor whose
    ///   codomain and domain are not isomorphic. On CUDA also for a stack too
    ///   large for one of the permutes, as [`Self::qr_compact`]'s *Errors*
    ///   state.
    ///
    /// As for one tensor, a non-finite entry is not refused.
    ///
    /// # CUDA storage
    ///
    /// As for [`Self::inv`], with the cost of [`TensorMap::solve`] there.
    pub fn solve(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
        rhs: &Self,
        rhs_rows: &[usize],
        rhs_cols: &[usize],
    ) -> Result<Self, BatchError> {
        if self.space.space().rule_identity() != rhs.space.space().rule_identity() {
            return Err(Error::RuleMismatch.into());
        }
        self.with_leg_roles(&mut cx.engines(), rows, cols, |a, engines| {
            rhs.with_leg_roles(engines, rhs_rows, rhs_cols, |rhs, engines| {
                common_members(a, rhs)?;
                admit_solve(&a.space, &rhs.space)?;

                let op = LeftSolve::new(&a.space, (&a.storage, a.member_len), &rhs.space)?;
                let routes = op.rhs_routes(&rhs.space)?;
                let storage = S::stack_solve(EXEC, engines, &op, rhs, &routes)?;
                // As in eager, the result keeps the divisor's provider.
                Ok(a.with_space(op.solution_space(&a.space)?, storage)?)
            })
        })
    }
}

/// The exponential of tensors and stacks on one storage.
#[doc(hidden)]
pub trait ExpExec<R, D>: FactorExec<R, D> + StackExec<D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: FactorScalar,
{
    /// [`TensorMap::exp`].
    fn exp(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &TensorMap<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<TensorMap<R, D, Self>, Error>;

    /// The payload of the exponential of every member of `source`, whose
    /// structure `routes` ([`exp_routes`]) admitted.
    fn stack_exp(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &StackedTensorMap<R, D, Self>,
        routes: &StackRoutes<R>,
    ) -> Result<Self, BatchError>;
}

impl<R, D> ExpExec<R, D> for Vec<D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + TypedAdjointSpace<R> + TypedTensorTransformDispatch<R, D>,
    D: AdvancedLinalgScalar,
{
    fn exp(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &TensorMap<R, D>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<TensorMap<R, D>, Error> {
        t.with_leg_roles(engines, rows, cols, |t, engines| t.factor_exp(engines))
    }

    fn stack_exp(
        _: ExecToken,
        engines: &mut Engines<'_>,
        source: &StackedTensorMap<R, D>,
        routes: &StackRoutes<R>,
    ) -> Result<Self, BatchError> {
        let len = source.member_len;
        // The members of the two routes; those not Hermitian first, because
        // only they can hold a non-finite entry.
        let mut kinds = [Vec::new(), Vec::new()];
        for member in 0..source.members {
            let data = &source.storage[member * len..][..len];
            let hermitian = exp_hermitian_regions(data, &routes.source_regions);
            kinds[usize::from(hermitian.map_err(Error::from)?)].push(member);
        }
        let mut image = |source: &StackedTensorMap<R, D>, hermitian: bool| {
            let mut solved = match hermitian {
                true => factor_stack_host(engines, source, routes, &Exponential::<true>)?,
                false => factor_stack_host(engines, source, routes, &Exponential::<false>)?,
            };
            Ok::<_, BatchError>(solved.payload.pop().ok_or_else(missing_factor)?)
        };
        if let Some(only) = kinds.iter().position(Vec::is_empty) {
            return image(source, only == 0);
        }
        let mut storage = symtn_tensors::zeroed_payload(source.storage.len());
        for (hermitian, members) in kinds.iter().enumerate() {
            let mut part = Vec::with_capacity(members.len() * len);
            for &member in members {
                part.extend_from_slice(&source.storage[member * len..][..len]);
            }
            let part = image(&source.with_storage(part, members.len()), hermitian == 1)?;
            for (&member, own) in members.iter().zip(part.chunks_exact(len.max(1))) {
                storage[member * len..][..len].copy_from_slice(own);
            }
        }
        Ok(storage)
    }
}

impl<R, D, S> StackedTensorMap<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: AdvancedLinalgScalar,
    S: ExpExec<R, D>,
{
    /// The exponential of every member: member `i` of the result is
    /// [`TensorMap::exp`] of member `i`, on its space.
    ///
    /// Leg roles are [`Self::inv`]'s. The algorithm is chosen per member as
    /// eager chooses it per tensor, and on the current split of a serial engine
    /// the result is the eager one bit for bit.
    ///
    /// ```
    /// use symtn::sector::{charge, U1FusionRule};
    /// use symtn::{GradedSpace, StackedTensorMap, TensorMap};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let leg = GradedSpace::new(U1FusionRule, [(charge(0), 2)])?;
    /// // `[0 x; 0 0]`, whose exponential is `[1 x; 0 1]`.
    /// let mut member = |x: f64| {
    ///     TensorMap::from_subblock_fn(engine, [&leg], [&leg], |_, at| {
    ///         if at[0] < at[1] { x } else { 0.0 }
    ///     })
    /// };
    /// let stack = StackedTensorMap::pack(&[member(0.0)?, member(3.0)?])?;
    ///
    /// let exp = stack.exp(engine, &[0], &[1])?;
    /// for (i, x) in [0.0, 3.0].into_iter().enumerate() {
    ///     let member = exp.member(engine, i)?;
    ///     for (got, want) in member.dense_data()?.iter().zip([1.0, 0.0, x, 1.0]) {
    ///         assert!((got - want).abs() < 1e-12);
    ///     }
    /// }
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// # Cost
    ///
    /// One batch over all coupled sectors and members on the engine's lanes,
    /// written once to the engine's scratch and once to the result. A stack
    /// with both Hermitian and other members takes one batch for each kind,
    /// on copies of their payloads, and copies the results together; the
    /// copies exist until the call returns.
    ///
    /// # Errors
    ///
    /// The call fails as a whole with [`BatchError::Operation`], for the
    /// reasons of [`TensorMap::exp`] and, on CUDA, for a stack too large for
    /// the permute of its leg roles, as [`Self::qr_compact`]'s *Errors* state.
    /// A non-finite entry of any member is refused before any solve.
    ///
    /// # CUDA storage
    ///
    /// Each member is the device tensor's exponential, by one body with it:
    /// see [`TensorMap::exp`], whose cost holds for the stack. Members of both
    /// kinds add one gather launch and one copy launch for each kind. The
    /// member count adds a cuBLAS GEMM only for a large block that is not
    /// Hermitian and whose members differ in their squarings, or whose
    /// balancing is undone.
    pub fn exp(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Self, BatchError> {
        self.with_leg_roles(&mut cx.engines(), rows, cols, |t, engines| {
            let family = EndomorphismFamily::Exp;
            family
                .require_endomorphism(t.space.space().homspace())
                .map_err(Error::from)?;
            let regions = regions_of(&t.space)?;
            validate_endomorphism_region_stacking(&regions, family).map_err(Error::from)?;

            let routes = exp_routes(&t.space)?;
            let storage = S::stack_exp(EXEC, engines, t, &routes)?;
            Ok(t.with_space(t.space.clone(), storage)?)
        })
    }
}
