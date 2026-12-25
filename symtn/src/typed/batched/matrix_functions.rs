//! The stacked inverse, left solve and exponential.

use super::contract_batch::common_members;
use super::factor::{missing_factor, StackOp, StackRoutes};
use super::routes::{block_routes, regions_of};
use super::*;
use crate::typed::dispatch::TypedTensorTransformDispatch;
use crate::typed::factorize::{
    admit_solve, output_space, require_isomorphic, solve_homspace, swapped_space,
    INV_NOT_ISOMORPHIC,
};
use crate::typed::ExecContext;
use symtn_core::FusionTreeHomSpace;
use symtn_dense::{DenseError, DenseFactorization, FactorGauge};
use symtn_matrixalgebra::seam::{
    exp_error, exp_hermitian_regions, exp_route, validate_endomorphism_region_stacking,
    EndomorphismFamily, FactorFamily, MemberBlock, StackSource,
};

/// The inverse of every block.
struct Inverse;

/// The left solve of every block of the right-hand sides by the divisor of
/// the same sector.
struct LeftSolve<'a, D> {
    divisor: StackSource<'a, D>,
    /// The divisor's regions, one per entry of `divisor.blocks`.
    regions: Vec<&'a CoupledSectorRegion>,
    /// The space of the solution.
    homspace: FusionTreeHomSpace,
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
        block_routes(source, swapped_space(source)?, |from, to| {
            to.row_trees() == from.col_trees() && to.col_trees() == from.row_trees()
        })
    }

    fn failure(&self, error: OperationError) -> Result<MemberFault, OperationError> {
        singular(error)
    }
}

impl<R, D> StackOp<R, D> for LeftSolve<'_, D>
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
        let mut divisors = self.regions.iter();
        let routes = block_routes(
            rhs,
            output_space(rhs, self.homspace.clone())?,
            |from, to| {
                to.col_trees() == from.col_trees()
                    && divisors.next().is_some_and(|divisor| {
                        divisor.coupled() == from.coupled()
                            && divisor.row_trees() == from.row_trees()
                            && divisor.col_trees() == to.row_trees()
                    })
            },
        )?;
        Ok(routes)
    }

    fn divisor(&self) -> Option<StackSource<'_, D>> {
        Some(self.divisor)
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
        block_routes(source, source.clone(), |from, to| from == to)
    }

    fn failure(&self, error: OperationError) -> Result<MemberFault, OperationError> {
        Err(match error {
            OperationError::Dense(error) => exp_error(error),
            error => error,
        })
    }
}

impl<R, D> StackedTensorMap<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + TypedTensorTransformDispatch<R, D> + TypedTensorRootDispatch<R>,
    D: FactorizationScalar,
{
    /// The one output of `op`, whose routes have exactly one.
    fn image<O: StackOp<R, D, Factor = D>>(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
        op: &O,
    ) -> Result<Self, BatchError> {
        let (routes, payloads) = self.solve_host(cx, rows, cols, op)?;
        let output = routes.payload.into_iter().zip(payloads.payload).next();
        let (output, storage) = output.ok_or_else(missing_factor)?;
        Ok(self.with_space(output.space, storage)?)
    }

    /// The inverse of every member: member `i` of the result is
    /// [`TensorMap::inv`] of member `i`, on its space `domain <- codomain`.
    ///
    /// `rows` and `cols` must be the members' current split, as for
    /// [`Self::svd_compact`]. On a serial engine the result is the eager one
    /// bit for bit.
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
    ///   isomorphic and for leg roles other than the current split.
    ///
    /// As for one tensor, a non-finite entry is not refused.
    ///
    /// # CUDA storage
    ///
    /// A device stack has no inverse, so the call does not compile.
    pub fn inv(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Self, BatchError> {
        self.admit_split("inv", rows, cols)?;
        require_isomorphic(&self.space, INV_NOT_ISOMORPHIC)?;
        self.image(cx, rows, cols, &Inverse)
    }

    /// Solves `self * x = rhs` for every member: member `i` of the result is
    /// [`TensorMap::solve`] of member `i` of `self` and member `i` of `rhs`,
    /// on the space `domain(self) <- domain(rhs)`.
    ///
    /// `rows`, `cols` and `rhs_rows`, `rhs_cols` must be the current splits of
    /// the two stacks, as for [`Self::svd_compact`]. On a serial engine the
    /// result is the eager one bit for bit.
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
    /// As for [`Self::inv`]. Both stacks are read in place.
    ///
    /// # Errors
    ///
    /// The call fails as a whole:
    ///
    /// - [`BatchError::MemberRejected`] lists every member with a singular
    ///   divisor as [`MemberFault::Singular`], as [`Self::inv`] does;
    /// - [`BatchError::Operation`] with [`Error::RuleMismatch`] for stacks of
    ///   different rules, then for leg roles other than the current splits,
    ///   different member counts, unequal codomains and a divisor whose
    ///   codomain and domain are not isomorphic.
    ///
    /// As for one tensor, a non-finite entry is not refused.
    ///
    /// # CUDA storage
    ///
    /// A device stack has no left solve, so the call does not compile.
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
        self.admit_split("solve", rows, cols)?;
        rhs.admit_split("solve", rhs_rows, rhs_cols)?;
        common_members(self, rhs)?;
        admit_solve(&self.space, &rhs.space)?;

        let (own, other) = (regions_of(&self.space)?, regions_of(&rhs.space)?);
        // The divisors of the right-hand side's blocks; a sector it does not
        // have is not solved.
        let regions: Vec<_> = other
            .iter()
            .filter_map(|region| {
                let at = own.binary_search_by_key(&region.coupled(), CoupledSectorRegion::coupled);
                at.ok().map(|at| &own[at])
            })
            .collect();
        let blocks: Vec<_> = regions
            .iter()
            .map(|region| MemberBlock {
                offset: region.range().start,
                strides: [1, region.rows()],
            })
            .collect();
        let homspace = solve_homspace(&self.space, &rhs.space);
        let op = LeftSolve {
            divisor: StackSource {
                storage: &self.storage,
                member_len: self.member_len,
                blocks: &blocks,
            },
            regions,
            homspace: homspace.clone(),
        };
        let solution = rhs.image(cx, rhs_rows, rhs_cols, &op)?;
        // As in eager, the result keeps the divisor's provider.
        Ok(self.with_space(output_space(&self.space, homspace)?, solution.storage)?)
    }

    /// The exponential of every member: member `i` of the result is
    /// [`TensorMap::exp`] of member `i`, on its space.
    ///
    /// `rows` and `cols` must be the members' current split, as for
    /// [`Self::svd_compact`]. The algorithm is chosen per member as eager
    /// chooses it per tensor, and on a serial engine the result is the eager
    /// one bit for bit.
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
    /// reasons of [`TensorMap::exp`] and for leg roles other than the current
    /// split. A non-finite entry of any member is refused before any solve.
    ///
    /// # CUDA storage
    ///
    /// A device stack has no exponential, so the call does not compile.
    pub fn exp(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Self, BatchError> {
        self.admit_split("exp", rows, cols)?;
        let family = EndomorphismFamily::Exp;
        family
            .require_endomorphism(self.space.space().homspace())
            .map_err(Error::from)?;
        let regions = regions_of(&self.space)?;
        validate_endomorphism_region_stacking(&regions, family).map_err(Error::from)?;

        // The members of the two routes; those not Hermitian first, because
        // only they can hold a non-finite entry.
        let mut routes = [Vec::new(), Vec::new()];
        for member in 0..self.members {
            let data = &self.storage[member * self.member_len..][..self.member_len];
            let hermitian = exp_hermitian_regions(data, &regions).map_err(Error::from)?;
            routes[usize::from(hermitian)].push(member);
        }
        match &routes {
            [_, hermitian] if hermitian.is_empty() => {
                return self.image(cx, rows, cols, &Exponential::<false>)
            }
            [others, _] if others.is_empty() => {
                return self.image(cx, rows, cols, &Exponential::<true>)
            }
            _ => {}
        }
        let mut storage = symtn_tensors::zeroed_payload(self.storage.len());
        for (hermitian, members) in routes.iter().enumerate() {
            let part = self.select(cx, members)?;
            let part = match hermitian == 1 {
                true => part.image(cx, rows, cols, &Exponential::<true>)?,
                false => part.image(cx, rows, cols, &Exponential::<false>)?,
            };
            let own = part.storage.chunks_exact(self.member_len.max(1));
            for (&member, own) in members.iter().zip(own) {
                storage[member * self.member_len..][..self.member_len].copy_from_slice(own);
            }
        }
        Ok(self.with_space(self.space.clone(), storage)?)
    }
}
