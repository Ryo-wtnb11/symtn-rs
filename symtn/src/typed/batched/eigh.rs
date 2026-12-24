#[cfg(feature = "cuda")]
use super::factor::{CudaStackOp, StackPayloads};
use super::factor::{StackFactorExec, StackFactors, StackOp, StackOutput, StackRoutes};
use super::*;
#[cfg(feature = "cuda")]
use crate::typed::ensure_cuda_owns;
use crate::typed::{Eigh, ExecContext};
use symtn_dense::{DenseFactorization, FactorGauge};
use symtn_matrixalgebra::seam::{op::EighFull, EighScratch, FactorFamily, MemberBlock, Solved};

impl<R, D, S> StackedTensorMap<R, D, S>
where
    R: TypedSectorAdmission<
            Sector = <R as SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = symtn_core::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra
        + SectorCodec,
    D: FactorizationScalar,
    S: StackFactorExec<R, D, EighFull>,
{
    /// The Hermitian eigendecomposition `t v = v d` of every member: member
    /// `i` of `d` and `v` is [`TensorMap::eigh_full`] of member `i`, with its
    /// spaces, ascending order and gauge. `d` is a dense stack; read its
    /// eigenvalues with [`Self::diagview`].
    ///
    /// `rows`, `cols` and `hermitian_tol` are that method's. A stack has no
    /// batched permute, so `rows` and `cols` must be the members' current
    /// split (`0..nout` and `nout..rank`). On a serial Host engine the
    /// factors are the eager ones bit for bit; on a pooled one they may
    /// differ in the last bits where the solver runs a block at another
    /// thread width than eager.
    ///
    /// ```
    /// use symtn::sector::{charge, U1FusionRule};
    /// use symtn::{Eigh, GradedSpace, HermitianTol, StackedTensorMap, TensorMap};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let leg = GradedSpace::new(U1FusionRule, [(charge(0), 2)])?;
    /// // Eigenvalues `x - 1` and `x + 1`.
    /// let mut member = |x: f64| {
    ///     TensorMap::from_subblock_fn(engine, [&leg], [&leg], |_, at| {
    ///         if at[0] == at[1] { x } else { 1.0 }
    ///     })
    /// };
    /// let rho = StackedTensorMap::pack(&[member(1.0)?, member(5.0)?])?;
    ///
    /// let Eigh { d, v } = rho.eigh_full(engine, &[0], &[1], HermitianTol::DEFAULT)?;
    /// let spectra = d.diagview(engine)?;
    /// // One entry per sector, the members one after the other.
    /// let expected: [f64; 4] = [0.0, 2.0, 4.0, 6.0];
    /// for (got, want) in spectra[0].values.iter().zip(expected) {
    ///     assert!((got - want).abs() < 1e-12);
    /// }
    /// assert_eq!(v.len(), 2);
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// # Cost
    ///
    /// The coupled-sector routes are derived per call, as eager does, once
    /// whatever the member count `B`.
    ///
    /// **Host**: every member is admitted (the eager Hermitian and
    /// finite-input rules) before any member is solved. The solve is one
    /// executor batch with one strided `[n, n, B]` input per nonempty coupled
    /// sector, read in place. Two output buffers are allocated. The solver's
    /// output (as large as `v` plus the eigenvalues) stays in the caller's
    /// CPU engine between calls while it fits the engine's limit
    /// ([`crate::scratch`]); beyond the limit it is allocated per call. The
    /// number of allocations of a warm call does not grow with `B` on a
    /// serial engine.
    ///
    /// **CUDA**: per call, whatever `B`: one admission upload, launch and
    /// download; one Tenferro solver call per coupled sector (each reads its
    /// solver status, a host barrier, inside the backend); one spectra
    /// download, from which the host derives the ascending order; one upload
    /// of the `B · Σ n` ordered eigenvalues and one strided copy per sector
    /// onto `d`'s diagonals; and per sector one gauge launch, one column
    /// gather with its `[B · n, 2]` index upload, and one strided copy into
    /// `v`. `d` and `v` are one zeroed device allocation each (a memset, no
    /// upload), made after the last solve. Every buffer is freed in the order
    /// of the engine's stream, after the work submitted before, also when the
    /// call fails. A solver call is one cuSOLVER `XsyevBatched` launch on
    /// cuSOLVER 11.7.1 or newer; an older library runs one `syevd` per member
    /// inside it. With `B > 1` the batched solver may differ from eager in
    /// the last bits, so device results are deterministic for a fixed `B` but
    /// not bit-stable across `B`.
    ///
    /// # Errors
    ///
    /// The batch fails as a whole, and no factor is returned.
    ///
    /// - [`BatchError::MemberRejected`] lists every non-Hermitian member,
    ///   found before any solve, or every member with a non-finite
    ///   eigenvalue, found after the solves.
    /// - [`BatchError::Operation`] is the error the eager operation reports,
    ///   and [`Error::InvalidArgument`] for leg roles other than the current
    ///   split. Each member's first failing coupled sector decides, as in
    ///   eager: on Host an eigensolver that does not converge is the error of
    ///   the whole call. The solver does not say which member of a sector
    ///   failed, so when members are already rejected the sector is solved
    ///   again for each of the others.
    /// - [`BatchError::Solver`] on CUDA, when the solver reports a numerical
    ///   failure on a block.
    ///
    /// On CUDA a complex stack of more than one member is refused with
    /// `OperationError::Dense(DenseError::Unsupported)` before any device
    /// work, because Tenferro offers no way to require its batched solver.
    #[allow(clippy::type_complexity)]
    pub fn eigh_full(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
        hermitian_tol: HermitianTol,
    ) -> Result<Eigh<Self, StackedTensorMap<R, RealOf<D>, S::Spectrum>>, BatchError> {
        // Checked before the admission of a member, which reads every
        // `InvalidArgument` of the region check as a non-Hermitian member.
        hermitian_tol.validate().map_err(Error::from)?;
        self.factor(cx, rows, cols, &EighFull { hermitian_tol })
    }
}

/// `eigh_full` keeps every eigenpair, so nothing in its routes depends on the
/// payload.
impl<R, D> StackOp<R, D> for EighFull
where
    R: TypedSectorAdmission<
            Sector = <R as SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = symtn_core::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra
        + SectorCodec,
    D: FactorScalar,
{
    const NAME: &'static str = "a stacked eigh_full";
    const KERNEL: (DenseFactorization, FactorGauge) =
        (DenseFactorization::Eigh, FactorGauge::LargestInLeft);
    const FAMILY: FactorFamily = FactorFamily::Eigh;
    type Output<S: FactorExec<R, D>> =
        Eigh<StackedTensorMap<R, D, S>, StackedTensorMap<R, RealOf<D>, S::Spectrum>>;

    /// Eager's routes: each coupled sector's rank is its full `n`.
    fn routes(&self, source: &BoundDynamicFusionMapSpace<R>) -> Result<StackRoutes<R>, Error> {
        let space = source.space();
        symtn_matrixalgebra::seam::EndomorphismFamily::EighFull
            .require_endomorphism(space.homspace())?;
        let regions = space
            .structure()
            .coupled_sector_regions(space.nout())?
            .ok_or(OperationError::Internal {
                message: "a stacked eigh_full needs packed coupled-sector regions",
            })?;
        if regions.iter().any(|region| region.rows() != region.cols()) {
            return Err(OperationError::SpaceMismatch {
                message: symtn_matrixalgebra::seam::EIGH_NOT_SQUARE,
            }
            .into());
        }
        symtn_matrixalgebra::seam::validate_endomorphism_region_stacking(
            &regions,
            symtn_matrixalgebra::seam::EndomorphismFamily::EighFull,
        )?;
        let plan = symtn_matrixalgebra::seam::compact_factor_routes::<
            symtn_core::MultiplicityFreeAdmissionMode,
            R,
        >(source)?;
        let middle = plan.bond_space::<symtn_core::MultiplicityFreeAdmissionMode, R>(source)?;
        let bond = crate::typed::inspection::dense_diagonals(&middle, "eigh_full")?;
        let count = plan.executed_routes().count();
        let mut shapes = Vec::with_capacity(count);
        let mut sources = Vec::with_capacity(count);
        let mut vectors = Vec::with_capacity(count);
        let mut diagonals = Vec::with_capacity(count);
        for (route, left, _) in plan.executed_routes() {
            // Owned facade storage is canonical, so an eigenvector region
            // is the solver's block as it is, on both placements.
            if !plan.left_preserves_trees(route) {
                return Err(internal_layout_error(
                    "an EIGH eigenvector region does not reproduce its source tree layout",
                ));
            }
            let n = route.rank();
            let diagonal = bond
                .binary_search_by_key(&route.sector(), |diagonal| diagonal.sector)
                .ok()
                .map(|at| &bond[at])
                .filter(|diagonal| diagonal.count == n)
                .ok_or_else(|| {
                    internal_layout_error("an EIGH route has no matching diagonal block")
                })?;
            let block = |offset| MemberBlock {
                offset,
                strides: [1, n],
            };
            shapes.push([n, n]);
            sources.push(block(regions[route.source_region()].range().start));
            vectors.push(block(plan.left_regions()[left].range().start));
            diagonals.push(MemberBlock {
                offset: diagonal.offset,
                strides: [diagonal.step, 0],
            });
        }
        Ok(StackRoutes {
            shapes,
            sources,
            payload: vec![StackOutput {
                space: plan.left_space(source)?,
                blocks: vectors,
                identities: Vec::new(),
            }],
            real: Some(StackOutput {
                space: middle,
                blocks: diagonals,
                identities: Vec::new(),
            }),
            source_regions: regions,
        })
    }

    /// The Hermitian rule also rejects every non-finite entry, so there is no
    /// separate finite-input scan.
    fn admit(&self, member: &[D], routes: &StackRoutes<R>) -> Result<Option<MemberFault>, Error> {
        match symtn_matrixalgebra::seam::validate_hermitian_regions(
            member,
            &routes.source_regions,
            self.hermitian_tol,
        ) {
            Ok(()) => Ok(None),
            // The routes admitted the shapes, so this is the content rule,
            // the only other error the check reports.
            Err(OperationError::InvalidArgument { .. }) => Ok(Some(MemberFault::NotHermitian)),
            Err(other) => Err(other.into()),
        }
    }

    fn settle(
        &self,
        shapes: &[[usize; 2]],
    ) -> impl FnMut([usize; 2], &mut Solved<'_, D>) -> Result<(), MemberFault> + Send {
        let max_n = shapes.iter().map(|shape| shape[0]).max().unwrap_or(0);
        let mut scratch = EighScratch::<D>::for_order(max_n);
        move |[n, _], solved| {
            let [vectors, _] = &mut solved.payload;
            symtn_matrixalgebra::seam::order_eigh_sector(solved.real, vectors, n, &mut scratch)
                .map_err(|_| MemberFault::NonFiniteEigenvalue)
        }
    }

    fn finish<S: FactorExec<R, D>>(
        &self,
        mut factors: StackFactors<'_, R, D, S>,
    ) -> Result<Self::Output<S>, Error> {
        Ok(Eigh {
            d: factors.real()?,
            v: factors.payload()?,
        })
    }
}

#[cfg(feature = "cuda")]
impl<R, D> CudaStackOp<R, D> for EighFull
where
    R: TypedSectorAdmission<
            Sector = <R as SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = symtn_core::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra
        + SectorCodec,
    D: FactorScalar,
{
    fn factor_cuda(
        &self,
        engines: &mut Engines<'_>,
        source: &StackedTensorMap<R, D, CudaStorage<D>>,
        routes: &StackRoutes<R>,
    ) -> Result<StackPayloads<CudaStorage<D>, CudaStorage<RealOf<D>>>, BatchError>
    where
        R::Mode: super::super::cuda_storage::CudaAdmission<R>,
        D: CudaFactorizationPayload,
    {
        eigh_stack_cuda(engines, source, routes, self.hermitian_tol)
    }
}

/// The device kernel. Every buffer it drops, on any path, is freed in stream
/// order by the runtime that owns it, so work already submitted on it
/// finishes first.
#[cfg(feature = "cuda")]
fn eigh_stack_cuda<R, D>(
    engines: &mut Engines<'_>,
    source: &StackedTensorMap<R, D, CudaStorage<D>>,
    routes: &StackRoutes<R>,
    hermitian_tol: HermitianTol,
) -> Result<StackPayloads<CudaStorage<D>, CudaStorage<RealOf<D>>>, BatchError>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + super::super::cuda_storage::CudaAdmission<R>,
    D: CudaFactorizationPayload,
{
    let payloads = |v, d| StackPayloads {
        payload: vec![v],
        real: Some(d),
    };
    let (members, len) = (source.members, source.member_len);
    let mut lease =
        crate::engine_lease::cuda_call(crate::typed::cuda_engine(engines, &source.storage))?;
    let cuda = &mut *lease;
    ensure_cuda_owns(cuda, "eigh_full", &[&source.storage.0])?;

    let admission: Vec<(usize, usize)> = routes
        .source_regions
        .iter()
        .map(|region| (region.range().start, region.rows()))
        .collect();
    let accepted = symtn_dense::cuda_hermitian_regions_batched::<D>(
        cuda,
        &source.storage.0,
        &admission,
        members,
        len,
        hermitian_tol
            .resolve(<D as symtn_matrixalgebra::FactorScalar>::epsilon())
            .map_err(Error::from)?,
    )
    .map_err(dense_err)?;
    let rejected: Vec<_> = accepted
        .chunks(admission.len().max(1))
        .enumerate()
        .filter(|(_, member)| member.contains(&false))
        .map(|(member, _)| (member, MemberFault::NotHermitian))
        .collect();
    if !rejected.is_empty() {
        return Err(BatchError::MemberRejected { members: rejected });
    }

    let ([vectors_out], Some(spectra_out)) = (routes.payload.as_slice(), &routes.real) else {
        return Err(internal_layout_error("an EIGH has one factor and one spectrum").into());
    };
    let block_orders = || routes.shapes.iter().map(|shape| shape[0]);
    let mut device_spectra = Vec::with_capacity(routes.shapes.len());
    let mut vectors = Vec::with_capacity(routes.shapes.len());
    for (n, &MemberBlock { offset, .. }) in block_orders().zip(&routes.sources) {
        let (values, vector) = symtn_dense::cuda_eigh_region_batched::<D>(
            cuda,
            &source.storage.0,
            offset,
            n,
            members,
            len,
        )
        .map_err(|error| match error {
            // Only the solver's own status names a block; argument,
            // bounds and backend failures are the operation's.
            error @ symtn_dense::DenseError::NumericalFailure { .. } => BatchError::Solver {
                // The solved block's region: an empty one may share its start.
                block: admission
                    .iter()
                    .position(|&region| region == (offset, n))
                    .unwrap_or_default(),
                source: dense_err(error),
            },
            other => BatchError::Operation(dense_err(other)),
        })?;
        device_spectra.push(values);
        vectors.push(vector);
    }
    let raw = symtn_dense::cuda_download_batched_spectra::<D>(cuda, &device_spectra, members)
        .map_err(dense_err)?;
    drop(device_spectra);

    // Per member and sector, eager's order (one authority).
    let total: usize = block_orders().sum();
    let mut sorted = vec![RealOf::<D>::from_real(0.0); total * members];
    let mut orders = vec![0; total * members];
    let mut faults = Vec::new();
    for member in 0..members {
        let mut finite = true;
        let mut base = member * total;
        for n in block_orders() {
            let values = &raw[base..base + n];
            finite &= values.iter().all(|&value| value.into().is_finite());
            let order = &mut orders[base..base + n];
            symtn_matrixalgebra::seam::ascending_eigh_order(values, order);
            for (slot, &index) in sorted[base..base + n].iter_mut().zip(order.iter()) {
                *slot = values[index];
            }
            base += n;
        }
        if !finite {
            faults.push((member, MemberFault::NonFiniteEigenvalue));
        }
    }
    if !faults.is_empty() {
        return Err(BatchError::MemberRejected { members: faults });
    }

    let (d_len, v_len) = (spectra_out.member_len(), vectors_out.member_len());
    let mut d_storage =
        CudaStorage::<RealOf<D>>::zeros_members(cuda, d_len, members).map_err(Error::from)?;
    // Zero-filled although every element is overwritten below: Tenferro's
    // uninitialized allocation yields an owned tensor only through `unsafe`.
    let mut v_storage =
        CudaStorage::<D>::zeros_members(cuda, v_len, members).map_err(Error::from)?;
    if total == 0 {
        return Ok(payloads(v_storage, d_storage));
    }
    let values = CudaStorage::upload_owned(cuda, sorted).map_err(Error::from)?;
    let region = |n: usize, strides: [usize; 2], offset: usize| {
        symtn_dense::CudaRegion::new(vec![n, members], strides.to_vec(), offset).map_err(dense_err)
    };
    let mut spectrum = 0;
    for (index, (n, mut gauged)) in block_orders().zip(vectors).enumerate() {
        let MemberBlock {
            offset,
            strides: [step, _],
        } = spectra_out.blocks[index];
        symtn_dense::cuda_copy_strided_into::<RealOf<D>>(
            cuda,
            &values.0,
            &region(n, [1, total], spectrum)?,
            &mut d_storage.0,
            &region(n, [step, d_len], offset)?,
        )
        .map_err(dense_err)?;
        let columns: Vec<usize> = (0..members)
            .flat_map(|member| orders[member * total + spectrum..][..n].iter().copied())
            .collect();
        // Eager's gauge, on every member's columns at once: the
        // `[n, n, B]` buffer is one stacked factor.
        symtn_dense::cuda_column_gauge::<D>(cuda, &mut gauged, None).map_err(dense_err)?;
        symtn_dense::cuda_gather_columns_batched_into::<D>(
            cuda,
            &mut v_storage.0,
            vectors_out.blocks[index].offset,
            n,
            v_len,
            &gauged,
            n,
            members,
            &columns,
            &[(0, 0, n)],
        )
        .map_err(dense_err)?;
        spectrum += n;
    }
    Ok(payloads(v_storage, d_storage))
}
