use super::*;
use crate::engine_lease::EighStackScratch;
#[cfg(feature = "cuda")]
use crate::typed::ensure_cuda_owns;
use crate::typed::{Eigh, Engines, ExecContext, EXEC};

/// The factors of a stacked `eigh_full` on storage `S`.
pub(in crate::typed) type StackEigh<R, D, S> = Eigh<
    StackedTensorMap<R, D, S>,
    StackedTensorMap<R, RealOf<D>, <S as FactorExec<R, D>>::Spectrum>,
>;

/// The data-independent part of a stacked eigendecomposition, derived from
/// one member's structure for either placement (`eigh_full` keeps every
/// eigenpair, so nothing depends on the payload). Every per-route table
/// follows the order of the executed (nonzero-rank) coupled sectors.
#[doc(hidden)]
pub struct EighRoutes<R> {
    /// One member's coupled-sector regions, for admission.
    source_regions: Arc<[CoupledSectorRegion]>,
    left_space: BoundDynamicFusionMapSpace<R>,
    middle_space: BoundDynamicFusionMapSpace<R>,
    /// Each route's region in `source_regions`.
    #[cfg(feature = "cuda")]
    regions: Vec<usize>,
    /// Each route's coupled sector in a source member, `(offset, n)`.
    sectors: Vec<(usize, usize)>,
    /// Offset of each route's `n x n` eigenvector region within a member.
    targets: Vec<usize>,
    /// Each route's diagonal in `d`: `(offset, step)` within a member.
    diagonals: Vec<(usize, usize)>,
    /// Eigenvalues per member (`Σ n` over the routes).
    spectrum_len: usize,
}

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
    S: FactorExec<R, D> + StackExec<D>,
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
        // Checked before the kernels: the Host one reads every
        // `InvalidArgument` of the region check as a non-Hermitian member.
        hermitian_tol.validate().map_err(Error::from)?;
        let routes = EighRoutes::new(self, rows, cols)?;
        S::eigh_full_stack(EXEC, &mut cx.engines(), self, &routes, hermitian_tol)
    }
}

/// Every diagonal fusion-tree block of a `bond <- bond` structure as
/// `(coupled sector, offset, step, count)`, read as eager
/// `diagonal_bond_data` reads it.
fn sector_diagonals(
    structure: &symtn_core::BlockStructure,
) -> Result<Vec<(SectorId, usize, usize, usize)>, Error> {
    let mut diagonals = Vec::with_capacity(structure.block_count());
    for index in 0..structure.block_count() {
        let block = structure.block(index)?;
        let symtn_core::BlockKey::FusionTree(tree) = block.key() else {
            continue;
        };
        let strides = block.strides();
        let shape = block.shape();
        diagonals.push((
            tree.codomain_tree().coupled(),
            block.offset(),
            strides[0] + strides[1],
            shape[0].min(shape[1]),
        ));
    }
    Ok(diagonals)
}

impl<R> EighRoutes<R>
where
    R: TypedSectorAdmission<
            Sector = <R as SectorCodec>::Sector,
            Error = symtn_core::FusionAlgebraError,
            Mode = symtn_core::MultiplicityFreeAdmissionMode,
        > + MultiplicityFreeRigidSymbols
        + CheckedFusionAlgebra
        + SectorCodec,
{
    /// Admits the split and the structure, and derives the eager routes from
    /// it: each coupled sector's rank is its full `n`.
    fn new<D, S>(
        source: &StackedTensorMap<R, D, S>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Self, Error> {
        let space = source.space.space();
        let nout = space.nout();
        if !rows.iter().copied().eq(0..nout) || !cols.iter().copied().eq(nout..space.rank()) {
            return Err(Error::InvalidArgument(
                "a stacked eigh_full supports only the members' current split; \
                 permute the members before pack"
                    .to_owned(),
            ));
        }
        symtn_matrixalgebra::seam::EndomorphismFamily::EighFull
            .require_endomorphism(space.homspace())?;
        let regions =
            space
                .structure()
                .coupled_sector_regions(nout)?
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
        >(&source.space)?;
        let left_space = plan.left_space(&source.space)?;
        let middle_space =
            plan.bond_space::<symtn_core::MultiplicityFreeAdmissionMode, R>(&source.space)?;
        let bond = sector_diagonals(middle_space.space().structure())?;
        let count = plan.executed_routes().count();
        #[cfg(feature = "cuda")]
        let mut region_of = Vec::with_capacity(count);
        let mut sectors = Vec::with_capacity(count);
        let mut targets = Vec::with_capacity(count);
        let mut diagonals = Vec::with_capacity(count);
        let mut spectrum_len = 0;
        for (route, left, _) in plan.executed_routes() {
            // Owned facade storage is canonical, so an eigenvector region
            // is the solver's block as it is, on both placements.
            if !plan.left_preserves_trees(route) {
                return Err(internal_layout_error(
                    "an EIGH eigenvector region does not reproduce its source tree layout",
                ));
            }
            let n = route.rank();
            let diagonal = match bond.iter().find(|entry| entry.0 == route.sector()) {
                Some(&(_, offset, step, count)) if count == n => (offset, step),
                _ => {
                    return Err(internal_layout_error(
                        "an EIGH route has no matching diagonal block",
                    ))
                }
            };
            #[cfg(feature = "cuda")]
            region_of.push(route.source_region());
            sectors.push((regions[route.source_region()].range().start, n));
            targets.push(plan.left_regions()[left].range().start);
            diagonals.push(diagonal);
            spectrum_len += n;
        }
        Ok(Self {
            source_regions: regions,
            left_space,
            middle_space,
            #[cfg(feature = "cuda")]
            regions: region_of,
            sectors,
            targets,
            diagonals,
            spectrum_len,
        })
    }
}

impl<R: TypedSectorAdmission> EighRoutes<R> {
    /// The payload lengths of one member of `d` and of `v`.
    fn member_lens(&self) -> (usize, usize) {
        (
            self.middle_space.space().required_len(),
            self.left_space.space().required_len(),
        )
    }

    /// The factor stacks over their finished payloads.
    fn factors<D, S>(
        &self,
        source: &StackedTensorMap<R, D, S>,
        d: S::Spectrum,
        v: S,
    ) -> Result<StackEigh<R, D, S>, Error>
    where
        R::Mode: FusionMode<R>,
        D: FactorScalar,
        S: FactorExec<R, D>,
    {
        Ok(Eigh {
            d: source.with_space(self.middle_space.clone(), d)?,
            v: source.with_space(self.left_space.clone(), v)?,
        })
    }
}

/// The Host kernel: the solver writes the engine's scratch, from which each
/// block is checked, ordered and copied into the outputs.
pub(in crate::typed) fn eigh_stack_host<R, D>(
    engines: &mut Engines<'_>,
    source: &StackedTensorMap<R, D>,
    routes: &EighRoutes<R>,
    hermitian_tol: HermitianTol,
) -> Result<StackEigh<R, D, Vec<D>>, BatchError>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + TypedTensorTransformDispatch<R, D>,
    D: FactorizationScalar,
{
    crate::typed::admit_host_engine(engines)?;
    let members = source.members;
    let len = source.member_len;
    let rejected = source
        .storage
        .chunks_exact(len.max(1))
        .enumerate()
        .filter_map(|(member, data)| {
            match symtn_matrixalgebra::seam::validate_hermitian_regions(
                data,
                &routes.source_regions,
                hermitian_tol,
            ) {
                Ok(()) => None,
                // The routes admitted the shapes, so this is the content
                // rule, the only other error the check reports.
                Err(OperationError::InvalidArgument { .. }) => {
                    Some(Ok((member, MemberFault::NotHermitian)))
                }
                Err(other) => Some(Err(Error::from(other))),
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    if !rejected.is_empty() {
        return Err(BatchError::MemberRejected { members: rejected });
    }

    let (d_len, v_len) = routes.member_lens();
    let mut d_storage = symtn_tensors::zeroed_payload::<RealOf<D>>(d_len * members);
    let mut v_storage = symtn_tensors::zeroed_payload::<D>(v_len * members);
    let max_n = routes.sectors.iter().map(|&(_, n)| n).max().unwrap_or(0);
    let mut order = symtn_matrixalgebra::seam::EighScratch::<D>::for_order(max_n);
    let mut ascending = vec![RealOf::<D>::from_real(0.0); max_n];
    // The scope body is `Send`; the bound spaces are not, so it borrows only
    // the tables and the payloads.
    let storage = source.storage.as_slice();
    let (d_out, v_out) = (d_storage.as_mut_slice(), v_storage.as_mut_slice());
    let EighRoutes {
        sectors,
        targets,
        diagonals,
        ..
    } = routes;
    let mut dense = crate::engine_lease::lease_dense();
    let faults = EighStackScratch::<D>::with_engine(
        crate::typed::host_engine(engines),
        (v_len * members, routes.spectrum_len * members),
        |engine, vector_slab, value_slab| {
            // One linear-algebra scope for the batch: eager opens one per
            // member.
            symtn_matrixalgebra::seam::in_linalg_scope(engine, dense.dense(), |dense, engine| {
                for data in storage.chunks_exact(len.max(1)) {
                    symtn_matrixalgebra::seam::require_finite_eigh_input(data)?;
                }
                let mut failures = Vec::new();
                symtn_matrixalgebra::seam::eigh_stack_into(
                    engine,
                    dense,
                    storage,
                    len,
                    members,
                    sectors,
                    vector_slab,
                    value_slab,
                    |sector, error| {
                        failures.push((sector, error));
                        Ok(())
                    },
                )?;
                let mut failures = failures.into_iter().peekable();
                // In member order, one per member. As in eager, a member's
                // first failing sector decides, so a member listed here is not
                // read in the later sectors.
                let mut faults: Vec<(usize, MemberFault)> = Vec::new();
                let (mut vectors, mut values) = (vector_slab, value_slab);
                for (index, &(source, n)) in sectors.iter().enumerate() {
                    let failure = failures.next_if(|&(sector, _)| sector == index);
                    let resolve = failure.is_some();
                    // The solver's own failure is the operation's error, not a
                    // member fault. It names no member: with no member
                    // rejected yet it is final; otherwise a rejected member
                    // may have caused it, and the others are solved again one
                    // by one.
                    if let Some((_, error)) = failure
                        && faults.is_empty()
                    {
                        return Err(error);
                    }
                    let target = targets[index];
                    let (offset, step) = diagonals[index];
                    for member in 0..members {
                        let (solved, block);
                        (solved, values) = values.split_at_mut(n);
                        (block, vectors) = vectors.split_at_mut(n * n);
                        let Err(at) = faults.binary_search_by_key(&member, |fault| fault.0) else {
                            continue;
                        };
                        if resolve {
                            symtn_matrixalgebra::seam::eigh_stack_into(
                                engine,
                                dense,
                                storage,
                                len,
                                1,
                                &[(member * len + source, n)],
                                block,
                                solved,
                                |_, error| Err(error),
                            )?;
                        }
                        let ascending = &mut ascending[..n];
                        match symtn_matrixalgebra::seam::order_eigh_sector_into(
                            solved, block, n, &mut order, ascending,
                        ) {
                            Ok(()) => {}
                            Err(OperationError::Dense(
                                symtn_dense::DenseError::NumericalFailure {
                                    op: symtn_matrixalgebra::seam::EIGH_EIGENVALUE_CHECK,
                                    ..
                                },
                            )) => {
                                faults.insert(at, (member, MemberFault::NonFiniteEigenvalue));
                                continue;
                            }
                            Err(other) => return Err(other),
                        }
                        v_out[member * v_len + target..][..n * n].copy_from_slice(block);
                        let d_member = &mut d_out[member * d_len..][..d_len];
                        for (position, &value) in ascending.iter().enumerate() {
                            d_member[offset + position * step] = value;
                        }
                    }
                }
                Ok(faults)
            })
        },
    )
    .map_err(Error::from)?;
    if !faults.is_empty() {
        return Err(BatchError::MemberRejected { members: faults });
    }
    Ok(routes.factors(source, d_storage, v_storage)?)
}

/// The device kernel. Every buffer it drops, on any path, is freed in stream
/// order by the runtime that owns it, so work already submitted on it
/// finishes first.
#[cfg(feature = "cuda")]
pub(in crate::typed) fn eigh_stack_cuda<R, D>(
    engines: &mut Engines<'_>,
    source: &StackedTensorMap<R, D, CudaStorage<D>>,
    routes: &EighRoutes<R>,
    hermitian_tol: HermitianTol,
) -> Result<StackEigh<R, D, CudaStorage<D>>, BatchError>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + super::super::cuda_storage::CudaAdmission<R>,
    D: CudaFactorizationPayload,
{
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

    let mut device_spectra = Vec::with_capacity(routes.sectors.len());
    let mut vectors = Vec::with_capacity(routes.sectors.len());
    for (&(offset, n), &block) in routes.sectors.iter().zip(&routes.regions) {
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
                block,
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
    let total = routes.spectrum_len;
    let mut sorted = vec![RealOf::<D>::from_real(0.0); total * members];
    let mut orders = vec![0; total * members];
    let mut faults = Vec::new();
    for member in 0..members {
        let mut finite = true;
        let mut base = member * total;
        for &(_, n) in &routes.sectors {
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

    let (d_len, v_len) = routes.member_lens();
    let mut d_storage =
        CudaStorage::<RealOf<D>>::zeros_members(cuda, d_len, members).map_err(Error::from)?;
    // Zero-filled although every element is overwritten below: Tenferro's
    // uninitialized allocation yields an owned tensor only through `unsafe`.
    let mut v_storage =
        CudaStorage::<D>::zeros_members(cuda, v_len, members).map_err(Error::from)?;
    if total == 0 {
        return Ok(routes.factors(source, d_storage, v_storage)?);
    }
    let values = CudaStorage::upload_owned(cuda, sorted).map_err(Error::from)?;
    let region = |n: usize, strides: [usize; 2], offset: usize| {
        symtn_dense::CudaRegion::new(vec![n, members], strides.to_vec(), offset).map_err(dense_err)
    };
    let mut spectrum = 0;
    for (index, (&(_, n), mut gauged)) in routes.sectors.iter().zip(vectors).enumerate() {
        let (offset, step) = routes.diagonals[index];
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
            routes.targets[index],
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
    Ok(routes.factors(source, d_storage, v_storage)?)
}
