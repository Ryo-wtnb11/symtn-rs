use super::*;
use symtn_dense::{
    CudaEighForm, CudaGemmMembers, CudaQrColumns, CudaQrForm, CudaSmallFactorJob,
    CudaSmallFactorOp, CudaSpectrum, DenseError, DenseGemmBatchJob, MatrixOp,
};
use symtn_operations::{cuda_products_into, CudaProducts};

pub(crate) fn dense_err(err: symtn_dense::DenseError) -> Error {
    Error::from(symtn_tensors::OperationError::Dense(err))
}

/// The error of one tensor's (or part's) device factorization, with the
/// source region it concerns (its index in the whole plan) when the body
/// knows it: a block's own solve, a kernel job's status, a block's non-finite
/// eigenvalues. A part of a
/// mixed-residency payload ranks its solve fault by that region, so the
/// minimum across parts is the region one device reports; a single-device
/// caller takes the error alone.
#[derive(Debug)]
pub(crate) struct RegionError {
    pub(crate) region: Option<usize>,
    pub(crate) error: Error,
}

impl From<Error> for RegionError {
    fn from(error: Error) -> Self {
        Self {
            region: None,
            error,
        }
    }
}

impl From<OperationError> for RegionError {
    fn from(error: OperationError) -> Self {
        Error::from(error).into()
    }
}

impl From<RegionError> for Error {
    fn from(error: RegionError) -> Self {
        error.error
    }
}

#[inline]
pub(crate) fn cuda_hermitian_regions<D: CudaPayload>(
    cuda: &mut CudaDenseContext,
    source: &CudaDenseStorage,
    regions: &[(usize, usize)],
    relative_tolerance: f64,
) -> Result<Vec<bool>, Error> {
    dense_cuda_hermitian_regions::<D>(cuda, source, regions, relative_tolerance).map_err(dense_err)
}

/// The Host finite-input stage of the eager factorizations on a
/// device payload: one device scan and one scalar D2H, so a nonfinite input
/// is refused with the Host error before any output or solver call.
pub(crate) fn require_finite_cuda_input<D: CudaPayload>(
    cuda: &mut CudaDenseContext,
    source: &CudaDenseStorage,
    family: symtn_matrixalgebra::seam::FactorFamily,
) -> Result<(), Error> {
    if symtn_dense::cuda_all_finite::<D>(cuda, source).map_err(dense_err)? {
        Ok(())
    } else {
        Err(symtn_matrixalgebra::seam::nonfinite_factor_input(family).into())
    }
}

/// Fills the diagonal of a coupled-layout `W <- W` host buffer from
/// per-sector spectra: the tests' host reference for the device's diagonals.
#[cfg(test)]
pub(crate) fn fill_diagonal_values<D: CudaPayload>(
    structure: &BlockStructure,
    data: &mut [D],
    spectra: &[symtn_matrixalgebra::SectorSpectrum<D>],
) -> Result<(), Error> {
    let mut cursor = super::fusion_tree::SpectrumCursor::default();
    for index in 0..structure.block_count() {
        let block = structure.block(index)?;
        let BlockKey::FusionTree(tree) = block.key() else {
            continue;
        };
        let sector = tree.codomain_tree().coupled();
        let Some(entry) = cursor.find(spectra, sector) else {
            continue;
        };
        let strides = block.strides();
        let offset = block.offset();
        let count = block.shape()[0].min(block.shape()[1]);
        for position in 0..count {
            data[offset + position * (strides[0] + strides[1])] = entry.values[position];
        }
    }
    Ok(())
}

/// The plan's nonzero-rank routes with their `(left, right)` factor regions:
/// a zero-rank sector has nothing to decompose or publish.
pub(super) fn executed_routes(
    plan: &CompactFactorPlan,
) -> impl Iterator<Item = (&CompactFactorRoute, usize, usize)> {
    plan.executed_routes()
}

/// Owned facade storage is canonical, so every compact factor region
/// reproduces its source's tree layout and is placed by one whole-factor
/// copy; any other route is an internal layout error.
pub(super) fn require_aligned_route(
    plan: &CompactFactorPlan,
    route: &CompactFactorRoute,
) -> Result<(), Error> {
    if plan.left_preserves_trees(route) && plan.right_preserves_trees(route) {
        Ok(())
    } else {
        Err(internal_layout_error(
            "a CUDA compact factor region does not reproduce its source tree layout",
        ))
    }
}

/// The payload's real lane width, which the small-factor footprints price.
fn small_factor_real<D: CudaPayload>() -> usize {
    std::mem::size_of::<D>() / (1 + usize::from(<D as symtn_dense::CudaScalar>::IS_COMPLEX))
}

/// The jobs of one device factorization call: every coupled sector it solves of
/// one tensor's structure, for each of `members` tensors stored one
/// after the other. One tensor, or one part of a mixed-residency payload, is
/// a stack of one.
pub(super) struct FactorJobs {
    pub(super) op: CudaSmallFactorOp,
    /// Per solved block, in source order: its index among the source's
    /// coupled sectors, which an error names, and its extents and offsets in
    /// one member.
    pub(super) blocks: Vec<(usize, CudaSmallFactorJob)>,
    pub(super) members: usize,
    /// The elements between two members of the source and of each factor.
    pub(super) source_len: usize,
    pub(super) left_len: usize,
    /// Zero for an EIGH and a null basis, which have no right factor.
    pub(super) right_len: usize,
    /// Zero for a QR, which has no spectrum.
    pub(super) middle_len: usize,
    /// The `(offset, order)` of each block of the left and of the right
    /// factor that no solve writes: an identity, for a sector the source has
    /// no block in.
    pub(super) identities: [Vec<(usize, usize)>; 2],
}

impl FactorJobs {
    /// The jobs of one tensor (or part) over `source_len` elements from its
    /// compact factor plan, whose factor regions must be the solver's own
    /// compact factors. `middle` is the bond factor's regions and length for
    /// an EIGH or SVD.
    pub(super) fn of_plan(
        op: CudaSmallFactorOp,
        plan: &CompactFactorPlan,
        source_len: usize,
        middle: Option<(&[CoupledSectorRegion], usize)>,
    ) -> Result<Self, Error> {
        let diagonals = middle
            .map(|(regions, _)| validate_cuda_svd_middle_regions(plan, regions))
            .transpose()?;
        let has_right = op != CudaSmallFactorOp::Eigh(CudaEighForm::Full);
        let mut blocks = Vec::with_capacity(plan.routes().len());
        for (index, (route, left, right)) in executed_routes(plan).enumerate() {
            let source = &plan.source_regions()[route.source_region()];
            let (left, right) = (&plan.left_regions()[left], &plan.right_regions()[right]);
            let (rows, cols, rank) = (source.rows(), source.cols(), route.rank());
            if has_right {
                require_aligned_route(plan, route)?;
            } else if !plan.left_preserves_trees(route) {
                return Err(internal_layout_error(
                    "a CUDA EIGH eigenvector region does not reproduce its source tree layout",
                ));
            }
            if rank != rows.min(cols)
                || (left.rows(), left.cols()) != (rows, rank)
                || (has_right && (right.rows(), right.cols()) != (rank, cols))
            {
                return Err(internal_layout_error(
                    "a CUDA compact factor region does not match its source block",
                ));
            }
            blocks.push((
                plan.global_region(route.source_region()),
                CudaSmallFactorJob {
                    src_offset: source.range().start,
                    rows,
                    cols,
                    left_offset: left.range().start,
                    right_offset: if has_right { right.range().start } else { 0 },
                    diagonal_offset: diagonals.as_ref().map_or(0, |starts| starts[index]),
                },
            ));
        }
        Ok(Self {
            op,
            blocks,
            members: 1,
            source_len,
            left_len: plan.left_len(),
            right_len: if has_right { plan.right_len() } else { 0 },
            middle_len: middle.map_or(0, |(_, len)| len),
            identities: Default::default(),
        })
    }
}

/// The factors of one device factorization call, member-major: `Q`, `U` or
/// `V`; `R` or `Vh` (none for an EIGH or a null basis); and the spectrum on
/// the diagonals of the bond factor (none for a QR).
pub(super) struct CudaFactors<D: CudaFactorizationPayload> {
    pub(super) left: CudaStorage<D>,
    pub(super) right: Option<CudaStorage<D>>,
    pub(super) middle: Option<CudaStorage<RealOf<D>>>,
}

/// Why a device factorization call fails.
#[derive(Debug)]
pub(super) enum FactorFault {
    /// The solve of coupled sector `region` failed: the solver's own status,
    /// from the provider or the kernel, is a [`DenseError::NumericalFailure`],
    /// anything else a failure of the call.
    Solver { region: usize, error: DenseError },
    /// Every member with a non-finite eigenvalue, in member order, with its
    /// first such coupled sector.
    NonFinite(Vec<(usize, usize)>),
    /// An error of the whole call.
    Call(Error),
}

impl From<Error> for FactorFault {
    fn from(error: Error) -> Self {
        Self::Call(error)
    }
}

impl From<DenseError> for FactorFault {
    fn from(error: DenseError) -> Self {
        Self::Call(dense_err(error))
    }
}

impl From<FactorFault> for RegionError {
    fn from(fault: FactorFault) -> Self {
        let (region, error) = match fault {
            // One tensor's caller learns the block from no variant, so its
            // solver status is a backend error as every other failed solve.
            FactorFault::Solver {
                region,
                error:
                    DenseError::NumericalFailure {
                        backend,
                        op,
                        message,
                    },
            } => (
                Some(region),
                DenseError::Backend {
                    backend,
                    op,
                    message,
                },
            ),
            FactorFault::Solver { region, error } => (Some(region), error),
            FactorFault::NonFinite(members) => (
                members.first().map(|&(_, region)| region),
                DenseError::NumericalFailure {
                    backend: symtn_dense::DenseBackend::Cuda,
                    op: symtn_matrixalgebra::seam::EIGH_EIGENVALUE_CHECK,
                    message: "eigenvalues must be finite".to_string(),
                },
            ),
            FactorFault::Call(error) => return error.into(),
        };
        Self {
            region,
            error: dense_err(error),
        }
    }
}

/// `len` zeroed elements for each of `members` members.
pub(super) fn zeroed_members<D: CudaPayload>(
    cuda: &mut CudaDenseContext,
    len: usize,
    members: usize,
) -> Result<CudaStorage<D>, Error> {
    #[cfg(test)]
    probe::hit(probe::Event::CudaFactorZeroOutput);
    Ok(match members {
        1 => CudaStorage::zeros(cuda, len)?,
        _ => CudaStorage::zeros_members(cuda, len, members)?,
    })
}

/// The products `jobs` of blocks of two factors, `ops` applied to `operands`
/// (each with its member length), for every member into zeroed members of
/// `len` elements. The jobs write blocks of distinct coupled sectors.
pub(super) fn cuda_products<D: CudaFactorizationPayload>(
    cuda: &mut CudaDenseContext,
    members: usize,
    ops: [MatrixOp; 2],
    [(lhs, lhs_len), (rhs, rhs_len)]: [(&CudaDenseStorage, usize); 2],
    len: usize,
    jobs: &[DenseGemmBatchJob],
) -> Result<CudaStorage<D>, Error> {
    let mut output = zeroed_members::<D>(cuda, len, members)?;
    // Distinct coupled sectors have disjoint regions.
    let products = CudaProducts {
        ops,
        jobs,
        coefficients: &vec![1.0; jobs.len()],
    };
    let members = (members != 1).then_some(CudaGemmMembers {
        count: members,
        strides: [lhs_len, rhs_len, len],
    });
    cuda_products_into::<D, f64>(
        cuda,
        products,
        &mut output.0,
        lhs,
        rhs,
        members,
        <D as symtn_dense::CudaScalar>::ONE,
        <D as symtn_dense::CudaScalar>::ZERO,
    )?;
    Ok(output)
}

/// `len` elements for each of `members` members, zeroed but for the blocks
/// `identities`, which one move launch writes for every member from one
/// uploaded unit element.
pub(super) fn factor_members<D: CudaPayload>(
    cuda: &mut CudaDenseContext,
    len: usize,
    members: usize,
    identities: &[(usize, usize)],
) -> Result<CudaStorage<D>, Error> {
    if members == 0 || identities.is_empty() {
        return zeroed_members(cuda, len, members);
    }
    let items: Vec<_> = identities
        .iter()
        .map(|&(offset, order)| symtn_dense::CudaMoveItem {
            kind: symtn_dense::CudaMoveKind::Move,
            dims: vec![order, members],
            dst_strides: vec![order + 1, len],
            src_strides: vec![0, 0],
            dst_offset: offset,
            src_offset: 0,
            coefficient: None,
            theta_bits: None,
            conjugate: false,
            sources: None,
        })
        .collect();
    let one = CudaStorage::upload_owned(cuda, vec![D::ONE])?;
    super::cuda_transfer::cuda_unit_moves(
        cuda,
        &one,
        len,
        (members != 1).then_some(members),
        &items,
        "factorization",
    )
}

/// The device core of every CUDA factorization: `jobs` of `source` into fresh
/// zeroed factors in the Host gauge, whatever the member count one submission
/// per kernel launch, provider call, gauge and copy below.
///
/// The small-factor rule (`CudaSmallFactorCosts`) splits the coupled sectors:
/// the blocks it takes are solved for every member in one launch of the op's
/// kernel, one job and one status word per block and member; every other block
/// is one provider call on its `[rows, cols, members]` view, then one gauge
/// (EIGH, SVD) and one copy per factor. The QR of a stack is the exception:
/// the other blocks of all members are one call of
/// [`symtn_dense::cuda_batched_qr`], a fixed number of submissions per distinct
/// shape, which writes the factors in place.
///
/// The rule prices a QR or SVD of a stack as one solve after the other, which
/// is what the provider does for an SVD; no price is fitted for the batched QR.
/// A block that one tensor leaves to the provider may then go to the kernel for
/// a stack, whose members differ from their eager factors by rounding.
///
/// Transfers: one table upload when the kernel takes a block and, for an EIGH
/// or SVD, one download of its statuses; an EIGH also downloads the
/// provider's spectra once and uploads them ordered once. The identity blocks
/// of a factor are two uploads, the unit and the move table, and one launch.
/// An EIGH's
/// eigenvectors are placed after that download, a QR's or SVD's factors as
/// each block is solved, so their raw factors do not add up over the blocks.
///
/// Every error drops the factors. A kernel job at its sweep cap on a lower
/// block takes precedence over a failed provider call, as if the blocks were
/// solved in order.
pub(super) fn cuda_factor<D: CudaFactorizationPayload>(
    cuda: &mut CudaDenseContext,
    source: &CudaStorage<D>,
    jobs: &FactorJobs,
) -> Result<CudaFactors<D>, FactorFault> {
    let members = jobs.members;
    let [left, right] = &jobs.identities;
    let mut factors = CudaFactors {
        left: factor_members(cuda, jobs.left_len, members, left)?,
        right: match jobs.op {
            CudaSmallFactorOp::Eigh(_)
            | CudaSmallFactorOp::Qr(CudaQrForm {
                columns: CudaQrColumns::Null,
                ..
            }) => None,
            _ => Some(factor_members(cuda, jobs.right_len, members, right)?),
        },
        middle: match jobs.op {
            CudaSmallFactorOp::Qr(_) => None,
            _ => Some(zeroed_members(cuda, jobs.middle_len, members)?),
        },
    };
    if members == 0 || jobs.blocks.is_empty() {
        return Ok(factors);
    }
    let outputs = [
        Some(&mut factors.left.0),
        factors.right.as_mut().map(|right| &mut right.0),
        factors.middle.as_mut().map(|middle| &mut middle.0),
    ];
    let kernel = launch_kernel_blocks(cuda, source, jobs, outputs)?;
    if let (CudaSmallFactorOp::Qr(form), 2..) = (jobs.op, members) {
        let blocks: Vec<_> = jobs
            .blocks
            .iter()
            .zip(&kernel.routed)
            .filter_map(|(&(_, block), routed)| (!routed).then_some(block))
            .collect();
        if !blocks.is_empty() {
            symtn_dense::cuda_batched_qr::<D>(
                cuda,
                form,
                &blocks,
                members,
                (&source.0, jobs.source_len),
                (&mut factors.left.0, jobs.left_len),
                (factors.right.as_mut()).map(|right| (&mut right.0, jobs.right_len)),
            )?;
            #[cfg(test)]
            {
                probe::hit(probe::Event::CudaFactorDecomposition);
                inject_factor_failure("decomposition")?;
            }
        }
        return Ok(factors);
    }
    let mut eigenvectors = Vec::new();
    let mut spectra = Vec::new();
    for (&(region, block), _) in jobs
        .blocks
        .iter()
        .zip(&kernel.routed)
        .filter(|(_, routed)| !**routed)
    {
        let CudaSmallFactorJob {
            src_offset: offset,
            rows,
            cols,
            ..
        } = block;
        let (source, stride) = (&source.0, jobs.source_len);
        match jobs.op {
            CudaSmallFactorOp::Qr(form) => {
                // One member: a stack's blocks took the batched routine above.
                let (q, r) =
                    symtn_dense::cuda_qr_region::<D>(cuda, source, offset, rows, cols, form)
                        .map_err(|error| kernel.solver_fault(cuda, jobs, region, error))?;
                let raw = RawFactors::new(q, r);
                place_pair(cuda, jobs, &block, &mut factors, &raw)?;
            }
            CudaSmallFactorOp::Svd(form) => {
                let (mut u, spectrum, mut vh) = symtn_dense::cuda_svd_region::<D>(
                    cuda, source, offset, rows, cols, members, stride, form,
                )
                .map_err(|error| kernel.solver_fault(cuda, jobs, region, error))?;
                symtn_dense::cuda_column_gauge::<D>(cuda, &mut u, Some(&mut vh))?;
                let raw = RawFactors::new(u, Some(vh));
                place_pair(cuda, jobs, &block, &mut factors, &raw)?;
                if let Some(middle) = &mut factors.middle {
                    symtn_dense::cuda_copy_spectrum_into::<RealOf<D>>(
                        cuda,
                        spectrum,
                        &mut middle.0,
                        block.diagonal_offset,
                        form.bonds(rows, cols)[0] + 1,
                        jobs.middle_len,
                    )?;
                }
            }
            CudaSmallFactorOp::Eigh(_) => {
                let (values, vectors) =
                    symtn_dense::cuda_eigh_region::<D>(cuda, source, offset, cols, members, stride)
                        .map_err(|error| kernel.solver_fault(cuda, jobs, region, error))?;
                spectra.push(values);
                eigenvectors.push((region, block, vectors));
            }
        }
        #[cfg(test)]
        {
            probe::hit(probe::Event::CudaFactorDecomposition);
            inject_factor_failure("decomposition")?;
        }
    }
    match jobs.op {
        CudaSmallFactorOp::Qr(_) => {}
        CudaSmallFactorOp::Svd(_) => {
            require_converged(jobs.op, members, &kernel.statuses(cuda)?, usize::MAX)?;
        }
        CudaSmallFactorOp::Eigh(_) => {
            place_eigenpairs(cuda, jobs, &kernel, spectra, eigenvectors, &mut factors)?;
        }
    }
    Ok(factors)
}

#[cfg(test)]
fn inject_factor_failure(stage: &'static str) -> Result<(), Error> {
    if probe::fires(probe::Fault::CudaFactor(stage)) {
        return Err(Error::InvalidArgument(format!(
            "injected CUDA factorization {stage} failure"
        )));
    }
    Ok(())
}

/// The raw factors of one provider call, dropped once they are placed.
struct RawFactors {
    left: CudaDenseStorage,
    right: Option<CudaDenseStorage>,
}

impl RawFactors {
    fn new(left: CudaDenseStorage, right: Option<CudaDenseStorage>) -> Self {
        #[cfg(test)]
        probe::enter(probe::Gauge::CudaFactorScratch);
        Self { left, right }
    }
}

#[cfg(test)]
impl Drop for RawFactors {
    fn drop(&mut self) {
        probe::leave(probe::Gauge::CudaFactorScratch);
    }
}

/// Places the left and right factor of `block` of every member
/// ([`place_factor`]). A QR's right factor has the left
/// one's columns as rows, of which a provider returns those it does not know
/// to be zero.
fn place_pair<D: CudaFactorizationPayload>(
    cuda: &mut CudaDenseContext,
    jobs: &FactorJobs,
    &CudaSmallFactorJob {
        rows,
        cols,
        left_offset,
        right_offset,
        ..
    }: &CudaSmallFactorJob,
    factors: &mut CudaFactors<D>,
    raw: &RawFactors,
) -> Result<(), FactorFault> {
    // The left factor's columns, the right one's rows and how many of these
    // `raw` holds.
    let (transposed, [bond, right_rows], held) = match jobs.op {
        CudaSmallFactorOp::Qr(form) => {
            let bond = form.q_columns(rows, cols).len();
            (form.transposed, [bond; 2], rows.min(cols))
        }
        CudaSmallFactorOp::Svd(form) => {
            let bonds = form.bonds(rows, cols);
            (false, bonds, bonds[1])
        }
        CudaSmallFactorOp::Eigh(_) => (false, [cols; 2], cols),
    };
    let strides = |rows, cols| match transposed {
        true => [cols, 1],
        false => [1, rows],
    };
    let members = jobs.members;
    let left = (left_offset, jobs.left_len);
    let at = ([rows, bond], strides(rows, bond));
    place_factor(cuda, &mut factors.left, left, at, &raw.left, members)?;
    if let (Some(target), Some(raw)) = (&mut factors.right, &raw.right) {
        let right = (right_offset, jobs.right_len);
        let at = ([held, cols], strides(right_rows, cols));
        place_factor(cuda, target, right, at, raw, members)?;
    }
    Ok(())
}

/// Copies one block's compact `extents` factor of every member to `offset` of
/// each member (`member_len` elements apart) of `dst`, with element `strides`
/// there, in one device copy: the jobs' builder proved the target region to be
/// the factor's.
fn place_factor<D: CudaPayload>(
    cuda: &mut CudaDenseContext,
    dst: &mut CudaStorage<D>,
    (offset, member_len): (usize, usize),
    (extents, strides): ([usize; 2], [usize; 2]),
    factor: &CudaDenseStorage,
    members: usize,
) -> Result<(), FactorFault> {
    if strides == [1, extents[0]] {
        let len = factor.len() / members;
        // One member is one contiguous run, whatever its member length.
        let stride = if members == 1 { len } else { member_len };
        symtn_dense::cuda_copy_region_into::<D>(
            cuda, &mut dst.0, offset, stride, factor, len, members,
        )?;
    } else {
        let [rows, cols] = extents;
        let dims = vec![rows, cols, members];
        symtn_dense::cuda_copy_strided_into::<D>(
            cuda,
            factor,
            &symtn_dense::CudaRegion::packed(&dims, 0)?,
            &mut dst.0,
            &symtn_dense::CudaRegion::new(dims, [&strides[..], &[member_len]].concat(), offset)?,
        )?;
    }
    #[cfg(test)]
    probe::hit(probe::Event::CudaFactorCopy);
    Ok(())
}

/// Orders the provider's eigenpairs ascending, as the Host does, and places
/// them: one download of `spectra`, one upload of the ordered values, and per
/// block one copy onto the bond factor's diagonals, one gauge and one copy of
/// the eigenvectors. Only a block whose solver order is not ascending (`-0.0`
/// after `+0.0`) takes its columns through a gather, with one index upload.
///
/// The kernel's blocks are already ordered and placed; their verdicts on
/// convergence and finite eigenvalues are read here with the others'.
pub(super) fn place_eigenpairs<D: CudaFactorizationPayload>(
    cuda: &mut CudaDenseContext,
    jobs: &FactorJobs,
    kernel: &KernelBlocks,
    spectra: Vec<CudaSpectrum>,
    eigenvectors: Vec<(usize, CudaSmallFactorJob, CudaDenseStorage)>,
    factors: &mut CudaFactors<D>,
) -> Result<(), FactorFault> {
    let members = jobs.members;
    let values = symtn_dense::cuda_download_spectra::<D>(cuda, &spectra)?;
    drop(spectra);
    let statuses = kernel.statuses(cuda)?;
    require_converged(jobs.op, members, &statuses, usize::MAX)?;

    let mut nonfinite: Vec<(usize, usize)> = statuses
        .iter()
        .filter(|(_, word)| status_code(*word) == symtn_dense::STATUS_NONFINITE)
        .map(|&((region, member), _)| (member, region))
        .collect();
    let mut ordered = Vec::with_capacity(values.iter().map(Vec::len).sum());
    let mut orders = Vec::with_capacity(values.len());
    for (&(region, block, _), values) in eigenvectors.iter().zip(&values) {
        let mut columns = vec![0; values.len()];
        let mut reordered = false;
        for (member, (values, columns)) in values
            .chunks_exact(block.cols)
            .zip(columns.chunks_exact_mut(block.cols))
            .enumerate()
        {
            if values.iter().any(|&value| !value.into().is_finite()) {
                nonfinite.push((member, region));
            }
            reordered |= symtn_matrixalgebra::seam::ascending_eigh_order(values, columns);
            ordered.extend(columns.iter().map(|&column| values[column]));
        }
        orders.push(reordered.then_some(columns));
    }
    require_finite_eigenvalues(nonfinite)?;
    let Some(middle) = factors.middle.as_mut().filter(|_| !ordered.is_empty()) else {
        return Ok(());
    };
    let ordered = CudaStorage::upload_owned(cuda, ordered).map_err(Error::from)?;
    let mut start = 0;
    for ((_, block, mut vectors), columns) in eigenvectors.into_iter().zip(orders) {
        #[cfg(test)]
        inject_factor_failure("assembly")?;
        let n = block.cols;
        let region = |strides: [usize; 2], offset| {
            symtn_dense::CudaRegion::new(vec![n, members], strides.to_vec(), offset)
        };
        symtn_dense::cuda_copy_strided_into::<RealOf<D>>(
            cuda,
            &ordered.0,
            &region([1, n], start)?,
            &mut middle.0,
            &region([n + 1, jobs.middle_len], block.diagonal_offset)?,
        )?;
        start += n * members;
        // Per column, so the gauge commutes with the reorder below.
        symtn_dense::cuda_column_gauge::<D>(cuda, &mut vectors, None)?;
        let target = (block.left_offset, jobs.left_len);
        match columns {
            None => {
                let at = ([n, n], [1, n]);
                place_factor(cuda, &mut factors.left, target, at, &vectors, members)?;
            }
            Some(columns) => symtn_dense::cuda_gather_columns_batched_into::<D>(
                cuda,
                &mut factors.left.0,
                target.0,
                n,
                target.1,
                &vectors,
                n,
                members,
                &columns,
                &[(0, 0, n)],
            )?,
        }
    }
    Ok(())
}

/// Refuses a call whose eigenvalues of the listed `(member, region)` are not
/// finite.
pub(super) fn require_finite_eigenvalues(
    mut nonfinite: Vec<(usize, usize)>,
) -> Result<(), FactorFault> {
    if nonfinite.is_empty() {
        return Ok(());
    }
    nonfinite.sort_unstable();
    nonfinite.dedup_by_key(|&mut (member, _)| member);
    Err(FactorFault::NonFinite(nonfinite))
}

/// The kernel's half of one call: which blocks the small-factor rule gave it,
/// and the launched table, if it gave any.
pub(super) struct KernelBlocks {
    /// Per block of [`FactorJobs::blocks`].
    pub(super) routed: Vec<bool>,
    pub(super) table: Option<symtn_dense::CudaSmallFactorTable>,
    /// Per job of the table, its `(region, member)`.
    pub(super) jobs: Vec<(usize, usize)>,
}

/// Solves the blocks the small-factor rule takes, for every member, in one
/// launch that writes straight into the zeroed `outputs`, the left and right
/// factor and the spectrum the op has: when there is any, one table upload and
/// one launch.
pub(super) fn launch_kernel_blocks<D: CudaFactorizationPayload>(
    cuda: &mut CudaDenseContext,
    source: &CudaStorage<D>,
    jobs: &FactorJobs,
    outputs: [Option<&mut CudaDenseStorage>; 3],
) -> Result<KernelBlocks, FactorFault> {
    let FactorJobs { op, members, .. } = *jobs;
    let shapes: Vec<[usize; 2]> = jobs
        .blocks
        .iter()
        .map(|(_, block)| [block.rows, block.cols])
        .collect();
    let (payload, real) = (std::mem::size_of::<D>(), small_factor_real::<D>());
    let costs = symtn_dense::cuda_small_factor_costs::<D>(cuda, op);
    let device = symtn_dense::cuda_small_factor_device(cuda)?;
    let routed = costs.kernel_jobs(op, &shapes, members, payload, real, device);
    let taken = routed.iter().filter(|routed| **routed).count() * members;
    let mut kernel = KernelBlocks {
        routed,
        table: None,
        jobs: Vec::with_capacity(taken),
    };
    if taken == 0 {
        return Ok(kernel);
    }
    let mut table = Vec::with_capacity(taken);
    for (&(region, block), _) in jobs
        .blocks
        .iter()
        .zip(&kernel.routed)
        .filter(|(_, routed)| **routed)
    {
        for member in 0..members {
            kernel.jobs.push((region, member));
            table.push(CudaSmallFactorJob {
                src_offset: block.src_offset + member * jobs.source_len,
                left_offset: block.left_offset + member * jobs.left_len,
                right_offset: block.right_offset + member * jobs.right_len,
                diagonal_offset: block.diagonal_offset + member * jobs.middle_len,
                ..block
            });
        }
    }
    let table = symtn_dense::CudaSmallFactorTableHost::build(
        op,
        &table,
        payload,
        real,
        device.shared_limit,
    )
    .map_err(|_| internal_layout_error("the CUDA small-factor blocks have no table"))?;
    let table = symtn_dense::CudaSmallFactorTable::upload(cuda, &table)?
        .ok_or_else(|| internal_layout_error("the CUDA small-factor table has no job"))?;
    match (op, outputs) {
        (CudaSmallFactorOp::Qr(_), [Some(left), right, _]) => {
            symtn_dense::cuda_small_qr_launch::<D>(cuda, &table, &source.0, left, right)?;
        }
        (CudaSmallFactorOp::Svd(_), [left, right, Some(middle)]) => {
            let vectors = left.zip(right).map(|(left, right)| [left, right]);
            symtn_dense::cuda_small_svd_launch::<D>(cuda, &table, &source.0, vectors, middle)?;
        }
        (CudaSmallFactorOp::Eigh(_), [left, _, Some(middle)]) => {
            symtn_dense::cuda_small_eigh_launch::<D>(cuda, &table, &source.0, left, middle)?;
        }
        _ => return Err(missing_factor().into()),
    }
    kernel.table = Some(table);
    Ok(kernel)
}

/// A factor the operation has but the core did not return.
pub(super) fn missing_factor() -> Error {
    internal_layout_error("a CUDA factorization returned no output for one of its factors")
}

/// A kernel job's `(region, member)` and its status word.
type JobStatus = ((usize, usize), i64);

impl KernelBlocks {
    /// Each kernel job's status: one download, which waits for the launch, or
    /// none when nothing was launched.
    fn statuses(&self, cuda: &CudaDenseContext) -> Result<Vec<JobStatus>, FactorFault> {
        let Some(table) = &self.table else {
            return Ok(Vec::new());
        };
        let words = symtn_dense::cuda_small_factor_statuses(cuda, table)?;
        Ok(self.jobs.iter().copied().zip(words).collect())
    }

    /// The call's fault when the provider's solve of block `region` failed
    /// with `error`: a kernel job on a lower block that did not converge is
    /// reported instead. The QR kernel has no failing status to read.
    pub(super) fn solver_fault(
        &self,
        cuda: &CudaDenseContext,
        jobs: &FactorJobs,
        region: usize,
        error: DenseError,
    ) -> FactorFault {
        let lower = match jobs.op {
            CudaSmallFactorOp::Qr(_) => Ok(()),
            _ => self
                .statuses(cuda)
                .and_then(|statuses| require_converged(jobs.op, jobs.members, &statuses, region)),
        };
        lower.err().unwrap_or(FactorFault::Solver { region, error })
    }
}

/// The low byte of a small-factor status word.
fn status_code(word: i64) -> i64 {
    word & 0xff
}

/// Refuses a call with a kernel job at its sweep cap on a block below
/// `below`: the lowest such block, with its lowest member.
pub(super) fn require_converged(
    op: CudaSmallFactorOp,
    members: usize,
    statuses: &[JobStatus],
    below: usize,
) -> Result<(), FactorFault> {
    let failed = statuses
        .iter()
        .filter(|&&((region, _), word)| {
            region < below && status_code(word) == symtn_dense::STATUS_SWEEP_CAP
        })
        .map(|&(job, _)| job)
        .min();
    let Some((region, member)) = failed else {
        return Ok(());
    };
    let (label, name) = match op {
        CudaSmallFactorOp::Eigh(_) => ("cuda_eigh", "EIGH"),
        CudaSmallFactorOp::Svd(_) => ("cuda_svd", "SVD"),
        CudaSmallFactorOp::Qr(_) => ("cuda_small_qr", "QR"),
    };
    let of_member = match members {
        1 => String::new(),
        _ => format!(" of member {member}"),
    };
    Err(FactorFault::Solver {
        region,
        error: DenseError::NumericalFailure {
            backend: symtn_dense::DenseBackend::Cuda,
            op: label,
            message: format!(
                "Jacobi {name} of source region {region}{of_member} did not converge in its sweep cap"
            ),
        },
    })
}

/// Validates the compact SVD diagonal factor against its routes and returns
/// each executed route's diagonal start: the packed `rank x rank` region's
/// offset, whose diagonal then has element stride `rank + 1`.
pub(super) fn validate_cuda_svd_middle_regions(
    plan: &CompactFactorPlan,
    middle_regions: &[CoupledSectorRegion],
) -> Result<Vec<usize>, Error> {
    let mut by_sector = HashMap::with_capacity(middle_regions.len());
    for region in middle_regions {
        if by_sector.insert(region.coupled(), region).is_some() {
            return Err(internal_layout_error(
                "compact SVD diagonal factor contains a duplicate coupled sector",
            ));
        }
    }
    let mut diagonals = Vec::with_capacity(middle_regions.len());
    for (route, _, _) in executed_routes(plan) {
        let rank = route.rank();
        let middle = by_sector.get(&route.sector()).ok_or_else(|| {
            internal_layout_error("compact SVD diagonal factor is missing a source sector")
        })?;
        let range_len = middle.range().len();
        let expected_len = rank.checked_mul(rank).ok_or_else(|| {
            internal_layout_error("compact SVD diagonal factor region length overflows")
        })?;
        if (middle.rows(), middle.cols()) != (rank, rank)
            || range_len != expected_len
            || !middle.has_aligned_diagonal()
        {
            return Err(internal_layout_error(
                "compact SVD diagonal factor region does not match its source route",
            ));
        }
        diagonals.push(middle.range().start);
    }
    if diagonals.len() != middle_regions.len() {
        return Err(internal_layout_error(
            "compact SVD diagonal factor does not have exactly one region per route",
        ));
    }
    Ok(diagonals)
}

/// Admits a CUDA operation's device inputs and destinations on the caller's
/// engine, before it uploads, allocates or writes anything. A buffer of
/// another engine is [`Error::PlacementMismatch`] even on the same device
/// ordinal: engines are separate allocation domains.
pub(crate) fn ensure_cuda_owns(
    cuda: &CudaDenseContext,
    op: &'static str,
    operands: &[&CudaDenseStorage],
) -> Result<(), Error> {
    cuda.ensure_owns(op, operands)
        .map_err(|_| Error::PlacementMismatch)
}
