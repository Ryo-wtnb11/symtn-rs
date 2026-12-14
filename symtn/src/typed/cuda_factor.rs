use super::*;

pub(crate) fn dense_err(err: symtn_dense::DenseError) -> Error {
    Error::from(symtn_tensors::OperationError::Dense(err))
}

/// A device factorization body's error, with the source region it concerns
/// (its index in the whole plan) when the body knows it: a block's own solve,
/// a kernel job's status, a block's non-finite eigenvalues. A part of a
/// mixed-residency payload ranks its solve fault by that region, so the
/// minimum across parts is the region one device reports; a single-device
/// caller takes the error alone.
#[derive(Debug)]
pub(crate) struct RegionError {
    pub(crate) region: Option<usize>,
    pub(crate) error: Error,
}

impl RegionError {
    /// `error` at `region` of `plan` (a part's own index).
    pub(crate) fn at(plan: &CompactFactorPlan, region: usize, error: impl Into<Error>) -> Self {
        Self {
            region: Some(plan.global_region(region)),
            error: error.into(),
        }
    }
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

/// Uploads a small host-built selector matrix (`rows x cols`, column-major,
/// zero except `entries`) used by the assembly GEMMs.
pub(crate) fn upload_selector<D: CudaPayload>(
    cuda: &mut CudaDenseContext,
    rows: usize,
    cols: usize,
    entries: impl Iterator<Item = (usize, usize, D)>,
) -> Result<CudaStorage<D>, Error> {
    let mut data = vec![D::ZERO; rows * cols];
    for (row, col, value) in entries {
        data[row + rows * col] = value;
    }
    let selector = CudaStorage::upload_owned(cuda, data).map_err(Error::from)?;
    #[cfg(test)]
    probe::hit(probe::Event::CudaSelectorUpload);
    Ok(selector)
}

#[inline]
pub(crate) fn cuda_qr_region<D: CudaPayload>(
    cuda: &mut CudaDenseContext,
    source: &CudaDenseStorage,
    offset: usize,
    rows: usize,
    cols: usize,
) -> Result<(CudaDenseStorage, CudaDenseStorage), Error> {
    let factors = dense_cuda_qr_region::<D>(cuda, source, offset, rows, cols).map_err(dense_err)?;
    #[cfg(test)]
    probe::hit(probe::Event::CudaQrDecomposition);
    Ok(factors)
}

#[inline]
pub(crate) fn cuda_svd_region<D: CudaPayload>(
    cuda: &mut CudaDenseContext,
    source: &CudaDenseStorage,
    offset: usize,
    rows: usize,
    cols: usize,
) -> Result<
    (
        CudaDenseStorage,
        symtn_dense::CudaSpectrum,
        CudaDenseStorage,
    ),
    Error,
> {
    let factors =
        dense_cuda_svd_region::<D>(cuda, source, offset, rows, cols).map_err(dense_err)?;
    #[cfg(test)]
    {
        probe::hit(probe::Event::CudaSvdDecomposition);
        probe::add(probe::Event::CudaSvdSpectrumScalar, factors.1.len());
    }
    Ok(factors)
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

#[inline]
pub(crate) fn typed_cuda_eigh_region<D: CudaPayload>(
    cuda: &mut CudaDenseContext,
    source: &CudaDenseStorage,
    offset: usize,
    n: usize,
) -> Result<(symtn_dense::CudaSpectrum, CudaDenseStorage), Error> {
    cuda_eigh_region::<D>(cuda, source, offset, n).map_err(dense_err)
}

/// Downloads the device spectra of one factorization call with one transfer.
#[inline]
pub(crate) fn cuda_download_spectra<D: CudaPayload>(
    cuda: &mut CudaDenseContext,
    spectra: &[symtn_dense::CudaSpectrum],
) -> Result<Vec<Vec<f64>>, Error> {
    symtn_dense::cuda_download_spectra::<D>(cuda, spectra).map_err(dense_err)
}

/// Writes `factor * selector` into a left-factor region with one GEMM.
///
/// Only valid on a route the plan proved layout-aligned: the target's
/// codomain trees tile it exactly as the source's do.
///
/// Each selector column holds a single unit entry, so the product is
/// mathematically a column permutation of `factor`; it is still a GEMM, so
/// the result is not promised to be the source bits. Tenferro's `gather_read`
/// reads a compact index view in place and would be bit-exact without GEMM
/// FLOPs; this route stays a GEMM until a device measurement decides between
/// them.
#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble_aligned_left_factor<D: CudaPayload>(
    cuda: &mut CudaDenseContext,
    dst: &mut CudaStorage<D>,
    target: &CoupledSectorRegion,
    factor: &CudaDenseStorage,
    k_full: usize,
    selector: &CudaStorage<D>,
    selector_offset: usize,
    kept: usize,
) -> Result<(), Error> {
    if target.rows() == 0 {
        return Ok(());
    }
    cuda_gemm_region_into::<D>(
        cuda,
        &mut dst.0,
        target.range().start,
        target.rows(),
        factor,
        0,
        target.rows(),
        &selector.0,
        selector_offset,
        k_full,
        target.rows(),
        k_full,
        kept,
        D::ONE,
        D::ZERO,
    )
    .map_err(dense_err)?;
    #[cfg(test)]
    probe::hit(probe::Event::CudaAssemblyGemm);
    Ok(())
}

/// Copies a whole compact device factor into its target sector region.
///
/// Only valid on a route the plan proved layout-aligned: the target region's
/// tree sequence equals the source's (same trees, extents and offsets), so the
/// region is exactly the compact factor and one device copy places it.
pub(crate) fn copy_whole_factor<D: CudaPayload>(
    cuda: &mut CudaDenseContext,
    dst: &mut CudaStorage<D>,
    target: &CoupledSectorRegion,
    factor: &CudaDenseStorage,
) -> Result<(), Error> {
    // `cuda_copy_region_into` accepts a source at least as long as the region
    // so one long buffer can serve every shorter region; this route instead
    // promises the factor *is* the region, so assert that here rather
    // than silently copying a prefix of a longer factor.
    if factor.len() != target.rows().saturating_mul(target.cols()) {
        return Err(internal_layout_error(
            "device factor length does not match its aligned target region",
        ));
    }
    cuda_copy_region_into::<D>(
        cuda,
        &mut dst.0,
        target.range().start,
        target.rows(),
        factor,
        target.rows(),
        target.cols(),
    )
    .map_err(dense_err)?;
    #[cfg(test)]
    probe::hit(probe::Event::CudaFactorCopy);
    Ok(())
}

/// Writes per-sector spectra onto the diagonals of `regions` (aligned square
/// diagonals of a `W <- W` layout, at their offsets in `data`, a whole payload
/// or a part) of a zeroed device buffer, mirroring the host
/// `symtn_matrixalgebra::diagonal_bond_data`: one upload of the `Σ n` values
/// and one strided copy per block, so the zero off-diagonal never crosses
/// the bus.
///
/// Blocks of a sector in `skip` (written elsewhere, by the small-factor
/// kernel) are passed over without a lookup.
pub(crate) fn write_diagonal_values<D: CudaPayload>(
    cuda: &mut CudaDenseContext,
    regions: &[CoupledSectorRegion],
    data: &mut CudaStorage<D>,
    spectra: &[symtn_matrixalgebra::SectorSpectrum<f64>],
    skip: &HashSet<SectorId>,
) -> Result<(), Error> {
    let mut cursor = super::fusion_tree::SpectrumCursor::default();
    let mut values = Vec::new();
    let mut runs = Vec::new();
    for region in regions {
        let sector = region.coupled();
        if skip.contains(&sector) {
            continue;
        }
        let Some(entry) = cursor.find(spectra, sector) else {
            continue;
        };
        if !region.has_aligned_diagonal() {
            return Err(internal_layout_error(
                "a diagonal factor region has no aligned diagonal",
            ));
        }
        let count = region.rows().min(region.cols());
        if count == 0 {
            continue;
        }
        runs.push((values.len(), region.range().start, region.rows() + 1, count));
        values.extend(
            entry.values[..count]
                .iter()
                .map(|&value| D::from_real(value)),
        );
    }
    if values.is_empty() {
        return Ok(());
    }
    let values = CudaStorage::upload_owned(cuda, values)?;
    for (source, offset, step, count) in runs {
        let region = |stride: usize, offset: usize| {
            symtn_dense::CudaRegion::new(vec![count], vec![stride], offset).map_err(dense_err)
        };
        symtn_dense::cuda_copy_strided_into::<D>(
            cuda,
            &values.0,
            &region(1, source)?,
            &mut data.0,
            &region(step, offset)?,
        )
        .map_err(dense_err)?;
    }
    Ok(())
}

/// Fills the diagonal of a coupled-layout `W <- W` host buffer from
/// per-sector spectra: the tests' host reference for
/// [`write_diagonal_values`], kept as its own loop so it stays independent.
#[cfg(test)]
pub(crate) fn fill_diagonal_values<D: CudaPayload>(
    structure: &BlockStructure,
    data: &mut [D],
    spectra: &[symtn_matrixalgebra::SectorSpectrum<f64>],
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
            data[offset + position * (strides[0] + strides[1])] =
                D::from_real(entry.values[position]);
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

/// Per route, whether it goes to the kernel; the kernel's jobs and, per
/// job, the plan's source region.
struct SmallFactorSplit {
    routed: Vec<bool>,
    jobs: Vec<symtn_dense::CudaSmallFactorJob>,
    regions: Vec<usize>,
}

/// The split of a compact QR or SVD call's `routes` by the small-factor rule
/// (`CudaSmallFactorCosts`, a block that fits one CTA's shared memory):
/// whether each route goes to `op`'s kernel, and the kernel's jobs with
/// their source regions. Each job's factor regions are checked to be the
/// block's `m×k` and `k×n`; `diagonals` (SVD) gives each route's diagonal
/// start in the bond-space factor.
fn small_factor_jobs<D: CudaPayload>(
    cuda: &mut CudaDenseContext,
    op: symtn_dense::CudaSmallFactorOp,
    plan: &CompactFactorPlan,
    routes: &[(&CompactFactorRoute, usize, usize)],
    diagonals: Option<&[usize]>,
) -> Result<SmallFactorSplit, Error> {
    let source_region = |route: &CompactFactorRoute| &plan.source_regions()[route.source_region()];
    let shapes: Vec<[usize; 2]> = routes
        .iter()
        .map(|&(route, _, _)| [source_region(route).rows(), source_region(route).cols()])
        .collect();
    let costs = symtn_dense::cuda_small_factor_costs::<D>(cuda, op);
    let device = symtn_dense::cuda_small_factor_device(cuda).map_err(dense_err)?;
    let routed = costs.kernel_jobs(
        op,
        &shapes,
        std::mem::size_of::<D>(),
        small_factor_real::<D>(),
        device,
    );
    let (mut jobs, mut regions) = (Vec::new(), Vec::new());
    for (index, ((&(route, left, right), &[m, n]), _)) in routes
        .iter()
        .zip(&shapes)
        .zip(&routed)
        .enumerate()
        .filter(|(_, (_, routed))| **routed)
    {
        let k = m.min(n);
        let (left, right) = (&plan.left_regions()[left], &plan.right_regions()[right]);
        if (left.rows(), left.cols()) != (m, k) || (right.rows(), right.cols()) != (k, n) {
            return Err(internal_layout_error(
                "a CUDA compact factor region does not match its source block",
            ));
        }
        regions.push(route.source_region());
        jobs.push(symtn_dense::CudaSmallFactorJob {
            src_offset: source_region(route).range().start,
            rows: m,
            cols: n,
            left_offset: left.range().start,
            right_offset: right.range().start,
            diagonal_offset: diagonals.map_or(0, |diagonals| diagonals[index]),
        });
    }
    Ok(SmallFactorSplit {
        routed,
        jobs,
        regions,
    })
}

/// The uploaded table of `op`'s `jobs` (one H2D), or `None` for no job.
fn upload_small_factor_table<D: CudaPayload>(
    cuda: &mut CudaDenseContext,
    op: symtn_dense::CudaSmallFactorOp,
    jobs: &[symtn_dense::CudaSmallFactorJob],
) -> Result<Option<symtn_dense::CudaSmallFactorTable>, Error> {
    if jobs.is_empty() {
        return Ok(None);
    }
    let limit = symtn_dense::cuda_small_factor_device(cuda)
        .map_err(dense_err)?
        .shared_limit;
    let table = symtn_dense::CudaSmallFactorTableHost::build(
        op,
        jobs,
        std::mem::size_of::<D>(),
        small_factor_real::<D>(),
        limit,
    )
    .map_err(|_| internal_layout_error("the CUDA small-factor blocks have no table"))?;
    symtn_dense::CudaSmallFactorTable::upload(cuda, &table).map_err(dense_err)
}

/// Solves the QR routes the small-factor rule sends to the kernel in one
/// launch, writing `Q` and `R` straight into their aligned regions of the
/// zeroed `left` and `right`. Returns, per route of `routes`, whether the
/// kernel took it; the caller solves the others per block. Costs, when any
/// route is taken: one table upload and one launch, no download.
pub(super) fn small_qr_routes<D: CudaPayload>(
    cuda: &mut CudaDenseContext,
    plan: &CompactFactorPlan,
    routes: &[(&CompactFactorRoute, usize, usize)],
    source: &CudaDenseStorage,
    left: &mut CudaStorage<D>,
    right: &mut CudaStorage<D>,
) -> Result<Vec<bool>, Error> {
    let op = symtn_dense::CudaSmallFactorOp::Qr;
    let SmallFactorSplit { routed, jobs, .. } =
        small_factor_jobs::<D>(cuda, op, plan, routes, None)?;
    if let Some(table) = upload_small_factor_table::<D>(cuda, op, &jobs)? {
        symtn_dense::cuda_small_qr_launch::<D>(cuda, &table, source, &mut left.0, &mut right.0)
            .map_err(dense_err)?;
    }
    Ok(routed)
}

/// Solves the compact SVD routes the small-factor rule sends to the kernel
/// in one launch, writing `U`, `Vh` and the descending singular values
/// straight into their aligned regions of the zeroed `left`, `right` and
/// `middle` (the diagonal of each route's block from `diagonals`). Returns,
/// per route of `routes`, whether the kernel took it, and the launch to read
/// the statuses from; the caller solves the others per block. Costs, when
/// any route is taken: one table upload and one launch.
pub(super) fn small_svd_routes<D: CudaPayload>(
    cuda: &mut CudaDenseContext,
    plan: &CompactFactorPlan,
    routes: &[(&CompactFactorRoute, usize, usize)],
    diagonals: &[usize],
    source: &CudaDenseStorage,
    [left, right, middle]: [&mut CudaStorage<D>; 3],
) -> Result<(Vec<bool>, Option<SmallFactorLaunch>), Error> {
    let op = symtn_dense::CudaSmallFactorOp::Svd;
    let SmallFactorSplit {
        routed,
        jobs,
        regions,
    } = small_factor_jobs::<D>(cuda, op, plan, routes, Some(diagonals))?;
    let Some(table) = upload_small_factor_table::<D>(cuda, op, &jobs)? else {
        return Ok((routed, None));
    };
    symtn_dense::cuda_small_svd_launch::<D>(
        cuda,
        &table,
        source,
        &mut left.0,
        &mut right.0,
        &mut middle.0,
    )
    .map_err(dense_err)?;
    Ok((routed, Some(SmallFactorLaunch { table, regions })))
}

/// The kernel half of a device EIGH or SVD call: the launched table and,
/// per job, the plan's source region.
pub(super) struct SmallFactorLaunch {
    table: symtn_dense::CudaSmallFactorTable,
    regions: Vec<usize>,
}

/// The low byte of a small-factor status word.
pub(super) fn status_code(word: i64) -> i64 {
    word & 0xff
}

/// The lowest source region below `below` whose job reported `code`, from
/// `(region, status word)` pairs: the sector whose error the call returns
/// (the per-block path stops at its first failing region).
pub(super) fn first_status(jobs: &[(usize, i64)], code: i64, below: usize) -> Option<usize> {
    jobs.iter()
        .filter(|&&(region, word)| region < below && status_code(word) == code)
        .map(|&(region, _)| region)
        .min()
}

impl SmallFactorLaunch {
    /// Each job's `(source region, status word)`: one download, which waits
    /// for the launch.
    pub(super) fn statuses(&self, cuda: &CudaDenseContext) -> Result<Vec<(usize, i64)>, Error> {
        let words =
            symtn_dense::cuda_small_factor_statuses(cuda, &self.table).map_err(dense_err)?;
        Ok(self.regions.iter().copied().zip(words).collect())
    }
}

/// A kernel job that reached the sweep cap: the variant an eager device
/// solver failure of `op` reaches the caller as on the per-block route.
pub(super) fn sweep_cap_error(op: symtn_dense::CudaSmallFactorOp, region: usize) -> Error {
    let (label, name) = match op {
        symtn_dense::CudaSmallFactorOp::Eigh => ("cuda_eigh", "EIGH"),
        symtn_dense::CudaSmallFactorOp::Svd => ("cuda_svd", "SVD"),
        symtn_dense::CudaSmallFactorOp::Qr => ("cuda_small_qr", "QR"),
    };
    dense_err(symtn_dense::DenseError::Backend {
        backend: symtn_dense::DenseBackend::Cuda,
        op: label,
        message: format!(
            "Jacobi {name} of source region {region} did not converge in its sweep cap"
        ),
    })
}

/// Solves the EIGH regions the small-factor rule sends to the kernel
/// (`CudaSmallFactorCosts`, a block that fits one CTA's shared memory) in
/// one launch, writing `V` and the ascending eigenvalues straight into their
/// aligned regions of the zeroed `vectors` and `diagonal`. Returns, per
/// source region of `plan`, whether the kernel took it, and the launch to
/// read the statuses from; the caller solves the others per block. Costs,
/// when any region is taken: one table upload and one launch.
pub(super) fn small_eigh_routes<D: CudaPayload>(
    cuda: &mut CudaDenseContext,
    plan: &CompactFactorPlan,
    middle_regions: &[CoupledSectorRegion],
    source: &CudaDenseStorage,
    vectors: &mut CudaStorage<D>,
    diagonal: &mut CudaStorage<D>,
) -> Result<(Vec<bool>, Option<SmallFactorLaunch>), Error> {
    use symtn_dense::{CudaSmallFactorJob, CudaSmallFactorOp};
    let op = CudaSmallFactorOp::Eigh;
    let routes: Vec<_> = executed_routes(plan).collect();
    let diagonals = validate_cuda_svd_middle_regions(plan, middle_regions)?;
    let shapes: Vec<[usize; 2]> = routes
        .iter()
        .map(|&(route, _, _)| [route.rank(); 2])
        .collect();
    let costs = symtn_dense::cuda_small_factor_costs::<D>(cuda, op);
    let device = symtn_dense::cuda_small_factor_device(cuda).map_err(dense_err)?;
    let routed = costs.kernel_jobs(
        op,
        &shapes,
        std::mem::size_of::<D>(),
        small_factor_real::<D>(),
        device,
    );
    let mut kernel = vec![false; plan.source_regions().len()];
    let (mut jobs, mut regions) = (Vec::new(), Vec::new());
    for (((route, left, _), &diagonal_offset), _) in routes
        .iter()
        .zip(&diagonals)
        .zip(&routed)
        .filter(|(_, routed)| **routed)
    {
        let n = route.rank();
        let source_region = &plan.source_regions()[route.source_region()];
        let left = &plan.left_regions()[*left];
        if !plan.left_preserves_trees(route)
            || (left.rows(), left.cols()) != (n, n)
            || (source_region.rows(), source_region.cols()) != (n, n)
        {
            return Err(internal_layout_error(
                "a CUDA EIGH eigenvector region does not reproduce its source tree layout",
            ));
        }
        kernel[route.source_region()] = true;
        regions.push(route.source_region());
        jobs.push(CudaSmallFactorJob {
            src_offset: source_region.range().start,
            rows: n,
            cols: n,
            left_offset: left.range().start,
            right_offset: 0,
            diagonal_offset,
        });
    }
    let Some(table) = upload_small_factor_table::<D>(cuda, op, &jobs)? else {
        return Ok((kernel, None));
    };
    symtn_dense::cuda_small_eigh_launch::<D>(cuda, &table, source, &mut vectors.0, &mut diagonal.0)
        .map_err(dense_err)?;
    Ok((kernel, Some(SmallFactorLaunch { table, regions })))
}

pub(super) struct TypedCudaQrScratch {
    pub(super) left: CudaDenseStorage,
    pub(super) right: CudaDenseStorage,
}

impl TypedCudaQrScratch {
    pub(super) fn new(left: CudaDenseStorage, right: CudaDenseStorage) -> Self {
        #[cfg(test)]
        probe::enter(probe::Gauge::CudaQrScratch);
        Self { left, right }
    }
}

#[cfg(all(test, feature = "cuda"))]
impl Drop for TypedCudaQrScratch {
    fn drop(&mut self) {
        probe::leave(probe::Gauge::CudaQrScratch);
    }
}

pub(super) struct TypedCudaSvdScratch<D: CudaPayload> {
    pub(super) left: CudaDenseStorage,
    pub(super) right: CudaDenseStorage,
    payload: std::marker::PhantomData<D>,
}

impl<D: CudaPayload> TypedCudaSvdScratch<D> {
    pub(super) fn new(left: CudaDenseStorage, right: CudaDenseStorage) -> Self {
        #[cfg(test)]
        probe::enter(probe::Gauge::CudaSvdScratch);
        Self {
            left,
            right,
            payload: std::marker::PhantomData,
        }
    }
}

#[cfg(all(test, feature = "cuda"))]
impl<D: CudaPayload> Drop for TypedCudaSvdScratch<D> {
    fn drop(&mut self) {
        probe::leave(probe::Gauge::CudaSvdScratch);
    }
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

pub(super) fn download_cuda_reduction_partials<D: CudaPayload>(
    partials: &CudaStorage<D>,
    cuda: &CudaDenseContext,
) -> Result<Vec<D>, Error> {
    #[cfg(test)]
    {
        probe::hit(probe::Event::CudaReductionDownload);
        probe::add(probe::Event::CudaReductionDevicePartials, partials.len());
    }
    let values = partials.download(cuda)?;
    #[cfg(test)]
    probe::add(probe::Event::CudaReductionHostPartials, values.len());
    Ok(values)
}
