use super::*;
use crate::cuda_small_factor_table::{CudaQrColumns, CudaQrForm, CudaSvdForm};

/// A factorization's real spectrum (singular values or eigenvalues), still
/// device-resident in the payload's real lane.
///
/// Why not downloaded by the factorization itself: every download blocks the
/// host until the stream drains, so a per-block download would make a
/// block-sparse factorization pay one host sync per coupled sector.
/// Callers collect the spectra of all their blocks and read them with one
/// [`cuda_download_spectra`].
///
/// It records the device of the context whose solver produced it, as
/// [`CudaDenseStorage`] does, and every consumer rejects a context on another
/// device before any submission. Reference provenance — TensorKit,
/// TensorOperations and QSpace have no explicit device-admission path to
/// port — is recorded in `docs/backend_policy.md#device-validation`.
pub struct CudaSpectrum {
    pub(super) tensor: Tensor,
    pub(super) device: CudaPlacement,
}
impl CudaSpectrum {
    /// Number of values.
    pub fn len(&self) -> usize {
        self.tensor.shape().iter().product()
    }

    /// Whether the spectrum holds no values.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
/// Rejects a context on another device than any of `spectra`, empty ones
/// included, before the caller submits or allocates anything.
pub(super) fn ensure_spectra_device(
    ctx_device: CudaPlacement,
    op: &'static str,
    spectra: &[CudaSpectrum],
) -> Result<(), DenseError> {
    // The operand name is formatted only for the error: a matching download,
    // one spectrum per coupled sector, allocates nothing on the host here.
    match spectra
        .iter()
        .enumerate()
        .find(|(_, spectrum)| spectrum.device != ctx_device)
    {
        Some((index, spectrum)) => ensure_cuda_device(
            ctx_device,
            op,
            &[(&format!("spectra[{index}]"), spectrum.device)],
        ),
        None => Ok(()),
    }
}
/// Downloads `spectra` (all from factorizations of payload `D`, so in its real
/// lane, and all of one member count) with at most one transfer: two or more
/// nonempty spectra are first concatenated on device. Returns each spectrum's
/// values in input order, the members of a stacked one after the other; they
/// are the solver's own, since concatenation only moves them.
pub fn cuda_download_spectra<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    spectra: &[CudaSpectrum],
) -> Result<Vec<Vec<D::Real>>, DenseError> {
    const OP: &str = "cuda_download_spectra";
    ensure_spectra_device(ctx.device, OP, spectra)?;
    let parts: Vec<&Tensor> = spectra
        .iter()
        .filter(|spectrum| !spectrum.is_empty())
        .map(|spectrum| &spectrum.tensor)
        .collect();
    let members = parts.first().map_or(&[][..], |part| &part.shape()[1..]);
    if parts.iter().any(|part| &part.shape()[1..] != members) {
        return Err(cuda_error(OP, "the spectra have different member counts"));
    }
    let members: usize = members.iter().product();
    let values = match parts.as_slice() {
        [] => Vec::new(),
        [single] => download_scalars::<D::Real>(ctx, single)?,
        _ => {
            let gathered = ctx
                .backend
                .concatenate_read(
                    &parts
                        .iter()
                        .map(|&part| TensorRead::from_tensor(part))
                        .collect::<Vec<_>>(),
                    0,
                )
                .map_err(|err| cuda_error(OP, err))?;
            download_scalars::<D::Real>(ctx, &gathered)?
        }
    };
    let total: usize = spectra.iter().map(CudaSpectrum::len).sum();
    if values.len() != total {
        return Err(cuda_error(
            OP,
            format!(
                "downloaded {} spectrum values; expected {total}",
                values.len()
            ),
        ));
    }
    // Column-major `[total / members, members]`: a member's spectra are one
    // column.
    let column = total / members;
    let mut start = 0;
    Ok(spectra
        .iter()
        .map(|spectrum| {
            let n = spectrum.len() / members;
            let own = (0..members)
                .flat_map(|member| &values[member * column + start..][..n])
                .copied()
                .collect();
            start += n;
            own
        })
        .collect())
}
/// Writes `spectrum`, whose real lane is `D`, into `dst` as
/// `dst[dst_offset + j * dst_stride + b * dst_member_stride] = spectrum[j, b]`
/// for every member `b`, entirely on the device: with `dst_stride = k + 1` it
/// is the diagonal of a packed `k x k` block. `dst_member_stride` is not read
/// for the spectrum of a single region.
///
/// One [`cuda_copy_strided_into`]: no allocation, and nothing crosses the
/// host boundary. An empty spectrum is a no-op once `spectrum` and `dst` are
/// proven to be on the context's device.
pub fn cuda_copy_spectrum_into<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    spectrum: CudaSpectrum,
    dst: &mut CudaDenseStorage,
    dst_offset: usize,
    dst_stride: usize,
    dst_member_stride: usize,
) -> Result<(), DenseError> {
    const OP: &str = "cuda_copy_spectrum";
    ensure_cuda_device(
        ctx.device,
        OP,
        &[("spectrum", spectrum.device), ("dst", dst.device)],
    )?;
    let len = spectrum.len();
    if len == 0 {
        return Ok(());
    }
    if D::typed(&spectrum.tensor).is_none() {
        return Err(dtype_mismatch::<D>(OP, &spectrum.tensor));
    }
    let dims = spectrum.tensor.shape().to_vec();
    let strides = [dst_stride, dst_member_stride][..dims.len()].to_vec();
    let src_region = CudaRegion::packed(&dims, 0)?;
    let dst_region = CudaRegion::new(dims, strides, dst_offset)?;
    // Wraps the solver's buffer without an allocation, so none is counted.
    let src = CudaDenseStorage {
        tensor: spectrum.tensor,
        dtype: D::DTYPE,
        len,
        device: spectrum.device,
        runtime: ctx.runtime.clone(),
    };
    cuda_copy_strided_into::<D>(ctx, &src, &src_region, dst, &dst_region)
}
/// The solver's operand: the `rows x cols` region at `offset` with element
/// `strides`, stacked `members` times `member_stride` elements apart as
/// `[rows, cols, members]`. A single region stays a matrix.
fn stacked_view<D: CudaScalar>(
    src: &CudaDenseStorage,
    offset: usize,
    [rows, cols]: [usize; 2],
    strides: [usize; 2],
    members: usize,
    member_stride: usize,
) -> Result<TensorView<'_>, DenseError> {
    let (mut dims, mut strides) = (vec![rows, cols], strides.to_vec());
    if members != 1 {
        dims.push(members);
        strides.push(member_stride);
    }
    let region = CudaRegion::new(dims, strides, offset)?;
    validate_region(&region, src.len)?;
    src.region_view_nd::<D>(
        region.dims(),
        &isize_strides(region.strides())?,
        region.offset_isize()?,
    )
}
/// The shape of a factor that is `dims` for one region, over the member axis
/// of [`stacked_view`].
fn stacked_shape(dims: &[usize], members: usize) -> Vec<usize> {
    let mut shape = dims.to_vec();
    if members != 1 {
        shape.push(members);
    }
    shape
}
/// A failed solver call: the solver's own status (cuSOLVER `info > 0`) is a
/// numerical failure of some member, everything else the call's.
fn solver_error(op: &'static str, err: tenferro_tensor::Error) -> DenseError {
    if err.kind() == tenferro_tensor::ErrorKind::NumericalFailure {
        DenseError::NumericalFailure {
            backend: DenseBackend::Cuda,
            op,
            message: err.to_string(),
        }
    } else {
        cuda_error(op, err)
    }
}
/// cuSOLVER SVD of one packed column-major `rows x cols` region:
/// `region = U * diag(s) * Vt` with `k = min(rows, cols)`. `U` (`rows x k`,
/// or square in a full `form`), the `k` singular values `s` (descending) and
/// `Vt` (`k x cols`, or square) all stay device-resident; read `s` with
/// [`cuda_download_spectra`].
///
/// `members` regions, member `b` at `offset + b * member_stride`, are one
/// backend call and one `solver_calls` count; every factor then has a trailing
/// member axis when `members != 1`. Tenferro reads the solver status of the
/// whole batch once and reports the first failure without its member, as
/// [`DenseError::NumericalFailure`].
///
/// # Errors
///
/// [`DenseError::Unsupported`] for a values-only `form`, which
/// [`cuda_svd_values_region`] solves.
#[allow(clippy::too_many_arguments)]
pub fn cuda_svd_region<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    src: &CudaDenseStorage,
    offset: usize,
    rows: usize,
    cols: usize,
    members: usize,
    member_stride: usize,
    form: CudaSvdForm,
) -> Result<(CudaDenseStorage, CudaSpectrum, CudaDenseStorage), DenseError> {
    ensure_cuda_device(ctx.device, "cuda_svd", &[("src", src.device)])?;
    let view = stacked_view::<D>(src, offset, [rows, cols], [1, rows], members, member_stride)?;
    let options = SvdOptions::default().shape(match form {
        CudaSvdForm::Compact => SvdShape::Thin,
        CudaSvdForm::Full => SvdShape::Full,
        CudaSvdForm::Values => {
            return Err(DenseError::Unsupported {
                op: "cuda_svd",
                message: "a values-only form returns no vectors".to_string(),
            })
        }
    });
    record(|stats| stats.solver_calls += 1);
    let tenferro_linalg::Svd { u, s, vh: vt } = TensorRead::from_view(view)
        .svd_with(&options, &mut *ctx.backend)
        .map_err(|err| solver_error("cuda_svd", err))?;
    let vt = CudaDenseStorage::from_tensor::<D>("cuda_svd", vt, ctx)?;
    let s = CudaSpectrum {
        tensor: s,
        device: ctx.device,
    };
    let u = CudaDenseStorage::from_tensor::<D>("cuda_svd", u, ctx)?;
    validate_svd_factor_shapes(
        [u.tensor.shape(), s.tensor.shape(), vt.tensor.shape()],
        [rows, cols],
        members,
        form,
    )?;
    Ok((u, s, vt))
}
pub(super) fn validate_svd_factor_shapes(
    [u, s, vt]: [&[usize]; 3],
    [rows, cols]: [usize; 2],
    members: usize,
    form: CudaSvdForm,
) -> Result<(), DenseError> {
    let [left, right] = form.bonds(rows, cols);
    let expected = [&[rows, left][..], &[rows.min(cols)], &[right, cols]]
        .map(|dims| stacked_shape(dims, members));
    if [u, s, vt] != expected.each_ref().map(Vec::as_slice) {
        return Err(cuda_error(
            "cuda_svd",
            format!("device SVD returned U={u:?}, S={s:?}, Vt={vt:?}; expected {expected:?}"),
        ));
    }
    Ok(())
}
/// cuSOLVER QR of one packed column-major `rows x cols` block:
/// `block = Q * R` with `k = min(rows, cols)`, the columns of `Q` that `form`
/// names (`rows x q`) and, except for a null basis, `R` (`k x cols`; its rows
/// past `k` are zero) device-resident, in the positive-diagonal gauge
/// (`R_jj` real and non-negative, phase 1 kept when `R_jj == 0`). The region
/// at `offset` is the block, or with `form.transposed` its transpose; the
/// factors are the block's either way.
///
/// The gauge is Tenferro's own [`QrGauge::PositiveDiagonal`]: it is applied on
/// device inside the QR primitive, so no diagonal crosses to the host and no
/// symtn-side re-gauging selector exists.
///
/// Every [`CudaScalar`] payload is admitted.
///
/// `members` regions, member `b` at `offset + b * member_stride`, are one
/// backend call and one `solver_calls` count; every factor then has a trailing
/// member axis when `members != 1`. Tenferro reads the solver status of the
/// whole batch once and reports the first failure without its member, as
/// [`DenseError::NumericalFailure`].
///
/// Columns of `Q` past the first `k` come from the compact reflectors
/// (`geqrf`) applied to the identity's columns, `O(m n^2 + m^2 n)` for
/// `m > n`. Tenferro forms them for one matrix at a time and reads the
/// status of that `geqrf` back.
///
/// # Errors
///
/// [`DenseError::Unsupported`] for more than one member when `form` asks for
/// such columns.
#[allow(clippy::too_many_arguments)]
pub fn cuda_qr_region<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    src: &CudaDenseStorage,
    offset: usize,
    rows: usize,
    cols: usize,
    members: usize,
    member_stride: usize,
    form: CudaQrForm,
) -> Result<(CudaDenseStorage, Option<CudaDenseStorage>), DenseError> {
    const OP: &str = "cuda_qr";
    ensure_cuda_device(ctx.device, OP, &[("src", src.device)])?;
    let columns = form.q_columns(rows, cols);
    let compact = form.is_compact(rows, cols);
    if !compact && members != 1 {
        return Err(DenseError::Unsupported {
            op: OP,
            message: "Q past the compact factor is formed for one region a call".to_string(),
        });
    }
    let strides = if form.transposed {
        [cols, 1]
    } else {
        [1, rows]
    };
    let view = stacked_view::<D>(src, offset, [rows, cols], strides, members, member_stride)?;
    let options = QrOptions::default().gauge(QrGauge::PositiveDiagonal);
    record(|stats| stats.solver_calls += 1);
    let failed = |err| solver_error(OP, err);
    let (q, r) = if compact {
        let tenferro_linalg::Qr { q, r } = TensorRead::from_view(view)
            .qr_with(&options, &mut *ctx.backend)
            .map_err(failed)?;
        (q, Some(r))
    } else {
        let reflectors = TensorRead::from_view(view)
            .householder_qr(&mut *ctx.backend)
            .map_err(failed)?;
        let r = match form.columns {
            CudaQrColumns::Null => None,
            _ => Some(reflectors.r(options, &mut *ctx.backend).map_err(failed)?),
        };
        // A column past `k` has no diagonal of `R` to gauge it.
        let gauge = if r.is_some() {
            options
        } else {
            QrOptions::default()
        };
        let q = reflectors
            .q_columns(columns.clone(), gauge, &mut *ctx.backend)
            .map_err(failed)?;
        (q, r)
    };
    let r = r
        .map(|r| CudaDenseStorage::from_tensor::<D>(OP, r, ctx))
        .transpose()?;
    let q = CudaDenseStorage::from_tensor::<D>(OP, q, ctx)?;
    validate_qr_factor_shapes(
        q.tensor.shape(),
        r.as_ref().map(|r| r.tensor.shape()),
        [rows, cols],
        columns.len(),
        members,
    )?;
    Ok((q, r))
}
pub(super) fn validate_qr_factor_shapes(
    q: &[usize],
    r: Option<&[usize]>,
    [rows, cols]: [usize; 2],
    columns: usize,
    members: usize,
) -> Result<(), DenseError> {
    let expected =
        [[rows, columns], [rows.min(cols), cols]].map(|dims| stacked_shape(&dims, members));
    if q != expected[0] || r.is_some_and(|r| r != expected[1]) {
        return Err(cuda_error(
            "cuda_qr",
            format!("device QR returned Q={q:?}, R={r:?}; expected {expected:?}"),
        ));
    }
    Ok(())
}
/// cuSOLVER Hermitian eigendecomposition of one packed column-major
/// `n x n` region: eigenvalues (ascending) and eigenvectors (`n x n`, one
/// eigenvector per column, in the same order) stay device-resident; read the
/// eigenvalues with [`cuda_download_spectra`] for host ordering and
/// truncation decisions.
///
/// `members` regions, member `b` at `offset + b * member_stride`, are one
/// backend call and one `solver_calls` count; every factor then has a trailing
/// member axis when `members != 1`. Tenferro reads the solver status of the
/// whole batch once and reports the first failure without its member, as
/// [`DenseError::NumericalFailure`].
///
/// Tenferro's `Auto` driver solves a single matrix with `syevd` and a batch
/// of more than one with one `XsyevBatched` launch when cuSOLVER is 11.7.1 or
/// newer; with an older library it launches one `syevd` per matrix inside
/// this one backend call. The batched routine may differ from the per-matrix
/// one in the last ULPs.
pub fn cuda_eigh_region<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    src: &CudaDenseStorage,
    offset: usize,
    n: usize,
    members: usize,
    member_stride: usize,
) -> Result<(CudaSpectrum, CudaDenseStorage), DenseError> {
    ensure_cuda_device(ctx.device, "cuda_eigh", &[("src", src.device)])?;
    let view = stacked_view::<D>(src, offset, [n, n], [1, n], members, member_stride)?;
    record(|stats| stats.solver_calls += 1);
    let tenferro_linalg::Eigh { values, vectors } = TensorRead::from_view(view)
        .eigh(&mut *ctx.backend)
        .map_err(|err| solver_error("cuda_eigh", err))?;
    let vectors = CudaDenseStorage::from_tensor::<D>("cuda_eigh", vectors, ctx)?;
    let values = CudaSpectrum {
        tensor: values,
        device: ctx.device,
    };
    validate_eigh_factor_shapes([values.tensor.shape(), vectors.tensor.shape()], n, members)?;
    Ok((values, vectors))
}
/// The singular values of the regions [`cuda_svd_region`] solves, without
/// vectors: one backend call, inside which Tenferro runs its values-only
/// cuSOLVER routine once per member, or one `gesvdjBatched` for several square
/// members of order up to 32 (`Complex32` excepted). The status is read once
/// for all of them.
pub fn cuda_svd_values_region<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    src: &CudaDenseStorage,
    offset: usize,
    [rows, cols]: [usize; 2],
    members: usize,
    member_stride: usize,
) -> Result<CudaSpectrum, DenseError> {
    const OP: &str = "cuda_svd";
    ensure_cuda_device(ctx.device, OP, &[("src", src.device)])?;
    let view = stacked_view::<D>(src, offset, [rows, cols], [1, rows], members, member_stride)?;
    record(|stats| stats.solver_calls += 1);
    let values = TensorRead::from_view(view)
        .svdvals_with(&SvdvalsOptions::default(), &mut *ctx.backend)
        .map_err(|err| solver_error(OP, err))?;
    spectrum(ctx, OP, values, rows.min(cols), members)
}
/// The eigenvalues of the regions [`cuda_eigh_region`] solves, without
/// vectors: the values-only mode of the same cuSOLVER routines, so one batched
/// launch for more than one member when cuSOLVER is 11.7.1 or newer.
pub fn cuda_eigh_values_region<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    src: &CudaDenseStorage,
    offset: usize,
    n: usize,
    members: usize,
    member_stride: usize,
) -> Result<CudaSpectrum, DenseError> {
    const OP: &str = "cuda_eigh";
    ensure_cuda_device(ctx.device, OP, &[("src", src.device)])?;
    let view = stacked_view::<D>(src, offset, [n, n], [1, n], members, member_stride)?;
    record(|stats| stats.solver_calls += 1);
    let values = TensorRead::from_view(view)
        .eigvalsh_with(&EigvalshOptions::default(), &mut *ctx.backend)
        .map_err(|err| solver_error(OP, err))?;
    spectrum(ctx, OP, values, n, members)
}
/// `values` as the spectrum of `members` regions with `len` values each.
fn spectrum(
    ctx: &CudaDenseContext,
    op: &'static str,
    values: Tensor,
    len: usize,
    members: usize,
) -> Result<CudaSpectrum, DenseError> {
    let expected = stacked_shape(&[len], members);
    if values.shape() != expected {
        return Err(cuda_error(
            op,
            format!(
                "device solver returned {:?} values; expected {expected:?}",
                values.shape()
            ),
        ));
    }
    Ok(CudaSpectrum {
        tensor: values,
        device: ctx.device,
    })
}
/// Writes selected eigenvector columns of every member into a stacked
/// destination: for member `b` and output column `c`, column
/// `columns[b * kept + c]` of member `b` of `src`, a compact buffer of
/// `members` `n x n` matrices (as [`cuda_eigh_region`] returns it).
///
/// The destination is the `dst_ld x kept` region at `dst_offset` of each
/// member (leading dimension `dst_ld`, member stride `dst_member_stride`).
/// One Tenferro `gather` over all members, then one strided copy per entry
/// of `rows`: `(src_row, dst_row, rows)` copies source rows `src_row..src_row
/// + rows` of every selected column to rows `dst_row..dst_row + rows` of the
/// destination region. So a layout-aligned target is one entry and a
/// tree-wise target one entry per codomain tree.
///
/// Every entry is validated before any submission: source rows inside `n`,
/// destination rows inside `dst_ld` and pairwise disjoint, and the whole
/// destination region inside `dst` and injective. A rejected call writes
/// nothing.
///
/// Why not a selector GEMM: over a member
/// axis the selector is `members · n · kept` values uploaded per call and
/// `2 n² kept` FLOPs per member, against `2 · members · kept` indices and
/// `n · kept` moves here; on an A100 the GEMM measured up to
/// 53x slower at 1024 members and at most 0.3 ms faster at 16. The values
/// are moved, not recomputed, so the result is the source bits (a NaN
/// payload may be canonicalized by the copy).
///
/// Counts one `h2d_calls` for the index table and one `copy_calls` per
/// submission (the gather and each copy).
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn cuda_gather_columns_batched_into<D: CudaScalar>(
    ctx: &mut CudaDenseContext,
    dst: &mut CudaDenseStorage,
    dst_offset: usize,
    dst_ld: usize,
    dst_member_stride: usize,
    src: &CudaDenseStorage,
    n: usize,
    members: usize,
    columns: &[usize],
    rows: &[(usize, usize, usize)],
) -> Result<(), DenseError> {
    const OP: &str = "cuda_gather_columns";
    ensure_cuda_device(ctx.device, OP, &[("dst", dst.device), ("src", src.device)])?;
    if members == 0 || columns.is_empty() {
        return Ok(());
    }
    let kept = columns.len() / members;
    if kept * members != columns.len()
        || columns.iter().any(|&column| column >= n)
        || src.len != n * n * members
    {
        return Err(cuda_error(
            OP,
            "columns must hold `kept` source columns (< n) per member of an [n, n, members] source",
        ));
    }
    validate_gather_rows(n, dst_ld, rows).map_err(|message| cuda_error(OP, message))?;
    let target = CudaRegion::new(
        vec![dst_ld, kept, members],
        vec![1, dst_ld, dst_member_stride],
        dst_offset,
    )?;
    validate_destination_layout(OP, &target)?;
    validate_region(&target, dst.len)?;

    let to_i64 =
        |value: usize| i64::try_from(value).map_err(|_| cuda_error(OP, "index exceeds i64"));
    let mut indices = Vec::with_capacity(2 * columns.len());
    for &column in columns {
        indices.push(to_i64(column)?);
    }
    for member in 0..members {
        for _ in 0..kept {
            indices.push(to_i64(member)?);
        }
    }
    let host =
        i64::into_tensor(vec![columns.len(), 2], indices).map_err(|err| cuda_error(OP, err))?;
    let indices = upload_tensor(&ctx.runtime, &host).map_err(|err| cuda_error(OP, err))?;
    record_h2d(2 * columns.len() * std::mem::size_of::<i64>());
    let config = tenferro_tensor::GatherConfig {
        offset_dims: [0].into_iter().collect(),
        collapsed_slice_dims: [1, 2].into_iter().collect(),
        start_index_map: vec![1, 2],
        index_vector_dim: 1,
        slice_sizes: vec![n, 1, 1],
    };
    let vectors = src.region_view_nd::<D>(&[n, n, members], &isize_strides(&[1, n, n * n])?, 0)?;
    record(|stats| stats.copy_calls += 1);
    let gathered = ctx
        .backend
        .gather_read(
            TensorRead::from_view(vectors),
            TensorRead::from_tensor(&indices),
            &config,
        )
        .map_err(|err| cuda_error(OP, err))?;
    // `[n, kept * members]`, member-major: the compact `[n, kept, members]`.
    let gathered = CudaDenseStorage::from_tensor::<D>(OP, gathered, ctx)?;
    for &(src_row, dst_row, count) in rows {
        if count == 0 {
            continue;
        }
        cuda_copy_strided_into::<D>(
            ctx,
            &gathered,
            &CudaRegion::new(vec![count, kept, members], vec![1, n, n * kept], src_row)?,
            dst,
            &CudaRegion::new(
                vec![count, kept, members],
                vec![1, dst_ld, dst_member_stride],
                dst_offset + dst_row,
            )?,
        )?;
    }
    Ok(())
}
pub(super) fn validate_eigh_factor_shapes(
    [values, vectors]: [&[usize]; 2],
    n: usize,
    members: usize,
) -> Result<(), DenseError> {
    let expected = [&[n][..], &[n, n]].map(|dims| stacked_shape(dims, members));
    if [values, vectors] != expected.each_ref().map(Vec::as_slice) {
        return Err(cuda_error(
            "cuda_eigh",
            format!(
                "device EIGH returned values={values:?}, vectors={vectors:?}; expected {expected:?}"
            ),
        ));
    }
    Ok(())
}
