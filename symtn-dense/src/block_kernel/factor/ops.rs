use super::*;

/// One compact factorization the provider runs per block. The shared code
/// owns validation, costing and scheduling; an implementation owns only its
/// provider call and its factors' shapes.
pub(crate) trait Factor {
    /// The per-matrix entry's `DenseError` label.
    const ENTRY: &'static str;
    /// The provider op, whose name labels the provider's error payloads.
    const OP: tlinalg::Op;

    /// The op name of the per-matrix entry's own validation errors (rank,
    /// squareness, dtype, layout).
    const VALIDATION: &'static str = Self::OP.as_str();

    /// Whether the provider requires square matrices: tenferro checks this
    /// after the rank and before the zero-extent shortcut.
    const SQUARE: bool = false;

    /// Whether the provider reads each item's transpose (the first two
    /// extents and strides swapped, no copy) instead of the item itself.
    const TRANSPOSED: bool = false;

    /// tlinalg's work estimates for one `m x n` item of scalar `T`, in
    /// weighted multiply-adds: its total work and the part a team inside the
    /// item can pay back (`estimate_work`, `estimate_payback_work`).
    fn estimates<T: tlinalg::FaerScalar>(m: usize, n: usize) -> [f64; 2];

    /// The op name of the per-matrix entry's rank and squareness errors for
    /// an input of `shape`: [`Self::VALIDATION`] unless the entry routes
    /// inputs of some ranks elsewhere.
    fn validation(_shape: &[usize]) -> &'static str {
        Self::VALIDATION
    }

    /// The per-matrix entry's error for a provider failure (also of its
    /// workspace query) on an input of `shape`.
    fn provider_failure(error: tlinalg::Error, _shape: &[usize]) -> DenseError {
        tenferro_error(Self::ENTRY, provider_error(Self::OP, error))
    }

    /// The factors of one input of matrix extents `dims = [m, n]` and batch
    /// dimensions `batch`, from the provider, or empty ones when `raw` is
    /// `None` (a zero extent).
    fn factor<T: Scalar>(
        raw: Option<RawStridedRef<'_, T>>,
        dims: [usize; 2],
        batch: &[usize],
        exec: &mut Exec<'_>,
    ) -> Result<Vec<DenseTensor>, DenseError>;
}

/// SVD: compact (`FULL` false) `[U, S, Vh]` of shapes `[m, k, b..]`,
/// `[k, b..]`, `[k, n, b..]` with `k = min(m, n)`, or full `[m, m, b..]`,
/// `[k, b..]`, `[n, n, b..]`; `S` is real. Both are tenferro's
/// `svd_typed` (the provider's `svd_into` with the `full` flag, no
/// post-processing), whose full form of an input with a zero extent is
/// identity `U` and `Vh`.
pub(crate) struct SvdJob<const FULL: bool>;

/// Compact SVD ([`SvdJob`]).
pub(crate) type Svd = SvdJob<false>;

/// Full SVD ([`SvdJob`]).
pub(crate) type SvdFull = SvdJob<true>;

impl<const FULL: bool> SvdJob<FULL> {
    /// The extents of `U`'s columns and `Vh`'s rows.
    pub(super) fn vector_dims(m: usize, n: usize) -> [usize; 2] {
        if FULL {
            [m, n]
        } else {
            [m.min(n); 2]
        }
    }
}

impl<const FULL: bool> Factor for SvdJob<FULL> {
    const ENTRY: &'static str = if FULL { "svd_full_read" } else { "svd_read" };
    // tenferro reports a full SVD's provider failures under `Op::Svd` too,
    // and only its own validation as `svd_full`.
    const OP: tlinalg::Op = tlinalg::Op::Svd;
    const VALIDATION: &'static str = if FULL { "svd_full" } else { Self::OP.as_str() };

    fn estimates<T: tlinalg::FaerScalar>(m: usize, n: usize) -> [f64; 2] {
        use tlinalg::svd::{estimate_payback_work, estimate_work};
        [estimate_work::<T>(m, n), estimate_payback_work::<T>(m, n)]
    }

    fn factor<T: Scalar>(
        raw: Option<RawStridedRef<'_, T>>,
        [m, n]: [usize; 2],
        batch: &[usize],
        exec: &mut Exec<'_>,
    ) -> Result<Vec<DenseTensor>, DenseError> {
        let k = m.min(n);
        let [u_cols, v_rows] = Self::vector_dims(m, n);
        let (mut u, mut s, mut vt) = (Vec::new(), Vec::new(), Vec::new());
        match raw {
            Some(raw) => tlinalg::svd::svd(Self::OP, raw, FULL, &mut u, &mut s, &mut vt, exec)
                .map_err(|err| tenferro_error(Self::ENTRY, provider_error(Self::OP, err)))?,
            None if FULL => {
                let Ok(items) = checked_len(batch) else {
                    // The output metadata refuses the batch; an output it
                    // would admit still cannot hold the identities.
                    return Err(output::<Self, T>(&[m, m], batch, Vec::new())
                        .err()
                        .unwrap_or(DenseError::ElementCountOverflow));
                };
                u = vec![T::ZERO; checked_len(&[m, m, items])?];
                vt = vec![T::ZERO; checked_len(&[n, n, items])?];
                identity_columns(&mut u, m, m, 0);
                identity_columns(&mut vt, n, n, 0);
            }
            None => {}
        }
        Ok(vec![
            output::<Self, T>(&[m, u_cols], batch, u)?,
            output::<Self, <T as TensorScalar>::Real>(&[k], batch, s)?,
            output::<Self, T>(&[v_rows, n], batch, vt)?,
        ])
    }
}

/// Compact QR: `[Q, R]` of shapes `[m, k, b..]`, `[k, n, b..]` with
/// `k = min(m, n)`, in the provider's gauge.
pub(crate) struct Qr;

impl Factor for Qr {
    const ENTRY: &'static str = "qr_read";
    const OP: tlinalg::Op = tlinalg::Op::Qr;

    fn estimates<T: tlinalg::FaerScalar>(m: usize, n: usize) -> [f64; 2] {
        use tlinalg::qr::{estimate_payback_work, estimate_work};
        [estimate_work::<T>(m, n), estimate_payback_work::<T>(m, n)]
    }

    fn factor<T: Scalar>(
        raw: Option<RawStridedRef<'_, T>>,
        [m, n]: [usize; 2],
        batch: &[usize],
        exec: &mut Exec<'_>,
    ) -> Result<Vec<DenseTensor>, DenseError> {
        let k = m.min(n);
        let (mut q, mut r) = (Vec::new(), Vec::new());
        if let Some(raw) = raw {
            tlinalg::qr::qr(Self::OP, raw, &mut q, &mut r, exec)
                .map_err(|err| tenferro_error(Self::ENTRY, provider_error(Self::OP, err)))?;
        }
        Ok(vec![
            output::<Self, T>(&[m, k], batch, q)?,
            output::<Self, T>(&[k, n], batch, r)?,
        ])
    }
}

/// Compact LQ: `[L, Q]` of shapes `[m, k, b..]`, `[k, n, b..]` with
/// `k = min(m, n)`, from the provider's QR of the transposed read:
/// `X^T = Q' R'` gives `X = R'^T Q'^T`, so `L = R'^T` and `Q = Q'^T`, each
/// transposed inside the job. No adjoint of `X` is staged.
///
/// Why the transpose, not the adjoint, of `X`: a strided read can swap axes
/// but not conjugate, and `Q'^T` has orthonormal rows like `Q'^H`
/// (`Q'^T conj(Q') = conj(Q'^H Q') = I`).
pub(crate) struct Lq;

impl Factor for Lq {
    const ENTRY: &'static str = Qr::ENTRY;
    const OP: tlinalg::Op = Qr::OP;
    const TRANSPOSED: bool = true;

    fn estimates<T: tlinalg::FaerScalar>(m: usize, n: usize) -> [f64; 2] {
        Qr::estimates::<T>(n, m)
    }

    fn factor<T: Scalar>(
        raw: Option<RawStridedRef<'_, T>>,
        [m, n]: [usize; 2],
        batch: &[usize],
        exec: &mut Exec<'_>,
    ) -> Result<Vec<DenseTensor>, DenseError> {
        let k = m.min(n);
        let (mut q, mut r) = (Vec::new(), Vec::new());
        if let Some(raw) = raw {
            tlinalg::qr::qr(Self::OP, raw, &mut q, &mut r, exec)
                .map_err(|err| tenferro_error(Self::ENTRY, provider_error(Self::OP, err)))?;
        }
        Ok(vec![
            output::<Self, T>(&[m, k], batch, transpose_items(&r, k, m))?,
            output::<Self, T>(&[k, n], batch, transpose_items(&q, n, k))?,
        ])
    }
}

/// The transpose of each column-major `rows x cols` item of `data`,
/// column-major `cols x rows` per item.
fn transpose_items<T: Copy>(data: &[T], rows: usize, cols: usize) -> Vec<T> {
    let mut transpose = Vec::with_capacity(data.len());
    if rows * cols == 0 {
        return transpose;
    }
    for item in data.chunks_exact(rows * cols) {
        for row in 0..rows {
            transpose.extend((0..cols).map(|col| item[row + rows * col]));
        }
    }
    transpose
}

/// Full QR: `[Q, R]` of shapes `[m, m, b..]`, `[m, n, b..]`. When `m <= n`
/// it is the compact QR ([`Qr`]), whose `Q` is already square. Otherwise
/// the provider's compact Householder factor of `X` has its reflectors
/// applied to `I_m` (MatrixAlgebraKit `qr_full`): `O(m n^2 + m^2 n)`, no
/// `[X I]` augmentation; `R` is the factor's upper trapezoid. Both in the
/// provider's gauge.
pub(crate) struct QrFull;

impl Factor for QrFull {
    const ENTRY: &'static str = Qr::ENTRY;
    const OP: tlinalg::Op = Qr::OP;

    fn estimates<T: tlinalg::FaerScalar>(m: usize, n: usize) -> [f64; 2] {
        if m <= n {
            return Qr::estimates::<T>(m, n);
        }
        householder_estimates::<T>(m, n, m)
    }

    fn factor<T: Scalar>(
        raw: Option<RawStridedRef<'_, T>>,
        [m, n]: [usize; 2],
        batch: &[usize],
        exec: &mut Exec<'_>,
    ) -> Result<Vec<DenseTensor>, DenseError> {
        if m <= n {
            return Qr::factor::<T>(raw, [m, n], batch, exec);
        }
        let Ok(items) = checked_len(batch) else {
            // The output metadata refuses the batch as owned QR does; an
            // output it would admit still cannot hold the batch's factors.
            return Err(output::<Self, T>(&[m, m], batch, Vec::new())
                .err()
                .unwrap_or(DenseError::ElementCountOverflow));
        };
        let mut r = vec![T::ZERO; checked_len(&[m, n, items])?];
        let mut q = vec![T::ZERO; checked_len(&[m, m, items])?];
        match raw {
            Some(raw) => {
                compact_copy(raw, &mut r);
                owned_householder::<T>(&mut r, [m, n], items, &mut q, 0, exec)
                    .map_err(|err| tenferro_error(Self::ENTRY, provider_error(Self::OP, err)))?;
                zero_below_diagonal(&mut r, m, n);
            }
            None => identity_columns(&mut q, m, m, 0),
        }
        Ok(vec![
            output::<Self, T>(&[m, m], batch, q)?,
            output::<Self, T>(&[m, n], batch, r)?,
        ])
    }
}

/// The shape-based QR null basis: `[N]` of shape `[m, m - k, b..]` with
/// `k = min(m, n)`, the reflectors of `X`'s compact Householder factor
/// applied to `[0; I_{m-k}]` (MatrixAlgebraKit `qr_null`), written at its
/// final size; nothing is solved when `m <= n`.
pub(crate) struct QrNull;

impl Factor for QrNull {
    const ENTRY: &'static str = Qr::ENTRY;
    const OP: tlinalg::Op = Qr::OP;

    // An input with no null direction (`m <= n`) runs no provider call: its
    // empty basis is written without a factorization.
    fn estimates<T: tlinalg::FaerScalar>(m: usize, n: usize) -> [f64; 2] {
        if m <= n {
            return [0.0; 2];
        }
        householder_estimates::<T>(m, n, m - n)
    }

    fn factor<T: Scalar>(
        raw: Option<RawStridedRef<'_, T>>,
        [m, n]: [usize; 2],
        batch: &[usize],
        exec: &mut Exec<'_>,
    ) -> Result<Vec<DenseTensor>, DenseError> {
        let null = m - m.min(n);
        let Ok(items) = checked_len(batch) else {
            // The output metadata refuses the batch as owned QR does; an
            // output it would admit still cannot hold the batch's factors.
            return Err(output::<Self, T>(&[m, null], batch, Vec::new())
                .err()
                .unwrap_or(DenseError::ElementCountOverflow));
        };
        let mut basis = vec![T::ZERO; checked_len(&[m, null, items])?];
        match raw {
            Some(raw) if null > 0 => {
                let mut state = vec![T::ZERO; checked_len(&[m, n, items])?];
                compact_copy(raw, &mut state);
                owned_householder::<T>(&mut state, [m, n], items, &mut basis, n, exec)
                    .map_err(|err| tenferro_error(Self::ENTRY, provider_error(Self::OP, err)))?;
            }
            Some(_) => {}
            None => identity_columns(&mut basis, m, null, m - null),
        }
        Ok(vec![output::<Self, T>(&[m, null], batch, basis)?])
    }
}

/// tlinalg's estimates of a compact Householder factor of `m x n` plus its
/// reflectors applied to `cols` target columns.
fn householder_estimates<T: tlinalg::FaerScalar>(m: usize, n: usize, cols: usize) -> [f64; 2] {
    let shape = reflector_shape(m, n, cols);
    [
        householder::estimate_work::<T>(m, n)
            + householder::estimate_apply_reflectors_work::<T>(shape),
        householder::estimate_payback_work::<T>(m, n)
            + householder::estimate_apply_reflectors_payback_work::<T>(shape),
    ]
}

/// Every reflector of an `m x n` compact factor applied to `cols` columns.
pub(super) fn reflector_shape(m: usize, n: usize, cols: usize) -> ReflectorShape {
    ReflectorShape {
        rows: m,
        a_cols: n,
        cols,
        k: m.min(n),
    }
}

/// The product of `extents`, or [`DenseError::ElementCountOverflow`].
fn checked_len(extents: &[usize]) -> Result<usize, DenseError> {
    extents
        .iter()
        .try_fold(1usize, |len, &extent| len.checked_mul(extent))
        .ok_or(DenseError::ElementCountOverflow)
}

/// Copies the nonempty strided `raw` into `out` as compact column-major
/// items, in batch order.
pub(super) fn compact_copy<T: Copy>(raw: RawStridedRef<'_, T>, out: &mut [T]) {
    let (dims, strides, data) = (raw.dims(), raw.strides(), raw.data());
    let (m, n) = (dims[0], dims[1]);
    for (item, block) in out.chunks_exact_mut(m * n).enumerate() {
        let mut base = raw.offset();
        let mut rest = item;
        for (&extent, &stride) in dims[2..].iter().zip(&strides[2..]) {
            base += (rest % extent) as isize * stride;
            rest /= extent;
        }
        for col in 0..n {
            for row in 0..m {
                let at = base + row as isize * strides[0] + col as isize * strides[1];
                // `RawStridedRef::new` proved every reachable offset in range.
                block[row + m * col] = data[at as usize];
            }
        }
    }
}

/// Writes `[0; I_cols; 0]` into each column-major `m x cols` item of `c`,
/// the identity block starting at row `first`.
pub(super) fn identity_columns<T: Scalar>(c: &mut [T], m: usize, cols: usize, first: usize) {
    c.fill(T::ZERO);
    if m * cols == 0 {
        return;
    }
    for item in c.chunks_exact_mut(m * cols) {
        for col in 0..cols {
            item[first + col + m * col] = T::ONE;
        }
    }
}

/// Zeroes the strictly lower triangle of each column-major `m x n` item,
/// leaving the upper trapezoid `R` of a compact Householder factor.
pub(super) fn zero_below_diagonal<T: Scalar>(r: &mut [T], m: usize, n: usize) {
    if m * n == 0 {
        return;
    }
    for item in r.chunks_exact_mut(m * n) {
        for col in 0..n.min(m) {
            item[col + 1 + m * col..m * (col + 1)].fill(T::ZERO);
        }
    }
}

/// Factors each compact `m x n` item of `state` in place (`R` above the
/// diagonal, reflectors below, coefficients into `coeff`), then sets each
/// `m x cols` item of `target` to `[0; I_cols]` with the identity from row
/// `first` and applies `Q` to it: `Q`'s columns `first..first + cols`.
///
/// Why the `Vec` coefficient wrapper: tlinalg's `compact_factor_into` writes them as
/// `MaybeUninit` while `apply_reflectors_into` reads `&[T]`; joining the two
/// would need `unsafe`, so the lane lends a reused `Vec` instead and only the
/// factor's own workspace is allocated per call.
#[allow(clippy::too_many_arguments)]
pub(super) fn householder_into<T: Scalar>(
    state: &mut [T],
    [m, n]: [usize; 2],
    batch: usize,
    coeff: &mut Vec<T>,
    target: &mut [T],
    first: usize,
    workspace: &mut [MaybeUninit<u8>],
    exec: &mut Exec<'_>,
) -> tlinalg::Result<()> {
    let cols = target.len().checked_div(m * batch).unwrap_or(0);
    householder::compact_factor(tlinalg::Op::HouseholderQr, m, n, batch, state, coeff, exec)?;
    identity_columns(target, m, cols, first);
    householder::apply_reflectors_into(
        tlinalg::Op::HouseholderQrQColumns,
        reflector_shape(m, n, cols),
        batch,
        state,
        coeff,
        target,
        false,
        workspace,
        exec,
    )
}

/// [`householder_into`] with a fresh coefficient `Vec` and reflector
/// workspace: the owned batch's per-block storage.
fn owned_householder<T: Scalar>(
    state: &mut [T],
    dims @ [m, n]: [usize; 2],
    batch: usize,
    target: &mut [T],
    first: usize,
    exec: &mut Exec<'_>,
) -> tlinalg::Result<()> {
    let cols = target.len().checked_div(m * batch).unwrap_or(0);
    let bytes = householder::apply_reflectors_workspace::<T>(
        reflector_shape(m, n, cols),
        batch,
        false,
        exec,
    )?;
    let mut workspace = vec![MaybeUninit::uninit(); bytes];
    householder_into(
        state,
        dims,
        batch,
        &mut Vec::new(),
        target,
        first,
        &mut workspace,
        exec,
    )
}

/// Polar decomposition (MatrixAlgebraKit `left_polar!` / `right_polar!` via
/// `PolarViaSVD`): left (`LEFT`) `[W, P]` of shapes `[m, n, b..]` and
/// `[n, n, b..]` for `m >= n`, right `[P, Wh]` of shapes `[m, m, b..]` and
/// `[m, n, b..]` for `n >= m`. Destination form only: one job runs the
/// compact SVD into lane scratch, `W = U Vh`, the `sqrt(S)` scaling of `Vh`
/// (left) or `U` (right), `P = X^H X` (or `X X^H`) and the Hermitian
/// projection, both products writing the destinations.
pub(crate) struct Polar<const LEFT: bool>;

impl<const LEFT: bool> Factor for Polar<LEFT> {
    const ENTRY: &'static str = Svd::ENTRY;
    const OP: tlinalg::Op = Svd::OP;

    // The SVD's estimates plus the two products' weighted work: the item's
    // whole weighted work, which the batch decision's query reads. The lane
    // model prices the SVD and each product as its own stage
    // (`FactorInto::stage_works`).
    fn estimates<T: tlinalg::FaerScalar>(m: usize, n: usize) -> [f64; 2] {
        composite_estimates(<Self as FactorInto>::stage_works::<T>(m, n))
    }

    fn factor<T: Scalar>(
        _: Option<RawStridedRef<'_, T>>,
        _: [usize; 2],
        _: &[usize],
        _: &mut Exec<'_>,
    ) -> Result<Vec<DenseTensor>, DenseError> {
        Err(crate::executor::destination_only_error(if LEFT {
            crate::DenseFactorization::LeftPolar
        } else {
            crate::DenseFactorization::RightPolar
        }))
    }
}

/// Hermitian exponential (MatrixAlgebraKit `exponential!` via
/// `MatrixFunctionViaEigh`): `[exp]` of shape `[n, n, b..]`. Destination
/// form only: one job runs the Hermitian eigendecomposition into lane
/// scratch, checks its eigenvalues are finite, scales `V`'s columns by
/// `exp(lambda / 2)`, writes `exp = Y Y^H` of that scaled `Y` and makes it
/// exactly Hermitian (`copytri`).
pub(crate) struct ExpViaEigh;

impl Factor for ExpViaEigh {
    const ENTRY: &'static str = Eigh::ENTRY;
    const OP: tlinalg::Op = Eigh::OP;
    const SQUARE: bool = true;

    // The eigendecomposition's estimates plus the product's weighted work
    // (see `Polar::estimates`).
    fn estimates<T: tlinalg::FaerScalar>(n: usize, m: usize) -> [f64; 2] {
        composite_estimates(<Self as FactorInto>::stage_works::<T>(n, m))
    }

    fn factor<T: Scalar>(
        _: Option<RawStridedRef<'_, T>>,
        _: [usize; 2],
        _: &[usize],
        _: &mut Exec<'_>,
    ) -> Result<Vec<DenseTensor>, DenseError> {
        Err(crate::executor::destination_only_error(
            crate::DenseFactorization::ExpViaEigh,
        ))
    }
}

/// A failed LU solve as tenferro's `solve_into` entry reports it: its
/// `solve_in_place_view` names a singular pivot after `route`, the route the
/// caller used, and maps every other failure as the provider op; the entry
/// then types a numerical failure.
fn solve_failure(error: tlinalg::Error, route: &'static str) -> DenseError {
    let error = match error {
        tlinalg::Error::Singular { .. } => {
            linalg_error(route, tenferro_linalg::Error::Singular { op: route })
        }
        other => provider_error(Inv::OP, other),
    };
    tenferro_solve_error(error)
}

/// Inverse (TensorKit `inv` per block): `[inv]` of shape `[n, n, b..]`.
/// Destination form only: one job writes `I_n` into each destination item
/// and solves `X Y = I` there in place, tlinalg's partial-pivot LU
/// `solve_into` with no separate right-hand side. tenferro's
/// `solve_read_into` (the per-matrix `solve_into` entry) is the same call on
/// a copied right-hand side, with the same validation, singularity check and
/// errors: those of its direct route for a nonempty rank-two input
/// (`solve_read_into`), and for any other rank or a zero extent those of the
/// `solve_read` it falls back to (`solve`).
pub(crate) struct Inv;

impl Factor for Inv {
    const ENTRY: &'static str = "solve_into";
    const OP: tlinalg::Op = tlinalg::Op::Solve;
    const VALIDATION: &'static str = "solve_read_into";
    const SQUARE: bool = true;

    fn estimates<T: tlinalg::FaerScalar>(n: usize, _: usize) -> [f64; 2] {
        use tlinalg::lu::{estimate_solve_payback_work, estimate_solve_work};
        [
            estimate_solve_work::<T>(n, n),
            estimate_solve_payback_work::<T>(n, n),
        ]
    }

    // tenferro's `solve_read_into` solves a nonempty rank-two input directly
    // and hands any other rank or a zero extent to `solve_read`, whose errors
    // name `solve`.
    fn validation(shape: &[usize]) -> &'static str {
        if shape.len() == 2 && !shape.contains(&0) {
            Self::VALIDATION
        } else {
            Self::OP.as_str()
        }
    }

    fn provider_failure(error: tlinalg::Error, shape: &[usize]) -> DenseError {
        solve_failure(error, Self::validation(shape))
    }

    fn factor<T: Scalar>(
        _: Option<RawStridedRef<'_, T>>,
        _: [usize; 2],
        _: &[usize],
        _: &mut Exec<'_>,
    ) -> Result<Vec<DenseTensor>, DenseError> {
        Err(crate::executor::destination_only_error(
            crate::DenseFactorization::Inv,
        ))
    }
}

/// Left solve `A X = B` (TensorKit `\` per block): `[X]` of shape
/// `[n, k, b..]`, for the input `B` of that shape and the divisor `A` of
/// [`FactorDest::with_divisor`]. Destination form only, with the provider
/// call, checks and errors of [`Inv`].
///
/// Why `B` is the input: it alone fixes every extent of the job.
pub(crate) struct Solve;

impl Factor for Solve {
    const ENTRY: &'static str = Inv::ENTRY;
    const OP: tlinalg::Op = Inv::OP;
    const VALIDATION: &'static str = Inv::VALIDATION;

    fn estimates<T: tlinalg::FaerScalar>(n: usize, k: usize) -> [f64; 2] {
        use tlinalg::lu::{estimate_solve_payback_work, estimate_solve_work};
        [
            estimate_solve_work::<T>(n, k),
            estimate_solve_payback_work::<T>(n, k),
        ]
    }

    fn validation(shape: &[usize]) -> &'static str {
        Inv::validation(shape)
    }

    fn provider_failure(error: tlinalg::Error, shape: &[usize]) -> DenseError {
        solve_failure(error, Self::validation(shape))
    }

    fn factor<T: Scalar>(
        _: Option<RawStridedRef<'_, T>>,
        _: [usize; 2],
        _: &[usize],
        _: &mut Exec<'_>,
    ) -> Result<Vec<DenseTensor>, DenseError> {
        Err(crate::executor::destination_only_error(
            crate::DenseFactorization::Solve,
        ))
    }
}

/// Exponential of any square matrix by scaling and squaring ([`pade`]):
/// `[exp]` of shape `[n, n, b..]`. Destination form only.
pub(crate) struct ExpViaPade;

impl Factor for ExpViaPade {
    const ENTRY: &'static str = Inv::ENTRY;
    const OP: tlinalg::Op = Inv::OP;
    const VALIDATION: &'static str = Inv::VALIDATION;
    const SQUARE: bool = true;

    // The solve's estimates plus the products' weighted work (see
    // `Polar::estimates`).
    fn estimates<T: tlinalg::FaerScalar>(n: usize, m: usize) -> [f64; 2] {
        composite_estimates(<Self as FactorInto>::stage_works::<T>(n, m))
    }

    // The one provider call is the solve of a rank-two system.
    fn provider_failure(error: tlinalg::Error, _: &[usize]) -> DenseError {
        solve_failure(error, Self::VALIDATION)
    }

    fn factor<T: Scalar>(
        _: Option<RawStridedRef<'_, T>>,
        _: [usize; 2],
        _: &[usize],
        _: &mut Exec<'_>,
    ) -> Result<Vec<DenseTensor>, DenseError> {
        Err(crate::executor::destination_only_error(
            crate::DenseFactorization::ExpViaPade,
        ))
    }
}

/// Hermitian eigendecomposition: `[values, vectors]` of shapes `[n, b..]`
/// (real) and `[n, n, b..]`.
pub(crate) struct Eigh;

impl Factor for Eigh {
    const ENTRY: &'static str = "eigh_read";
    const OP: tlinalg::Op = tlinalg::Op::Eigh;
    const SQUARE: bool = true;

    fn estimates<T: tlinalg::FaerScalar>(n: usize, _: usize) -> [f64; 2] {
        use tlinalg::eigh::{estimate_payback_work, estimate_work};
        [estimate_work::<T>(n), estimate_payback_work::<T>(n)]
    }

    fn factor<T: Scalar>(
        raw: Option<RawStridedRef<'_, T>>,
        [n, _]: [usize; 2],
        batch: &[usize],
        exec: &mut Exec<'_>,
    ) -> Result<Vec<DenseTensor>, DenseError> {
        let (mut values, mut vectors) = (Vec::new(), Vec::new());
        if let Some(raw) = raw {
            tlinalg::eigh::eigh(Self::OP, raw, &mut values, &mut vectors, exec)
                .map_err(|err| tenferro_error(Self::ENTRY, provider_error(Self::OP, err)))?;
        }
        Ok(vec![
            output::<Self, <T as TensorScalar>::Real>(&[n], batch, values)?,
            output::<Self, T>(&[n, n], batch, vectors)?,
        ])
    }
}

/// Hermitian eigenvalues only: `[values]` of shape `[n, b..]`, real.
pub(crate) struct EighVals;

impl EighVals {
    /// The provider's eigenvalues of every item, for the owned and the destination
    /// form.
    pub(super) fn solve<T: Scalar>(
        raw: RawStridedRef<'_, T>,
        exec: &mut Exec<'_>,
    ) -> tlinalg::Result<Vec<<T as TensorScalar>::Real>> {
        let mut values = Vec::new();
        tlinalg::eigh::eigh_values(Self::OP, raw, &mut values, exec)?;
        Ok(values)
    }
}

impl Factor for EighVals {
    const ENTRY: &'static str = "eigh_values";
    const OP: tlinalg::Op = tlinalg::Op::EighValues;
    const SQUARE: bool = true;

    fn estimates<T: tlinalg::FaerScalar>(n: usize, _: usize) -> [f64; 2] {
        use tlinalg::eigh::{estimate_payback_work, estimate_work};
        [estimate_work::<T>(n), estimate_payback_work::<T>(n)]
    }

    fn factor<T: Scalar>(
        raw: Option<RawStridedRef<'_, T>>,
        [n, _]: [usize; 2],
        batch: &[usize],
        exec: &mut Exec<'_>,
    ) -> Result<Vec<DenseTensor>, DenseError> {
        let values = match raw {
            Some(raw) => Self::solve::<T>(raw, exec)
                .map_err(|err| tenferro_error(Self::ENTRY, provider_error(Self::OP, err)))?,
            None => Vec::new(),
        };
        Ok(vec![output::<Self, <T as TensorScalar>::Real>(
            &[n],
            batch,
            values,
        )?])
    }
}

/// Singular values only: `[S]` of shape `[k, b..]` with `k = min(m, n)`, real.
pub(crate) struct SvdVals;

impl SvdVals {
    /// The provider's singular values of every item, for the owned and the destination
    /// form.
    pub(super) fn solve<T: Scalar>(
        raw: RawStridedRef<'_, T>,
        exec: &mut Exec<'_>,
    ) -> tlinalg::Result<Vec<<T as TensorScalar>::Real>> {
        let mut values = Vec::new();
        tlinalg::svd::svd_values(Self::OP, raw, &mut values, exec)?;
        Ok(values)
    }
}

impl Factor for SvdVals {
    const ENTRY: &'static str = "svd_values";
    const OP: tlinalg::Op = tlinalg::Op::SvdValues;

    fn estimates<T: tlinalg::FaerScalar>(m: usize, n: usize) -> [f64; 2] {
        use tlinalg::svd::{estimate_payback_work, estimate_work};
        [estimate_work::<T>(m, n), estimate_payback_work::<T>(m, n)]
    }

    fn factor<T: Scalar>(
        raw: Option<RawStridedRef<'_, T>>,
        [m, n]: [usize; 2],
        batch: &[usize],
        exec: &mut Exec<'_>,
    ) -> Result<Vec<DenseTensor>, DenseError> {
        let values = match raw {
            Some(raw) => Self::solve::<T>(raw, exec)
                .map_err(|err| tenferro_error(Self::ENTRY, provider_error(Self::OP, err)))?,
            None => Vec::new(),
        };
        Ok(vec![output::<Self, <T as TensorScalar>::Real>(
            &[m.min(n)],
            batch,
            values,
        )?])
    }
}

/// General eigenvalues only: `[values]` of shape `[n, b..]` in the input's
/// complex counterpart.
pub(crate) struct EigVals;

impl EigVals {
    /// The provider's eigenvalues of every item, for the owned and the destination
    /// form.
    pub(super) fn solve<T: Scalar>(
        raw: RawStridedRef<'_, T>,
        exec: &mut Exec<'_>,
    ) -> tlinalg::Result<Vec<T::EigScalar>> {
        let mut values = Vec::new();
        T::eig_values(raw, &mut values, exec)?;
        Ok(values)
    }
}

impl Factor for EigVals {
    const ENTRY: &'static str = "eig_values";
    const OP: tlinalg::Op = tlinalg::Op::EigValues;
    const SQUARE: bool = true;

    fn estimates<T: tlinalg::FaerScalar>(n: usize, _: usize) -> [f64; 2] {
        use tlinalg::eig::{estimate_payback_work, estimate_work};
        [estimate_work::<T>(n), estimate_payback_work::<T>(n)]
    }

    fn factor<T: Scalar>(
        raw: Option<RawStridedRef<'_, T>>,
        [n, _]: [usize; 2],
        batch: &[usize],
        exec: &mut Exec<'_>,
    ) -> Result<Vec<DenseTensor>, DenseError> {
        let values = match raw {
            Some(raw) => Self::solve::<T>(raw, exec)
                .map_err(|err| tenferro_error(Self::ENTRY, provider_error(Self::OP, err)))?,
            None => Vec::new(),
        };
        Ok(vec![output::<Self, T::EigScalar>(&[n], batch, values)?])
    }
}

/// General eigendecomposition: `[values, vectors]` of shapes `[n, b..]` and
/// `[n, n, b..]` in the input's complex counterpart, the eigenvector columns
/// in tenferro's unit 2-norm gauge.
pub(crate) struct Eig;

impl Eig {
    /// The provider's eigenpairs of the `items` items of order `n > 0`, each
    /// vector at unit 2-norm, for the owned and the destination form.
    #[allow(clippy::type_complexity)]
    pub(super) fn solve<T: Scalar>(
        raw: RawStridedRef<'_, T>,
        n: usize,
        items: usize,
        exec: &mut Exec<'_>,
    ) -> Result<(Vec<T::EigScalar>, Vec<T::EigScalar>), JobError> {
        let (mut values, mut vectors) = (Vec::new(), Vec::new());
        T::eig(raw, &mut values, &mut vectors, exec)?;
        T::normalize_eig(&mut vectors, n, items).map_err(JobError::Output)?;
        Ok((values, vectors))
    }
}

impl Factor for Eig {
    const ENTRY: &'static str = "eig_read";
    const OP: tlinalg::Op = tlinalg::Op::Eig;
    const SQUARE: bool = true;

    fn estimates<T: tlinalg::FaerScalar>(n: usize, m: usize) -> [f64; 2] {
        EigVals::estimates::<T>(n, m)
    }

    fn factor<T: Scalar>(
        raw: Option<RawStridedRef<'_, T>>,
        [n, _]: [usize; 2],
        batch: &[usize],
        exec: &mut Exec<'_>,
    ) -> Result<Vec<DenseTensor>, DenseError> {
        let (values, vectors) = match raw {
            Some(raw) => Self::solve::<T>(raw, n, checked_len(batch)?, exec)
                .map_err(|error| error.into_failure::<Self>(&[n, n]).into_error())?,
            None => (Vec::new(), Vec::new()),
        };
        Ok(vec![
            output::<Self, T::EigScalar>(&[n], batch, values)?,
            output::<Self, T::EigScalar>(&[n, n], batch, vectors)?,
        ])
    }
}

/// A column-major factor of shape `dims` followed by `batch`.
fn output<F: Factor, T: TensorScalar>(
    dims: &[usize],
    batch: &[usize],
    data: Vec<T>,
) -> Result<DenseTensor, DenseError> {
    Tensor::from_vec_col_major([dims, batch].concat(), data)
        .map_err(|err| tenferro_error(F::ENTRY, err))
        .and_then(DenseTensor::from_tenferro)
}
