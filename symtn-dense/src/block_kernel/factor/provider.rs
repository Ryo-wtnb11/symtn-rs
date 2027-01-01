use super::*;

/// The checks the per-matrix entry makes before it enters the engine, in its
/// order: an offset and strides tenferro's view can represent, then the
/// provider's dtype set. The view itself is built only to name the dtype it
/// refuses: a `DenseView` has already been checked against its storage.
pub(super) fn preflight<F: Factor>(input: DenseRead<'_>) -> Result<StrideVec, DenseError> {
    fn signed<T>(view: DenseView<'_, T>) -> Result<StrideVec, DenseError> {
        let offset = view.offset();
        isize::try_from(offset).map_err(|_| DenseError::OffsetOverflow { value: offset })?;
        strides_to_isize(view.strides())
    }
    match input {
        DenseRead::F32(view) => signed(view),
        DenseRead::F64(view) => signed(view),
        DenseRead::C32(view) => signed(view),
        DenseRead::C64(view) => signed(view),
        _ => {
            let (op, dtype) = (F::VALIDATION, tenferro_view(input)?.dtype());
            Err(tenferro_error(
                F::ENTRY,
                linalg_error(op, tenferro_linalg::Error::UnsupportedDType { op, dtype }),
            ))
        }
    }
}

pub(super) fn factor<F: Factor>(
    input: DenseRead<'_>,
    strides: &[isize],
    exec: &mut Exec<'_>,
) -> Result<Vec<DenseTensor>, DenseError> {
    match input {
        DenseRead::F32(view) => factor_typed::<F, _>(view, strides, exec),
        DenseRead::F64(view) => factor_typed::<F, _>(view, strides, exec),
        DenseRead::C32(view) => factor_typed::<F, _>(view, strides, exec),
        DenseRead::C64(view) => factor_typed::<F, _>(view, strides, exec),
        _ => unreachable!("preflight admits the provider's dtypes only"),
    }
}

/// tenferro's `svd_impl`/`qr_impl`/`eigh_impl`/`eig_impl` (values-only forms) on
/// one input: rank check, the square check where the provider requires one,
/// the empty-extent shortcut, then the provider's batched factorization.
pub(super) fn factor_typed<F: Factor, T: Scalar>(
    view: DenseView<'_, T>,
    strides: &[isize],
    exec: &mut Exec<'_>,
) -> Result<Vec<DenseTensor>, DenseError> {
    let op = F::VALIDATION;
    let shape = view.shape();
    let [m, n, batch @ ..] = shape else {
        return Err(tenferro_error(
            F::ENTRY,
            tenferro_tensor::Error::rank_mismatch(op, 2, shape.len()),
        ));
    };
    if F::SQUARE && m != n {
        return Err(tenferro_error(
            F::ENTRY,
            tenferro_tensor::Error::shape_mismatch(op, vec![*m], vec![*n]),
        ));
    }
    let dims = [*m, *n];
    if shape.contains(&0) {
        return F::factor::<T>(None, dims, batch, exec);
    }
    // The provider's safe `Vec` entry: its workspace query and `*_into` on
    // one per-call region. The owned outcome needs fresh factor storage per
    // block anyway; the destination batch (`factor_into_typed`) is the
    // lane-reused-workspace route.
    with_provider_read::<F, T, _>(view, strides, |raw| F::factor(Some(raw), dims, batch, exec))
}

/// Runs `solve` on the provider's read of the nonempty `view`: the view
/// itself, or for a [`Factor::TRANSPOSED`] factorization its transpose (the
/// first two extents and strides swapped, no copy).
pub(super) fn with_provider_read<F: Factor, T, R>(
    view: DenseView<'_, T>,
    strides: &[isize],
    solve: impl FnOnce(RawStridedRef<'_, T>) -> Result<R, DenseError>,
) -> Result<R, DenseError> {
    // `DenseView` validated the offset against the storage, and the tenferro
    // view (preflight) proved it fits `isize`.
    let offset = isize::try_from(view.offset()).map_err(|_| DenseError::OffsetOverflow {
        value: view.offset(),
    })?;
    let (swapped_shape, swapped_strides): (ShapeVec, StrideVec);
    let (shape, strides) = if F::TRANSPOSED {
        let mut shape: ShapeVec = view.shape().iter().copied().collect();
        let mut strides: StrideVec = strides.iter().copied().collect();
        shape.swap(0, 1);
        strides.swap(0, 1);
        (swapped_shape, swapped_strides) = (shape, strides);
        (&swapped_shape[..], &swapped_strides[..])
    } else {
        (view.shape(), strides)
    };
    let raw = RawStridedRef::new(view.data(), shape, strides, offset).map_err(|err| {
        tenferro_error(
            F::ENTRY,
            tenferro_tensor::Error::invalid_argument(F::VALIDATION, "layout", err.to_string()),
        )
    })?;
    solve(raw)
}

pub(in crate::block_kernel) fn linalg_error(
    op: &'static str,
    error: tenferro_linalg::Error,
) -> tenferro_tensor::Error {
    tenferro_tensor::Error::extension(
        op,
        tenferro_linalg::LINALG_EXTENSION_FAMILY_ID,
        error.kind(),
        error,
    )
}

/// tenferro-linalg's `map_error` for the colmat provider (`cpu/tlinalg_error.rs`),
/// so a provider failure is the same `tenferro_tensor::Error` value either
/// route reports.
pub(super) fn provider_error(op: tlinalg::Op, error: tlinalg::Error) -> tenferro_tensor::Error {
    use tenferro_linalg::Error as Linalg;
    let op = op.as_str();
    match error {
        tlinalg::Error::NonConvergence { .. } => linalg_error(op, Linalg::NonConvergence { op }),
        tlinalg::Error::NonFinite { role, .. } => linalg_error(
            op,
            Linalg::NonFinite {
                op,
                role: role.as_str(),
            },
        ),
        tlinalg::Error::Singular { .. } => linalg_error(op, Linalg::Singular { op }),
        tlinalg::Error::InvalidArgument { role, detail, .. } => {
            tenferro_tensor::Error::invalid_argument(op, role, detail)
        }
        // tenferro wraps the same fields in its private `BackendError`, whose
        // message is this variant's; the colmat provider never reports it.
        error @ tlinalg::Error::InvalidWorkspace { .. } => {
            tenferro_tensor::Error::backend_source(op, error)
        }
        tlinalg::Error::Inconsistent { detail, .. } => {
            tenferro_tensor::Error::Internal(format!("{op}: {detail}"))
        }
        error @ tlinalg::Error::InsufficientWorkspace { .. } => {
            tenferro_tensor::Error::runtime_state_source(op, error)
        }
        other => tenferro_tensor::Error::Internal(format!(
            "{op}: unmapped linalg provider error {other:?}"
        )),
    }
}
