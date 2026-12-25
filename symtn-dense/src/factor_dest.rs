//! Caller-owned destinations of one batched factorization
//! ([`crate::DenseExecutor::factorize_batch_into`]): their validation and
//! the element arithmetic of the native placement and post-processing.

use num_complex::{Complex32, Complex64};
use tenferro_tensor::ShapeVec;

use crate::executor::arity_mismatch;
use crate::{DenseDType, DenseError, DenseFactorization, DenseRead, DenseViewMut, DenseWrite};

/// How a [`FactorDest`] receives one input's factors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FactorPlacement {
    /// The factors of the input exactly as the owned batch returns
    /// them.
    #[default]
    AsComputed,
    /// The factors of the input's adjoint problem: the outputs in reversed
    /// factor order, each conjugate-transposed (per batch item), the
    /// spectrum unchanged. QR of `A` is placed as the LQ of `A^H`
    /// (`l = R^H`, `q = Q^H`); the compact SVD of `A` as the compact SVD of
    /// `A^H` (`u = Vh^H`, `s`, `vt = U^H`), and the full SVD likewise.
    /// Every other op refuses it.
    Adjoint,
}

/// The gauge a [`FactorDest`]'s factors are brought to after its input is
/// solved, applied to the placed outputs by the executor before the
/// destination is delivered (MatrixAlgebraKit's `gaugefix!` conventions).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FactorGauge {
    /// The factors as the solver returns them.
    #[default]
    AsSolved,
    /// QR, full QR and LQ (a QR placed `Adjoint` is an LQ): with
    /// `D = diag(phase(T_jj))` of the triangular factor `T`, `Q -> Q D`,
    /// `R -> D^H R` (LQ: `L -> L D^H`, `Q -> D Q`), so `T`'s diagonal is
    /// real non-negative; a zero diagonal entry keeps phase one
    /// (MatrixAlgebraKit's `positive = true` and `sign_safe`).
    PositiveDiagonal,
    /// Compact and full SVD: the first largest-magnitude entry of each `U`
    /// column made real non-negative, `U_j -> U_j conj(s)`,
    /// `Vh_j -> s Vh_j`; full SVD's `Vh` rows past `U`'s columns use their
    /// own first largest entry (`Vh_j -> conj(s) Vh_j`). Eigh: the same
    /// rule on each eigenvector column, `V_j -> V_j conj(s)`; a zero column
    /// is kept.
    LargestInLeft,
    /// Compact SVD: the first largest-magnitude entry of each `Vh` row made
    /// real non-negative, `Vh_j -> conj(s) Vh_j`, `U_j -> U_j s`.
    LargestInRight,
}

/// Why one input's factorization failed, kept apart so a caller applies its
/// own precedence between solver failures and malformed outputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FactorFailure {
    /// The solver failed: the provider reported this error for the input.
    Solver(DenseError),
    /// The solver returned, but its outputs fail the op's own output check
    /// (the Hermitian exponential's finite-eigenvalue check,
    /// [`EIGH_EIGENVALUE_CHECK`]), or its input fails a check only the solve
    /// can make ([`EXP_ENTRY_CHECK`], [`EXP_NORM_CHECK`]), or, for a custom executor, do not fit the
    /// destination.
    Output(DenseError),
}

/// The `op` of symtn's own Hermitian eigenvalue check, so a caller can tell
/// it from an executor's `NumericalFailure` by matching it exactly.
#[doc(hidden)]
pub const EIGH_EIGENVALUE_CHECK: &str = "eigh eigenvalue check";

/// The `op`s of the refusals of a scaling-and-squaring exponential
/// ([`DenseFactorization::ExpViaPade`]): a nonfinite entry, and finite entries
/// whose balanced 1-norm overflows.
#[doc(hidden)]
pub const EXP_ENTRY_CHECK: &str = "exp entry check";
#[doc(hidden)]
pub const EXP_NORM_CHECK: &str = "exp 1-norm check";

/// The finite-eigenvalue check of an admitted finite input's Hermitian
/// eigendecomposition: a nonfinite eigenvalue is the eigensolver's numerical
/// failure, not a misuse ([`EIGH_EIGENVALUE_CHECK`]).
#[doc(hidden)]
pub fn finite_eigenvalues<R: Into<f64>>(
    values: impl IntoIterator<Item = R>,
) -> Result<(), DenseError> {
    if values.into_iter().all(|value| value.into().is_finite()) {
        return Ok(());
    }
    Err(DenseError::NumericalFailure {
        backend: crate::DenseBackend::Tenferro,
        op: EIGH_EIGENVALUE_CHECK,
        message: "eigenvalues must be finite".to_string(),
    })
}

impl FactorFailure {
    /// The error, whatever its origin.
    pub fn into_error(self) -> DenseError {
        match self {
            Self::Solver(error) | Self::Output(error) => error,
        }
    }
}

/// The destinations of one input of a batched factorization, in the op's
/// owned output order: `Qr` and `QrFull` `[q, r, -]`, `QrNull` `[n, -, -]`,
/// `Lq` `[l, q, -]`, `Svd` and `SvdFull` `[u, s, vt]`, `Eigh` `[values, vectors, -]`,
/// `LeftPolar` `[w, p, -]`, `RightPolar` `[p, wh, -]`, `ExpViaEigh`
/// and `ExpViaPade` `[exp, -, -]`, `Inv` `[inv, -, -]`, `Solve` `[x, -, -]`, `Eig` `[values, vectors, -]`,
/// `SvdVals`, `EighVals` and `EigVals` `[values, -, -]` (`-` is `None`).
///
/// Each factor view has the input's dtype and each spectrum (`s`, eigh
/// `values`) the input's real counterpart (`f32` for `f32`/`c32`, `f64` for
/// `f64`/`c64`), exactly what the owned batch returns; every output of `Eig`
/// and `EigVals` has the input's complex counterpart. Every view is
/// compact column-major with the output's shape, which [`FactorPlacement`]
/// sets: for an `m x n` input with trailing batch dimensions `b..` and
/// `k = min(m, n)`, `AsComputed` QR is `[m, k, b..]`, `[k, n, b..]` and
/// `Adjoint` QR `[n, k, b..]`, `[k, m, b..]`; LQ is `[m, k, b..]`,
/// `[k, n, b..]`; full QR is `[m, m, b..]`, `[m, n, b..]` and the QR null
/// basis `[m, m - k, b..]`; SVD adds `s` of shape
/// `[k, b..]` between them, and full SVD is `[m, m, b..]`, `[k, b..]`,
/// `[n, n, b..]` (`Adjoint`: `[n, n, b..]`, `[k, b..]`, `[m, m, b..]`); eigh and eig of `n x n` are `[n, b..]`, `[n, n, b..]`; a
/// values-only op has its full form's spectrum alone;
/// left polar is `[m, n, b..]`, `[n, n, b..]`, right polar
/// `[m, m, b..]`, `[m, n, b..]` and the exponentials and the
/// inverse of `n x n` `[n, n, b..]`; the solution of a solve has its
/// right-hand side's `[n, k, b..]`.
///
/// A polar destination may also receive the eigendecomposition of its `P`
/// from the same SVD ([`Self::with_eigenbasis`]).
#[derive(Debug)]
pub struct FactorDest<'a> {
    pub(crate) outputs: [Option<DenseWrite<'a>>; 3],
    pub(crate) extra: Extra<'a>,
    placement: FactorPlacement,
    gauge: FactorGauge,
}

/// What an op has besides its outputs. No op has both.
#[derive(Debug)]
pub(crate) enum Extra<'a> {
    None,
    /// The `[vh, s]` of [`FactorDest::with_eigenbasis`].
    Eigenbasis([DenseWrite<'a>; 2]),
    /// The `a` of [`FactorDest::with_divisor`].
    Divisor(DenseRead<'a>),
}

impl<'a> FactorDest<'a> {
    pub fn new(outputs: [Option<DenseWrite<'a>>; 3], placement: FactorPlacement) -> Self {
        Self {
            outputs,
            extra: Extra::None,
            placement,
            gauge: FactorGauge::AsSolved,
        }
    }

    /// This polar destination also receiving the eigendecomposition
    /// `P = vh^H diag(s) vh` of its positive factor, taken from the SVD the
    /// polar decomposition already computes: left polar of `m x n` writes
    /// `vh = Vh` (`[n, n, b..]`) and the singular values `s` (`[n, b..]`),
    /// right polar `vh = U^H` (`[m, m, b..]`) and `s` (`[m, b..]`), `s` in
    /// the input's real counterpart dtype. `W` and `P` are unchanged. Any
    /// other op refuses it in validation ([`DenseError::Unsupported`]); an
    /// executor that cannot write it must refuse it likewise.
    pub fn with_eigenbasis(self, vh: DenseWrite<'a>, s: DenseWrite<'a>) -> Self {
        Self {
            extra: Extra::Eigenbasis([vh, s]),
            ..self
        }
    }

    /// This `Solve` destination with the divisor `a` of its system `a x = b`,
    /// whose right-hand side `b` is the input: `[n, n, b..]` for an input
    /// `[n, k, b..]`, of the input's dtype and read through its own strides.
    /// Validation refuses a `Solve` without it and any other op with it.
    pub fn with_divisor(self, a: DenseRead<'a>) -> Self {
        Self {
            extra: Extra::Divisor(a),
            ..self
        }
    }

    /// The divisor of [`Self::with_divisor`].
    pub fn divisor(&self) -> Option<DenseRead<'a>> {
        match self.extra {
            Extra::Divisor(a) => Some(a),
            _ => None,
        }
    }

    /// This destination brought to `gauge` before delivery; an op the gauge
    /// does not apply to is refused by the batch's validation.
    pub fn with_gauge(self, gauge: FactorGauge) -> Self {
        Self { gauge, ..self }
    }

    pub fn placement(&self) -> FactorPlacement {
        self.placement
    }

    pub fn gauge(&self) -> FactorGauge {
        self.gauge
    }

    /// The outputs in the op's owned order, `None` past the op's arity.
    pub fn outputs_mut(&mut self) -> &mut [Option<DenseWrite<'a>>; 3] {
        &mut self.outputs
    }

    /// This destination for a shorter borrow.
    pub(crate) fn reborrow(&mut self) -> FactorDest<'_> {
        FactorDest {
            outputs: self
                .outputs
                .each_mut()
                .map(|output| output.as_mut().map(DenseWrite::reborrow)),
            extra: match &mut self.extra {
                Extra::None => Extra::None,
                Extra::Eigenbasis(basis) => {
                    Extra::Eigenbasis(basis.each_mut().map(DenseWrite::reborrow))
                }
                Extra::Divisor(a) => Extra::Divisor(*a),
            },
            placement: self.placement,
            gauge: self.gauge,
        }
    }

    /// The views present, in output order, then the eigenbasis.
    pub(crate) fn views(&self) -> impl Iterator<Item = &DenseWrite<'a>> {
        self.outputs
            .iter()
            .flatten()
            .chain(self.eigenbasis().into_iter().flatten())
    }

    /// Splits the leading `shapes` entries (one shape per [`Self::views`]) off
    /// every compact view of this destination (see [`DenseWrite::split_front`]).
    pub(crate) fn split_front(&mut self, shapes: &'a [ShapeVec]) -> Self {
        let mut shapes = shapes.iter();
        let mut split = |view: &mut DenseWrite<'a>| {
            view.split_front(shapes.next().expect("one shape per view"))
        };
        Self {
            outputs: self
                .outputs
                .each_mut()
                .map(|output| output.as_mut().map(&mut split)),
            extra: match &mut self.extra {
                Extra::None => Extra::None,
                Extra::Eigenbasis(basis) => Extra::Eigenbasis(basis.each_mut().map(split)),
                Extra::Divisor(a) => Extra::Divisor(*a),
            },
            placement: self.placement,
            gauge: self.gauge,
        }
    }

    /// The `[vh, s]` of [`Self::with_eigenbasis`], if requested.
    pub fn eigenbasis_mut(&mut self) -> Option<&mut [DenseWrite<'a>; 2]> {
        match &mut self.extra {
            Extra::Eigenbasis(basis) => Some(basis),
            _ => None,
        }
    }

    /// [`Self::eigenbasis_mut`], shared.
    fn eigenbasis(&self) -> Option<&[DenseWrite<'a>; 2]> {
        match &self.extra {
            Extra::Eigenbasis(basis) => Some(basis),
            _ => None,
        }
    }
}

const ENTRY: &str = "factorize_batch_into";

/// The number of outputs `op` delivers into a destination.
#[inline]
fn arity(op: DenseFactorization) -> usize {
    match op {
        DenseFactorization::QrNull
        | DenseFactorization::ExpViaEigh
        | DenseFactorization::ExpViaPade
        | DenseFactorization::Inv
        | DenseFactorization::Solve
        | DenseFactorization::SvdVals
        | DenseFactorization::EighVals
        | DenseFactorization::EigVals => 1,
        DenseFactorization::Qr
        | DenseFactorization::Lq
        | DenseFactorization::QrFull
        | DenseFactorization::Eigh
        | DenseFactorization::Eig
        | DenseFactorization::LeftPolar
        | DenseFactorization::RightPolar => 2,
        DenseFactorization::Svd | DenseFactorization::SvdFull => 3,
    }
}

/// The real counterpart of a floating dtype.
fn real_of(dtype: DenseDType) -> Option<DenseDType> {
    match dtype {
        DenseDType::F32 | DenseDType::C32 => Some(DenseDType::F32),
        DenseDType::F64 | DenseDType::C64 => Some(DenseDType::F64),
        _ => None,
    }
}

/// The complex counterpart of a real floating dtype.
fn complex_of(real: DenseDType) -> DenseDType {
    match real {
        DenseDType::F32 => DenseDType::C32,
        _ => DenseDType::C64,
    }
}

/// Output `index`'s leading extents (before the batch dimensions) of `op`
/// on an `m x n` input, as the destination stores it, and how many of the
/// two are used (one for a spectrum).
#[inline]
fn head(
    op: DenseFactorization,
    placement: FactorPlacement,
    [m, n]: [usize; 2],
    index: usize,
) -> ([usize; 2], usize) {
    let k = m.min(n);
    let adjoint = placement == FactorPlacement::Adjoint;
    match (op, index, adjoint) {
        (DenseFactorization::EighVals | DenseFactorization::EigVals, _, _)
        | (DenseFactorization::Eigh | DenseFactorization::Eig, 0, _) => ([m, 0], 1),
        (DenseFactorization::Eigh | DenseFactorization::Eig, _, _) => ([m, m], 2),
        (DenseFactorization::SvdVals, _, _)
        | (DenseFactorization::Svd | DenseFactorization::SvdFull, 1, _) => ([k, 0], 1),
        // `Adjoint` places `U^H` last.
        (DenseFactorization::SvdFull, 0, false) | (DenseFactorization::SvdFull, 2, true) => {
            ([m, m], 2)
        }
        (DenseFactorization::SvdFull, _, _) => ([n, n], 2),
        (DenseFactorization::QrFull, 0, _) => ([m, m], 2),
        (DenseFactorization::QrFull, _, _) => ([m, n], 2),
        (DenseFactorization::QrNull, _, _) => ([m, m - k], 2),
        (DenseFactorization::LeftPolar, 0, _) => ([m, n], 2),
        (DenseFactorization::LeftPolar, _, _) => ([n, n], 2),
        (DenseFactorization::RightPolar, 0, _) => ([m, m], 2),
        (DenseFactorization::RightPolar, _, _) => ([m, n], 2),
        (
            DenseFactorization::ExpViaEigh
            | DenseFactorization::ExpViaPade
            | DenseFactorization::Inv,
            _,
            _,
        ) => ([m, m], 2),
        (DenseFactorization::Solve, _, _) => ([m, n], 2),
        (_, 0, false) => ([m, k], 2),
        (_, 0, true) => ([n, k], 2),
        (_, _, false) => ([k, n], 2),
        (_, _, true) => ([k, m], 2),
    }
}

/// One output of a [`FactorDest`], per batch item, in the dtype
/// [`FactorDest`] gives it.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DestinationOutput {
    /// A spectrum of this length.
    Spectrum(usize),
    /// A `[rows, cols]` factor.
    Factor([usize; 2]),
}

/// The outputs `op` writes into an `AsComputed` [`FactorDest`] for an input
/// of extents `shape`, in the destination's order.
#[doc(hidden)]
#[inline]
pub fn destination_outputs(
    op: DenseFactorization,
    shape: [usize; 2],
) -> [Option<DestinationOutput>; 3] {
    let arity = arity(op);
    std::array::from_fn(|index| {
        (index < arity).then(
            || match head(op, FactorPlacement::AsComputed, shape, index) {
                ([len, _], 1) => DestinationOutput::Spectrum(len),
                (extents, _) => DestinationOutput::Factor(extents),
            },
        )
    })
}

fn write_strides<'b>(write: &'b DenseWrite<'_>) -> (&'b [usize], usize) {
    match write {
        DenseWrite::F32(view) => (view.strides(), view.offset()),
        DenseWrite::F64(view) => (view.strides(), view.offset()),
        DenseWrite::I32(view) => (view.strides(), view.offset()),
        DenseWrite::I64(view) => (view.strides(), view.offset()),
        DenseWrite::Bool(view) => (view.strides(), view.offset()),
        DenseWrite::C32(view) => (view.strides(), view.offset()),
        DenseWrite::C64(view) => (view.strides(), view.offset()),
    }
}

/// Checks `actual == head ++ batch` without allocating unless it fails.
fn check_shape(actual: &[usize], head: &[usize], batch: &[usize]) -> Result<(), DenseError> {
    if actual.len() == head.len() + batch.len()
        && actual[..head.len()] == *head
        && actual[head.len()..] == *batch
    {
        return Ok(());
    }
    Err(DenseError::ShapeMismatch {
        op: ENTRY,
        expected: [head, batch].concat(),
        actual: actual.to_vec(),
    })
}

/// Checks that a view of `shape` is compact column-major, returning its
/// element count.
pub(crate) fn check_compact(shape: &[usize], strides: &[usize]) -> Result<usize, DenseError> {
    let len = shape
        .iter()
        .try_fold(1usize, |acc, &dim| acc.checked_mul(dim))
        .ok_or(DenseError::ElementCountOverflow)?;
    if len == 0 {
        return Ok(0);
    }
    let mut expected = 1usize;
    for (&dim, &stride) in shape.iter().zip(strides) {
        if stride != expected {
            let mut compact = Vec::with_capacity(shape.len());
            let mut step = 1usize;
            for &dim in shape {
                compact.push(step);
                step = step.saturating_mul(dim);
            }
            return Err(DenseError::ShapeMismatch {
                op: ENTRY,
                expected: compact,
                actual: strides.to_vec(),
            });
        }
        expected *= dim;
    }
    Ok(len)
}

/// Validates every destination of the batch before any solve or write:
/// the destination count, each destination's output pattern and placement,
/// then for each input the provider can factor (a floating rank-2-or-more
/// input, square for eigh) each output's dtype, shape and compact layout.
/// An input the solver refuses keeps that refusal as its delivered outcome.
pub(crate) fn validate(
    op: DenseFactorization,
    inputs: &[DenseRead<'_>],
    dests: &[FactorDest<'_>],
) -> Result<(), DenseError> {
    let arity = arity(op);
    if dests.len() != inputs.len() {
        return Err(arity_mismatch(ENTRY, inputs.len(), dests.len()));
    }
    for (input, dest) in inputs.iter().zip(dests) {
        let present = dest
            .outputs
            .iter()
            .filter(|output| output.is_some())
            .count();
        if present != arity || dest.outputs[..arity].iter().any(Option::is_none) {
            return Err(arity_mismatch(ENTRY, arity, present));
        }
        if dest.placement == FactorPlacement::Adjoint
            && !matches!(
                op,
                DenseFactorization::Qr | DenseFactorization::Svd | DenseFactorization::SvdFull
            )
        {
            return Err(DenseError::Unsupported {
                op: ENTRY,
                message: format!("{op:?} has no adjoint placement"),
            });
        }
        if dest.gauge != FactorGauge::AsSolved
            && crate::factor_gauge::kind(op, dest.placement, dest.gauge).is_none()
        {
            return Err(DenseError::Unsupported {
                op: ENTRY,
                message: format!("{op:?} has no {:?} gauge", dest.gauge),
            });
        }
        let polar = matches!(
            op,
            DenseFactorization::LeftPolar | DenseFactorization::RightPolar
        );
        if dest.eigenbasis().is_some() && !polar {
            return Err(DenseError::Unsupported {
                op: ENTRY,
                message: format!("{op:?} has no eigenbasis output"),
            });
        }
        if dest.divisor().is_some() != (op == DenseFactorization::Solve) {
            return Err(DenseError::Unsupported {
                op: ENTRY,
                message: match dest.divisor() {
                    Some(_) => format!("{op:?} takes no divisor"),
                    None => format!("{op:?} needs a divisor"),
                },
            });
        }
        let dtype = input.dtype();
        let Some(real) = real_of(dtype) else {
            continue;
        };
        let [m, n, batch @ ..] = input.shape() else {
            continue;
        };
        if matches!(
            op,
            DenseFactorization::Eigh
                | DenseFactorization::EighVals
                | DenseFactorization::Eig
                | DenseFactorization::EigVals
                | DenseFactorization::ExpViaEigh
                | DenseFactorization::ExpViaPade
                | DenseFactorization::Inv
        ) && m != n
        {
            continue;
        }
        if let Some(divisor) = dest.divisor() {
            if divisor.dtype() != dtype {
                return Err(DenseError::DTypeMismatch {
                    op: ENTRY,
                    expected: dtype,
                    actual: divisor.dtype(),
                });
            }
            check_shape(divisor.shape(), &[*m, *m], batch)?;
        }
        for (index, output) in dest.outputs[..arity].iter().enumerate() {
            let output = output.as_ref().expect("the pattern was checked");
            let (dims, rank) = head(op, dest.placement, [*m, *n], index);
            let expected = match op {
                DenseFactorization::Eig | DenseFactorization::EigVals => complex_of(real),
                _ if rank == 1 => real,
                _ => dtype,
            };
            if output.dtype() != expected {
                return Err(DenseError::DTypeMismatch {
                    op: ENTRY,
                    expected,
                    actual: output.dtype(),
                });
            }
            check_shape(output.shape(), &dims[..rank], batch)?;
            check_compact(output.shape(), write_strides(output).0)?;
        }
        if let Some([vh, s]) = dest.eigenbasis() {
            // The order of `P`: `n` for the left polar, `m` for the right.
            let order = if op == DenseFactorization::LeftPolar {
                *n
            } else {
                *m
            };
            for (output, expected, head) in [(vh, dtype, &[order, order][..]), (s, real, &[order])]
            {
                if output.dtype() != expected {
                    return Err(DenseError::DTypeMismatch {
                        op: ENTRY,
                        expected,
                        actual: output.dtype(),
                    });
                }
                check_shape(output.shape(), head, batch)?;
                check_compact(output.shape(), write_strides(output).0)?;
            }
        }
    }
    Ok(())
}

/// A scalar a destination holds: its conjugate, the arithmetic of the polar
/// and exponential post-processing, and its compact destination payload.
pub(crate) trait Element: Copy {
    /// The real counterpart, in which a spectrum is published.
    type Spectrum: tenferro_tensor::TensorScalar + Default + Into<f64>;
    fn conj(self) -> Self;
    /// `self * sqrt(sigma)`.
    fn scale_by_sqrt(self, sigma: Self::Spectrum) -> Self;
    /// `self * exp(lambda / 2)`.
    fn scale_by_half_exp(self, lambda: Self::Spectrum) -> Self;
    /// The real part, as this scalar.
    fn real_part(self) -> Self;
    /// `(self + other^H) / 2`.
    fn hermitian_mean(self, other: Self) -> Self;
    #[cfg(test)]
    fn read(view: crate::DenseView<'_, Self>) -> DenseRead<'_>;
    #[cfg(test)]
    fn write(view: DenseViewMut<'_, Self>) -> DenseWrite<'_>;
    /// The compact payload of a validated destination of this scalar,
    /// `None` for another dtype.
    fn compact<'b>(write: &'b mut DenseWrite<'_>) -> Option<&'b mut [Self]>;
}

macro_rules! element {
    ($ty:ty, $real:ty, $variant:ident,
     |$c:ident| $conj:expr, |$p:ident| $part:expr,
     |$x:ident, $s:ident| $scale:expr) => {
        impl Element for $ty {
            type Spectrum = $real;
            fn conj(self) -> Self {
                let $c = self;
                $conj
            }
            fn scale_by_sqrt(self, sigma: $real) -> Self {
                let ($x, $s) = (self, sigma.sqrt());
                $scale
            }
            fn scale_by_half_exp(self, lambda: $real) -> Self {
                let ($x, $s) = (self, (lambda / 2.0).exp());
                $scale
            }
            fn real_part(self) -> Self {
                let $p = self;
                $part
            }
            fn hermitian_mean(self, other: Self) -> Self {
                let sum = self + Element::conj(other);
                let half: $real = 0.5;
                let $x = sum;
                let $s = half;
                $scale
            }
            #[cfg(test)]
            fn read(view: crate::DenseView<'_, Self>) -> DenseRead<'_> {
                DenseRead::$variant(view)
            }
            #[cfg(test)]
            fn write(view: DenseViewMut<'_, Self>) -> DenseWrite<'_> {
                DenseWrite::$variant(view)
            }
            fn compact<'b>(write: &'b mut DenseWrite<'_>) -> Option<&'b mut [Self]> {
                match write {
                    DenseWrite::$variant(view) => Some(compact_mut(view)),
                    _ => None,
                }
            }
        }
    };
}

element!(f32, f32, F32, |v| v, |v| v, |x, s| x * s);
element!(f64, f64, F64, |v| v, |v| v, |x, s| x * s);
element!(
    Complex32,
    f32,
    C32,
    |v| Complex32::conj(&v),
    |v| Complex32::new(v.re, 0.0),
    |x, s| x * s
);
element!(
    Complex64,
    f64,
    C64,
    |v| Complex64::conj(&v),
    |v| Complex64::new(v.re, 0.0),
    |x, s| x * s
);

/// The compact payload of a validated destination view.
pub(crate) fn compact_mut<'b, T>(view: &'b mut DenseViewMut<'_, T>) -> &'b mut [T] {
    let len = view.shape().iter().product::<usize>();
    let offset = view.offset();
    &mut view.data_mut()[offset..offset + len]
}

/// Writes the conjugate transpose of each `rows x cols` column-major item of
/// `source` into the matching `cols x rows` item of `dest`.
pub(crate) fn adjoint_items<T: Element>(source: &[T], rows: usize, cols: usize, dest: &mut [T]) {
    map_transposed_items(source, rows, cols, dest, T::conj);
}

/// Writes `map` of each entry of each `rows x cols` column-major item of
/// `source` into the transposed position of the matching `cols x rows`
/// item of `dest`.
pub(crate) fn map_transposed_items<T: Copy>(
    source: &[T],
    rows: usize,
    cols: usize,
    dest: &mut [T],
    map: impl Fn(T) -> T,
) {
    let item = rows * cols;
    if item == 0 {
        return;
    }
    for (source, dest) in source.chunks_exact(item).zip(dest.chunks_exact_mut(item)) {
        for col in 0..cols {
            for row in 0..rows {
                dest[col + cols * row] = map(source[row + rows * col]);
            }
        }
    }
}

/// The sink of [`crate::DenseExecutor::factorize_batch_into`].
pub(crate) type FactorSink<'s> =
    dyn FnMut(usize, &mut FactorDest<'_>, Result<(), FactorFailure>) -> Result<(), DenseError> + 's;

/// The refusal of a polar input in the wrong direction: left polar needs
/// `m >= n`, right polar `n >= m`. Checked after the rank and before the
/// zero-extent shortcut.
pub(crate) fn polar_direction(left: bool, [m, n]: [usize; 2]) -> Result<(), DenseError> {
    if left && m >= n || !left && n >= m {
        return Ok(());
    }
    let (long, short) = (m.max(n), m.min(n));
    Err(DenseError::ShapeMismatch {
        op: if left { "left_polar" } else { "right_polar" },
        expected: if left {
            vec![long, short]
        } else {
            vec![short, long]
        },
        actual: vec![m, n],
    })
}

/// Scales each item's `Vh` rows (left) or `U` columns (right) by
/// `sqrt(sigma(i))` in place, `i` the singular value's index over the whole
/// batch: `X = sqrt(S) Vh` or `U sqrt(S)`, the factor of `P = X^H X` or
/// `X X^H`.
pub(crate) fn scale_polar_factor<T: Element>(
    left: bool,
    [m, n]: [usize; 2],
    items: usize,
    sigma: impl Fn(usize) -> T::Spectrum,
    u: &mut [T],
    vh: &mut [T],
) {
    let k = m.min(n);
    for item in 0..items {
        if left {
            let vh = &mut vh[item * k * n..][..k * n];
            // Column by column: a `Vh` row is strided by `k`.
            for col in 0..n {
                for row in 0..k {
                    vh[row + k * col] = vh[row + k * col].scale_by_sqrt(sigma(item * k + row));
                }
            }
        } else {
            let u = &mut u[item * m * k..][..m * k];
            for col in 0..k {
                let sigma = sigma(item * k + col);
                for value in &mut u[m * col..m * (col + 1)] {
                    *value = value.scale_by_sqrt(sigma);
                }
            }
        }
    }
}

/// Scales each item's `n x n` eigenvectors `x` column by column by
/// `exp(lambda(i) / 2)` in place, `i` the eigenvalue's index over the whole
/// batch: `Y = V exp(D / 2)`, the factor of `exp(X) = Y Y^H`.
pub(crate) fn scale_exp_factor<T: Element>(
    n: usize,
    items: usize,
    lambda: impl Fn(usize) -> T::Spectrum,
    x: &mut [T],
) {
    for item in 0..items {
        let x = &mut x[item * n * n..][..n * n];
        for col in 0..n {
            let lambda = lambda(item * n + col);
            for value in &mut x[n * col..n * (col + 1)] {
                *value = value.scale_by_half_exp(lambda);
            }
        }
    }
}

/// Makes each column-major `n x n` item of `data` exactly Hermitian as
/// LAPACK `copytri` (`'U'`, conjugating) publishes it: the upper triangle
/// kept, the diagonal its real part, the lower triangle its adjoint.
pub(crate) fn copytri_items<T: Element>(data: &mut [T], n: usize) {
    if n == 0 {
        return;
    }
    for item in data.chunks_exact_mut(n * n) {
        for col in 0..n {
            item[col + n * col] = item[col + n * col].real_part();
            for row in 0..col {
                item[col + n * row] = item[row + n * col].conj();
            }
        }
    }
}

/// Replaces each column-major `n x n` item of `data` by its Hermitian part
/// `(A + A^H) / 2`, so `P` is exactly Hermitian whatever the product's
/// rounding.
pub(crate) fn project_hermitian_items<T: Element>(data: &mut [T], n: usize) {
    if n == 0 {
        return;
    }
    for item in data.chunks_exact_mut(n * n) {
        for col in 0..n {
            for row in 0..=col {
                let value = item[row + n * col].hermitian_mean(item[col + n * row]);
                item[row + n * col] = value;
                item[col + n * row] = value.conj();
            }
        }
    }
}
