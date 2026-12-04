use super::*;

/// Scalar contract for the factorization layer: the adjoint and
/// real-embedding used by the factor builders, and allocator zeroing of its
/// outputs ([`ZeroBytes`]). Implemented for the single- and double-precision
/// real and complex scalars, and sealed by its dense-executor I/O.
pub trait FactorScalar: DenseRecouplingScalar + ZeroBytes + sealed::DenseIo {
    /// Output scalar of the general (non-Hermitian) eigendecomposition.
    type Eig: FactorScalar;
    /// Real scalar used by singular-value/eigenvalue outputs.
    type Real: DenseRecouplingScalar + Into<f64>;

    fn from_real(value: f64) -> Self;
    /// Widens to `Complex64` (general eigenvalue bookkeeping).
    fn widen_complex(self) -> Complex64;
    /// Narrows from `Complex64` (lossy for the single-precision scalars).
    fn from_complex64(value: Complex64) -> Self;
    fn adjoint(self) -> Self;
    /// LAPACK's `xLAMCH('P')` — `eps * base`, the spacing of one — in the
    /// *real component* type of `Self`.
    fn epsilon() -> f64;
    /// LAPACK's `xLAMCH('S')` — the safe minimum, the smallest positive normal
    /// number — in the *real component* type of `Self`.
    ///
    /// Paired with [`FactorScalar::epsilon`] this reproduces the machine bounds
    /// the reference `gebal` derives (`sgebal.f:330` for the single-precision
    /// blocks, `dgebal.f:330` for the double), which have to come from the
    /// component type: the double bounds let the radix loop of a single
    /// precision block reach a factor around `2^970`, and `from_real` of that
    /// is `inf` in `f32`.
    fn safe_minimum() -> f64;
}

impl FactorScalar for f32 {
    type Eig = num_complex::Complex32;
    type Real = f32;

    fn from_real(value: f64) -> Self {
        value as f32
    }

    #[inline]
    fn widen_complex(self) -> Complex64 {
        Complex64::new(self as f64, 0.0)
    }

    #[inline]
    fn from_complex64(value: Complex64) -> Self {
        value.re as f32
    }

    #[inline]
    fn adjoint(self) -> Self {
        self
    }

    fn epsilon() -> f64 {
        f32::EPSILON as f64
    }

    fn safe_minimum() -> f64 {
        f32::MIN_POSITIVE as f64
    }
}

impl FactorScalar for f64 {
    type Eig = Complex64;
    type Real = f64;

    fn from_real(value: f64) -> Self {
        value
    }

    #[inline]
    fn widen_complex(self) -> Complex64 {
        Complex64::new(self, 0.0)
    }

    #[inline]
    fn from_complex64(value: Complex64) -> Self {
        value.re
    }

    #[inline]
    fn adjoint(self) -> Self {
        self
    }

    fn epsilon() -> f64 {
        f64::EPSILON
    }

    fn safe_minimum() -> f64 {
        f64::MIN_POSITIVE
    }
}

impl FactorScalar for num_complex::Complex32 {
    type Eig = num_complex::Complex32;
    type Real = f32;

    fn from_real(value: f64) -> Self {
        num_complex::Complex32::new(value as f32, 0.0)
    }

    #[inline]
    fn widen_complex(self) -> Complex64 {
        Complex64::new(self.re as f64, self.im as f64)
    }

    #[inline]
    fn from_complex64(value: Complex64) -> Self {
        num_complex::Complex32::new(value.re as f32, value.im as f32)
    }

    #[inline]
    fn adjoint(self) -> Self {
        self.conj()
    }

    fn epsilon() -> f64 {
        f32::EPSILON as f64
    }

    fn safe_minimum() -> f64 {
        f32::MIN_POSITIVE as f64
    }
}

impl FactorScalar for Complex64 {
    type Eig = Complex64;
    type Real = f64;

    fn from_real(value: f64) -> Self {
        Complex64::new(value, 0.0)
    }

    #[inline]
    fn widen_complex(self) -> Complex64 {
        self
    }

    #[inline]
    fn from_complex64(value: Complex64) -> Self {
        value
    }

    #[inline]
    fn adjoint(self) -> Self {
        self.conj()
    }

    fn epsilon() -> f64 {
        f64::EPSILON
    }

    fn safe_minimum() -> f64 {
        f64::MIN_POSITIVE
    }
}

/// Magnitude used by the truncation selection over a spectrum.
pub trait SpectrumMagnitude: Copy {
    fn magnitude(self) -> f64;
}

impl SpectrumMagnitude for f64 {
    fn magnitude(self) -> f64 {
        self.abs()
    }
}

impl SpectrumMagnitude for Complex64 {
    fn magnitude(self) -> f64 {
        self.norm()
    }
}

// The single-precision magnitudes widen *before* the absolute value or the
// hypotenuse, so a `Complex32` whose components straddle the `f32` range still
// reports a finite magnitude and the truncation policies compare the same
// `f64` quantities they compare for a double-precision payload.
impl SpectrumMagnitude for f32 {
    fn magnitude(self) -> f64 {
        f64::from(self).abs()
    }
}

impl SpectrumMagnitude for num_complex::Complex32 {
    fn magnitude(self) -> f64 {
        Complex64::new(f64::from(self.re), f64::from(self.im)).norm()
    }
}

/// One coupled sector's factorization spectrum: singular values (`f64`,
/// descending), Hermitian eigenvalues (signed `f64`, ascending), or general
/// eigenvalues (`Complex64`, ascending lexicographic `(re, im)`).
#[derive(Clone, Debug, PartialEq)]
pub struct SectorSpectrum<V = f64> {
    pub sector: SectorId,
    pub values: Vec<V>,
}

/// The factorization a finite-input check guards; it names the operation in
/// the error.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FactorFamily {
    Svd,
    Qr,
    Lq,
    Polar,
    Null,
    Eig,
    Eigh,
}

/// The one finite-input stage of every factorization (#1986): a NaN or an
/// infinite component is refused with the same typed error in both modes and
/// on dense and diagonal storage, after the route's structural admission
/// (bond, endomorphism, stacking, polar shape) and before any numerical work.
///
/// Why stricter than TensorKit and MatrixAlgebraKit, which have no uniform
/// finite-input stage: there, dense eig/eigh refuse it through
/// backend-specific errors (LAPACK `chkfinite`, or the Hermiticity check),
/// dense SVD fails in LAPACK only for NaN, and QR/LQ/polar/null and the
/// diagonal routes propagate it. One typed error costs an `O(n)` scan,
/// negligible next to the `O(n³)` factorization.
///
/// Why chunks folded with `&` rather than one short-circuit `all`: the
/// per-element branch keeps the scan scalar, while a branch-free fold per
/// chunk vectorizes and still stops within one chunk of a non-finite value.
/// Why `re * 0 + im * 0 == 0` rather than two `is_finite` calls: it is zero
/// exactly when both components are finite (a non-finite factor gives NaN),
/// and it needs one compare per complex element instead of two.
pub(crate) fn require_finite_factor_input<D: FactorScalar>(
    values: &[D],
    family: FactorFamily,
) -> Result<(), OperationError> {
    let finite = values.chunks(FINITE_SCAN_CHUNK).all(|chunk| {
        chunk.iter().fold(true, |finite, &value| {
            let value = value.widen_complex();
            finite & (value.re * 0.0 + value.im * 0.0 == 0.0)
        })
    });
    if finite {
        return Ok(());
    }
    Err(nonfinite_factor_input(family))
}

const FINITE_SCAN_CHUNK: usize = 1024;

/// The one error of [`require_finite_factor_input`], for a storage that
/// decides finiteness itself (a CUDA payload scans on its device).
#[doc(hidden)]
pub fn nonfinite_factor_input(family: FactorFamily) -> OperationError {
    OperationError::InvalidArgument {
        message: match family {
            FactorFamily::Svd => "svd input components must be finite",
            FactorFamily::Qr => "qr input components must be finite",
            FactorFamily::Lq => "lq input components must be finite",
            FactorFamily::Polar => "polar input components must be finite",
            FactorFamily::Null => "null input components must be finite",
            FactorFamily::Eig => "eig input components must be finite",
            FactorFamily::Eigh => "eigh input components must be finite",
        },
    }
}

/// Why a hidden supertrait rather than `FactorScalar` methods: the dense
/// executor's buffer types are not part of symtn's public contract, so only
/// this crate may name or call the conversions between them and a payload.
mod sealed {
    use super::*;

    /// The proof that a [`DenseIo`] conversion is called from inside this
    /// crate: the supertrait is unnameable, but a generic `D: FactorScalar`
    /// still resolves its methods, so sealing alone would leave them callable.
    pub struct Token(());

    /// The only [`Token`].
    pub(crate) const DENSE_IO: Token = Token(());

    pub trait DenseIo: Sized {
        fn dense_slice(_: Token, tensor: &DenseTensor) -> Result<&[Self], DenseError>;
        /// Consuming conversions may transfer backend-owned host storage.
        fn dense_into_vec(_: Token, tensor: DenseTensor) -> Result<Vec<Self>, DenseError>;
        /// Real spectrum output (singular values, Hermitian eigenvalues)
        /// widened to `f64` for the host-side truncation policies.
        fn real_spectrum(_: Token, tensor: &DenseTensor) -> Result<Vec<f64>, DenseError>;
        /// [`Self::real_spectrum`] into `out` (cleared first), reusing its
        /// capacity.
        fn real_spectrum_into(
            _: Token,
            tensor: &DenseTensor,
            out: &mut Vec<f64>,
        ) -> Result<(), DenseError>;
    }

    impl DenseIo for f32 {
        fn dense_slice(_: Token, tensor: &DenseTensor) -> Result<&[Self], DenseError> {
            tensor.as_f32_slice()
        }

        fn dense_into_vec(_: Token, tensor: DenseTensor) -> Result<Vec<Self>, DenseError> {
            tensor.into_f32_vec()
        }

        fn real_spectrum(_: Token, tensor: &DenseTensor) -> Result<Vec<f64>, DenseError> {
            Ok(tensor
                .as_f32_slice()?
                .iter()
                .map(|&value| value as f64)
                .collect())
        }

        fn real_spectrum_into(
            _: Token,
            tensor: &DenseTensor,
            out: &mut Vec<f64>,
        ) -> Result<(), DenseError> {
            let values = tensor.as_f32_slice()?;
            out.clear();
            out.extend(values.iter().map(|&value| value as f64));
            Ok(())
        }
    }

    impl DenseIo for f64 {
        fn dense_slice(_: Token, tensor: &DenseTensor) -> Result<&[Self], DenseError> {
            tensor.as_f64_slice()
        }

        fn dense_into_vec(_: Token, tensor: DenseTensor) -> Result<Vec<Self>, DenseError> {
            tensor.into_f64_vec()
        }

        fn real_spectrum(_: Token, tensor: &DenseTensor) -> Result<Vec<f64>, DenseError> {
            Ok(tensor.as_f64_slice()?.to_vec())
        }

        fn real_spectrum_into(
            _: Token,
            tensor: &DenseTensor,
            out: &mut Vec<f64>,
        ) -> Result<(), DenseError> {
            let values = tensor.as_f64_slice()?;
            out.clear();
            out.extend_from_slice(values);
            Ok(())
        }
    }

    impl DenseIo for num_complex::Complex32 {
        fn dense_slice(_: Token, tensor: &DenseTensor) -> Result<&[Self], DenseError> {
            tensor.as_c32_slice()
        }

        fn dense_into_vec(_: Token, tensor: DenseTensor) -> Result<Vec<Self>, DenseError> {
            tensor.into_c32_vec()
        }

        fn real_spectrum(_: Token, tensor: &DenseTensor) -> Result<Vec<f64>, DenseError> {
            Ok(tensor
                .as_f32_slice()?
                .iter()
                .map(|&value| value as f64)
                .collect())
        }

        fn real_spectrum_into(
            _: Token,
            tensor: &DenseTensor,
            out: &mut Vec<f64>,
        ) -> Result<(), DenseError> {
            let values = tensor.as_f32_slice()?;
            out.clear();
            out.extend(values.iter().map(|&value| value as f64));
            Ok(())
        }
    }

    impl DenseIo for Complex64 {
        fn dense_slice(_: Token, tensor: &DenseTensor) -> Result<&[Self], DenseError> {
            tensor.as_c64_slice()
        }

        fn dense_into_vec(_: Token, tensor: DenseTensor) -> Result<Vec<Self>, DenseError> {
            tensor.into_c64_vec()
        }

        fn real_spectrum(_: Token, tensor: &DenseTensor) -> Result<Vec<f64>, DenseError> {
            Ok(tensor.as_f64_slice()?.to_vec())
        }

        fn real_spectrum_into(
            _: Token,
            tensor: &DenseTensor,
            out: &mut Vec<f64>,
        ) -> Result<(), DenseError> {
            let values = tensor.as_f64_slice()?;
            out.clear();
            out.extend_from_slice(values);
            Ok(())
        }
    }
}

pub(crate) use sealed::{DenseIo, DENSE_IO};

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex32;

    fn refused<D: FactorScalar>(values: &[D]) -> bool {
        require_finite_factor_input(values, FactorFamily::Qr)
            == Err(nonfinite_factor_input(FactorFamily::Qr))
    }

    /// A non-finite component is refused wherever the chunked scan meets it:
    /// first and last element of a full chunk, a later chunk, and the
    /// remainder after the last full chunk.
    #[test]
    fn every_chunk_position_of_a_nonfinite_component_is_refused() {
        let len = 2 * FINITE_SCAN_CHUNK + 7;
        let positions = [
            0,
            FINITE_SCAN_CHUNK - 1,
            FINITE_SCAN_CHUNK,
            len - 7,
            len - 1,
        ];
        assert!(!refused(&vec![1.0f64; len]));
        assert!(!refused(&vec![Complex64::new(1.0, -1.0); len]));
        for &at in &positions {
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut real = vec![1.0f64; len];
                real[at] = bad;
                assert!(refused(&real), "f64 {bad} at {at}");
                let mut single = vec![1.0f32; len];
                single[at] = bad as f32;
                assert!(refused(&single), "f32 {bad} at {at}");
                for value in [Complex64::new(bad, 0.0), Complex64::new(0.0, bad)] {
                    let mut complex = vec![Complex64::new(1.0, -1.0); len];
                    complex[at] = value;
                    assert!(refused(&complex), "c64 {value} at {at}");
                }
                for value in [
                    Complex32::new(bad as f32, 0.0),
                    Complex32::new(0.0, bad as f32),
                ] {
                    let mut complex = vec![Complex32::new(1.0, -1.0); len];
                    complex[at] = value;
                    assert!(refused(&complex), "c32 {value} at {at}");
                }
            }
        }
    }

    /// Every finite component passes, including the extremes where `x * 0`
    /// must still be zero: the largest magnitude, a subnormal and `-0.0`.
    #[test]
    fn extreme_finite_components_are_accepted() {
        let len = 2 * FINITE_SCAN_CHUNK + 7;
        let real: Vec<f64> = [f64::MAX, -f64::MAX, f64::MIN_POSITIVE / 4.0, -0.0, 0.0]
            .into_iter()
            .cycle()
            .take(len)
            .collect();
        assert!(!refused(&real));
        let single: Vec<f32> = [f32::MAX, -f32::MAX, f32::MIN_POSITIVE / 4.0, -0.0, 0.0]
            .into_iter()
            .cycle()
            .take(len)
            .collect();
        assert!(!refused(&single));
        let complex: Vec<Complex64> = real
            .iter()
            .zip(real.iter().rev())
            .map(|(&re, &im)| Complex64::new(re, im))
            .collect();
        assert!(!refused(&complex));
        let complex: Vec<Complex32> = single
            .iter()
            .zip(single.iter().rev())
            .map(|(&re, &im)| Complex32::new(re, im))
            .collect();
        assert!(!refused(&complex));
    }
}
