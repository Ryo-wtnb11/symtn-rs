use super::*;

/// A scalar the provider factors; tlinalg returns its singular values and
/// Hermitian eigenvalues in [`TensorScalar::Real`], the type tenferro
/// publishes them in.
pub(crate) trait Scalar:
    tlinalg::FaerScalar<Real = <Self as Element>::Spectrum>
    + TensorScalar<Real = <Self as Element>::Spectrum>
    + Element
    + GaugeScalar
    + core::ops::Add<Output = Self>
{
    /// The complex counterpart, in which the general eigenvalues are
    /// published.
    type EigScalar: TensorScalar + Element;

    /// Zero and one, for identity targets and zeroed scratch.
    const ZERO: Self;
    const ONE: Self;

    /// The spacing of one and the smallest positive normal number of the real
    /// component (LAPACK's `xLAMCH('P')` and `xLAMCH('S')`).
    const SPACING: f64;
    const SAFE_MINIMUM: f64;

    /// The view of a read of this scalar, `None` for another dtype.
    fn view(read: DenseRead<'_>) -> Option<DenseView<'_, Self>>;

    /// The lane's typed scratch of this scalar.
    fn scratch(lane: &mut TypedScratch) -> &mut ScalarScratch<Self>;

    /// The geometry plan of `geometry` at this scalar.
    fn plan(geometry: Geometry) -> Result<Arc<ErasedPlan>, DenseError>;

    /// `gemm::grant` of a product with `plan` (from [`Self::plan`]) on a
    /// lane of `budget` slots of `exec`.
    fn product_grant(plan: &ErasedPlan, exec: &Exec<'_>, budget: usize) -> usize;

    /// `d = a b` with `plan` (from [`Self::plan`]) on `exec`.
    fn gemm(
        plan: &ErasedPlan,
        exec: &mut Exec<'_>,
        a: &[Self],
        b: &[Self],
        d: &mut [Self],
    ) -> Result<(), DenseError>;

    /// The compact payload of a spectrum destination (the real
    /// counterpart), `None` for another dtype.
    fn spectrum_slot<'b>(
        write: &'b mut DenseWrite<'_>,
    ) -> Option<&'b mut [<Self as TensorScalar>::Real]>;

    /// tlinalg's general eigenvalues only, in its order.
    fn eig_values(
        raw: RawStridedRef<'_, Self>,
        values: &mut Vec<Self::EigScalar>,
        exec: &mut Exec<'_>,
    ) -> tlinalg::Result<()>;

    /// tlinalg's general eigenpairs, in its order and gauge.
    fn eig(
        raw: RawStridedRef<'_, Self>,
        values: &mut Vec<Self::EigScalar>,
        vectors: &mut Vec<Self::EigScalar>,
        exec: &mut Exec<'_>,
    ) -> tlinalg::Result<()>;

    /// tenferro's unit 2-norm gauge on `items` column-major `n x n`
    /// eigenvector blocks (`n > 0`), failing as tenferro's `eig_read` does.
    fn normalize_eig(
        vectors: &mut [Self::EigScalar],
        n: usize,
        items: usize,
    ) -> Result<(), DenseError>;
}

// Why one impl per concrete scalar: tlinalg's general-eigenvalue type is an
// associated type of a trait it does not export, so it equals `EigScalar`
// only once the scalar is concrete.
macro_rules! scalar {
    ($ty:ty, $complex:ty, $real:ident, $variant:ident, $real_variant:ident, $slot:ident, $zero:expr, $one:expr) => {
        impl Scalar for $ty {
            const ZERO: Self = $zero;
            const ONE: Self = $one;
            const SPACING: f64 = $real::EPSILON as f64;
            const SAFE_MINIMUM: f64 = $real::MIN_POSITIVE as f64;
            type EigScalar = $complex;

            fn view(read: DenseRead<'_>) -> Option<DenseView<'_, Self>> {
                match read {
                    DenseRead::$variant(view) => Some(view),
                    _ => None,
                }
            }

            fn scratch(lane: &mut TypedScratch) -> &mut ScalarScratch<Self> {
                &mut lane.$slot
            }

            fn plan(geometry: Geometry) -> Result<Arc<ErasedPlan>, DenseError> {
                gemm::erased_plan::<$ty>(geometry)
            }

            fn product_grant(plan: &ErasedPlan, exec: &Exec<'_>, budget: usize) -> usize {
                gemm::erased_grant::<$ty>(plan, exec, budget, $one)
            }

            fn gemm(
                plan: &ErasedPlan,
                exec: &mut Exec<'_>,
                a: &[Self],
                b: &[Self],
                d: &mut [Self],
            ) -> Result<(), DenseError> {
                gemm::execute_erased::<$ty>(plan, exec, $one, a, b, d)
            }

            fn spectrum_slot<'b>(
                write: &'b mut DenseWrite<'_>,
            ) -> Option<&'b mut [<Self as TensorScalar>::Real]> {
                match write {
                    DenseWrite::$real_variant(view) => Some(compact_mut(view)),
                    _ => None,
                }
            }

            fn eig_values(
                raw: RawStridedRef<'_, $ty>,
                values: &mut Vec<$complex>,
                exec: &mut Exec<'_>,
            ) -> tlinalg::Result<()> {
                tlinalg::eig::eig_values(tlinalg::Op::EigValues, raw, values, exec)
            }

            fn eig(
                raw: RawStridedRef<'_, $ty>,
                values: &mut Vec<$complex>,
                vectors: &mut Vec<$complex>,
                exec: &mut Exec<'_>,
            ) -> tlinalg::Result<()> {
                tlinalg::eig::eig(tlinalg::Op::Eig, raw, values, vectors, exec)
            }

            fn normalize_eig(
                vectors: &mut [$complex],
                n: usize,
                items: usize,
            ) -> Result<(), DenseError> {
                tenferro_linalg::normalize_eig_vectors(vectors, n, items)
                    .map_err(|err| tenferro_error(Eig::ENTRY, err))
            }
        }
    };
}

scalar!(f32, Complex32, f32, F32, F32, f32, 0.0, 1.0);
scalar!(f64, Complex64, f64, F64, F64, f64, 0.0, 1.0);
scalar!(
    Complex32,
    Complex32,
    f32,
    C32,
    F32,
    c32,
    Complex32::new(0.0, 0.0),
    Complex32::new(1.0, 0.0)
);
scalar!(
    Complex64,
    Complex64,
    f64,
    C64,
    F64,
    c64,
    Complex64::new(0.0, 0.0),
    Complex64::new(1.0, 0.0)
);
