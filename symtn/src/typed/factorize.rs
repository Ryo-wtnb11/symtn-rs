use super::batched::{EigExec, ExpExec, PinvExec, RoutedOp, SolveExec, SpectraExec};
use super::*;
use symtn_matrixalgebra::seam::{op, FactorOutput, FactorSource};

mod api;
mod exp_solve;
mod inverse;
mod mode;

pub(super) use exp_solve::{admit_solve, solve_homspace};
pub(super) use inverse::{
    admit_rcond, output_space, require_isomorphic, swapped_space, INV_NOT_ISOMORPHIC,
};
pub use mode::FusionMode;
use mode::{AdjointRule, FactorOp};

/// `g⁽ᵏ⁾(x)` for `g(x) = x^p`: `p(p−1)…(p−k+1) x^(p−k)`, zero when the
/// falling factorial is (tested first, so never `0 · ∞`), and `None`, cut,
/// for `p − k < 0` and `|x| < rank_atol`: `|x|` because an integer `p`
/// admits a negative value. The one elementwise power of `diagonal_pow` on
/// every storage: order 0 is the value, and `rank_atol = 0` never cuts.
#[inline]
pub(super) fn power_derivative(x: f64, p: f64, order: u8, rank_atol: f64) -> Option<f64> {
    let falling = (0..order).fold(1.0, |product, n| product * (p - f64::from(n)));
    let exponent = p - f64::from(order);
    if falling == 0.0 {
        Some(0.0)
    } else if exponent < 0.0 && x.abs() < rank_atol {
        None
    } else {
        Some(falling * x.powf(exponent))
    }
}

/// The seam's executor lease, the one lease rule of every factorization in
/// both fusion modes: a dense executor is leased
/// only for the dense stage, after preflight, materialization and payload
/// binding, so a compact diagonal or an earlier error never builds an
/// executor.
pub(crate) struct DenseStage;

impl symtn_matrixalgebra::seam::ExecutorLease for DenseStage {
    type Executor = dyn symtn_dense::DenseExecutor + Send;

    // Why not `DenseLease::dense`: its signature ties the trait object's
    // lifetime to the borrow, while both arms hold `'static` executors.
    fn run<T>(self, stage: impl FnOnce(&mut Self::Executor) -> T) -> T {
        let mut lease = crate::engine_lease::lease_dense();
        let executor: &mut Self::Executor = &mut **lease
            .executor
            .as_mut()
            .expect("dense lease always owns an executor");
        stage(executor)
    }
}

/// Whether `op` redirects a lazy adjoint: a body whose only lazy-adjoint arm
/// is the redirect asserts it at compile time, so the rule table and the
/// body cannot disagree.
const fn redirects(op: FactorOp) -> bool {
    matches!(op.adjoint_rule(), AdjointRule::Redirect)
}

/// The seam source of an owned checked body: its compact diagonal, or its
/// dense payload bound to its space.
fn owned_factor_source<'a, R, D>(
    body: &'a TypedTensorBody<R, D>,
) -> Result<FactorSource<'a, R, D>, Error> {
    Ok(match body.data.as_ref() {
        TypedData::Diagonal(spectrum) => FactorSource::Diagonal {
            space: &body.space,
            spectrum,
        },
        TypedData::Dense(data) => {
            FactorSource::Dense(BoundDynamicTensorRef::try_new(&body.space, data)?)
        }
    })
}

/// `seam_op` of `source` on the Host engine: the one call of the
/// factorization seam, eager or tracked.
fn seam_factor<R, D, O>(
    engines: &mut Engines<'_>,
    seam_op: O,
    source: FactorSource<'_, R, D>,
) -> Result<O::Output, Error>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: FactorScalar,
    O: symtn_matrixalgebra::seam::FactorOp<R, D>,
{
    symtn_matrixalgebra::seam::factor::<R::Mode, _, _, _, _>(
        crate::typed::host_engine(engines),
        DenseStage,
        seam_op,
        source,
    )
    .map_err(|error| R::Mode::map_factor_error(EXEC, error))
}

impl<R, D> Tensor<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: TensorScalar,
{
    /// The bound space and dense payload of an owned operand on a dense
    /// route; a compact diagonal is densified operation-locally.
    #[allow(clippy::type_complexity)]
    fn dense_operand(
        &self,
    ) -> Result<(&BoundDynamicFusionMapSpace<R>, std::borrow::Cow<'_, [D]>), Error> {
        let body = self.owned_body().ok_or_else(|| {
            internal_layout_error("a dense-route operand must be owned after adjoint dispatch")
        })?;
        Ok((&body.space, body.materialized_dense_data()))
    }

    /// The storage `op` reads: the receiver's own, or for a lazy adjoint
    /// whatever [`FactorOp::adjoint_rule`] selects. `local` holds an
    /// operation-local materialization.
    fn factor_input<'a>(
        &'a self,
        engines: &mut Engines<'_>,
        op: FactorOp,
        local: &'a mut Option<Arc<TypedTensorBody<R, D>>>,
    ) -> Result<FactorSource<'a, R, D>, Error> {
        let view = match &self.repr {
            TypedTensorRepr::Owned(body) => return owned_factor_source(body),
            TypedTensorRepr::Adjoint(view) => view,
        };
        let parent = || BoundDynamicTensorRef::try_new(&view.parent.space, view.parent_data());
        match op.adjoint_rule() {
            AdjointRule::Parent => Ok(FactorSource::Dense(parent()?)),
            AdjointRule::AdjointSeam => Ok(FactorSource::AdjointOf { parent: parent()? }),
            AdjointRule::Materialize => {
                let local = local.insert(self.materialized_body_uncached(engines)?);
                owned_factor_source(local)
            }
            AdjointRule::Redirect => Err(internal_layout_error(
                "a redirected factorization must not read its own lazy input",
            )),
        }
    }

    /// `f(A)^H` for the lazy adjoint `self = A^H`, detached: the redirect
    /// of an operation with `f(A^H) = f(A)^H`. The parent is owned, so `f`
    /// never redirects again.
    fn adjoint_of_parent(
        &self,
        engines: &mut Engines<'_>,
        f: impl FnOnce(&Self, &mut Engines<'_>) -> Result<Self, Error>,
    ) -> Result<Self, Error> {
        f(&self.adjoint(&mut *engines)?, engines)?
            .adjoint(&mut *engines)?
            .materialized_tensor_uncached(engines)
    }

    /// A seam factor in the storage its route produced; the adjoint of a
    /// dense factor is materialized detached.
    fn factor_output(engines: &mut Engines<'_>, output: FactorOutput<R, D>) -> Result<Self, Error> {
        Ok(match output {
            FactorOutput::Dense(factor) => wrap_factor(factor),
            FactorOutput::Diagonal { space, values } => Tensor::with_spectrum_on(space, values),
            FactorOutput::DenseAdjoint(factor) => wrap_factor(factor)
                .adjoint(&mut *engines)?
                .materialized_tensor_uncached(engines)?,
        })
    }

    /// The one body of the values-only factorizations: `seam_op` computes
    /// the raw spectra, and the coupled sectors are decoded into public
    /// labels and sorted by label.
    fn factor_values<V, O>(
        &self,
        engines: &mut Engines<'_>,
        op: FactorOp,
        seam_op: O,
    ) -> Result<Vec<SectorSpectrum<R::Sector, V>>, Error>
    where
        D: FactorScalar,
        O: symtn_matrixalgebra::seam::FactorOp<
            R,
            D,
            Output = Vec<symtn_matrixalgebra::SectorSpectrum<V>>,
        >,
    {
        let mut local = None;
        let source = self.factor_input(engines, op, &mut local)?;
        let raw = seam_factor(engines, seam_op, source)?;
        let provider = self.logical_space().provider();
        let mut decoded = raw
            .into_iter()
            .map(|entry| {
                Ok(SectorSpectrum {
                    sector: R::Mode::decode_label(EXEC, provider, entry.sector)?,
                    values: entry.values,
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        // Public label order, not the engine's opaque sector-id order.
        decoded.sort_by(|left, right| left.sector.cmp(&right.sector));
        Ok(decoded)
    }

    /// QR of `self`: the source `op` selects, factored by [`Self::qr_of`].
    fn factor_qr<O>(
        &self,
        engines: &mut Engines<'_>,
        op: FactorOp,
        seam_op: O,
    ) -> Result<Qr<Self>, Error>
    where
        O: symtn_matrixalgebra::seam::FactorOp<R, D, Output = Qr<FactorOutput<R, D>>>,
    {
        let mut local = None;
        let source = self.factor_input(engines, op, &mut local)?;
        Self::qr_of(engines, seam_op, source)
    }

    /// The one body of QR: each factor keeps the storage its route produced.
    pub(super) fn qr_of<O>(
        engines: &mut Engines<'_>,
        seam_op: O,
        source: FactorSource<'_, R, D>,
    ) -> Result<Qr<Self>, Error>
    where
        O: symtn_matrixalgebra::seam::FactorOp<R, D, Output = Qr<FactorOutput<R, D>>>,
    {
        let Qr { q, r } = seam_factor(engines, seam_op, source)?;
        Ok(Qr {
            q: Self::factor_output(engines, q)?,
            r: Self::factor_output(engines, r)?,
        })
    }

    /// LQ of `self`: the source `op` selects, factored by [`Self::lq_of`].
    fn factor_lq<O>(
        &self,
        engines: &mut Engines<'_>,
        op: FactorOp,
        seam_op: O,
    ) -> Result<Lq<Self>, Error>
    where
        O: symtn_matrixalgebra::seam::FactorOp<R, D, Output = Lq<FactorOutput<R, D>>>,
    {
        let mut local = None;
        let source = self.factor_input(engines, op, &mut local)?;
        Self::lq_of(engines, seam_op, source)
    }

    /// The one body of LQ: each factor keeps the storage its route produced.
    pub(super) fn lq_of<O>(
        engines: &mut Engines<'_>,
        seam_op: O,
        source: FactorSource<'_, R, D>,
    ) -> Result<Lq<Self>, Error>
    where
        O: symtn_matrixalgebra::seam::FactorOp<R, D, Output = Lq<FactorOutput<R, D>>>,
    {
        let Lq { l, q } = seam_factor(engines, seam_op, source)?;
        Ok(Lq {
            l: Self::factor_output(engines, l)?,
            q: Self::factor_output(engines, q)?,
        })
    }

    /// The one body of the null spaces: the right one with `right`. Under
    /// [`AdjointRule::Redirect`] a lazy adjoint's null space is the adjoint of
    /// the opposite null space of its (owned) parent, detached.
    fn factor_null(&self, engines: &mut Engines<'_>, right: bool) -> Result<Self, Error>
    where
        R::Mode: TypedAdjointSpace<R>,
        D: FactorScalar,
    {
        let op = if right {
            FactorOp::RightNull
        } else {
            FactorOp::LeftNull
        };
        if matches!(&self.repr, TypedTensorRepr::Adjoint(_))
            && op.adjoint_rule() == AdjointRule::Redirect
        {
            return self.adjoint_of_parent(engines, |parent, engines| {
                parent.factor_null(engines, !right)
            });
        }
        let mut local = None;
        let source = self.factor_input(engines, op, &mut local)?;
        let factor = if right {
            seam_factor(engines, op::RightNull, source)?
        } else {
            seam_factor(engines, op::LeftNull, source)?
        };
        Ok(wrap_factor(factor))
    }

    /// The one body of the left polar decomposition. A lazy adjoint `A^H` is
    /// read in place as the right polar of its parent `A = p wh`: `A^H =
    /// wh^H p`, with `wh^H` detached. A compact diagonal factors directly on
    /// its bond.
    fn factor_left_polar(&self, engines: &mut Engines<'_>) -> Result<LeftPolar<Self>, Error>
    where
        D: FactorizationScalar,
    {
        let mut local = None;
        let source = self.factor_input(engines, FactorOp::LeftPolar, &mut local)?;
        let LeftPolar { w, p } =
            seam_factor(engines, symtn_matrixalgebra::seam::op::LeftPolar, source)?;
        Ok(LeftPolar {
            w: Self::factor_output(engines, w)?,
            p: Self::factor_output(engines, p)?,
        })
    }

    /// The polar factors of `source` with the eigendecomposition of its `P`
    /// from the same SVD, `[w, p, vh, s]` (left) or `[p, wh, vh, s]`
    /// (`right`): `vh` and `s` on `P`'s space, `s` with the singular values
    /// on its diagonal, and `w`, `p` bit for bit [`Self::left_polar`]'s
    /// (`right_polar`'s). What a tracked polar records.
    #[cfg(feature = "autodiff")]
    pub(super) fn polar_eigenbasis_of(
        engines: &mut Engines<'_>,
        source: FactorSource<'_, R, D>,
        right: bool,
    ) -> Result<[Self; 4], Error>
    where
        D: FactorizationScalar,
    {
        let seam_op = symtn_matrixalgebra::seam::op::PolarEigenbasis { right };
        let [a, b, c, d] = seam_factor(engines, seam_op, source)?;
        Ok([
            Self::factor_output(engines, a)?,
            Self::factor_output(engines, b)?,
            Self::factor_output(engines, c)?,
            Self::factor_output(engines, d)?,
        ])
    }

    /// The one body of the right polar decomposition; see
    /// [`Self::factor_left_polar`].
    fn factor_right_polar(&self, engines: &mut Engines<'_>) -> Result<RightPolar<Self>, Error>
    where
        D: FactorizationScalar,
    {
        let mut local = None;
        let source = self.factor_input(engines, FactorOp::RightPolar, &mut local)?;
        let RightPolar { p, wh } =
            seam_factor(engines, symtn_matrixalgebra::seam::op::RightPolar, source)?;
        Ok(RightPolar {
            p: Self::factor_output(engines, p)?,
            wh: Self::factor_output(engines, wh)?,
        })
    }

    /// The Hermitian eigendecomposition of `self`, by [`Self::eigh_full_of`].
    fn factor_eigh_full(
        &self,
        engines: &mut Engines<'_>,
        hermitian_tol: HermitianTol,
    ) -> Result<Eigh<Self, Tensor<R, RealOf<D>>>, Error>
    where
        D: FactorizationScalar,
    {
        let mut local = None;
        let source = self.factor_input(engines, FactorOp::EighFull, &mut local)?;
        Self::eigh_full_of(engines, self.logical_space(), source, hermitian_tol)
    }

    /// The one body of the Hermitian eigendecomposition of `source`, whose
    /// logical space is `space`: `d` is a compact diagonal on the spectrum
    /// bond `fuse(V)` (`seam::spectrum_bond`).
    pub(super) fn eigh_full_of(
        engines: &mut Engines<'_>,
        space: &BoundDynamicFusionMapSpace<R>,
        source: FactorSource<'_, R, D>,
        hermitian_tol: HermitianTol,
    ) -> Result<Eigh<Self, Tensor<R, RealOf<D>>>, Error>
    where
        D: FactorizationScalar,
    {
        let seam_op = symtn_matrixalgebra::seam::op::EighFull { hermitian_tol };
        let (v, mut eigenvalues) = seam_factor(engines, seam_op, source)?.into_parts();
        let bond = symtn_matrixalgebra::seam::spectrum_bond::<R::Mode, _, _>(space, &eigenvalues)
            .map_err(|error| R::Mode::map_factor_error(EXEC, error))?;
        Ok(Eigh {
            d: diagonal_factor_on_bound(bond, &mut eigenvalues, |value| value),
            v: wrap_factor(v),
        })
    }

    /// The one body of the general eigendecomposition; complex factors at the
    /// payload's precision, `d` on the spectrum bond as for
    /// [`Self::eigh_full_of`].
    #[allow(clippy::type_complexity)]
    fn factor_eig_full(
        &self,
        engines: &mut Engines<'_>,
    ) -> Result<Eig<Tensor<R, <D as FactorScalar>::Eig>>, Error>
    where
        D: AdvancedLinalgScalar,
        <D as FactorScalar>::Eig: TensorScalar,
    {
        let mut local = None;
        let source = self.factor_input(engines, FactorOp::EigFull, &mut local)?;
        let out = seam_factor(engines, symtn_matrixalgebra::seam::op::EigFull, source)?;
        let (v, mut eigenvalues) = out.into_parts();
        let space = symtn_matrixalgebra::seam::spectrum_bond::<R::Mode, _, _>(
            self.logical_space(),
            &eigenvalues,
        )
        .map_err(|error| R::Mode::map_factor_error(EXEC, error))?;
        Ok(Eig {
            d: diagonal_factor_on_bound(
                space,
                &mut eigenvalues,
                <<D as FactorScalar>::Eig as FactorScalar>::from_complex64,
            ),
            v: wrap_factor(v),
        })
    }

    /// The compact SVD of `self`, by [`Self::svd_compact_of`].
    fn factor_svd_compact(
        &self,
        engines: &mut Engines<'_>,
    ) -> Result<Svd<Self, Tensor<R, RealOf<D>>>, Error>
    where
        D: FactorizationScalar,
    {
        let mut local = None;
        let source = self.factor_input(engines, FactorOp::SvdCompact, &mut local)?;
        Self::svd_compact_of(engines, self.logical_space(), source)
    }

    /// The one body of compact SVD of `source`, whose logical space is
    /// `space`: `s` is a compact diagonal on the fresh spectrum bond
    /// `fuse(V)` (`seam::spectrum_bond`).
    pub(super) fn svd_compact_of(
        engines: &mut Engines<'_>,
        space: &BoundDynamicFusionMapSpace<R>,
        source: FactorSource<'_, R, D>,
    ) -> Result<Svd<Self, Tensor<R, RealOf<D>>>, Error>
    where
        D: FactorizationScalar,
    {
        let (u, vh, mut spectrum) =
            seam_factor(engines, symtn_matrixalgebra::seam::op::SvdCompact, source)?;
        let bond = symtn_matrixalgebra::seam::spectrum_bond::<R::Mode, _, _>(space, &spectrum)
            .map_err(|error| R::Mode::map_factor_error(EXEC, error))?;
        Ok(Svd {
            u: wrap_factor(u),
            s: diagonal_factor_on_bound(bond, &mut spectrum, |value| value),
            vh: wrap_factor(vh),
        })
    }

    /// The one body of full SVD. A compact diagonal takes the compact SVD,
    /// with which its full SVD coincides (TensorKit
    /// `svd_compact!(::DiagonalAlgorithm)` is `svd_full!`). Otherwise `s` is
    /// compact on the spectrum bond when every sector is square, and
    /// dense (possibly rectangular) when not.
    fn factor_svd_full(
        &self,
        engines: &mut Engines<'_>,
    ) -> Result<Svd<Self, Tensor<R, RealOf<D>>>, Error>
    where
        D: FactorizationScalar,
    {
        if self.spectrum().is_some() {
            return self.factor_svd_compact(engines);
        }
        let mut local = None;
        let source = self.factor_input(engines, FactorOp::SvdFull, &mut local)?;
        let factors = seam_factor(engines, symtn_matrixalgebra::seam::op::SvdFull, source)?;
        let (u, vh, mut spectrum, row_dimensions, col_dimensions) = factors.into_parts();
        if full_svd_compact_bond(&u, &vh, &spectrum) {
            let space = symtn_matrixalgebra::seam::spectrum_bond::<R::Mode, _, _>(
                self.logical_space(),
                &spectrum,
            )
            .map_err(|error| R::Mode::map_factor_error(EXEC, error))?;
            return Ok(Svd {
                u: wrap_factor(u),
                s: diagonal_factor_on_bound(space, &mut spectrum, |value| value),
                vh: wrap_factor(vh),
            });
        }
        let s = symtn_matrixalgebra::seam::rectangular_diagonal_bond_tensor(
            &<R::Mode as symtn_matrixalgebra::seam::FactorMode<R>>::authority(self.logical_space()),
            &spectrum,
            &row_dimensions,
            &col_dimensions,
        )
        .map_err(|error| R::Mode::map_factor_error(EXEC, error))?;
        Ok(Svd {
            u: wrap_factor(u),
            s: wrap_factor(s),
            vh: wrap_factor(vh),
        })
    }
}

/// The storage kernels of the factorizations with a device route
/// (`qr_compact`, `svd_compact`, `eigh_full`): one typed body per operation,
/// with each storage supplying its admission *sequence* and its
/// execution.
///
/// The admission rules and their refusals are not the storage's: the Host
/// kernel admits inside the matrix-algebra stage, and the device kernel asks
/// the same matrix-algebra seam (endomorphism and stacking admission, the
/// finite-input and Hermitian refusals) at the points its own placement
/// preflight and device scans dictate. Only measuring a rule on the device
/// (finiteness, hermiticity) is storage code.
///
/// Each kernel factors the matrix view the body's leg roles selected, in
/// whatever representation it holds; a representation the storage cannot
/// factor is its `UnsupportedOnDevice`, raised before any output exists.
#[doc(hidden)]
pub trait FactorExec<R, D>: TypedStorage<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: FactorScalar,
{
    /// The storage of a real spectrum factor (`s`, `d`): this one's, at the
    /// payload's real dtype.
    type Spectrum: TypedStorage<R, D::Real>;

    /// `op` of the matrix view `t.permute(rows, cols)`: `t` itself when the
    /// leg roles keep the current split, else one permute first.
    ///
    /// A storage factors only through it, so the factorizations need no
    /// transform family: a storage without one refuses a moved split here.
    fn with_factor_view<T>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
        op: impl FnOnce(&Tensor<R, D, Self>, &mut Engines<'_>) -> Result<T, Error>,
    ) -> Result<T, Error>
    where
        D: TensorScalar,
        R::Mode: TypedTensorTransformDispatch<R, D>;

    /// `permute(rows, cols)` of every member of `stack`, for its leg roles
    /// ([`Self::with_factor_view`] is the tensor's). No stack holds a storage
    /// without its own body, which keeps this refusal.
    fn permute_stack(
        _: ExecToken,
        _: &mut Engines<'_>,
        _: &StackedTensor<R, D, Self>,
        _: &[usize],
        _: &[usize],
    ) -> Result<StackedTensor<R, D, Self>, Error> {
        Err(Error::UnsupportedOnDevice(
            "a stack on this storage has no permute".into(),
        ))
    }

    /// Compact QR of `t`'s current split.
    fn qr_compact(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D, Self>,
    ) -> Result<Qr<Tensor<R, D, Self>>, Error>;

    /// Compact SVD of `t`'s current split.
    #[allow(clippy::type_complexity)]
    fn svd_compact(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D, Self>,
    ) -> Result<Svd<Tensor<R, D, Self>, SpectrumMap<R, D, Self>>, Error>;

    /// [`Tensor::svd_trunc`] of `t`'s matrix view `rows <- cols`.
    fn svd_trunc(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
        truncation: &Truncation,
    ) -> Result<TruncatedSvd<R, D, Self, Self::Spectrum>, Error>
    where
        D: FactorizationScalar,
        R::Mode: TypedTensorTransformDispatch<R, D>
            + TypedTensorRootDispatch<R>
            + TypedTruncationDispatch<R>;

    /// Hermitian eigendecomposition of `t`'s current split.
    #[allow(clippy::type_complexity)]
    fn eigh_full(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D, Self>,
        hermitian_tol: HermitianTol,
    ) -> Result<Eigh<Tensor<R, D, Self>, SpectrumMap<R, D, Self>>, Error>;

    /// [`Tensor::eigh_trunc`] of `t`'s matrix view `rows <- cols`.
    fn eigh_trunc(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
        hermitian_tol: HermitianTol,
        truncation: &Truncation,
    ) -> Result<TruncatedEigh<R, D, Self, Self::Spectrum>, Error>
    where
        D: FactorizationScalar,
        R::Mode: TypedTensorTransformDispatch<R, D>
            + TypedTensorRootDispatch<R>
            + TypedTruncationDispatch<R>;
}

/// The spectrum factor (`s`, `d`) of a decomposition of a
/// `Tensor<R, D, S>`: real, on the same storage.
pub(crate) type SpectrumMap<R, D, S> = Tensor<R, RealOf<D>, <S as FactorExec<R, D>>::Spectrum>;

/// The labelled real spectra of a payload `D`, one per coupled sector.
pub(crate) type RealSpectra<R, D> =
    Vec<SectorSpectrum<<R as TypedSectorAdmission>::Sector, RealOf<D>>>;

/// The factors of a truncated SVD and the truncation decision.
pub(crate) type TruncatedSvd<R, D, S, V> = (
    Svd<Tensor<R, D, S>, Tensor<R, RealOf<D>, V>>,
    TruncatedSelection<R>,
);

/// The factors of a truncated Hermitian eigendecomposition and the truncation
/// decision.
pub(crate) type TruncatedEigh<R, D, S, V> = (
    Eigh<Tensor<R, D, S>, Tensor<R, RealOf<D>, V>>,
    TruncatedSelection<R>,
);

/// The legs a selection of the bond restricts in the vectors before the
/// spectrum (`u`, `v`), the spectrum (`s`, `d`) and the vectors after it
/// (`vh`), in that order: the domain leg (axis `nout`), both legs, the
/// codomain leg. The one cut list of every truncated decomposition; an
/// eigendecomposition has no third factor.
pub(crate) fn bond_legs<R>(
    nout: usize,
    selection: &LegSelection<R>,
) -> [Vec<(usize, &LegSelection<R>)>; 3] {
    [
        vec![(nout, selection)],
        vec![(0, selection), (1, selection)],
        vec![(0, selection)],
    ]
}

/// `vectors` and `spectrum` (`u` and `s`, or `v` and `d`) cut to the
/// [`GradedSpace::find_truncated`] decision on `spectra`, the diagonal of
/// `spectrum`: `restrict_leg` of each on its [`bond_legs`], with the decision
/// itself.
#[allow(clippy::type_complexity)]
pub(crate) fn truncate_bond<R, D, S, V, T>(
    engines: &mut Engines<'_>,
    vectors: &Tensor<R, D, S>,
    spectrum: &Tensor<R, V, T>,
    spectra: &[SectorSpectrum<R::Sector, V>],
    truncation: &Truncation,
) -> Result<(Tensor<R, D, S>, Tensor<R, V, T>, TruncatedSelection<R>), Error>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorRootDispatch<R> + TypedTruncationDispatch<R>,
    S: RestrictExec<R, D>,
    V: SpectrumMagnitude,
    T: RestrictExec<R, V>,
{
    let found = spectrum.domain()[0].find_truncated(spectra, truncation)?;
    let [vector_legs, spectrum_legs, _] = bond_legs(vectors.codomain_rank(), &found.selection);
    let vectors = S::restrict_leg(engines, vectors, &vector_legs)?;
    let spectrum = T::restrict_leg(engines, spectrum, &spectrum_legs)?;
    Ok((vectors, spectrum, found))
}

/// The compact SVD `factors` cut by [`truncate_bond`], `vh` with them.
#[allow(clippy::type_complexity)]
pub(crate) fn truncate_svd<R, D, S, V>(
    engines: &mut Engines<'_>,
    factors: Svd<Tensor<R, D, S>, Tensor<R, RealOf<D>, V>>,
    spectra: &[SectorSpectrum<R::Sector, RealOf<D>>],
    truncation: &Truncation,
) -> Result<TruncatedSvd<R, D, S, V>, Error>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorRootDispatch<R> + TypedTruncationDispatch<R>,
    D: FactorizationScalar,
    S: RestrictExec<R, D>,
    V: RestrictExec<R, RealOf<D>>,
{
    let Svd { u, s, vh } = factors;
    let (u, s, found) = truncate_bond(engines, &u, &s, spectra, truncation)?;
    let [_, _, vh_legs] = bond_legs(0, &found.selection);
    let vh = S::restrict_leg(engines, &vh, &vh_legs)?;
    Ok((Svd { u, s, vh }, found))
}

/// One stage of per-sector products in one batched GEMM: per job,
/// `ops[0](lhs block) · ops[1](rhs block)` overwrites its block of `dst`,
/// every block a dense column-major one of the flat buffers at its job's
/// offset, for each of `members` members `strides` elements apart in `dst`,
/// `lhs` and `rhs`. Callers leave out jobs with an empty extent (their blocks
/// stay as the callers' buffers hold them); with no job no dense call is made.
#[allow(clippy::too_many_arguments)]
pub(super) fn products<D: TensorScalar + symtn_operations::DenseBlockScalar>(
    engine: &mut dyn symtn_dense::Engine,
    executor: &mut (dyn symtn_dense::DenseExecutor + Send),
    (lhs, rhs): (&[D], &[D]),
    ops: [symtn_dense::MatrixOp; 2],
    jobs: &[symtn_dense::DenseGemmBatchJob],
    (members, strides): (usize, [usize; 3]),
    dst: &mut [D],
) -> Result<(), symtn_dense::DenseError> {
    use symtn_dense::{DenseView, DenseViewMut};
    if jobs.is_empty() {
        return Ok(());
    }
    let runs = symtn_dense::strided_batch_runs(jobs);
    let (lhs_len, rhs_len, dst_len) = ([lhs.len()], [rhs.len()], [dst.len()]);
    let lhs = D::dense_read(DenseView::new(lhs, &lhs_len, &[1], 0)?);
    let rhs = D::dense_read(DenseView::new(rhs, &rhs_len, &[1], 0)?);
    let dst = D::dense_write(DenseViewMut::new(dst, &dst_len, &[1], 0)?);
    let (one, zero) = (
        <D as FactorScalar>::from_real(1.0),
        <D as FactorScalar>::from_real(0.0),
    );
    executor.matmul_batch_axpby_into(
        engine,
        dst,
        lhs,
        rhs,
        jobs,
        &runs,
        members,
        strides,
        ops,
        one.dense_scalar(),
        zero.dense_scalar(),
    )
}

/// The kernel of the factorization `O` on one storage, for the operations
/// that are nothing but their routes: `svd_full`, `qr_full`, the LQs, the null
/// spaces and the polar decompositions. A storage without an implementation
/// does not have the method, and the error names `O`.
#[doc(hidden)]
pub trait RoutedExec<R, D, O>: TypedStorage<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: FactorScalar,
    O: RoutedOp,
{
    /// The storage of a real spectrum factor, which only an SVD has.
    type Spectrum: TypedStorage<R, D::Real>;

    /// `O` of `t`'s matrix view `rows <- cols`.
    fn factor(
        engines: &mut Engines<'_>,
        t: &Tensor<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<RoutedOutput<R, D, Self, O>, Error>;
}

/// The result of [`RoutedExec::factor`] on storage `S`.
#[doc(hidden)]
pub type RoutedOutput<R, D, S, O> = <O as RoutedOp>::Output<
    Tensor<R, D, S>,
    Tensor<R, RealOf<D>, <S as RoutedExec<R, D, O>>::Spectrum>,
>;

/// The Host kernels: the payload is factored by the matrix-algebra seam.
macro_rules! host_routed {
    ($($op:ident: |$t:ident, $engines:ident| $factor:expr),+ $(,)?) => {$(
        impl<R, D> RoutedExec<R, D, op::$op> for Vec<D>
        where
            R: TypedSectorAdmission,
            R::Mode: FusionMode<R> + TypedTensorTransformDispatch<R, D>,
            D: FactorizationScalar,
        {
            type Spectrum = Vec<RealOf<D>>;

            fn factor(
                engines: &mut Engines<'_>,
                t: &Tensor<R, D>,
                rows: &[usize],
                cols: &[usize],
            ) -> Result<RoutedOutput<R, D, Self, op::$op>, Error> {
                t.with_leg_roles(engines, rows, cols, |$t, $engines| $factor)
            }
        }
    )+};
}
host_routed! {
    SvdFull: |t, engines| t.factor_svd_full(engines),
    QrFull: |t, engines| t.factor_qr(engines, FactorOp::QrFull, op::QrFull),
    LqCompact: |t, engines| t.factor_lq(engines, FactorOp::LqCompact, op::LqCompact),
    LqFull: |t, engines| t.factor_lq(engines, FactorOp::LqFull, op::LqFull),
    LeftNull: |t, engines| t.factor_null(engines, false),
    RightNull: |t, engines| t.factor_null(engines, true),
    LeftPolar: |t, engines| t.factor_left_polar(engines),
    RightPolar: |t, engines| t.factor_right_polar(engines),
}

impl<R, D> FactorExec<R, D> for Vec<D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + TypedTensorTransformDispatch<R, D>,
    D: FactorizationScalar,
{
    type Spectrum = Vec<RealOf<D>>;

    fn with_factor_view<T>(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D>,
        rows: &[usize],
        cols: &[usize],
        op: impl FnOnce(&Tensor<R, D>, &mut Engines<'_>) -> Result<T, Error>,
    ) -> Result<T, Error>
    where
        D: TensorScalar,
        R::Mode: TypedTensorTransformDispatch<R, D>,
    {
        t.with_leg_roles(engines, rows, cols, op)
    }

    fn permute_stack(
        _: ExecToken,
        engines: &mut Engines<'_>,
        stack: &StackedTensor<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<StackedTensor<R, D, Self>, Error> {
        stack.permuted(engines, rows, cols)
    }

    fn qr_compact(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D>,
    ) -> Result<Qr<Tensor<R, D>>, Error> {
        t.factor_qr(
            engines,
            FactorOp::QrCompact,
            symtn_matrixalgebra::seam::op::QrCompact,
        )
    }

    fn svd_compact(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D>,
    ) -> Result<Svd<Tensor<R, D>, Tensor<R, RealOf<D>>>, Error> {
        t.factor_svd_compact(engines)
    }

    fn svd_trunc(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D>,
        rows: &[usize],
        cols: &[usize],
        truncation: &Truncation,
    ) -> Result<TruncatedSvd<R, D, Self, Self::Spectrum>, Error>
    where
        D: FactorizationScalar,
        R::Mode: TypedTensorTransformDispatch<R, D>
            + TypedTensorRootDispatch<R>
            + TypedTruncationDispatch<R>,
    {
        t.with_leg_roles(engines, rows, cols, |t, engines| {
            let factors = t.factor_svd_compact(engines)?;
            let spectra = factors.s.diagview(&mut *engines)?;
            truncate_svd(engines, factors, &spectra, truncation)
        })
    }

    fn eigh_full(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D>,
        hermitian_tol: HermitianTol,
    ) -> Result<Eigh<Tensor<R, D>, Tensor<R, RealOf<D>>>, Error> {
        t.factor_eigh_full(engines, hermitian_tol)
    }

    fn eigh_trunc(
        _: ExecToken,
        engines: &mut Engines<'_>,
        t: &Tensor<R, D>,
        rows: &[usize],
        cols: &[usize],
        hermitian_tol: HermitianTol,
        truncation: &Truncation,
    ) -> Result<TruncatedEigh<R, D, Self, Self::Spectrum>, Error>
    where
        D: FactorizationScalar,
        R::Mode: TypedTensorTransformDispatch<R, D>
            + TypedTensorRootDispatch<R>
            + TypedTruncationDispatch<R>,
    {
        t.with_leg_roles(engines, rows, cols, |t, engines| {
            let Eigh { d, v } = t.factor_eigh_full(engines, hermitian_tol)?;
            let spectra = d.diagview(&mut *engines)?;
            let (v, d, found) = truncate_bond(engines, &v, &d, &spectra, truncation)?;
            Ok((Eigh { d, v }, found))
        })
    }
}
