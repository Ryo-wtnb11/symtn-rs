use super::*;

mod api;
mod exp_solve;
mod inverse;
mod mode;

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

/// The runtime as the seam's executor lease, the one lease rule of every
/// factorization in both fusion modes: a dense executor is leased
/// only for the dense stage, after preflight, materialization and payload
/// binding, so a compact diagonal or an earlier error never builds an
/// executor.
pub(crate) struct RuntimeDense<'a>(pub(crate) &'a Runtime);

impl symtn_matrixalgebra::seam::ExecutorLease for RuntimeDense<'_> {
    type Executor = dyn symtn_dense::DenseExecutor + Send;

    // Why not `DenseLease::dense`: its signature ties the trait object's
    // lifetime to the borrow, while both arms hold `'static` executors.
    fn run<T>(self, stage: impl FnOnce(&mut Self::Executor) -> T) -> T {
        let mut lease = self.0.lease_dense();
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
) -> Result<symtn_matrixalgebra::seam::FactorSource<'a, R, D>, Error> {
    Ok(match body.data.as_ref() {
        TypedData::Diagonal(spectrum) => symtn_matrixalgebra::seam::FactorSource::Diagonal {
            space: &body.space,
            spectrum,
        },
        TypedData::Dense(data) => symtn_matrixalgebra::seam::FactorSource::Dense(
            BoundDynamicTensorRef::try_new(&body.space, data)?,
        ),
    })
}

impl<R, D> TensorMap<R, D>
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
    ) -> Result<symtn_matrixalgebra::seam::FactorSource<'a, R, D>, Error> {
        let view = match &self.repr {
            TypedTensorRepr::Owned(body) => return owned_factor_source(body),
            TypedTensorRepr::Adjoint(view) => view,
        };
        match op.adjoint_rule() {
            AdjointRule::Parent => Ok(symtn_matrixalgebra::seam::FactorSource::Dense(
                BoundDynamicTensorRef::try_new(&view.parent.space, view.parent_data())
                    .map_err(Error::from)?,
            )),
            AdjointRule::Materialize => {
                let local = local.insert(self.materialized_body_uncached(engines)?);
                Ok(owned_factor_source(local)?)
            }
            AdjointRule::Redirect | AdjointRule::AdjointSeam => Err(internal_layout_error(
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
    fn factor_output(
        &self,
        engines: &mut Engines<'_>,
        output: symtn_matrixalgebra::seam::FactorOutput<R, D>,
    ) -> Result<Self, Error> {
        Ok(match output {
            symtn_matrixalgebra::seam::FactorOutput::Dense(factor) => {
                wrap_factor_on(&self.runtime, factor)
            }
            symtn_matrixalgebra::seam::FactorOutput::Diagonal { space, values } => {
                self.with_spectrum_on(space, values)
            }
            symtn_matrixalgebra::seam::FactorOutput::DenseAdjoint(factor) => {
                wrap_factor_on(&self.runtime, factor)
                    .adjoint(&mut *engines)?
                    .materialized_tensor_uncached(engines)?
            }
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
        let raw = symtn_matrixalgebra::seam::factor::<R::Mode, _, _, _, _>(
            crate::typed::host_engine(engines),
            RuntimeDense(&self.runtime),
            seam_op,
            source,
        )
        .map_err(|error| R::Mode::map_factor_error(EXEC, error))?;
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

    /// The one body of QR: each factor keeps the storage its route produced.
    fn factor_qr<O>(
        &self,
        engines: &mut Engines<'_>,
        op: FactorOp,
        seam_op: O,
    ) -> Result<Qr<Self>, Error>
    where
        D: FactorScalar,
        O: symtn_matrixalgebra::seam::FactorOp<
            R,
            D,
            Output = Qr<symtn_matrixalgebra::seam::FactorOutput<R, D>>,
        >,
    {
        let mut local = None;
        let source = self.factor_input(engines, op, &mut local)?;
        let Qr { q, r } = symtn_matrixalgebra::seam::factor::<R::Mode, _, _, _, _>(
            crate::typed::host_engine(engines),
            RuntimeDense(&self.runtime),
            seam_op,
            source,
        )
        .map_err(|error| R::Mode::map_factor_error(EXEC, error))?;
        Ok(Qr {
            q: self.factor_output(engines, q)?,
            r: self.factor_output(engines, r)?,
        })
    }

    /// The one body of LQ: each factor keeps the storage its route produced.
    /// Under [`AdjointRule::AdjointSeam`] a lazy adjoint's dense parent is
    /// read in place.
    fn factor_lq<O>(
        &self,
        engines: &mut Engines<'_>,
        op: FactorOp,
        seam_op: O,
    ) -> Result<Lq<Self>, Error>
    where
        D: FactorScalar,
        O: symtn_matrixalgebra::seam::FactorOp<
            R,
            D,
            Output = Lq<symtn_matrixalgebra::seam::FactorOutput<R, D>>,
        >,
    {
        let Lq { l, q } = self.seam_factors(engines, op, seam_op)?;
        Ok(Lq {
            l: self.factor_output(engines, l)?,
            q: self.factor_output(engines, q)?,
        })
    }

    /// The one body of the null spaces. Under [`AdjointRule::Redirect`] a
    /// lazy adjoint's null space is the adjoint of `partner` (the opposite
    /// null space) of its parent, detached.
    fn factor_null<O>(
        &self,
        engines: &mut Engines<'_>,
        op: FactorOp,
        partner: impl FnOnce(&Self, &mut Engines<'_>) -> Result<Self, Error>,
        seam_op: O,
    ) -> Result<Self, Error>
    where
        R::Mode: TypedAdjointSpace<R>,
        D: FactorScalar,
        O: symtn_matrixalgebra::seam::FactorOp<
            R,
            D,
            Output = symtn_matrixalgebra::BoundDynFactor<R, D>,
        >,
    {
        if matches!(&self.repr, TypedTensorRepr::Adjoint(_))
            && op.adjoint_rule() == AdjointRule::Redirect
        {
            return self.adjoint_of_parent(engines, partner);
        }
        let mut local = None;
        let source = self.factor_input(engines, op, &mut local)?;
        let factor = symtn_matrixalgebra::seam::factor::<R::Mode, _, _, _, _>(
            crate::typed::host_engine(engines),
            RuntimeDense(&self.runtime),
            seam_op,
            source,
        )
        .map_err(|error| R::Mode::map_factor_error(EXEC, error))?;
        Ok(wrap_factor_on(&self.runtime, factor))
    }

    /// The one body of the left polar decomposition. A lazy adjoint `A^H` is
    /// read in place as the right polar of its parent `A = p wh`: `A^H =
    /// wh^H p`, with `wh^H` detached. A compact diagonal factors directly on
    /// its bond.
    fn factor_left_polar(&self, engines: &mut Engines<'_>) -> Result<LeftPolar<Self>, Error>
    where
        D: FactorizationScalar,
    {
        let LeftPolar { w, p } = self.seam_factors(
            engines,
            FactorOp::LeftPolar,
            symtn_matrixalgebra::seam::op::LeftPolar,
        )?;
        Ok(LeftPolar {
            w: self.factor_output(engines, w)?,
            p: self.factor_output(engines, p)?,
        })
    }

    /// The polar factors of dense `self` with the eigendecomposition of
    /// its `P` from the same SVD, `[w, p, vh, s]` (left) or `[p, wh, vh, s]`
    /// (`right`): `vh` and `s` on `P`'s space, `s` with the singular values
    /// on its diagonal, and `w`, `p` bit for bit [`Self::left_polar`]'s
    /// (`right_polar`'s). What a tracked polar records.
    #[cfg(feature = "autodiff")]
    pub(super) fn polar_eigenbasis(
        &self,
        engines: &mut Engines<'_>,
        right: bool,
    ) -> Result<[Self; 4], Error>
    where
        D: FactorizationScalar,
    {
        let op = if right {
            FactorOp::RightPolar
        } else {
            FactorOp::LeftPolar
        };
        let [a, b, c, d] = self.seam_factors(
            engines,
            op,
            symtn_matrixalgebra::seam::op::PolarEigenbasis { right },
        )?;
        Ok([
            self.factor_output(engines, a)?,
            self.factor_output(engines, b)?,
            self.factor_output(engines, c)?,
            self.factor_output(engines, d)?,
        ])
    }

    /// The one body of the right polar decomposition; see
    /// [`Self::factor_left_polar`].
    fn factor_right_polar(&self, engines: &mut Engines<'_>) -> Result<RightPolar<Self>, Error>
    where
        D: FactorizationScalar,
    {
        let RightPolar { p, wh } = self.seam_factors(
            engines,
            FactorOp::RightPolar,
            symtn_matrixalgebra::seam::op::RightPolar,
        )?;
        Ok(RightPolar {
            p: self.factor_output(engines, p)?,
            wh: self.factor_output(engines, wh)?,
        })
    }

    /// The one body of the Hermitian eigendecomposition: `d` is a compact
    /// diagonal on the spectrum bond `fuse(V)` (`seam::spectrum_bond`).
    fn factor_eigh_full(
        &self,
        engines: &mut Engines<'_>,
        hermitian_tol: HermitianTol,
    ) -> Result<Eigh<Self, TensorMap<R, RealOf<D>>>, Error>
    where
        D: FactorizationScalar,
    {
        let mut local = None;
        let source = self.factor_input(engines, FactorOp::EighFull, &mut local)?;
        let out = symtn_matrixalgebra::seam::factor::<R::Mode, _, _, _, _>(
            crate::typed::host_engine(engines),
            RuntimeDense(&self.runtime),
            symtn_matrixalgebra::seam::op::EighFull { hermitian_tol },
            source,
        )
        .map_err(|error| R::Mode::map_factor_error(EXEC, error))?;
        let (v, mut eigenvalues) = out.into_parts();
        let space = symtn_matrixalgebra::seam::spectrum_bond::<R::Mode, _, _>(
            self.logical_space(),
            &eigenvalues,
        )
        .map_err(|error| R::Mode::map_factor_error(EXEC, error))?;
        Ok(Eigh {
            d: diagonal_factor_on_bound(&self.runtime, space, &mut eigenvalues, |value| value),
            v: wrap_factor_on(&self.runtime, v),
        })
    }

    /// The one body of the general eigendecomposition; complex factors at the
    /// payload's precision, `d` on the spectrum bond as for
    /// [`Self::factor_eigh_full`].
    #[allow(clippy::type_complexity)]
    fn factor_eig_full(
        &self,
        engines: &mut Engines<'_>,
    ) -> Result<Eig<TensorMap<R, <D as FactorScalar>::Eig>>, Error>
    where
        D: AdvancedLinalgScalar,
        <D as FactorScalar>::Eig: TensorScalar,
    {
        let mut local = None;
        let source = self.factor_input(engines, FactorOp::EigFull, &mut local)?;
        let out = symtn_matrixalgebra::seam::factor::<R::Mode, _, _, _, _>(
            crate::typed::host_engine(engines),
            RuntimeDense(&self.runtime),
            symtn_matrixalgebra::seam::op::EigFull,
            source,
        )
        .map_err(|error| R::Mode::map_factor_error(EXEC, error))?;
        let (v, mut eigenvalues) = out.into_parts();
        let space = symtn_matrixalgebra::seam::spectrum_bond::<R::Mode, _, _>(
            self.logical_space(),
            &eigenvalues,
        )
        .map_err(|error| R::Mode::map_factor_error(EXEC, error))?;
        Ok(Eig {
            d: diagonal_factor_on_bound(
                &self.runtime,
                space,
                &mut eigenvalues,
                <<D as FactorScalar>::Eig as FactorScalar>::from_complex64,
            ),
            v: wrap_factor_on(&self.runtime, v),
        })
    }

    /// The factors `seam_op` computes. Under [`AdjointRule::AdjointSeam`] a
    /// lazy adjoint's dense parent is read in place.
    fn seam_factors<O>(
        &self,
        engines: &mut Engines<'_>,
        op: FactorOp,
        seam_op: O,
    ) -> Result<O::Output, Error>
    where
        D: FactorScalar,
        O: symtn_matrixalgebra::seam::FactorOp<R, D>,
    {
        let mut local = None;
        let source = match &self.repr {
            TypedTensorRepr::Adjoint(view) if op.adjoint_rule() == AdjointRule::AdjointSeam => {
                symtn_matrixalgebra::seam::FactorSource::AdjointOf {
                    parent: BoundDynamicTensorRef::try_new(&view.parent.space, view.parent_data())
                        .map_err(Error::from)?,
                }
            }
            _ => self.factor_input(engines, op, &mut local)?,
        };
        symtn_matrixalgebra::seam::factor::<R::Mode, _, _, _, _>(
            crate::typed::host_engine(engines),
            RuntimeDense(&self.runtime),
            seam_op,
            source,
        )
        .map_err(|error| R::Mode::map_factor_error(EXEC, error))
    }

    /// The one body of compact SVD: `s` is a compact diagonal on the fresh
    /// spectrum bond `fuse(V)` (`seam::spectrum_bond`).
    fn factor_svd_compact(
        &self,
        engines: &mut Engines<'_>,
    ) -> Result<Svd<Self, TensorMap<R, RealOf<D>>>, Error>
    where
        D: FactorizationScalar,
    {
        let (u, vh, mut spectrum) = self.seam_factors(
            engines,
            FactorOp::SvdCompact,
            symtn_matrixalgebra::seam::op::SvdCompact,
        )?;
        let space = symtn_matrixalgebra::seam::spectrum_bond::<R::Mode, _, _>(
            self.logical_space(),
            &spectrum,
        )
        .map_err(|error| R::Mode::map_factor_error(EXEC, error))?;
        Ok(Svd {
            u: wrap_factor_on(&self.runtime, u),
            s: diagonal_factor_on_bound(&self.runtime, space, &mut spectrum, |value| value),
            vh: wrap_factor_on(&self.runtime, vh),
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
    ) -> Result<Svd<Self, TensorMap<R, RealOf<D>>>, Error>
    where
        D: FactorizationScalar,
    {
        if self.spectrum().is_some() {
            return self.factor_svd_compact(engines);
        }
        let factors = self.seam_factors(
            engines,
            FactorOp::SvdFull,
            symtn_matrixalgebra::seam::op::SvdFull,
        )?;
        let (u, vh, mut spectrum, row_dimensions, col_dimensions) = factors.into_parts();
        if full_svd_compact_bond(&u, &vh, &spectrum) {
            let space = symtn_matrixalgebra::seam::spectrum_bond::<R::Mode, _, _>(
                self.logical_space(),
                &spectrum,
            )
            .map_err(|error| R::Mode::map_factor_error(EXEC, error))?;
            return Ok(Svd {
                u: wrap_factor_on(&self.runtime, u),
                s: diagonal_factor_on_bound(&self.runtime, space, &mut spectrum, |value| value),
                vh: wrap_factor_on(&self.runtime, vh),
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
            u: wrap_factor_on(&self.runtime, u),
            s: wrap_factor_on(&self.runtime, s),
            vh: wrap_factor_on(&self.runtime, vh),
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
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
        op: impl FnOnce(&TensorMap<R, D, Self>, &mut Engines<'_>) -> Result<T, Error>,
    ) -> Result<T, Error>
    where
        D: TensorScalar,
        R::Mode: TypedTensorTransformDispatch<R, D>;

    /// Compact QR of `t`'s current split.
    fn qr_compact(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
    ) -> Result<Qr<TensorMap<R, D, Self>>, Error>;

    /// Compact SVD of `t`'s current split.
    #[allow(clippy::type_complexity)]
    fn svd_compact(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
    ) -> Result<Svd<TensorMap<R, D, Self>, SpectrumMap<R, D, Self>>, Error>;

    /// [`TensorMap::svd_trunc`] of `t`'s matrix view `rows <- cols`.
    fn svd_trunc(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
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
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
        hermitian_tol: HermitianTol,
    ) -> Result<Eigh<TensorMap<R, D, Self>, SpectrumMap<R, D, Self>>, Error>;

    /// [`EighFullPlan::execute`]'s solve of every member of `source` into
    /// `buffers` (allocated when `None`) and `workspace`'s sorted spectra,
    /// after the plan checked the workspace and the source signature.
    fn eigh_full_stack(
        engines: &mut Engines<'_>,
        _: ExecToken,
        plan: &EighFullPlan<R, D, Self>,
        source: &StackedTensorMap<R, D, Self>,
        buffers: &mut Option<super::batched::StackPair<R, D, Self>>,
        workspace: &mut EighFullWorkspace<R, D, Self>,
    ) -> Result<(), BatchError>
    where
        R: MultiplicityFreeRigidSymbols + CheckedFusionAlgebra + SectorCodec;
}

/// The spectrum factor (`s`, `d`) of a decomposition of a
/// `TensorMap<R, D, S>`: real, on the same storage.
pub(crate) type SpectrumMap<R, D, S> = TensorMap<R, RealOf<D>, <S as FactorExec<R, D>>::Spectrum>;

/// The labelled real spectra of a payload `D`, one per coupled sector.
pub(crate) type RealSpectra<R, D> =
    Vec<SectorSpectrum<<R as TypedSectorAdmission>::Sector, RealOf<D>>>;

/// The factors of a truncated SVD and the truncation decision.
pub(crate) type TruncatedSvd<R, D, S, V> = (
    Svd<TensorMap<R, D, S>, TensorMap<R, RealOf<D>, V>>,
    TruncatedSelection<R>,
);

/// The legs of `u`, `s` and `vh` (in that order) a selection of the compact
/// bond restricts: `u`'s domain leg (axis `u_nout`), both legs of `s`, `vh`'s
/// codomain leg. The one cut list of every truncated SVD: eager
/// [`truncate_svd`], and the tracked op's record and executor.
pub(crate) fn svd_bond_legs<R>(
    u_nout: usize,
    selection: &LegSelection<R>,
) -> [Vec<(usize, &LegSelection<R>)>; 3] {
    [
        vec![(u_nout, selection)],
        vec![(0, selection), (1, selection)],
        vec![(0, selection)],
    ]
}

/// `factors` cut to the [`GradedSpace::find_truncated`] decision on their
/// spectrum `spectra`: `restrict_leg` of each factor on its
/// [`svd_bond_legs`], with the decision itself.
#[allow(clippy::type_complexity)]
pub(crate) fn truncate_svd<R, D, S, V>(
    engines: &mut Engines<'_>,
    factors: Svd<TensorMap<R, D, S>, TensorMap<R, RealOf<D>, V>>,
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
    let found = s.domain()[0].find_truncated(spectra, truncation)?;
    let [u_legs, s_legs, vh_legs] = svd_bond_legs(u.codomain_rank(), &found.selection);
    let kept = Svd {
        u: S::restrict_leg(engines, EXEC, &u, &u_legs)?,
        s: V::restrict_leg(engines, EXEC, &s, &s_legs)?,
        vh: S::restrict_leg(engines, EXEC, &vh, &vh_legs)?,
    };
    Ok((kept, found))
}

/// The compact LQ kernel of one storage: the Host payload is factored by the
/// matrix-algebra seam, and a tracked one records the same factorization for
/// differentiation. LQ has no device route, so device storage does not
/// implement it.
#[doc(hidden)]
pub trait LqExec<R, D>: TypedStorage<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
{
    /// [`TensorMap::lq_compact`] of `t`'s matrix view `rows <- cols`.
    fn lq_compact(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Lq<TensorMap<R, D, Self>>, Error>;
}

impl<R, D> LqExec<R, D> for Vec<D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + TypedAdjointSpace<R> + TypedTensorTransformDispatch<R, D>,
    D: FactorizationScalar,
{
    fn lq_compact(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Lq<TensorMap<R, D>>, Error> {
        t.with_leg_roles(engines, rows, cols, |t, engines| {
            t.factor_lq(
                engines,
                FactorOp::LqCompact,
                symtn_matrixalgebra::seam::op::LqCompact,
            )
        })
    }
}

/// The polar kernels of one storage: the Host payload is factored by the
/// matrix-algebra seam, and a tracked one records the same factorization for
/// differentiation. Polar has no device route, so device storage does not
/// implement it.
#[doc(hidden)]
pub trait PolarExec<R, D>: TypedStorage<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
{
    /// [`TensorMap::left_polar`] of `t`'s matrix view `rows <- cols`.
    fn left_polar(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<LeftPolar<TensorMap<R, D, Self>>, Error>;

    /// [`TensorMap::right_polar`] of `t`'s matrix view `rows <- cols`.
    fn right_polar(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D, Self>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<RightPolar<TensorMap<R, D, Self>>, Error>;
}

impl<R, D> PolarExec<R, D> for Vec<D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + TypedTensorTransformDispatch<R, D>,
    D: FactorizationScalar,
{
    fn left_polar(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<LeftPolar<TensorMap<R, D>>, Error> {
        t.with_leg_roles(engines, rows, cols, |t, engines| {
            t.factor_left_polar(engines)
        })
    }

    fn right_polar(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<RightPolar<TensorMap<R, D>>, Error> {
        t.with_leg_roles(engines, rows, cols, |t, engines| {
            t.factor_right_polar(engines)
        })
    }
}

impl<R, D> FactorExec<R, D> for Vec<D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + TypedTensorTransformDispatch<R, D>,
    D: FactorizationScalar,
{
    type Spectrum = Vec<RealOf<D>>;

    fn with_factor_view<T>(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D>,
        rows: &[usize],
        cols: &[usize],
        op: impl FnOnce(&TensorMap<R, D>, &mut Engines<'_>) -> Result<T, Error>,
    ) -> Result<T, Error>
    where
        D: TensorScalar,
        R::Mode: TypedTensorTransformDispatch<R, D>,
    {
        t.with_leg_roles(engines, rows, cols, op)
    }

    fn qr_compact(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D>,
    ) -> Result<Qr<TensorMap<R, D>>, Error> {
        t.factor_qr(
            engines,
            FactorOp::QrCompact,
            symtn_matrixalgebra::seam::op::QrCompact,
        )
    }

    fn svd_compact(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D>,
    ) -> Result<Svd<TensorMap<R, D>, TensorMap<R, RealOf<D>>>, Error> {
        t.factor_svd_compact(engines)
    }

    fn svd_trunc(
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D>,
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
        engines: &mut Engines<'_>,
        _: ExecToken,
        t: &TensorMap<R, D>,
        hermitian_tol: HermitianTol,
    ) -> Result<Eigh<TensorMap<R, D>, TensorMap<R, RealOf<D>>>, Error> {
        t.factor_eigh_full(engines, hermitian_tol)
    }

    fn eigh_full_stack(
        engines: &mut Engines<'_>,
        _: ExecToken,
        plan: &EighFullPlan<R, D>,
        source: &StackedTensorMap<R, D>,
        buffers: &mut Option<super::batched::StackPair<R, D, Self>>,
        workspace: &mut EighFullWorkspace<R, D>,
    ) -> Result<(), BatchError>
    where
        R: MultiplicityFreeRigidSymbols + CheckedFusionAlgebra + SectorCodec,
    {
        plan.run_host(engines, source, buffers, &mut workspace.sorted)
    }
}
