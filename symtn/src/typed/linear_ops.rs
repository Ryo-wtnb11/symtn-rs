use super::*;
use symtn_operations::host_pool::{vector_region, Exec};
use symtn_operations::host_vector;

// The `re`/`im` gates are law checks (`re(t) + i·im(t)` rebuilds `t`).
// TensorKit's real-input
// branches (`real(t) = t`, `imag(t) = zerovector(t)` for a real scalartype)
// are statically unrepresentable here: these methods exist on complex
// tensors only, and `to_c64().real()` covers the round trip.
impl<R, T> TensorMap<R, num_complex::Complex<T>>
where
    T: TensorScalar,
    num_complex::Complex<T>: TensorScalar,
{
    /// The element-wise real part, as a real tensor map of the same
    /// precision on the same spaces (TensorKit `Base.real`: blockwise
    /// element-wise, result scalartype real).
    ///
    /// A compact spectrum maps spectrum-to-spectrum and stays compact. A cold
    /// lazy adjoint uses an operation-local payload for the `O(stored_len)`
    /// output; the logical space is shared.
    ///
    /// # Errors
    ///
    /// The materialization of a lazy adjoint input can fail on the engine.
    pub fn real(&self, cx: &mut (impl ExecContext + ?Sized)) -> Result<TensorMap<R, T>, Error> {
        self.map_parts(&mut cx.engines(), |value| value.re)
    }

    /// The element-wise imaginary part, as a real tensor map of the same
    /// precision on the same spaces (TensorKit `Base.imag`).
    ///
    /// A compact spectrum maps spectrum-to-spectrum and stays compact. A cold
    /// lazy adjoint uses an operation-local payload for the `O(stored_len)`
    /// output; the logical space is shared.
    ///
    /// # Errors
    ///
    /// As [`Self::real`].
    pub fn imag(&self, cx: &mut (impl ExecContext + ?Sized)) -> Result<TensorMap<R, T>, Error> {
        self.map_parts(&mut cx.engines(), |value| value.im)
    }

    /// The shared owned-input route of [`Self::real`] / [`Self::imag`].
    fn map_parts(
        &self,
        engines: &mut Engines<'_>,
        part: impl Fn(num_complex::Complex<T>) -> T,
    ) -> Result<TensorMap<R, T>, Error> {
        admit_host_engine(engines)?;
        let source = self.materialized_body_uncached(engines)?;
        let body = match source.data.as_ref() {
            TypedData::Dense(data) => TypedTensorBody::dense(
                source.space.clone(),
                data.iter().map(|&value| part(value)).collect(),
            ),
            TypedData::Diagonal(spectrum) => {
                TypedTensorBody::diagonal(source.space.clone(), map_spectrum_dtype(spectrum, part))
            }
        };
        Ok(TensorMap {
            repr: owned_repr(body),
        })
    }
}

#[allow(private_bounds)]
impl<R, D, S> TensorMap<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: TypedAdjointSpace<R>,
    D: TensorScalar,
    S: ElementwiseExec<R, D>,
{
    /// Returns the linear combination
    /// `x.axpby(alpha, &y, beta) == alpha * x + beta * y` on the operands'
    /// common tensor space, where `x` is the receiver.
    ///
    /// The name is BLAS `axpby`: each coefficient sits next to the operand it
    /// multiplies. [`Self::add`] and [`Self::sub`] take no coefficients.
    /// There is no `add` with coefficients because VectorInterface's
    /// `add(y, x, α, β)` computes `β·y + α·x`, binding them the other way
    /// round; a ported call would compile and silently swap them.
    ///
    /// Both operands must share exactly the same tensor space and
    /// block layout. Two compact diagonal inputs stay compact. A mixed
    /// compact/dense pair allocates only the dense result. Two lazy adjoints
    /// give the lazy adjoint `adjoint(conj(alpha) * x' + conj(beta) * y')` of
    /// their parents' combination, so only the parent-sized sum is allocated;
    /// one lazy operand is read in its logical orientation without filling its
    /// cache. A zero coefficient drops its operand, NaN and Inf included
    /// (TensorKit's `add`); signed-zero bits are storage-local.
    ///
    /// Returns `SpaceMismatch` (unequal spaces or block layouts) before
    /// producing a result. See [`Self::norm`] for a runnable example.
    ///
    /// # CUDA storage
    ///
    /// The same rule, through one body for every representation:
    /// each nonzero-coefficient operand is read by one strided `dot_general`
    /// per stored block, an owned operand as one packed block and a lazy one
    /// from its parent's blocks, conjugating, with its coefficient as
    /// the descriptor scale. Nothing is materialized and nothing crosses the
    /// host boundary except the output's zero initialization.
    ///
    /// ```compile_fail,E0061
    /// use symtn::sector::U1;
    /// use symtn::TensorMap;
    ///
    /// fn coefficients(engine: &mut symtn::CpuEngine, x: &TensorMap<U1, f64>) {
    ///     let _ = x.add(engine, x, 1.0, 2.0);
    /// }
    /// ```
    pub fn axpby(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        alpha: D,
        y: &TensorMap<R, D, S>,
        beta: D,
    ) -> Result<Self, Error> {
        let engines = &mut cx.engines();
        self.axpby_impl(engines, alpha, y, beta)
    }

    /// `self + other`, both on the same tensor space; [`Self::axpby`] takes
    /// coefficients.
    ///
    /// Result storage, cost and errors are those of `axpby` with coefficients
    /// 1 and 1. The coefficients are numbers that multiply the entries, so a
    /// complex entry with an infinite or NaN part can also get a NaN in its
    /// other part, where a plain sum would not.
    ///
    /// ```
    /// use symtn::sector::{charge, U1};
    /// use symtn::{CpuEngine, GradedSpace, TensorMap};
    ///
    /// let engine = &mut CpuEngine::serial();
    /// let v = GradedSpace::new(U1, [(charge(0), 1), (charge(1), 1)])?;
    /// let diag = |x, y| [(charge(0), vec![x]), (charge(1), vec![y])];
    /// let a = TensorMap::<_, f64>::diagonal(engine, &v, diag(3.0, 5.0))?;
    /// let b = TensorMap::<_, f64>::diagonal(engine, &v, diag(1.0, 2.0))?;
    /// assert_eq!(a.add(engine, &b)?.tr(engine)?, 11.0);
    /// assert_eq!(a.sub(engine, &b)?.tr(engine)?, 5.0);
    /// # Ok::<(), symtn::Error>(())
    /// ```
    pub fn add(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        other: &TensorMap<R, D, S>,
    ) -> Result<Self, Error> {
        self.axpby(cx, D::from_real(1.0), other, D::from_real(1.0))
    }

    /// `self - other`, both on the same tensor space; [`Self::axpby`] takes
    /// coefficients.
    ///
    /// Result storage, cost and errors are those of `axpby` with coefficients
    /// 1 and -1. The coefficients are numbers that multiply the entries, so a
    /// complex entry with an infinite or NaN part can also get a NaN in its
    /// other part, where a plain difference would not. See [`Self::add`] for a
    /// runnable example.
    pub fn sub(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        other: &TensorMap<R, D, S>,
    ) -> Result<Self, Error> {
        self.axpby(cx, D::from_real(1.0), other, D::from_real(-1.0))
    }

    fn axpby_impl(
        &self,
        engines: &mut Engines<'_>,
        alpha: D,
        y: &TensorMap<R, D, S>,
        beta: D,
    ) -> Result<Self, Error> {
        self.axpby_checked(engines, alpha, y, beta)
    }

    /// The one body of [`Self::axpby`].
    fn axpby_checked(
        &self,
        engines: &mut Engines<'_>,
        alpha: D,
        other: &Self,
        beta: D,
    ) -> Result<Self, Error> {
        require_same_space(self, other)?;
        if let (Some(x), Some(y)) = (S::as_host(EXEC, self), S::as_host(EXEC, other)) {
            if x.spectrum().is_some() || y.spectrum().is_some() {
                admit_host_engine(engines)?;
            }
            if let Some(sum) = x.compact_axpby(alpha, y, beta)? {
                return S::from_host(EXEC, sum);
            }
        }
        if let (TypedTensorRepr::Adjoint(x), TypedTensorRepr::Adjoint(y)) =
            (&self.repr, &other.repr)
        {
            // `alpha A^H + beta B^H == (conj(alpha) A + conj(beta) B)^H`.
            let sum = x.parent_tensor().axpby_checked(
                engines,
                FactorScalar::adjoint(alpha),
                &y.parent_tensor(),
                FactorScalar::adjoint(beta),
            )?;
            return sum.lazy_adjoint_on(&x.adjoint);
        }
        S::combine(engines, self, alpha, Some((other, beta)))
    }

    /// Returns `factor * self`: `factor` a payload scalar, or on tracked
    /// storage a tracked scalar of the payload dtype; a
    /// tracked scalar of another dtype goes through `AdScalar::convert` first.
    ///
    /// Compact diagonal storage stays compact. A dense lazy adjoint remains
    /// lazy by scaling its parent with the conjugated factor, so no receiver
    /// materialization is cached. A zero factor gives exact zeros whatever
    /// `self` holds (TensorKit's `scale(x, 0)`); signed-zero bits are
    /// storage-local.
    pub fn scale(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        factor: impl ScaleFactor<R, D, S>,
    ) -> Result<Self, Error> {
        let engines = &mut cx.engines();
        factor.scale_tensor(engines, self)
    }

    fn scale_impl(&self, engines: &mut Engines<'_>, factor: D) -> Result<Self, Error> {
        if let Some(spectrum) = self.spectrum() {
            admit_host_engine(engines)?;
            return Ok(self.with_spectrum(
                spectrum
                    .iter()
                    .map(|entry| symtn_matrixalgebra::SectorSpectrum {
                        sector: entry.sector,
                        values: entry
                            .values
                            .iter()
                            .map(|&value| scale_value(value, factor))
                            .collect(),
                    })
                    .collect(),
            ));
        }
        if let TypedTensorRepr::Adjoint(view) = &self.repr {
            let parent = view
                .parent_tensor()
                .scale(&mut *engines, FactorScalar::adjoint(factor))?;
            return parent.lazy_adjoint_on(&view.adjoint);
        }
        S::combine(engines, self, factor, None)
    }

    /// `destination = alpha * self + beta * destination`: BLAS `axpby`,
    /// TensorKit `add!(ty, tx, α, β)`, in place on the destination's dense
    /// payload.
    ///
    /// Each element is `scale(destination, beta) + scale(self, alpha)` with
    /// VectorInterface's strong zero, in one pass: `beta == 0` does not let a
    /// NaN in `destination` through, and `alpha == 0` does not read `self`.
    /// A lazy-adjoint `self` is read in its logical orientation without
    /// filling its cache; a compact diagonal `self` is added onto the
    /// diagonal after `destination` is scaled.
    ///
    /// For an owned dense or compact `self`, on a team engine whose dispatch
    /// cost the payload pays for, the pass over `destination` is split across
    /// the engine's team; each element is computed by the
    /// same expression either way, so the result is bitwise independent of
    /// the engine's width.
    ///
    /// # CUDA storage
    ///
    /// One region move over the whole payload: an in-place copy for
    /// `alpha = 1`, `beta = 0`, otherwise one `dot_general` with `alpha` as its
    /// descriptor scale and `beta` in its epilogue. A lazy-adjoint `self` is
    /// read from its parent with one conjugating strided `dot_general` per
    /// block. No payload is uploaded or downloaded. The scalar templates its
    /// regions read (the one-element `1` of a `dot_general`, the one-element
    /// zero of a zero-scale fill, and the zero template of a zero-scale
    /// scaling) are uploaded, each one H2D and one device allocation, by the
    /// first call on an engine that needs them; the engine keeps them
    /// ([`crate::scratch`]) for later calls. A payload of another device or engine returns
    /// [`Error::PlacementMismatch`] before any upload.
    ///
    /// # Errors
    ///
    /// `SpaceMismatch` when the two tensors live
    /// on different spaces or block layouts;
    /// [`Error::UnsupportedDestination`] when `destination` is a lazy adjoint
    /// or a compact diagonal; [`Error::DestinationShared`] when `destination`
    /// aliases `self` or shares its storage with a clone. TensorKit checks the destination space before the kernel, so
    /// every destination error precedes a storage capability error.
    ///
    /// # Failure
    ///
    /// A validation or capability error leaves `destination` bit-identical:
    /// every check completes before the first write. On failure after
    /// validation (a backend or other execution error) the destination's
    /// contents are unspecified, while its space and block structure stay
    /// intact.
    ///
    /// ```
    /// use symtn::sector::{charge, U1};
    /// use symtn::{Dest, Error, GradedSpace, TensorMap};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let v = GradedSpace::new(U1, [(charge(0), 2)])?;
    /// let x: TensorMap<_, f64> = TensorMap::rand_with_seed(engine, [&v], [&v], 1)?;
    /// let mut y = x.zeros_like(engine)?;
    /// x.axpby_into(engine, Dest::scaled(&mut y, 2.0, 0.0))?;
    /// assert_eq!(y.dense_data()?, x.scale(engine, 2.0)?.dense_data()?);
    ///
    /// // A clone shares the payload, so it is not a valid destination.
    /// let shared = y.clone();
    /// assert_eq!(x.axpby_into(engine, Dest::accumulate(&mut y)), Err(Error::DestinationShared));
    /// drop(shared);
    /// # Ok::<(), symtn::Error>(())
    /// ```
    pub fn axpby_into(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        destination: Dest<'_, Self, D>,
    ) -> Result<(), Error> {
        let (destination, alpha, beta) = destination.into_parts();
        let engines = &mut cx.engines();
        self.axpby_into_impl(engines, destination, alpha, beta)
    }

    fn axpby_into_impl(
        &self,
        engines: &mut Engines<'_>,
        destination: &mut Self,
        alpha: D,
        beta: D,
    ) -> Result<(), Error> {
        axpby_into_checked(engines, self, destination, alpha, beta)
    }
}

impl<R, D, S> TensorMap<R, D, S> {
    /// `adjoint(self)` for an owned dense result whose adjoint space is
    /// already known: the elementwise redirects through a lazy parent keep
    /// the parent's space, so the operand's space pair is the result's,
    /// with no adjoint-space query.
    pub(super) fn lazy_adjoint_on(
        self,
        adjoint: &symtn_tensors::LazyAdjointSpace<R>,
    ) -> Result<Self, Error> {
        let TypedTensorRepr::Owned(parent) = self.repr else {
            return Err(internal_layout_error(
                "an elementwise parent result is owned",
            ));
        };
        Ok(Self {
            repr: TypedTensorRepr::Adjoint(Arc::new(TypedAdjointView::new(
                parent,
                adjoint.clone(),
            ))),
        })
    }
}

impl<R, D> TensorMap<R, D>
where
    D: TensorScalar,
{
    /// The compact arms of [`TensorMap::axpby`]: `None` unless an operand is
    /// a compact diagonal. Equal spaces are checked by the caller.
    fn compact_axpby(&self, alpha: D, other: &Self, beta: D) -> Result<Option<Self>, Error> {
        let (lhs, rhs) = (self.spectrum(), other.spectrum());
        if lhs.is_none() && rhs.is_none() {
            return Ok(None);
        }
        let sum = match (lhs, rhs) {
            (None, None) => return Ok(None),
            // A lazy adjoint against a spectrum: the oriented sum of the
            // lazy operand, then the spectrum added onto its diagonal.
            (Some(spectrum), None) if matches!(&other.repr, TypedTensorRepr::Adjoint(_)) => {
                self.with_data(lazy_plus_spectrum(other, beta, spectrum, alpha)?)
            }
            (None, Some(spectrum)) if matches!(&self.repr, TypedTensorRepr::Adjoint(_)) => {
                self.with_data(lazy_plus_spectrum(self, alpha, spectrum, beta)?)
            }
            // Two spectra on one bond space: the sum is diagonal too.
            (Some(lhs), Some(rhs)) => {
                if lhs.len() != rhs.len() {
                    return Err(spectra_disagree());
                }
                let sum = lhs
                    .iter()
                    .zip(rhs)
                    .map(|(left, right)| {
                        if left.sector != right.sector || left.values.len() != right.values.len() {
                            return Err(spectra_disagree());
                        }
                        Ok(symtn_matrixalgebra::SectorSpectrum {
                            sector: left.sector,
                            values: left
                                .values
                                .iter()
                                .zip(&right.values)
                                .map(|(&x, &y)| scale_value(x, alpha) + scale_value(y, beta))
                                .collect(),
                        })
                    })
                    .collect::<Result<Vec<_>, Error>>()?;
                self.with_spectrum(sum)
            }
            // Mixed: the result is dense, but the *diagonal operand* is never
            // materialized to get there — the one O(n²) buffer this needs is
            // the owned result, which scatters the spectrum onto its own
            // diagonal. Materializing first would allocate a second.
            (Some(diagonal), None) => self.with_data(scatter_spectrum(
                self.logical_space().space(),
                other
                    .owned_body()
                    .expect("owned add input")
                    .materialized_dense_data()
                    .as_ref(),
                beta,
                diagonal,
                alpha,
            )?),
            (None, Some(diagonal)) => self.with_data(scatter_spectrum(
                self.logical_space().space(),
                self.owned_body()
                    .expect("owned add input")
                    .materialized_dense_data()
                    .as_ref(),
                alpha,
                diagonal,
                beta,
            )?),
        };
        Ok(Some(sum))
    }
}

/// `factor * lazy + diagonal_factor * spectrum` as a dense payload on the
/// lazy operand's logical space.
fn lazy_plus_spectrum<R, D: TensorScalar>(
    lazy: &TensorMap<R, D>,
    factor: D,
    spectrum: &[symtn_matrixalgebra::SectorSpectrum<D>],
    diagonal_factor: D,
) -> Result<Vec<D>, Error> {
    let (operand, dense) = lazy.fusion_operand_and_data();
    let mut data = symtn_tensors::oriented_fusion_add_owned(
        lazy.logical_space().space().structure(),
        symtn_core::AllRegions,
        operand,
        &[(&dense[..], symtn_core::AllRegions)],
        operand,
        &[(&dense[..], symtn_core::AllRegions)],
        factor,
        D::from_real(0.0),
    )?;
    add_spectrum_into(
        lazy.logical_space().space(),
        &mut data,
        spectrum,
        diagonal_factor,
    )?;
    Ok(data)
}

/// The elementwise kernels for one storage.
///
/// [`TensorMap::scale`], [`TensorMap::zeros_like`], [`TensorMap::axpby`]
/// and [`TensorMap::axpby_into`] own admission, the compact arms and the
/// lazy-adjoint redirects; each calls exactly one of these kernels last,
/// after every no-write check. A storage without a kernel for an operand
/// representation returns [`Error::UnsupportedOnDevice`] there.
#[doc(hidden)]
pub(crate) trait ElementwiseExec<R, D>: TypedStorage<R, D> {
    /// A fresh exact-zero dense payload on an owned dense `t`'s space.
    fn zeros(
        engines: &mut Engines<'_>,
        t: &TensorMap<R, D, Self>,
    ) -> Result<TensorMap<R, D, Self>, Error>;

    /// `alpha * x + beta * y`, or `alpha * x` without `y`, as a fresh owned
    /// dense result on `x`'s logical space. The operands are dense, share
    /// one space, and at most one is a lazy adjoint; `x` alone
    /// is owned.
    fn combine(
        engines: &mut Engines<'_>,
        x: &TensorMap<R, D, Self>,
        alpha: D,
        y: Option<(&TensorMap<R, D, Self>, D)>,
    ) -> Result<TensorMap<R, D, Self>, Error>;

    /// `destination = alpha * x + beta * destination` into an admitted
    /// destination: same space, owned dense, unaliased, unique.
    fn axpby_into(
        engines: &mut Engines<'_>,
        x: &TensorMap<R, D, Self>,
        destination: &mut TensorMap<R, D, Self>,
        alpha: D,
        beta: D,
    ) -> Result<(), Error>;
}

impl<R, D: TensorScalar> ElementwiseExec<R, D> for Vec<D> {
    fn zeros(engines: &mut Engines<'_>, t: &TensorMap<R, D>) -> Result<TensorMap<R, D>, Error> {
        admit_host_engine(engines)?;
        let len = t
            .owned_body()
            .expect("owned zero input")
            .materialized_dense_data()
            .as_ref()
            .len();
        Ok(t.with_data(super::placed_zeros(engines, len, || {
            symtn_tensors::zeroed_payload(len)
        })?))
    }

    fn combine(
        engines: &mut Engines<'_>,
        x: &TensorMap<R, D>,
        alpha: D,
        y: Option<(&TensorMap<R, D>, D)>,
    ) -> Result<TensorMap<R, D>, Error> {
        admit_host_engine(engines)?;
        let Some((y, beta)) = y else {
            let data = x
                .owned_body()
                .expect("owned scale input")
                .materialized_dense_data();
            return Ok(x.with_data(host_combine(
                crate::typed::host_engine(engines),
                &data,
                alpha,
                None,
            )?));
        };
        if matches!(&x.repr, TypedTensorRepr::Adjoint(_))
            || matches!(&y.repr, TypedTensorRepr::Adjoint(_))
        {
            let (lhs, lhs_data) = x.fusion_operand_and_data();
            let (rhs, rhs_data) = y.fusion_operand_and_data();
            return Ok(x.with_data(symtn_tensors::oriented_fusion_add_owned(
                x.logical_space().space().structure(),
                symtn_core::AllRegions,
                lhs,
                &[(&lhs_data[..], symtn_core::AllRegions)],
                rhs,
                &[(&rhs_data[..], symtn_core::AllRegions)],
                alpha,
                beta,
            )?));
        }
        let lhs = x
            .owned_body()
            .expect("owned add input")
            .materialized_dense_data();
        let rhs = y
            .owned_body()
            .expect("owned add input")
            .materialized_dense_data();
        Ok(x.with_data(host_combine(
            crate::typed::host_engine(engines),
            &lhs,
            alpha,
            Some((&rhs, beta)),
        )?))
    }

    fn axpby_into(
        engines: &mut Engines<'_>,
        x: &TensorMap<R, D>,
        destination: &mut TensorMap<R, D>,
        alpha: D,
        beta: D,
    ) -> Result<(), Error> {
        admit_host_engine(engines)?;
        let TypedTensorRepr::Owned(destination_body) = &mut destination.repr else {
            return Err(internal_layout_error("ordinary destination checked above"));
        };
        let destination_data = Arc::get_mut(destination_body)
            .and_then(|body| Arc::get_mut(&mut body.data))
            .ok_or_else(|| internal_layout_error("unique destination checked above"))?;
        let TypedData::Dense(destination_data) = destination_data else {
            return Err(internal_layout_error("dense destination checked above"));
        };
        match &x.repr {
            TypedTensorRepr::Owned(body) => match body.data.as_ref() {
                TypedData::Dense(source) => {
                    if source.len() != destination_data.len() {
                        return Err(internal_layout_error(
                            "tensors have different dense payload lengths",
                        ));
                    }
                    vector_region(crate::typed::host_engine(engines), source.len(), |exec| {
                        axpby_slice(destination_data, source, alpha, beta, exec)
                    })??;
                }
                TypedData::Diagonal(spectrum) => {
                    let len = destination_data.len();
                    vector_region(crate::typed::host_engine(engines), len, |exec| {
                        scale_slice(destination_data, beta, exec)
                    })??;
                    add_spectrum_into(
                        x.logical_space().space(),
                        destination_data,
                        spectrum,
                        alpha,
                    )?;
                }
            },
            TypedTensorRepr::Adjoint(_) => {
                let (operand, source) = x.fusion_operand_and_data();
                let mut axpby = |exec: symtn_operations::host_pool::Exec<'_>| {
                    symtn_tensors::oriented_fusion_axpby_into(
                        exec,
                        x.logical_space().space().structure(),
                        symtn_core::AllRegions,
                        destination_data,
                        operand,
                        &[(&source[..], symtn_core::AllRegions)],
                        alpha,
                        beta,
                    )
                };
                // Why a token only for a plain copy: `alpha = 1, beta = 0`
                // is the one action whose strided kernel (a copy plan) can
                // fork; every other action runs on the calling thread, and
                // the engine was admitted above. Why not `vector_region`:
                // a permuted copy plan prices itself above the Copy row by
                // its runs, a rate only strided computes, so a Copy-row gate
                // would skip forks the plan takes.
                if alpha.is_one() && beta.is_zero() {
                    symtn_operations::host_pool::region(
                        crate::typed::host_engine(engines),
                        symtn_operations::host_pool::HostPoolSite::Strided,
                        axpby,
                    )??;
                } else {
                    axpby(symtn_operations::host_pool::Exec::serial())?;
                }
            }
        }
        Ok(())
    }
}

/// `alpha * lhs`, or `alpha * lhs + beta * rhs`, as a fresh Host buffer on
/// the engine's team when the payload pays for it: the owned dense kernel
/// of [`ElementwiseExec::combine`] on a Host payload or a Host part.
pub(super) fn host_combine<D: TensorScalar>(
    engine: &mut dyn Engine,
    lhs: &[D],
    alpha: D,
    rhs: Option<(&[D], D)>,
) -> Result<Vec<D>, Error> {
    let Some((rhs, beta)) = rhs else {
        return Ok(vector_region(engine, lhs.len(), |exec| {
            if exec.is_serial() {
                Ok(if alpha.is_zero() {
                    vec![D::zero() * alpha; lhs.len()]
                } else {
                    lhs.iter().map(|&value| alpha * value).collect()
                })
            } else if alpha.is_zero() {
                host_vector::fill_owned(lhs.len(), D::zero() * alpha, exec)
            } else {
                host_vector::map_owned(lhs, move |value| alpha * value, exec)
            }
        })??);
    };
    let combine = move |x: D, y: D| scale_value(x, alpha) + scale_value(y, beta);
    Ok(vector_region(engine, lhs.len(), |exec| {
        if exec.is_serial() {
            Ok(lhs.iter().zip(rhs).map(|(&x, &y)| combine(x, y)).collect())
        } else {
            host_vector::zip_owned(lhs, rhs, combine, exec)
        }
    })??)
}

/// `dst[i] = scale_value(dst[i], beta) + scale_value(src[i], alpha)`, bit for
/// bit, with the coefficient tests made once per call rather than per
/// element. A zero `beta` never reads `dst` (a NaN there is discarded) and a
/// zero `alpha` never reads `src`.
///
/// Why the exact-one arm still multiplies, by the constant one: a numeric
/// `β = 1` is BLAS `axpby` in TensorKit, and `(1+0i) * (inf+1i)` has a NaN
/// imaginary part, so the multiply cannot be skipped; the constant only lets
/// the compiler drop the multiplies that are exact. The arm takes a `beta`
/// whose bits are the constant's, so `1 - 0i` stays on the general arm and
/// keeps its zero signs.
pub(super) fn axpby_slice<D: TensorScalar>(
    dst: &mut [D],
    src: &[D],
    alpha: D,
    beta: D,
    exec: Exec<'_>,
) -> Result<(), Error> {
    fn each<D: TensorScalar>(
        dst: &mut [D],
        src: &[D],
        f: impl Fn(D, D) -> D + Send + Sync,
        exec: Exec<'_>,
    ) -> Result<(), Error> {
        if exec.is_serial() {
            for (value, &source) in dst.iter_mut().zip(src) {
                *value = f(*value, source);
            }
            return Ok(());
        }
        Ok(host_vector::map_into(
            dst,
            src,
            move |value, source| *value = f(*value, source),
            exec,
        )?)
    }
    let (zero_alpha, zero_beta) = (D::zero() * alpha, D::zero() * beta);
    match (alpha.is_zero(), beta.is_zero()) {
        (true, true) => update(dst, move |_| zero_beta + zero_alpha, exec),
        (true, false) => update(dst, move |value| beta * value + zero_alpha, exec),
        (false, true) => each(dst, src, move |_, source| zero_beta + alpha * source, exec),
        (false, false) if beta.is_exact_one() => {
            let one = D::one();
            each(
                dst,
                src,
                move |value, source| one * value + alpha * source,
                exec,
            )
        }
        (false, false) => each(
            dst,
            src,
            move |value, source| beta * value + alpha * source,
            exec,
        ),
    }
}

/// `dst[i] = f(dst[i])`: on the calling thread for a serial token, split
/// across the token otherwise; the bits do not depend on which.
fn update<D: TensorScalar>(
    dst: &mut [D],
    f: impl Fn(D) -> D + Send + Sync,
    exec: Exec<'_>,
) -> Result<(), Error> {
    if exec.is_serial() {
        dst.iter_mut().for_each(|value| *value = f(*value));
        return Ok(());
    }
    Ok(host_vector::map_in_place(
        dst,
        move |value| *value = f(*value),
        exec,
    )?)
}

/// `dst = factor * dst` with VectorInterface's strong zero: a zero factor
/// writes `0 * factor` without reading `dst`.
fn scale_slice<D: TensorScalar>(dst: &mut [D], factor: D, exec: Exec<'_>) -> Result<(), Error> {
    if factor.is_zero() {
        let zero = D::zero() * factor;
        update(dst, move |_| zero, exec)
    } else {
        update(dst, move |value| factor * value, exec)
    }
}

impl<R, D> TensorMap<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: TypedAdjointSpace<R>,
    D: TensorScalar,
{
    /// `self = factor * self` in place, VectorInterface `scale!(t, α)`, on
    /// the receiver's own storage: a dense payload element by element, a
    /// compact diagonal on its stored values (it stays compact, TensorKit's
    /// `scale!` over a `DiagonalTensorMap`'s blocks), and a lazy adjoint on
    /// its parent with the conjugated factor (it stays lazy, as
    /// [`Self::scale`] does). Nothing is allocated.
    ///
    /// # Errors
    ///
    /// [`Error::DestinationShared`] when the receiver shares its storage
    /// with another handle (a shallow `Clone`, or the parent of a lazy
    /// adjoint): writing it would change that handle too, and replacing it
    /// would silently allocate, so the call does neither and leaves the
    /// receiver unchanged. The scaling itself cannot fail.
    ///
    /// ```
    /// use symtn::sector::{charge, U1};
    /// use symtn::{Error, GradedSpace, TensorMap};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let v = GradedSpace::new(U1, [(charge(0), 2)])?;
    /// let mut t: TensorMap<_, f64> = TensorMap::rand_with_seed(engine, [&v], [&v], 1)?;
    /// let expected = t.scale(engine, 2.0)?;
    /// t.scale_in_place(engine, 2.0)?;
    /// assert_eq!(t.dense_data()?, expected.dense_data()?);
    ///
    /// let shared = t.clone();
    /// assert_eq!(t.scale_in_place(engine, 2.0), Err(Error::DestinationShared));
    /// drop(shared);
    /// # Ok::<(), symtn::Error>(())
    /// ```
    pub fn scale_in_place(
        &mut self,
        cx: &mut (impl ExecContext + ?Sized),
        factor: D,
    ) -> Result<(), Error> {
        let engines = &mut cx.engines();
        self.scale_in_place_impl(engines, factor)
    }

    fn scale_in_place_impl(&mut self, engines: &mut Engines<'_>, factor: D) -> Result<(), Error> {
        admit_host_engine(engines)?;
        let (body, factor) = match &mut self.repr {
            TypedTensorRepr::Owned(body) => (Arc::get_mut(body), factor),
            TypedTensorRepr::Adjoint(view) => (
                Arc::get_mut(view).and_then(|view| Arc::get_mut(&mut view.parent)),
                FactorScalar::adjoint(factor),
            ),
        };
        let data = body
            .and_then(|body| Arc::get_mut(&mut body.data))
            .ok_or(Error::DestinationShared)?;
        match data {
            TypedData::Dense(data) => {
                let len = data.len();
                vector_region(crate::typed::host_engine(engines), len, |exec| {
                    scale_slice(data, factor, exec)
                })
                .map_err(Error::from)??;
            }
            TypedData::Diagonal(spectrum) => {
                for entry in spectrum.iter_mut() {
                    scale_slice(&mut entry.values, factor, Exec::serial())?;
                }
            }
        }
        Ok(())
    }
}

/// The destination's space against the operation result's, as TensorKit
/// compares `space(tdst)`; the same error as [`unique_dense_destination`]'s
/// space check, for routes that compare the space before their other checks.
pub(super) fn require_destination_space(
    destination: &DynamicFusionMapSpace,
    expected: &DynamicFusionMapSpace,
) -> Result<(), Error> {
    if destination != expected {
        return Err(Error::from(symtn_tensors::OperationError::SpaceMismatch {
            message: "destination fusion space or block layout does not match the operation result",
        }));
    }
    Ok(())
}

/// The destination checks a `*_into` shares on every placement, in one
/// order: [`destination_precheck`], the result's space and block layout,
/// then [`destination_postcheck`].
pub(super) fn unique_dense_destination<'d, R, D, S>(
    destination: &'d TensorMap<R, D, S>,
    input: &Arc<TypedData<D, S>>,
    expected: &DynamicFusionMapSpace,
) -> Result<&'d S, Error>
where
    S: TensorStorage<D>,
{
    destination_precheck(destination, input)?;
    require_destination_space(destination.logical_space().space(), expected)?;
    destination_postcheck(destination, expected.required_len())
}

/// The destination checks before its space: owned dense storage, then no
/// alias of the input payload.
pub(super) fn destination_precheck<R, D, S>(
    destination: &TensorMap<R, D, S>,
    input: &Arc<TypedData<D, S>>,
) -> Result<(), Error> {
    batched::dense_payload(destination)
        .map_err(|representation| Error::UnsupportedDestination { representation })?;
    if Arc::ptr_eq(&destination.storage_body().data, input) {
        return Err(Error::DestinationShared);
    }
    Ok(())
}

/// The destination checks after its space: the exact `required` length, then
/// unique ownership. The caller ran [`destination_precheck`].
pub(super) fn destination_postcheck<R, D, S>(
    destination: &TensorMap<R, D, S>,
    required: usize,
) -> Result<&S, Error>
where
    S: TensorStorage<D>,
{
    let TypedTensorRepr::Owned(body) = &destination.repr else {
        return Err(internal_layout_error("ordinary destination checked above"));
    };
    let TypedData::Dense(data) = body.data.as_ref() else {
        return Err(internal_layout_error("dense destination checked above"));
    };
    if data.len() != required {
        return Err(internal_layout_error(
            "destination storage length does not match required length",
        ));
    }
    if Arc::strong_count(body) != 1 || Arc::strong_count(&body.data) != 1 {
        return Err(Error::DestinationShared);
    }
    Ok(data)
}

/// [`destination_postcheck`] against the destination's own space, then the
/// stored payload to write.
pub(super) fn destination_storage_mut<R, D, S>(
    destination: &mut TensorMap<R, D, S>,
) -> Result<&mut S, Error>
where
    S: TensorStorage<D>,
{
    destination_postcheck(
        destination,
        destination.logical_space().space().required_len(),
    )?;
    let TypedTensorRepr::Owned(body) = &mut destination.repr else {
        return Err(internal_layout_error("ordinary destination checked above"));
    };
    match Arc::get_mut(body).and_then(|body| Arc::get_mut(&mut body.data)) {
        Some(TypedData::Dense(data)) => Ok(data),
        _ => Err(internal_layout_error(
            "unique dense destination checked above",
        )),
    }
}

/// [`destination_storage_mut`] of a host destination, as a slice.
pub(super) fn destination_slice<R, D>(
    destination: &mut TensorMap<R, D>,
) -> Result<&mut [D], Error> {
    destination_storage_mut(destination).map(Vec::as_mut_slice)
}

/// `DynamicFusionMapSpace: PartialEq` covers the
/// hom space, the codomain/domain split and the block structure, which is
/// exactly what makes an element-wise combination meaningful.
pub(super) fn require_same_space<R, D, S>(
    a: &TensorMap<R, D, S>,
    b: &TensorMap<R, D, S>,
) -> Result<(), Error> {
    if a.logical_space().space() != b.logical_space().space() {
        return Err(Error::from(symtn_tensors::OperationError::SpaceMismatch {
            message: "tensors live on different spaces or block layouts",
        }));
    }
    Ok(())
}

/// The one body of [`TensorMap::axpby_into`], shared with the empty-pair
/// `trace_pairs_into`: the TensorKit order (space, then the
/// destination checks) before the one storage kernel.
pub(super) fn axpby_into_checked<R, D, S>(
    engines: &mut Engines<'_>,
    x: &TensorMap<R, D, S>,
    destination: &mut TensorMap<R, D, S>,
    alpha: D,
    beta: D,
) -> Result<(), Error>
where
    S: ElementwiseExec<R, D>,
{
    require_same_space(x, destination)?;
    unique_dense_destination(
        destination,
        &x.storage_body().data,
        x.logical_space().space(),
    )?;
    S::axpby_into(engines, x, destination, alpha, beta)
}

/// What [`TensorMap::scale`] multiplies by: a payload scalar `D` on every
/// storage, and, with the `autodiff` feature, a tracked `&AdScalar<D>` on
/// tracked storage, whose derivative reaches the scalar too.
pub trait ScaleFactor<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: TypedTensorModeDispatch<R>,
{
    /// `self * t`.
    ///
    /// # Errors
    ///
    /// As [`TensorMap::scale`].
    fn scale_tensor(
        self,
        engines: &mut Engines<'_>,
        t: &TensorMap<R, D, S>,
    ) -> Result<TensorMap<R, D, S>, Error>;
}

impl<R, D, S> ScaleFactor<R, D, S> for D
where
    R: TypedSectorAdmission,
    R::Mode: TypedAdjointSpace<R>,
    D: TensorScalar,
    S: ElementwiseExec<R, D>,
{
    fn scale_tensor(
        self,
        engines: &mut Engines<'_>,
        t: &TensorMap<R, D, S>,
    ) -> Result<TensorMap<R, D, S>, Error> {
        t.scale_impl(engines, self)
    }
}
