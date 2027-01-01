use super::*;

/// A [`Factor`] with a destination form: its provider workspace query and
/// its initialized-destination entry.
pub(crate) trait FactorInto: Factor {
    /// Nonzero for a composite job, the provider's factorization followed by
    /// the products of [`Self::geometries`], each a stage the lane model
    /// prices on its own; distinct per composite op, it tags the job's grant
    /// key. Zero for a single-stage factorization.
    const COMPOSITE: u64 = 0;

    /// A composite job's stages for one `m x n` item of scalar `T`: its
    /// factorization's tlinalg (total, payback) estimates and the weighted
    /// work of each product of [`Self::geometries`] (zero for an absent
    /// one); `None` for a single-stage factorization.
    fn stage_works<T: tlinalg::FaerScalar>(_m: usize, _n: usize) -> Option<([f64; 2], [f64; 2])> {
        None
    }

    /// tlinalg's workspace bytes for `batch` items of `dims` on `exec`: none
    /// for a provider entry that allocates its own.
    fn workspace<T: Scalar>(
        _dims: [usize; 2],
        _batch: usize,
        _exec: &Exec<'_>,
    ) -> tlinalg::Result<usize> {
        Ok(0)
    }

    /// The typed scratch elements one input needs: the factors it stages
    /// before writing its destinations, such as the provider-shaped factors
    /// under [`FactorPlacement::Adjoint`].
    fn scratch_len<T: Scalar>(
        _dims: [usize; 2],
        _batch: usize,
        _placement: FactorPlacement,
    ) -> usize {
        0
    }

    /// The real scratch elements one input needs: a spectrum it consumes
    /// instead of writing it to a destination.
    fn spectrum_len(_dims: [usize; 2], _batch: usize) -> usize {
        0
    }

    /// The Householder coefficients one input needs (the capacity of the
    /// lane's reused coefficient `Vec`).
    fn coeff_len(_dims: [usize; 2], _batch: usize) -> usize {
        0
    }

    /// Writes the outputs of an input with a zero extent, whose solve is
    /// skipped; most factorizations have nothing to write.
    fn empty_into<T: Scalar>(_dims: [usize; 2], _outputs: &mut [Option<DenseWrite<'_>>; 3]) {}

    /// The refusal of an input of matrix extents `dims` beyond the provider's
    /// own (a polar direction), checked after the rank and squareness and
    /// before the zero-extent shortcut.
    fn admit(_dims: [usize; 2]) -> Result<(), DenseError> {
        Ok(())
    }

    /// The geometries of the products one nonempty input of `dims`
    /// composes, whose plans are resolved before the lanes; a provider-only
    /// factorization has none.
    fn geometries(_dims: [usize; 2]) -> Result<[Option<Geometry>; 2], DenseError> {
        Ok([None, None])
    }

    /// Solves one input into the validated `dest`, with the plans of
    /// [`Self::geometries`] at `T`.
    #[allow(clippy::too_many_arguments)]
    fn factor_into<T: Scalar>(
        raw: RawStridedRef<'_, T>,
        dims: [usize; 2],
        batch: usize,
        dest: &mut FactorDest<'_>,
        workspace: &mut [MaybeUninit<u8>],
        scratch: &mut [T],
        spectrum: &mut [<T as Element>::Spectrum],
        coeff: &mut Vec<T>,
        plans: &Plans,
        exec: &mut Exec<'_>,
    ) -> Result<(), JobError>;
}

/// The resolved product plans of one job ([`FactorInto::geometries`]).
pub(crate) type Plans = [Option<Arc<ErasedPlan>>; 2];

/// Why one destination job failed: the delivered outcome tags a provider or
/// product failure as [`FactorFailure::Solver`] and an output check as
/// [`FactorFailure::Output`].
#[derive(Debug)]
pub(crate) enum JobError {
    /// The provider's factorization.
    Provider(tlinalg::Error),
    /// A product of the job's composition.
    Gemm(DenseError),
    /// A check of the job's outputs.
    Output(DenseError),
}

impl JobError {
    /// The delivered failure of an input of `shape` under `F`.
    pub(super) fn into_failure<F: Factor>(self, shape: &[usize]) -> FactorFailure {
        match self {
            Self::Provider(err) => FactorFailure::Solver(F::provider_failure(err, shape)),
            Self::Gemm(err) => FactorFailure::Solver(err),
            Self::Output(err) => FactorFailure::Output(err),
        }
    }
}

impl From<tlinalg::Error> for JobError {
    fn from(error: tlinalg::Error) -> Self {
        Self::Provider(error)
    }
}

fn slot<'b, T: Scalar>(output: &'b mut Option<DenseWrite<'_>>) -> &'b mut [T] {
    output
        .as_mut()
        .and_then(<T as Element>::compact)
        .expect("validation checked the destination dtype")
}

fn spectrum<'b, T: Scalar>(
    output: &'b mut Option<DenseWrite<'_>>,
) -> &'b mut [<T as TensorScalar>::Real] {
    output
        .as_mut()
        .and_then(T::spectrum_slot)
        .expect("validation checked the destination dtype")
}

/// The payload of a general eigendecomposition's output.
fn eig_slot<'b, T: Scalar>(output: &'b mut Option<DenseWrite<'_>>) -> &'b mut [T::EigScalar] {
    output
        .as_mut()
        .and_then(<T::EigScalar as Element>::compact)
        .expect("validation checked the destination dtype")
}

impl FactorInto for Qr {
    fn workspace<T: Scalar>(
        [m, n]: [usize; 2],
        batch: usize,
        exec: &Exec<'_>,
    ) -> tlinalg::Result<usize> {
        tlinalg::qr::qr_workspace::<T>(m, n, batch, exec)
    }

    fn scratch_len<T: Scalar>(
        [m, n]: [usize; 2],
        batch: usize,
        placement: FactorPlacement,
    ) -> usize {
        match placement {
            FactorPlacement::AsComputed => 0,
            FactorPlacement::Adjoint => (m + n) * m.min(n) * batch,
        }
    }

    fn factor_into<T: Scalar>(
        raw: RawStridedRef<'_, T>,
        [m, n]: [usize; 2],
        batch: usize,
        dest: &mut FactorDest<'_>,
        workspace: &mut [MaybeUninit<u8>],
        scratch: &mut [T],
        _: &mut [<T as Element>::Spectrum],
        _: &mut Vec<T>,
        _: &Plans,
        exec: &mut Exec<'_>,
    ) -> Result<(), JobError> {
        let placement = dest.placement();
        let [first, second, _] = &mut dest.outputs;
        match placement {
            FactorPlacement::AsComputed => Ok(tlinalg::qr::qr_into_init(
                Self::OP,
                raw,
                slot::<T>(first),
                slot::<T>(second),
                workspace,
                exec,
            )?),
            FactorPlacement::Adjoint => {
                let k = m.min(n);
                let (q, rest) = scratch.split_at_mut(m * k * batch);
                let r = &mut rest[..k * n * batch];
                tlinalg::qr::qr_into_init(Self::OP, raw, q, r, workspace, exec)?;
                adjoint_items(r, k, n, slot::<T>(first));
                adjoint_items(q, m, k, slot::<T>(second));
                Ok(())
            }
        }
    }
}

impl FactorInto for Lq {
    fn workspace<T: Scalar>(
        [m, n]: [usize; 2],
        batch: usize,
        exec: &Exec<'_>,
    ) -> tlinalg::Result<usize> {
        tlinalg::qr::qr_workspace::<T>(n, m, batch, exec)
    }

    fn scratch_len<T: Scalar>([m, n]: [usize; 2], batch: usize, _: FactorPlacement) -> usize {
        (n + m) * m.min(n) * batch
    }

    // `raw` is the transposed read `X^T` (`n x m`): its QR `Q' R'` lands in
    // the lane scratch, and one plain transpose pass writes `L = R'^T` and
    // `Q = Q'^T`. Why not conjugate: this is the QR of `X^T`, not of `X^H`,
    // so an adjoint would give the factors of `conj(X)`.
    fn factor_into<T: Scalar>(
        raw: RawStridedRef<'_, T>,
        [m, n]: [usize; 2],
        batch: usize,
        dest: &mut FactorDest<'_>,
        workspace: &mut [MaybeUninit<u8>],
        scratch: &mut [T],
        _: &mut [<T as Element>::Spectrum],
        _: &mut Vec<T>,
        _: &Plans,
        exec: &mut Exec<'_>,
    ) -> Result<(), JobError> {
        let [first, second, _] = &mut dest.outputs;
        let k = m.min(n);
        let (q, rest) = scratch.split_at_mut(n * k * batch);
        let r = &mut rest[..k * m * batch];
        tlinalg::qr::qr_into_init(Self::OP, raw, q, r, workspace, exec)?;
        map_transposed_items(r, k, m, slot::<T>(first), |value| value);
        map_transposed_items(q, n, k, slot::<T>(second), |value| value);
        Ok(())
    }
}

impl FactorInto for QrFull {
    fn workspace<T: Scalar>(
        dims @ [m, n]: [usize; 2],
        batch: usize,
        exec: &Exec<'_>,
    ) -> tlinalg::Result<usize> {
        if m <= n {
            return Qr::workspace::<T>(dims, batch, exec);
        }
        householder::apply_reflectors_workspace::<T>(reflector_shape(m, n, m), batch, false, exec)
    }

    fn coeff_len([m, n]: [usize; 2], batch: usize) -> usize {
        if m <= n {
            0
        } else {
            n * batch
        }
    }

    // `[m, 0]`: `Q = I_m`, `R` empty.
    fn empty_into<T: Scalar>([m, _]: [usize; 2], outputs: &mut [Option<DenseWrite<'_>>; 3]) {
        identity_columns(slot::<T>(&mut outputs[0]), m, m, 0);
    }

    // `m <= n`: the compact QR's destinations are the full ones. Otherwise
    // the input is copied once into `r`, factored there in place, and its
    // reflectors applied to `q = I_m`; `R` is the factor's upper trapezoid.
    fn factor_into<T: Scalar>(
        raw: RawStridedRef<'_, T>,
        [m, n]: [usize; 2],
        batch: usize,
        dest: &mut FactorDest<'_>,
        workspace: &mut [MaybeUninit<u8>],
        scratch: &mut [T],
        _: &mut [<T as Element>::Spectrum],
        coeff: &mut Vec<T>,
        _: &Plans,
        exec: &mut Exec<'_>,
    ) -> Result<(), JobError> {
        if m <= n {
            return Qr::factor_into::<T>(
                raw,
                [m, n],
                batch,
                dest,
                workspace,
                scratch,
                &mut [],
                coeff,
                &[None, None],
                exec,
            );
        }
        let [first, second, _] = &mut dest.outputs;
        let (q, r) = (slot::<T>(first), slot::<T>(second));
        compact_copy(raw, r);
        householder_into(r, [m, n], batch, coeff, q, 0, workspace, exec)?;
        zero_below_diagonal(r, m, n);
        Ok(())
    }
}

impl FactorInto for QrNull {
    fn workspace<T: Scalar>(
        [m, n]: [usize; 2],
        batch: usize,
        exec: &Exec<'_>,
    ) -> tlinalg::Result<usize> {
        let null = m - m.min(n);
        householder::apply_reflectors_workspace::<T>(
            reflector_shape(m, n, null),
            batch,
            false,
            exec,
        )
    }

    fn scratch_len<T: Scalar>([m, n]: [usize; 2], batch: usize, _: FactorPlacement) -> usize {
        if m > n {
            m * n * batch
        } else {
            0
        }
    }

    fn coeff_len([m, n]: [usize; 2], batch: usize) -> usize {
        if m > n {
            n * batch
        } else {
            0
        }
    }

    // `[m, 0]`: every direction is null, `N = I_m`.
    fn empty_into<T: Scalar>([m, n]: [usize; 2], outputs: &mut [Option<DenseWrite<'_>>; 3]) {
        let null = m - m.min(n);
        identity_columns(slot::<T>(&mut outputs[0]), m, null, m - null);
    }

    // The input is copied once into the lane scratch and factored there;
    // the reflectors go straight onto `n = [0; I_{m-k}]`, so only the final
    // `m x (m - k)` basis is written.
    fn factor_into<T: Scalar>(
        raw: RawStridedRef<'_, T>,
        [m, n]: [usize; 2],
        batch: usize,
        dest: &mut FactorDest<'_>,
        workspace: &mut [MaybeUninit<u8>],
        scratch: &mut [T],
        _: &mut [<T as Element>::Spectrum],
        coeff: &mut Vec<T>,
        _: &Plans,
        exec: &mut Exec<'_>,
    ) -> Result<(), JobError> {
        if m <= n {
            return Ok(());
        }
        let state = &mut scratch[..m * n * batch];
        compact_copy(raw, state);
        let basis = slot::<T>(&mut dest.outputs[0]);
        Ok(householder_into(
            state,
            [m, n],
            batch,
            coeff,
            basis,
            n,
            workspace,
            exec,
        )?)
    }
}

impl<const FULL: bool> FactorInto for SvdJob<FULL> {
    fn workspace<T: Scalar>(
        [m, n]: [usize; 2],
        batch: usize,
        exec: &Exec<'_>,
    ) -> tlinalg::Result<usize> {
        tlinalg::svd::svd_workspace::<T>(m, n, FULL, batch, exec)
    }

    fn scratch_len<T: Scalar>(
        [m, n]: [usize; 2],
        batch: usize,
        placement: FactorPlacement,
    ) -> usize {
        let [u_cols, v_rows] = Self::vector_dims(m, n);
        match placement {
            FactorPlacement::AsComputed => 0,
            FactorPlacement::Adjoint => (m * u_cols + v_rows * n) * batch,
        }
    }

    // Full: identity `U` and `Vh` (either placement, each square).
    fn empty_into<T: Scalar>(_: [usize; 2], outputs: &mut [Option<DenseWrite<'_>>; 3]) {
        if !FULL {
            return;
        }
        for index in [0, 2] {
            let dim = outputs[index]
                .as_ref()
                .map_or(0, |output| output.shape()[0]);
            identity_columns(slot::<T>(&mut outputs[index]), dim, dim, 0);
        }
    }

    fn factor_into<T: Scalar>(
        raw: RawStridedRef<'_, T>,
        [m, n]: [usize; 2],
        batch: usize,
        dest: &mut FactorDest<'_>,
        workspace: &mut [MaybeUninit<u8>],
        scratch: &mut [T],
        _: &mut [<T as Element>::Spectrum],
        _: &mut Vec<T>,
        _: &Plans,
        exec: &mut Exec<'_>,
    ) -> Result<(), JobError> {
        let placement = dest.placement();
        let [first, values, third] = &mut dest.outputs;
        let s = spectrum::<T>(values);
        match placement {
            FactorPlacement::AsComputed => {
                let (u, vt) = (slot::<T>(first), slot::<T>(third));
                Ok(tlinalg::svd::svd_into_init(
                    Self::OP,
                    raw,
                    FULL,
                    u,
                    s,
                    vt,
                    workspace,
                    exec,
                )?)
            }
            FactorPlacement::Adjoint => {
                let [u_cols, v_rows] = Self::vector_dims(m, n);
                let (u, rest) = scratch.split_at_mut(m * u_cols * batch);
                let vt = &mut rest[..v_rows * n * batch];
                tlinalg::svd::svd_into_init(Self::OP, raw, FULL, u, s, vt, workspace, exec)?;
                adjoint_items(vt, v_rows, n, slot::<T>(first));
                adjoint_items(u, m, u_cols, slot::<T>(third));
                Ok(())
            }
        }
    }
}

impl FactorInto for Eigh {
    fn workspace<T: Scalar>(
        [n, _]: [usize; 2],
        batch: usize,
        exec: &Exec<'_>,
    ) -> tlinalg::Result<usize> {
        tlinalg::eigh::eigh_workspace::<T>(n, true, batch, exec)
    }

    fn factor_into<T: Scalar>(
        raw: RawStridedRef<'_, T>,
        _: [usize; 2],
        _: usize,
        dest: &mut FactorDest<'_>,
        workspace: &mut [MaybeUninit<u8>],
        _: &mut [T],
        _: &mut [<T as Element>::Spectrum],
        _: &mut Vec<T>,
        _: &Plans,
        exec: &mut Exec<'_>,
    ) -> Result<(), JobError> {
        let [values, second, _] = &mut dest.outputs;
        let (w, vectors) = (spectrum::<T>(values), slot::<T>(second));
        Ok(tlinalg::eigh::eigh_into_init(
            Self::OP,
            raw,
            w,
            vectors,
            workspace,
            exec,
        )?)
    }
}

impl FactorInto for EighVals {
    fn workspace<T: Scalar>(
        [n, _]: [usize; 2],
        batch: usize,
        exec: &Exec<'_>,
    ) -> tlinalg::Result<usize> {
        tlinalg::eigh::eigh_values_workspace::<T>(n, batch, exec)
    }

    fn factor_into<T: Scalar>(
        raw: RawStridedRef<'_, T>,
        _: [usize; 2],
        _: usize,
        dest: &mut FactorDest<'_>,
        workspace: &mut [MaybeUninit<u8>],
        _: &mut [T],
        _: &mut [<T as Element>::Spectrum],
        _: &mut Vec<T>,
        _: &Plans,
        exec: &mut Exec<'_>,
    ) -> Result<(), JobError> {
        let values = spectrum::<T>(&mut dest.outputs[0]);
        Ok(tlinalg::eigh::eigh_values_into_init(
            Self::OP,
            raw,
            values,
            workspace,
            exec,
        )?)
    }
}

impl FactorInto for SvdVals {
    fn workspace<T: Scalar>(
        [m, n]: [usize; 2],
        batch: usize,
        exec: &Exec<'_>,
    ) -> tlinalg::Result<usize> {
        tlinalg::svd::svd_values_workspace::<T>(m, n, batch, exec)
    }

    fn factor_into<T: Scalar>(
        raw: RawStridedRef<'_, T>,
        _: [usize; 2],
        _: usize,
        dest: &mut FactorDest<'_>,
        workspace: &mut [MaybeUninit<u8>],
        _: &mut [T],
        _: &mut [<T as Element>::Spectrum],
        _: &mut Vec<T>,
        _: &Plans,
        exec: &mut Exec<'_>,
    ) -> Result<(), JobError> {
        let values = spectrum::<T>(&mut dest.outputs[0]);
        Ok(tlinalg::svd::svd_values_into_init(
            Self::OP,
            raw,
            values,
            workspace,
            exec,
        )?)
    }
}

// Why the destination forms of `EigVals` and `Eig` copy: tlinalg has only
// `MaybeUninit` destinations for them, and lending an initialized slab as one
// would need `unsafe`. The copy is one pass over the outputs; the owned form
// publishes the same `Vec`s.

impl FactorInto for EigVals {
    fn factor_into<T: Scalar>(
        raw: RawStridedRef<'_, T>,
        _: [usize; 2],
        _: usize,
        dest: &mut FactorDest<'_>,
        _: &mut [MaybeUninit<u8>],
        _: &mut [T],
        _: &mut [<T as Element>::Spectrum],
        _: &mut Vec<T>,
        _: &Plans,
        exec: &mut Exec<'_>,
    ) -> Result<(), JobError> {
        let values = Self::solve::<T>(raw, exec)?;
        eig_slot::<T>(&mut dest.outputs[0]).copy_from_slice(&values);
        Ok(())
    }
}

impl FactorInto for Eig {
    fn factor_into<T: Scalar>(
        raw: RawStridedRef<'_, T>,
        [n, _]: [usize; 2],
        batch: usize,
        dest: &mut FactorDest<'_>,
        _: &mut [MaybeUninit<u8>],
        _: &mut [T],
        _: &mut [<T as Element>::Spectrum],
        _: &mut Vec<T>,
        _: &Plans,
        exec: &mut Exec<'_>,
    ) -> Result<(), JobError> {
        let (values, vectors) = Self::solve::<T>(raw, n, batch, exec)?;
        eig_slot::<T>(&mut dest.outputs[0]).copy_from_slice(&values);
        eig_slot::<T>(&mut dest.outputs[1]).copy_from_slice(&vectors);
        Ok(())
    }
}

impl<const LEFT: bool> FactorInto for Polar<LEFT> {
    const COMPOSITE: u64 = if LEFT { 2 } else { 3 };

    // The compact SVD, `W = U Vh` (`m k n`) and `P` (`n k n` left, `m k m`
    // right), as `geometries` lays them out.
    fn stage_works<T: tlinalg::FaerScalar>(m: usize, n: usize) -> Option<([f64; 2], [f64; 2])> {
        let svd = Svd::estimates::<T>(m, n);
        let (m, n) = (m as f64, n as f64);
        let (k, order) = (m.min(n), if LEFT { n } else { m });
        Some((
            svd,
            [
                T::COMPLEX_WEIGHT * (m * k * n),
                T::COMPLEX_WEIGHT * (order * order * k),
            ],
        ))
    }

    fn workspace<T: Scalar>(
        [m, n]: [usize; 2],
        batch: usize,
        exec: &Exec<'_>,
    ) -> tlinalg::Result<usize> {
        tlinalg::svd::svd_workspace::<T>(m, n, false, batch, exec)
    }

    // `U` and `Vh` of the SVD.
    fn scratch_len<T: Scalar>([m, n]: [usize; 2], batch: usize, _: FactorPlacement) -> usize {
        (m + n) * m.min(n) * batch
    }

    // `S` of the SVD.
    fn spectrum_len([m, n]: [usize; 2], batch: usize) -> usize {
        m.min(n) * batch
    }

    fn admit(dims: [usize; 2]) -> Result<(), DenseError> {
        polar_direction(LEFT, dims)
    }

    // `W = U Vh`, then `P = X^H X` with `X = sqrt(S) Vh` (left, `n x n`) or
    // `P = X X^H` with `X = U sqrt(S)` (right, `m x m`); the adjoint operand
    // is the factor itself read transposed and conjugated.
    fn geometries([m, n]: [usize; 2]) -> Result<[Option<Geometry>; 2], DenseError> {
        let k = m.min(n);
        let job = |rows, contracted, cols| DenseGemmBatchJob {
            dst_offset: 0,
            lhs_offset: 0,
            rhs_offset: 0,
            rows,
            contracted,
            cols,
        };
        let w = Geometry::new(&job(m, k, n), [MatrixOp::Identity; 2])?;
        let p = if LEFT {
            Geometry::new(&job(n, k, n), [MatrixOp::Adjoint, MatrixOp::Identity])?
        } else {
            Geometry::new(&job(m, k, m), [MatrixOp::Identity, MatrixOp::Adjoint])?
        };
        Ok([Some(w), Some(p)])
    }

    // The products read the scaled factor in lane scratch only after `W`
    // and the eigenbasis read it unscaled; the destinations receive `W`,
    // `P` and, when requested, `P`'s eigenbasis.
    fn factor_into<T: Scalar>(
        raw: RawStridedRef<'_, T>,
        [m, n]: [usize; 2],
        batch: usize,
        dest: &mut FactorDest<'_>,
        workspace: &mut [MaybeUninit<u8>],
        scratch: &mut [T],
        spectrum: &mut [<T as Element>::Spectrum],
        _: &mut Vec<T>,
        plans: &Plans,
        exec: &mut Exec<'_>,
    ) -> Result<(), JobError> {
        let k = m.min(n);
        let (u, rest) = scratch.split_at_mut(m * k * batch);
        let vh = &mut rest[..k * n * batch];
        let s = &mut spectrum[..k * batch];
        tlinalg::svd::svd_into_init(Self::OP, raw, false, u, s, vh, workspace, exec)?;
        let [Some(w_plan), Some(p_plan)] = plans else {
            unreachable!("the batch resolved every admitted job's plans")
        };
        let [first, second, _] = &mut dest.outputs;
        let (w, p) = if LEFT {
            (first, second)
        } else {
            (second, first)
        };
        let (w, p) = (slot::<T>(w), slot::<T>(p));
        for item in 0..batch {
            let (u, vh) = (&u[item * m * k..][..m * k], &vh[item * k * n..][..k * n]);
            product(|| {
                T::gemm(
                    w_plan.as_ref(),
                    exec,
                    u,
                    vh,
                    &mut w[item * m * n..][..m * n],
                )
            })
            .map_err(JobError::Gemm)?;
        }
        // `P = Vh^H S Vh` (left) or `U S U^H` (right): `Vh`, or `U^H`, and `S`.
        if let Extra::Eigenbasis([basis, values]) = &mut dest.extra {
            let basis = <T as Element>::compact(basis).expect("validation checked the dtype");
            if LEFT {
                basis.copy_from_slice(vh);
            } else {
                adjoint_items(u, m, k, basis);
            }
            T::spectrum_slot(values)
                .expect("validation checked the dtype")
                .copy_from_slice(s);
        }
        scale_polar_factor(LEFT, [m, n], batch, |index| s[index], u, vh);
        let order = if LEFT { n } else { m };
        for item in 0..batch {
            let x = if LEFT {
                &vh[item * k * n..][..k * n]
            } else {
                &u[item * m * k..][..m * k]
            };
            let p = &mut p[item * order * order..][..order * order];
            product(|| T::gemm(p_plan.as_ref(), exec, x, x, p)).map_err(JobError::Gemm)?;
        }
        project_hermitian_items(p, order);
        Ok(())
    }
}

impl FactorInto for ExpViaEigh {
    const COMPOSITE: u64 = 1;

    // The eigendecomposition and `exp = Y Y^H` (`n n n`).
    fn stage_works<T: tlinalg::FaerScalar>(n: usize, m: usize) -> Option<([f64; 2], [f64; 2])> {
        let eigh = Eigh::estimates::<T>(n, m);
        let n = n as f64;
        Some((eigh, [T::COMPLEX_WEIGHT * n * n * n, 0.0]))
    }

    fn workspace<T: Scalar>(
        dims: [usize; 2],
        batch: usize,
        exec: &Exec<'_>,
    ) -> tlinalg::Result<usize> {
        Eigh::workspace::<T>(dims, batch, exec)
    }

    // `V` of the eigendecomposition.
    fn scratch_len<T: Scalar>([n, _]: [usize; 2], batch: usize, _: FactorPlacement) -> usize {
        n * n * batch
    }

    // Its eigenvalues.
    fn spectrum_len([n, _]: [usize; 2], batch: usize) -> usize {
        n * batch
    }

    // `exp = Y Y^H`, the adjoint operand `Y` itself read transposed and
    // conjugated.
    fn geometries([n, _]: [usize; 2]) -> Result<[Option<Geometry>; 2], DenseError> {
        let job = DenseGemmBatchJob {
            dst_offset: 0,
            lhs_offset: 0,
            rhs_offset: 0,
            rows: n,
            contracted: n,
            cols: n,
        };
        let product = Geometry::new(&job, [MatrixOp::Identity, MatrixOp::Adjoint])?;
        Ok([Some(product), None])
    }

    // A nonfinite eigenvalue stops the job before its scaling; the
    // destination receives only `exp`.
    fn factor_into<T: Scalar>(
        raw: RawStridedRef<'_, T>,
        [n, _]: [usize; 2],
        batch: usize,
        dest: &mut FactorDest<'_>,
        workspace: &mut [MaybeUninit<u8>],
        scratch: &mut [T],
        spectrum: &mut [<T as Element>::Spectrum],
        _: &mut Vec<T>,
        plans: &Plans,
        exec: &mut Exec<'_>,
    ) -> Result<(), JobError> {
        let vectors = &mut scratch[..n * n * batch];
        let values = &mut spectrum[..n * batch];
        tlinalg::eigh::eigh_into_init(Self::OP, raw, values, vectors, workspace, exec)?;
        let [Some(plan), None] = plans else {
            unreachable!("the batch resolved every admitted job's plan")
        };
        let lambda = |index: usize| values[index];
        crate::factor_dest::finite_eigenvalues((0..n * batch).map(lambda))
            .map_err(JobError::Output)?;
        scale_exp_factor(n, batch, lambda, vectors);
        let out = slot::<T>(&mut dest.outputs[0]);
        for item in 0..batch {
            let y = &vectors[item * n * n..][..n * n];
            let out = &mut out[item * n * n..][..n * n];
            product(|| T::gemm(plan.as_ref(), exec, y, y, out)).map_err(JobError::Gemm)?;
        }
        copytri_items(out, n);
        Ok(())
    }
}

impl FactorInto for Inv {
    fn workspace<T: Scalar>(
        [n, _]: [usize; 2],
        batch: usize,
        exec: &Exec<'_>,
    ) -> tlinalg::Result<usize> {
        tlinalg::lu::lu_solve_workspace::<T>(n, n, false, batch, exec)
    }

    // A singular item leaves its destination item holding `I_n`.
    fn factor_into<T: Scalar>(
        raw: RawStridedRef<'_, T>,
        [n, _]: [usize; 2],
        _: usize,
        dest: &mut FactorDest<'_>,
        workspace: &mut [MaybeUninit<u8>],
        _: &mut [T],
        _: &mut [<T as Element>::Spectrum],
        _: &mut Vec<T>,
        _: &Plans,
        exec: &mut Exec<'_>,
    ) -> Result<(), JobError> {
        let out = slot::<T>(&mut dest.outputs[0]);
        identity_columns(out, n, n, 0);
        solve_lu(raw, None, out, raw.dims(), workspace, exec)
    }
}

impl FactorInto for Solve {
    fn workspace<T: Scalar>(
        [n, k]: [usize; 2],
        batch: usize,
        exec: &Exec<'_>,
    ) -> tlinalg::Result<usize> {
        tlinalg::lu::lu_solve_workspace::<T>(n, k, false, batch, exec)
    }

    // The provider copies each right-hand side into its destination item
    // after that item's factorization, so a singular item's destination is
    // left as it was.
    fn factor_into<T: Scalar>(
        raw: RawStridedRef<'_, T>,
        _: [usize; 2],
        _: usize,
        dest: &mut FactorDest<'_>,
        workspace: &mut [MaybeUninit<u8>],
        _: &mut [T],
        _: &mut [<T as Element>::Spectrum],
        _: &mut Vec<T>,
        _: &Plans,
        exec: &mut Exec<'_>,
    ) -> Result<(), JobError> {
        let divisor = dest
            .divisor()
            .and_then(T::view)
            .expect("validation checked the divisor");
        let strides = strides_to_isize(divisor.strides()).map_err(JobError::Output)?;
        let offset = isize::try_from(divisor.offset()).map_err(|_| {
            JobError::Output(DenseError::OffsetOverflow {
                value: divisor.offset(),
            })
        })?;
        let divisor = RawStridedRef::new(divisor.data(), divisor.shape(), &strides, offset)
            .map_err(|error| layout("a", error))?;
        let x = slot::<T>(&mut dest.outputs[0]);
        solve_lu(divisor, Some(raw), x, raw.dims(), workspace, exec)
    }
}

/// The refusal of an operand of an LU solve the provider cannot view.
fn layout(role: &'static str, error: strided_view::StridedError) -> JobError {
    JobError::Output(tenferro_error(
        Inv::ENTRY,
        tenferro_tensor::Error::invalid_argument(Inv::VALIDATION, role, error.to_string()),
    ))
}

/// The one LU solve `a x = rhs` of every item into the compact `x` of shape
/// `dims`, which holds the right-hand sides itself when `rhs` is `None`.
fn solve_lu<T: Scalar>(
    a: RawStridedRef<'_, T>,
    rhs: Option<RawStridedRef<'_, T>>,
    x: &mut [T],
    dims: &[usize],
    workspace: &mut [MaybeUninit<u8>],
    exec: &mut Exec<'_>,
) -> Result<(), JobError> {
    let mut step = 1usize;
    // `x` is a compact allocation, so every stride fits.
    let strides: StrideVec = dims
        .iter()
        .map(|&extent| {
            let stride = step as isize;
            step = step.saturating_mul(extent);
            stride
        })
        .collect();
    let x = RawStridedMut::new(x, dims, &strides, 0).map_err(|error| layout("out", error))?;
    Ok(tlinalg::lu::solve_into(
        Inv::OP,
        a,
        rhs,
        x,
        false,
        workspace,
        exec,
    )?)
}

impl FactorInto for ExpViaPade {
    const COMPOSITE: u64 = 4;

    // The solve and the products of one `n x n` item without its squarings,
    // whose number only the content of the item fixes.
    fn stage_works<T: tlinalg::FaerScalar>(n: usize, _: usize) -> Option<([f64; 2], [f64; 2])> {
        let solve = Solve::estimates::<T>(n, n);
        let n = n as f64;
        let products = pade::PRODUCTS * T::COMPLEX_WEIGHT * n * n * n;
        Some((solve, [products, 0.0]))
    }

    fn workspace<T: Scalar>(
        [n, _]: [usize; 2],
        _: usize,
        exec: &Exec<'_>,
    ) -> tlinalg::Result<usize> {
        tlinalg::lu::lu_solve_workspace::<T>(n, n, false, 1, exec)
    }

    // One item at a time, whatever the batch.
    fn scratch_len<T: Scalar>([n, _]: [usize; 2], _: usize, _: FactorPlacement) -> usize {
        pade::scratch_len(n)
    }

    fn geometries([n, _]: [usize; 2]) -> Result<[Option<Geometry>; 2], DenseError> {
        let job = DenseGemmBatchJob {
            dst_offset: 0,
            lhs_offset: 0,
            rhs_offset: 0,
            rows: n,
            contracted: n,
            cols: n,
        };
        Ok([Some(Geometry::new(&job, [MatrixOp::Identity; 2])?), None])
    }

    fn factor_into<T: Scalar>(
        raw: RawStridedRef<'_, T>,
        [n, _]: [usize; 2],
        batch: usize,
        dest: &mut FactorDest<'_>,
        workspace: &mut [MaybeUninit<u8>],
        scratch: &mut [T],
        _: &mut [<T as Element>::Spectrum],
        _: &mut Vec<T>,
        plans: &Plans,
        exec: &mut Exec<'_>,
    ) -> Result<(), JobError> {
        let [Some(plan), None] = plans else {
            unreachable!("the batch resolved every admitted job's plan")
        };
        let out = &mut slot::<T>(&mut dest.outputs[0])[..n * n * batch];
        // Every item is exponentiated in its place in the destination.
        compact_copy(raw, out);
        let (shape, strides) = ([n, n], [1, n as isize]);
        for item in out.chunks_exact_mut(n * n) {
            pade::exp_in_place(item, n, scratch, |step| match step {
                pade::Step::Product(a, b, d) => {
                    product(|| T::gemm(plan.as_ref(), exec, a, b, d)).map_err(JobError::Gemm)
                }
                pade::Step::Solve(a, x) => {
                    let a = RawStridedRef::new(a, &shape, &strides, 0)
                        .map_err(|error| layout("a", error))?;
                    solve_lu(a, None, x, &shape, workspace, exec)
                }
            })?;
        }
        Ok(())
    }
}

/// Runs one dependency product of a destination job; tests count its
/// allocations apart from the job's own owners.
fn product<R>(f: impl FnOnce() -> R) -> R {
    #[cfg(test)]
    return owners::product(f);
    #[cfg(not(test))]
    f()
}
