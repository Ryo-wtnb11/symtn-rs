use super::*;

impl<R, D, S> Tensor<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: AdvancedLinalgScalar,
    S: SolveExec<R, D>,
{
    /// Solves `self * x = rhs` independently in every coupled sector, without
    /// forming an inverse.
    ///
    /// `rows` and `cols` select the receiver's matrix view, while
    /// `rhs_rows` and `rhs_cols` select the right-hand side's matrix view.
    /// Each pair names source axes in [`Self::permute`] order. The current
    /// split borrows its operand without a transform.
    ///
    /// The permuted operands must share a fusion-rule identity,
    /// their codomains must be exactly equal, and `self` must have isomorphic
    /// codomain and domain. The result has space
    /// `domain(permuted self) <- domain(permuted rhs)` and keeps `self`'s exact provider `Arc`.
    /// This is TensorKit's left solve `self \\ rhs`.
    /// TensorKit's right solve `self / rhs` can be composed from adjoints
    /// and this left solve with roles chosen in the adjointed axis order.
    ///
    /// Dense input uses one linear solve per coupled sector. A compact
    /// diagonal divisor instead applies its elementwise reciprocal (TensorKit
    /// `D \ t`): a compact right-hand side on the same bond gives a compact
    /// quotient on the divisor's space, and any other one — dense, in any
    /// layout, or a lazy adjoint read in place — lands in the output space
    /// with its leading (bond) axis scaled, `O(Σ_c k_c m_c)` with no LU, in
    /// both fusion modes. Every compact divisor, in any bond layout, is
    /// admitted through one shared structural check. Nonfinite divisor
    /// entries map through the reciprocal. An exact zero divisor entry is the
    /// dense route's singular-block operation error in every mode. A compact
    /// right-hand side of a dense divisor is densified into the solve buffer.
    /// On the dense route, lazy adjoints are materialized only for this call.
    ///
    /// # Errors
    ///
    /// In one order in every fusion mode, as TensorKit's `\` checks:
    /// [`Error::RuleMismatch`] for operands of different rules, then an
    /// operation `SpaceMismatch` for unequal codomains, then one when the
    /// divisor is not isomorphic, then the borrowed-view refusal below; an
    /// operation `Dense(NumericalFailure)` when a sector is singular comes
    /// after all of them. If a checked provider rejects the output space, its
    /// original error is available as the source. If any preflight, sector
    /// solve, or output-space creation fails, no result tensor is returned.
    /// Non-identity roles also return the existing [`Self::permute`] errors for
    /// malformed axes or unsupported braiding.
    ///
    /// ```
    /// use symtn::sector::{charge, U1};
    /// use symtn::{GradedSpace, Tensor};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let v = GradedSpace::new(U1, [(charge(0), 2)])?;
    /// let a: Tensor<_, f64> = Tensor::isomorphism(engine, [&v], [&v])?;
    /// let b: Tensor<_, f64> = Tensor::rand_with_seed(engine, [&v], [&v], 1)?;
    /// assert_eq!(a.solve(engine, &[0], &[1], &b, &[0], &[1])?.dense_data()?, b.dense_data()?);
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// # CUDA storage
    ///
    /// The blocks are solved on copies of both operands. Those of one order are
    /// one batch of cuBLAS's `getrfBatched` and `getrsBatched`, one LU call per
    /// order and one solve per distinct shape, with one upload and one download
    /// for all orders, or, where that is faster (few large blocks), one `getrf`
    /// and `getrs` of cuSOLVER per block. Such a call scans the divisor first,
    /// with one download more, and batches everything if an entry is not finite.
    /// A block that cuSOLVER does not factor is batched too, with one upload and
    /// one download more. The choice changes speed and rounding only; a cuSOLVER
    /// without these routines is [`Error::Operation`] when a block needs it. A
    /// singular block is reported after all are factored.
    /// A lazy adjoint operand is [`Error::UnsupportedOnDevice`]; a compact
    /// diagonal is dense on a device (see [`Self::place`]).
    pub fn solve(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
        rhs: &Self,
        rhs_rows: &[usize],
        rhs_cols: &[usize],
    ) -> Result<Self, Error> {
        // The rule first, ahead of the leg roles: the permute cannot
        // change it, so the first error does not depend on the roles or on
        // the rhs's ownership; the shape checks need the permuted operands. A moved compact divisor also becomes dense.
        self.require_solve_operands(rhs)?;
        let (divisor, rhs) = ((self, rows, cols), (rhs, rhs_rows, rhs_cols));
        S::solve(EXEC, &mut cx.engines(), divisor, rhs)
    }
}

impl<R, D, S> Tensor<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: AdvancedLinalgScalar,
    S: PinvExec<R, D>,
{
    /// TensorKit 0.17 / MatrixAlgebraKit `pinv`: the Moore-Penrose
    /// thresholded pseudo-inverse `t⁺ = V S⁺ Uᴴ`, where `t = U S Vᴴ` is the compact SVD and
    /// `S⁺` inverts every singular value above the cutoff and sends the rest to
    /// zero. This is the exact Moore-Penrose inverse of the hard-thresholded
    /// effective-rank tensor `t_r`. It is the Moore-Penrose inverse of `t`
    /// itself only when no genuinely nonzero singular value is discarded, and
    /// then satisfies `t t⁺ t = t`. It reduces to [`Self::inv`] when `t` is
    /// nonsingular and `rcond` keeps every singular value.
    ///
    /// # Tolerance, and the divergence from TensorKit
    ///
    /// The cutoff is `rcond * σ_max` with **one global `σ_max` taken across all
    /// coupled sectors**, and the comparison is strict: a singular value
    /// sitting exactly on the cutoff is discarded. TensorKit instead takes
    /// per-block `atol`/`rtol` keywords, so its relative tolerance is measured
    /// against each block's own largest singular value. That is a deliberate
    /// divergence, not a gap: a per-block relative tolerance cannot cut
    /// anything in a one-dimensional sector however small that sector's
    /// contribution to the tensor is. TensorKit's `DiagonalTensorMap` branch
    /// is deliberately **not** mirrored either: there `rtol` is ignored
    /// whenever `atol` is nonzero, the default is no cutoff at all, and its
    /// comparison (`abs(x) < tol` discards) *keeps* a value sitting exactly on
    /// the cutoff — the opposite of the strict `>` above.
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidArgument`] when `rcond` is not finite or is negative,
    ///   checked before any provider work or dense allocation.
    /// - [`Error::Operation`] (an `InvalidArgument`: `pinv singular values
    ///   must be finite`) for a nonfinite entry on dense or compact input, in
    ///   every fusion mode and on every dense provider; the dense route
    ///   refuses it before any provider SVD.
    /// - [`Error::Operation`] / [`Error::Core`] from dense SVD or recomposition.
    ///
    /// There is no singular-input failure: sending the offending directions to
    /// zero is what a pseudo-inverse is for.
    ///
    /// # Complexity and storage
    ///
    /// Dense input uses one compact SVD per nonempty coupled sector,
    /// `O(Σ_c n_c³)`, then folds `S⁺` into a column scaling and recomposes with
    /// one local GEMM. A Host compact diagonal input stays compact in every
    /// fusion mode and bond layout (TensorKit `pinv(::DiagonalTensorMap)`
    /// keeps `d.domain`): its magnitudes are compared unrounded, in `f64`,
    /// against the same global cutoff, and a retained subnormal inverts to its
    /// IEEE reciprocal (`Inf`). The dense route compares singular values at
    /// the payload's precision, so for `f32`/`Complex32` a value whose rounded
    /// magnitude lands on the other side of the cutoff is cut on one route and
    /// kept on the other. For `K` stored values and `G` sectors, its
    /// elementwise cutoff and reciprocal take `O(K + G)` time and result
    /// space.
    ///
    /// Checked Generic admits the dense route's swapped output with the
    /// source's exact provider `Arc` and validates its identity, HomSpace,
    /// rank, and layout before any SVD/GEMM. A lazy adjoint is read through its parent's SVD in the
    /// dense stage, `(A^H)^+ = U S^+ Vh` for `A = U S Vh`, in both modes.
    ///
    /// `rows` and `cols` are the leg roles: the operation acts on the matrix
    /// view `self.permute(rows, cols)`, and the current split costs nothing
    /// extra (see [`Self::svd_compact`]'s *Leg roles*).
    ///
    /// # CUDA storage
    ///
    /// The device [`Self::svd_compact`], with its admission, finite-input
    /// check, routes and refusal of a lazy adjoint; then the singular values
    /// are downloaded once, for the cutoff, `S⁺` is uploaded once and laid out
    /// by one launch, and `S⁺ Vᴴ` and its product with `Uᴴ` are formed on the
    /// device as in [`Self::left_polar`].
    pub fn pinv(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
        rcond: f64,
    ) -> Result<Self, Error> {
        S::pinv(EXEC, &mut cx.engines(), self, rows, cols, rcond)
    }
}

impl<R, D, S> Tensor<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + TypedTensorTransformDispatch<R, D>,
    D: FactorizationScalar,
    S: FactorExec<R, D>,
{
    /// Returns the compact QR factorization `self = q * r` as a [`Qr`].
    ///
    /// In coupled sector `c`, with block shape `m_c x n_c`, the bond dimension
    /// is `k_c = min(m_c, n_c)`. Thus `q : codomain(self) <- W` has
    /// orthonormal columns and `r : W <- domain(self)`. The diagonal of `r` is
    /// fixed to be real and non-negative, matching the default positive gauge.
    /// [`Self::qr_full`] instead uses `dim(W_c) = m_c`, making `q` square and
    /// `r` upper trapezoidal in every sector.
    ///
    /// An owned Host compact diagonal on `V <- V` is factorized directly and
    /// returns both factors in compact storage with `W = V`, including dual
    /// orientation, for multiplicity-free and checked-Generic providers alike
    /// (TensorKit's diagonal dispatch). Any other input, including a
    /// materialized diagonal, takes the dense route, whose `W` is a fresh
    /// nondual bond (TensorKit `fuse`); a dual `V` thus yields `W = V` or its
    /// nondual flip depending on storage. Swapped leg roles are one
    /// [`Self::permute`] first, so the rule follows the mode's rank-(1,1)
    /// swap of a compact diagonal: multiplicity-free rules with a real
    /// categorical scalar keep it compact, so the direct arm applies with the
    /// swapped leg as `W`; checked Generic densifies it and takes the dense
    /// route with a fresh nondual `W`.
    /// Phase is +1 at zero; work and output storage are `O(sum_c k_c)` after
    /// sector/layout validation. Use [`Self::diagview`] to read the factors,
    /// or [`Self::materialize`] before [`Self::dense_data`] for a dense buffer.
    /// A nonfinite entry, dense or diagonal, returns [`Error::Operation`] (an
    /// `InvalidArgument`: `qr`/`lq input components must be finite`) before
    /// any work.
    ///
    /// Other inputs run one dense QR per sector, with cost
    /// `O(sum_c m_c * n_c * min(m_c, n_c))`. Lazy adjoints are materialized
    /// only for the operation. Checked factors use the same provider
    /// instance as `self`.
    /// If any sector fails or the provider rejects an output space, no factors
    /// are returned.
    ///
    /// # Errors
    ///
    /// Dense execution returns [`Error::Operation`], while factor-layout
    /// failures return [`Error::Core`] where applicable. If a checked provider
    /// rejects an output space, its original error is available as the source.
    ///
    /// ```
    /// use symtn::sector::{charge, U1};
    /// use symtn::{GradedSpace, Qr, Tensor};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let v = GradedSpace::new(U1, [(charge(0), 2)])?;
    /// let a: Tensor<_, f64> = Tensor::rand_with_seed(engine, [&v], [&v], 3)?;
    /// let Qr { q, r } = a.qr_compact(engine, &[0], &[1])?;
    /// let rebuilt = q.compose(engine, &r)?;
    /// assert!(rebuilt.sub(engine, &a)?.norm(engine)? < 1e-12);
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// `rows` and `cols` are the leg roles: the operation acts on the matrix
    /// view `self.permute(rows, cols)`, and the current split costs nothing
    /// extra (see [`Self::svd_compact`]'s *Leg roles*).
    ///
    /// # Tracked storage
    ///
    /// With feature `autodiff`, a `Tracked` tensor is factored by the same
    /// Host kernel after the same admission. It differentiates by
    /// MatrixAlgebraKit's `qr_pushforward!` and `qr_pullback!` on every
    /// coupled sector, under the session's `FactorizationAdTol`
    /// (`AdSession::set_factorization_tol`, required before the call).
    ///
    /// # CUDA storage
    ///
    /// Owned dense device storage is factored as a stream over the coupled
    /// sectors, each gauge-fixed on the device by the backend's
    /// positive-diagonal QR (`R_jj` real and non-negative, phase 1 kept where
    /// `R_jj == 0`), so nothing of either factor crosses to the host. Each
    /// factor of a route is placed by one whole-factor device copy. A moved
    /// leg-role split is one device permute.
    /// A lazy adjoint device operand returns [`Error::UnsupportedOnDevice`]
    /// before any output exists.
    ///
    /// The finite-input check above holds on the device too, after the
    /// structural admission and before any output allocation or solver call: it
    /// costs one device scan of the payload and one scalar download, which
    /// synchronizes the host with the device.
    pub fn qr_compact(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Qr<Self>, Error> {
        let engines = &mut cx.engines();
        self.qr_compact_impl(engines, rows, cols)
    }

    fn qr_compact_impl(
        &self,
        engines: &mut Engines<'_>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Qr<Self>, Error> {
        S::with_factor_view(EXEC, engines, self, rows, cols, |t, engines| {
            S::qr_compact(EXEC, engines, t)
        })
    }

    /// Returns the compact singular-value decomposition
    /// `self = u * s * vh` as an [`Svd`], which states the spectrum order and
    /// the storage routes of `s`.
    ///
    /// Sector `c` uses `k_c = min(m_c, n_c)`, with
    /// `u : codomain(self) <- W`, `s : W <- W`, and
    /// `vh : W <- domain(self)`. `u` has orthonormal columns, `vh` has
    /// orthonormal rows, and each sector's singular values are non-negative and
    /// descending. [`Self::svd_full`] instead returns square outer factors and
    /// a generally rectangular `s`.
    ///
    /// `s` has the payload's real dtype [`FactorScalar::Real`] on every
    /// storage (TensorKit's `real(scalartype(t))`). For a complex payload,
    /// convert it explicitly before a product with `u` or `vh`:
    /// `s.convert::<Complex64>(engine)?`.
    ///
    /// On Host, compact `s` stores only `sum_c k_c` diagonal values for both
    /// multiplicity-free and checked-Generic providers. `s.materialize()`
    /// produces dense storage when needed.
    /// All checked factors retain the source's exact provider `Arc`.
    ///
    /// The bond `W` of `s` is TensorKit's `fuse(codomain)`: a nondual bond of
    /// the singular-value sectors, which a nondual `V <- V` input already is.
    ///
    /// Dense inputs cost `O(sum_c m_c * n_c * min(m_c, n_c))`. An owned
    /// compact diagonal is sorted directly by sector, without
    /// a dense input or dense SVD call; its dense `u` and `vh` still require
    /// `O(sum_c k_c²)` output storage and writes. A lazy adjoint is factored
    /// from its parent without materializing it, in the same gauge as its
    /// materialized adjoint. A compact diagonal uses the
    /// same direct per-sector sorting and factor publication in both modes; a
    /// nonfinite entry, here or in dense input, returns
    /// [`Error::Operation`] (an `InvalidArgument`: `svd input components must be finite`)
    /// before any work.
    /// Any sector, layout, or provider failure returns no factors.
    ///
    /// ```
    /// use symtn::sector::{charge, U1};
    /// use symtn::{GradedSpace, Svd, Tensor};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let v = GradedSpace::new(U1, [(charge(0), 2)])?;
    /// let a: Tensor<_, f64> = Tensor::rand_with_seed(engine, [&v], [&v], 4)?;
    /// let Svd { u, s, vh } = a.svd_compact(engine, &[0], &[1])?;
    /// let rebuilt = u.compose(engine, &s)?.compose(engine, &vh)?;
    /// assert!(rebuilt.sub(engine, &a)?.norm(engine)? < 1e-12);
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// # Leg roles
    ///
    /// `rows` and `cols` list source axes (`0..rank`, codomain first) exactly
    /// as for [`Self::permute`]. They are the codomain and the domain of the
    /// matrix this operation acts on, and the result is the operation applied
    /// to `self.permute(rows, cols)`; every space, factor and error stated
    /// here refers to that matrix view. The current split (`rows = 0..nout`,
    /// `cols = nout..rank`) borrows `self` and runs no transform. Any other
    /// split costs that one permute and nothing more: the permuted tensor is
    /// consumed in place of `self`, and its packed coupled-sector regions are
    /// read by the solver directly. Every factorization and matrix function
    /// (`svd_*`, `qr_*`, `lq_*`, the polar and null-space families, `eigh_*`,
    /// `eig_*`, `exp`, `inv`, `pinv`) takes its leg roles this way. A split
    /// other than the current one needs a symmetric braiding; otherwise the
    /// permute's `UnsupportedBraidingStyle` error is returned before any
    /// factorization work, as are its errors for malformed axes.
    ///
    /// # Tracked storage
    ///
    /// With feature `autodiff`, a `Tracked` tensor is decomposed by the same
    /// Host kernel after the same admission, and `s` is a dense tracked
    /// tensor (a tracked payload is dense); for a complex payload its real
    /// dtype costs one recorded conversion. It differentiates by
    /// MatrixAlgebraKit's `svd_pushforward!` and `svd_pullback!` on every
    /// coupled sector, emitted as tracked operations so that its derivatives
    /// differentiate again, under the session's `FactorizationAdTol`
    /// (`AdSession::set_factorization_tol`, required before the call). A
    /// truncated SVD composed from this call, the detached spectrum
    /// (`AdSession::value` of `s`, then [`Self::diagview`]),
    /// [`GradedSpace::find_truncated`] and [`Self::restrict_leg`] on `u`, `s`
    /// and `vh` differentiates correctly (the selection is not
    /// differentiated), but its reverse mode is this call's pullback on
    /// cotangents zero-filled off the kept positions: `O(m n k)` per coupled
    /// sector for the compact bond `k`. [`Self::svd_trunc`] is the
    /// truncation entry to differentiate through: its pullback runs on the
    /// kept positions alone.
    ///
    /// # CUDA storage
    ///
    /// Owned dense device storage is factored on the device. The returned
    /// `s` is a dense CUDA tensor, because CUDA diagonal storage is not part
    /// of the typed storage contract; each route's singular values are
    /// written onto its diagonal on the device (element stride `k + 1`). A
    /// moved leg-role split is one device permute. A lazy adjoint device
    /// operand returns [`Error::UnsupportedOnDevice`] before any output
    /// exists. The finite-input check above holds on the device too, after
    /// the structural admission and before any output allocation or solver
    /// call.
    ///
    /// `u` and `vh` carry the Host gauge: in every column of each sector's
    /// `u`, the first largest-magnitude entry is real and non-negative, and
    /// the matching `vh` row takes the inverse phase. Each nonempty block
    /// takes one of two routes, chosen per call by the device's cost model
    /// (`CudaSmallFactorCosts`); the route changes speed and rounding-level
    /// values (columns past a block's numerical rank are an orthonormal
    /// completion on either route), never the order, the gauge or the
    /// error:
    ///
    /// - Small blocks (whose working set fits one thread block's shared
    ///   memory) are solved together in one launch of symtn's small-block
    ///   SVD: one-sided Jacobi on the shorter side, the singular values
    ///   ranked descending and the Host gauge applied in the kernel, `u`,
    ///   `vh` and the diagonal of `s` written in place. Nothing numerical
    ///   crosses to the host: the call uploads its job table (`4 + 10·J`
    ///   words for `J` such blocks) and downloads it back once to read each
    ///   block's status word. A block that does not converge within the
    ///   sweep cap returns the error a failed device solver returns
    ///   (`DenseError::Backend`, op `cuda_svd`).
    /// - Every other block is decomposed by tenferro's device SVD and
    ///   assembled before its raw device factors are dropped: one whole-factor
    ///   copy each for `u` and `vh`, one strided copy of the singular values,
    ///   and one launch of the column gauge (`symtn_dense::cuda_column_gauge`)
    ///   for `u` and `vh` together, with the Host's bits for the same raw
    ///   factors, counted in `CudaTransferStats::gauge_ops`. The backend
    ///   reads O(1) solver-status metadata per such block, a host barrier
    ///   each.
    ///
    /// Transfers, exactly: the factors `u`, `s` and `vh` (`s` being
    /// `Σ_c k_c²` elements) are zeroed device allocations (a memset each, no
    /// H2D). Device to host, no tensor payload: one payload scalar, the
    /// finite-input scan's sum over the payload (a host sync), and, when any
    /// block took the small-block kernel, its job table with the status
    /// words in one download; the singular values never cross to the host.
    /// Host to device: the small-block kernel's job table, when any block
    /// took it, in one upload; nothing else.
    pub fn svd_compact(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Svd<Self, SpectrumMap<R, D, S>>, Error> {
        let engines = &mut cx.engines();
        self.svd_compact_impl(engines, rows, cols)
    }

    fn svd_compact_impl(
        &self,
        engines: &mut Engines<'_>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Svd<Self, SpectrumMap<R, D, S>>, Error> {
        S::with_factor_view(EXEC, engines, self, rows, cols, |t, engines| {
            S::svd_compact(EXEC, engines, t)
        })
    }

    /// Returns the truncated singular-value decomposition: the factors of
    /// [`Self::svd_compact`] cut to the bond states `truncation` keeps, with
    /// that decision (MatrixAlgebraKit and TensorKit `svd_trunc`).
    ///
    /// It is the truncation entry of the SVD. The result equals, bit for bit,
    /// the composition `svd_compact` → [`Self::diagview`] of `s` →
    /// [`GradedSpace::find_truncated`] on the bond → [`Self::restrict_leg`]
    /// of `u`'s bond leg, both legs of `s` and `vh`'s bond leg, which stays
    /// valid. The entry exists because it holds the kept set of the three
    /// factors as one decision, where MatrixAlgebraKit's `svd_trunc` holds
    /// its index set. The kept set and its ties are
    /// [`GradedSpace::find_truncated`]'s, which follows TensorKit's sector
    /// order and MatrixAlgebraKit's in-sector order; kept states stay in
    /// descending order within each sector, and a sector with nothing kept
    /// is absent from the truncated bond.
    ///
    /// The returned [`TruncatedSelection`] carries the kept bond subspace and
    /// `error`, MatrixAlgebraKit's `truncation_error`:
    /// `sqrt(sum_c dim(c) sum_discarded σ²)`, the Frobenius norm of
    /// `self - u s vh`. `error` is a detached `f64`.
    ///
    /// ```
    /// use symtn::sector::{charge, U1};
    /// use symtn::{GradedSpace, Svd, Tensor, Truncation};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let v = GradedSpace::new(U1, [(charge(0), 3)])?;
    /// let a: Tensor<_, f64> = Tensor::rand_with_seed(engine, [&v], [&v], 4)?;
    /// let (Svd { u, s, vh }, found) = a.svd_trunc(engine, &[0], &[1], &Truncation::rank(2))?;
    /// let approximation = u.compose(engine, &s)?.compose(engine, &vh)?;
    /// let residual = a.sub(engine, &approximation)?.norm(engine)?;
    /// assert!((residual - found.error).abs() < 1e-12);
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// Leg roles are those of [`Self::svd_compact`].
    ///
    /// # Cost
    ///
    /// [`Self::svd_compact`]'s, then the spectrum read (`O(sum_c k_c)`),
    /// [`GradedSpace::find_truncated`]'s spectrum-sized decision, and
    /// [`Self::restrict_leg`]'s three copies of the kept payload.
    ///
    /// # Tracked storage
    ///
    /// With feature `autodiff`, a `Tracked` tensor records one operation: the
    /// compact SVD of the tensor's value cut to the kept set, which is decided
    /// on the detached spectrum and not differentiated (nor is `error`). Its
    /// values and derivatives are the composition's, every order included.
    /// Forward mode restricts the compact factors' tangents,
    /// `O(m n k)` per coupled sector for the compact bond `k` (MatrixAlgebraKit
    /// has no truncated pushforward); reverse mode is MatrixAlgebraKit's
    /// `svd_pullback!` with the kept set as its `ind`, multiplying on the `p`
    /// kept positions alone, `O(m n p + (m + n) k p)`, where the
    /// composition's costs `O(m n k)`. It is therefore the truncation entry
    /// to differentiate through. It needs the session's `FactorizationAdTol`
    /// (`AdSession::set_factorization_tol`); without it the call is refused
    /// before the SVD runs. A reverse pass over a derivative (`grad` of a
    /// `grad` or of a `jvp`), which also carries cotangents of the compact
    /// factors, pulls back once on the whole bond, `O(m n k)`.
    ///
    /// A tracked tensor lives on the Host, so there is no device derivative.
    ///
    /// # Device storage
    ///
    /// The SVD runs on the device, as [`Self::svd_compact`]. The `K = sum_c k_c`
    /// diagonal entries of `s` are gathered on the device, by one move launch,
    /// and downloaded. Device-to-host: `svd_compact`'s own transfers plus
    /// exactly one download of `K` real values, which waits for the SVD; host-to-device: four
    /// small move tables (the spectrum gather and the three restrictions).
    /// The decision is
    /// [`GradedSpace::find_truncated`] on the host, the one implementation of
    /// its ties and quantum-dimension weights. `u`, `s` and `vh` are then
    /// restricted on the device ([`Self::restrict_leg`]) and never downloaded;
    /// `s` stays dense on the device. The kept spaces equal the Host's for the
    /// same spectrum; values agree with the Host's to rounding, since the
    /// device SVD is a different kernel.
    ///
    /// # Errors
    ///
    /// Those of [`Self::svd_compact`], [`GradedSpace::find_truncated`] and
    /// [`Self::restrict_leg`], before any factor is returned. A tensor whose
    /// blocks span several devices returns [`Error::UnsupportedOnDevice`]:
    /// place it on one device first.
    #[allow(clippy::type_complexity)]
    pub fn svd_trunc(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
        truncation: &Truncation,
    ) -> Result<(Svd<Self, SpectrumMap<R, D, S>>, TruncatedSelection<R>), Error>
    where
        R::Mode: TypedTensorRootDispatch<R> + TypedTruncationDispatch<R>,
    {
        let engines = &mut cx.engines();
        S::svd_trunc(EXEC, engines, self, rows, cols, truncation)
    }

    /// Returns the Hermitian eigendecomposition `self = v * d * v^H` as an
    /// [`Eigh`], which states the spectrum order and the storage routes of `d`.
    ///
    /// The input must be an endomorphism whose every coupled-sector block `A`
    /// is Hermitian to `hermitian_tol` (MatrixAlgebraKit's `hermitian_tol`):
    /// `‖(A − Aᴴ)/2‖_F ≤ tol · ‖A‖_F`, where [`HermitianTol::DEFAULT`] is
    /// `eps(real(D))^(3/4)`, MatrixAlgebraKit's level at unit norm. Unlike
    /// MatrixAlgebraKit's absolute `atol`, the tolerance is relative, so the
    /// decision does not change when `self` is rescaled. In each coupled sector,
    /// `v : codomain(self) <- W` is unitary and `d : W <- W` holds the signed
    /// real eigenvalues. Eigenvalues are ascending within each sector; each
    /// eigenvector's phase is fixed by making
    /// its largest-magnitude component real and non-negative. Bases inside an
    /// exactly degenerate eigenspace remain backend-dependent.
    ///
    /// `d` has the payload's real dtype on every storage, like
    /// [`Self::svd_compact`]'s `s`: convert it before a product with a
    /// complex `v`.
    ///
    /// Both multiplicity-free and checked-Generic `d` factors use compact
    /// diagonal storage. Checked factors retain the exact source provider
    /// `Arc`. An owned Host compact diagonal is read directly into a
    /// permutation eigenbasis, for both multiplicity-free and checked-Generic
    /// providers, after the same finite-input and Hermiticity checks as
    /// [`Self::eigh_vals`]; its dense output still occupies `Σ_c k_c²`
    /// elements. Lazy adjoints use an operation-local dense payload.
    ///
    /// # Errors and cost
    ///
    /// A non-endomorphism, failed Hermiticity check, or dense numerical failure
    /// returns [`Error::Operation`]. Layout failures retain [`Error::Core`],
    /// and multiplicity-free algebra failures retain [`Error::FusionAlgebra`]
    /// where applicable. For checked Generic, the original layout or provider
    /// error is available as the source. Factors are returned only after every
    /// sector succeeds; otherwise the method returns an error and no factors.
    /// The direct compact path sorts in `O(Σ_c k_c log k_c)` time and writes
    /// `O(Σ_c k_c²)` eigenvector elements; the general dense route costs
    /// `O(Σ_c n_c³)` time.
    ///
    /// ```
    /// use symtn::sector::{charge, U1};
    /// use symtn::{Eigh, GradedSpace, HermitianTol, Tensor};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let v = GradedSpace::new(U1, [(charge(0), 2)])?;
    /// let a: Tensor<_, f64> = Tensor::isomorphism(engine, [&v], [&v])?.scale(engine, 2.0)?;
    /// let Eigh { d, v: eigenvectors } = a.eigh_full(engine, &[0], &[1], HermitianTol::DEFAULT)?;
    /// let inverse = eigenvectors.adjoint(engine)?;
    /// let rebuilt = eigenvectors.compose(engine, &d)?.compose(engine, &inverse)?;
    /// assert!(rebuilt.sub(engine, &a)?.norm(engine)? < 1e-12);
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// `rows` and `cols` are the leg roles: the operation acts on the matrix
    /// view `self.permute(rows, cols)`, and the current split costs nothing
    /// extra (see [`Self::svd_compact`]'s *Leg roles*).
    ///
    /// # Tracked storage
    ///
    /// With feature `autodiff`, a `Tracked` tensor is decomposed by the same
    /// Host kernel after the same admission, and `d` is a dense tracked
    /// tensor (a tracked payload is dense); for a complex payload its real
    /// dtype costs one recorded conversion. It differentiates by
    /// MatrixAlgebraKit's `eigh_pullback!` and `eigh_pushforward!` on every
    /// coupled sector, under the session's `FactorizationAdTol`
    /// (`AdSession::set_factorization_tol`, required before the call), to
    /// any order.
    ///
    /// # CUDA storage
    ///
    /// Owned dense device storage is decomposed with both factors left on the
    /// source device; no receiver-sized payload is downloaded or
    /// materialized, and the returned `d` is a dense CUDA tensor, because CUDA
    /// diagonal storage is not part of the typed storage contract. A moved
    /// leg-role split is one device permute. A lazy adjoint device operand
    /// returns [`Error::UnsupportedOnDevice`] before any output exists.
    ///
    /// No truncation decision is made: every eigenpair is kept. Each coupled
    /// sector takes one of two routes, chosen per call by the device's cost
    /// model (`CudaSmallFactorCosts`); the route changes speed and
    /// rounding-level values (a degenerate eigenspace's basis is
    /// backend-dependent either way), never the order, the gauge or the
    /// error:
    ///
    /// - Small blocks (whose working set fits one thread block's shared
    ///   memory) are solved together in one launch of symtn's small-block
    ///   EIGH: two-sided cyclic Jacobi on the lower triangle, the eigenvalues
    ///   ranked ascending and the Host gauge applied in the kernel, `v` and
    ///   the diagonal of `d` written in place. Nothing numerical crosses to
    ///   the host: the call uploads its job table (`4 + 10·J` words for `J`
    ///   such blocks) and downloads it back once to read each block's status
    ///   word. A block that does not converge within the
    ///   sweep cap returns the error a failed device solver returns
    ///   (`DenseError::Backend`, op `cuda_eigh`).
    /// - Every other block is solved by cuSOLVER `syevd`. Its eigenvalues
    ///   cross to the host, where they are put in the Host order (ascending;
    ///   `syevd` already returns it, so only an O(n) check runs); the
    ///   eigenvectors stay on the device and are copied into `v` (one copy
    ///   per route), through a column gather for a sector whose order is not
    ///   the identity. `v` carries the Host gauge above, fixed on the
    ///   device without a transfer (`symtn_dense::cuda_column_gauge`): one
    ///   launch per route, with the Host's bits for the same raw
    ///   eigenvectors, counted in `CudaTransferStats::gauge_ops`.
    ///
    /// A nonfinite entry returns [`Error::Operation`] (an `InvalidArgument`:
    /// `eigh input components must be finite`) as on the Host: after the
    /// endomorphism, stacking and placement admission, before the Hermiticity
    /// check, and before any output allocation or solver call.
    ///
    /// Transfers, exactly:
    ///
    /// - Finite-input check: one device scan of the payload and one real
    ///   scalar download, a host sync.
    /// - Hermiticity admission (`cuda_hermitian_regions`): one upload of a
    ///   job table (`5 + 3J` `i64` words for `J` non-empty sectors), one
    ///   launch, and one download of six `f64` per tile of 1024 elements
    ///   (one tile per sector up to 32×32); none when every sector is
    ///   empty.
    /// - Device to host: the `syevd` sectors' eigenvalues (`Σ_c n_c` real
    ///   values) in one download, which the non-finite check and the host
    ///   ascending order consume; and, when any sector took the small-block
    ///   kernel, its job table with the status words in one download.
    /// - Host to device: the `syevd` sectors' `Σ_c n_c` sorted eigenvalues in
    ///   one upload, copied onto the diagonal of the zeroed `d` with one
    ///   strided device copy per block, and one column index upload per
    ///   sector whose solver order is not ascending (none for cuSOLVER
    ///   `syevd`); and, when any sector took the small-block kernel, its job
    ///   table in one upload. `d` and `v` are zeroed device allocations (a
    ///   memset each, no H2D).
    pub fn eigh_full(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
        hermitian_tol: HermitianTol,
    ) -> Result<Eigh<Self, SpectrumMap<R, D, S>>, Error> {
        let engines = &mut cx.engines();
        self.eigh_full_impl(engines, rows, cols, hermitian_tol)
    }

    fn eigh_full_impl(
        &self,
        engines: &mut Engines<'_>,
        rows: &[usize],
        cols: &[usize],
        hermitian_tol: HermitianTol,
    ) -> Result<Eigh<Self, SpectrumMap<R, D, S>>, Error> {
        S::with_factor_view(EXEC, engines, self, rows, cols, |t, engines| {
            S::eigh_full(EXEC, engines, t, hermitian_tol)
        })
    }

    /// Returns the truncated Hermitian eigendecomposition: the factors of
    /// [`Self::eigh_full`] cut to the eigenpairs `truncation` keeps, with that
    /// decision (MatrixAlgebraKit and TensorKit `eigh_trunc`).
    ///
    /// The result equals, bit for bit, the composition `eigh_full` →
    /// [`Self::diagview`] of `d` → [`GradedSpace::find_truncated`] on the bond
    /// → [`Self::restrict_leg`] of `v`'s bond leg and both legs of `d`.
    /// Eigenvalues are ranked by magnitude, so [`Truncation::rank`] keeps
    /// large negative ones as well as large positive ones, the two ends of the
    /// ascending order. Kept states stay in that order, and a sector with
    /// nothing kept is absent from the truncated bond.
    ///
    /// The returned [`TruncatedSelection`] carries the kept bond subspace and
    /// `error`, MatrixAlgebraKit's `truncation_error`:
    /// `sqrt(sum_c dim(c) sum_discarded λ²)`, the Frobenius norm of
    /// `self - v d v^H`. `error` is a detached `f64`.
    ///
    /// ```
    /// use symtn::sector::{charge, U1};
    /// use symtn::{Eigh, GradedSpace, HermitianTol, Tensor, Truncation};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let leg = GradedSpace::new(U1, [(charge(0), 3)])?;
    /// let h: Tensor<_, f64> = Tensor::from_subblock_fn(engine, [&leg], [&leg], |_, at| {
    ///     if at[0] == at[1] { [-3.0, 1.0, 2.0][at[0]] } else { 0.0 }
    /// })?;
    /// let (Eigh { d, v }, found) =
    ///     h.eigh_trunc(engine, &[0], &[1], HermitianTol::DEFAULT, &Truncation::rank(2))?;
    /// assert_eq!(d.diagview(engine)?[0].values, [-3.0, 2.0]);
    ///
    /// let inverse = v.adjoint(engine)?;
    /// let approximation = v.compose(engine, &d)?.compose(engine, &inverse)?;
    /// let residual = h.sub(engine, &approximation)?.norm(engine)?;
    /// assert!((residual - found.error).abs() < 1e-12);
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// Leg roles and the Hermiticity check are those of [`Self::eigh_full`].
    ///
    /// # Cost
    ///
    /// [`Self::eigh_full`]'s, then the spectrum read (`O(sum_c n_c)`),
    /// [`GradedSpace::find_truncated`]'s spectrum-sized decision, and
    /// [`Self::restrict_leg`]'s two copies of the kept payload.
    ///
    /// # Tracked storage
    ///
    /// With feature `autodiff`, a `Tracked` tensor records one operation that
    /// holds the kept set, which is decided on the detached spectrum and not
    /// differentiated (nor is `error`). Values and derivatives of every order
    /// are those of [`Self::eigh_full`], then [`Self::restrict_leg`]; a
    /// degenerate pair, one with the cut between its two values included, is
    /// judged as there, under the session's `FactorizationAdTol`, which is
    /// required. A gradient runs MatrixAlgebraKit's pullback on the `p` kept
    /// states alone, three products of `O(n² p)` per coupled sector of order
    /// `n`; forward mode and the derivatives of a gradient cost those of
    /// `eigh_full` on the whole bond, `O(n³)`.
    ///
    /// # Device storage
    ///
    /// The eigendecomposition runs on the device, as [`Self::eigh_full`].
    /// Device-to-host: that method's own transfers plus exactly one download
    /// of the `K = sum_c n_c` real diagonal entries of `d`, gathered by one
    /// move launch; host-to-device: its own plus three small move tables (the
    /// spectrum gather and the two restrictions). The decision is
    /// [`GradedSpace::find_truncated`] on the host. `v` and `d` are restricted
    /// on the device and never downloaded; `d` stays dense there. The kept
    /// spaces equal the Host's for the same spectrum; values agree with the
    /// Host's to rounding.
    ///
    /// # Errors
    ///
    /// Those of [`Self::eigh_full`], [`GradedSpace::find_truncated`] and
    /// [`Self::restrict_leg`], before any factor is returned. A tensor whose
    /// blocks span several devices returns [`Error::UnsupportedOnDevice`]:
    /// place it on one device first.
    #[allow(clippy::type_complexity)]
    pub fn eigh_trunc(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
        hermitian_tol: HermitianTol,
        truncation: &Truncation,
    ) -> Result<(Eigh<Self, SpectrumMap<R, D, S>>, TruncatedSelection<R>), Error>
    where
        R::Mode: TypedTensorRootDispatch<R> + TypedTruncationDispatch<R>,
    {
        let engines = &mut cx.engines();
        S::eigh_trunc(EXEC, engines, self, rows, cols, hermitian_tol, truncation)
    }
}

impl<R, D, S> Tensor<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + TypedTensorTransformDispatch<R, D>,
    D: FactorizationScalar,
    S: RoutedExec<R, D, op::SvdFull>,
{
    /// Returns the full SVD `self = u * s * vh` with square outer factors.
    ///
    /// In sector `c`, `u` is `m_c x m_c`, `vh` is `n_c x n_c`, and `s` is
    /// the rectangular `m_c x n_c` diagonal matrix, in the payload's real
    /// dtype (see [`Self::svd_compact`]). The spaces are
    /// `u : codomain <- W_out`, `s : W_out <- W_in`, and
    /// `vh : W_in <- domain`. It accepts the same inputs as
    /// [`Self::svd_compact`], but its square outer factors can require more
    /// dense storage. On Host, `s` uses compact diagonal storage on the bond
    /// `fuse(codomain)` exactly when the constructed `W_out` and `W_in` legs
    /// coincide and every positive bond sector has a complete spectrum.
    /// Otherwise it is dense. An owned compact diagonal input returns its
    /// [`Self::svd_compact`], with which its full SVD coincides (TensorKit
    /// `svd_compact!(::DiagonalAlgorithm)` is `svd_full!`), in every fusion
    /// mode: no dense input materialization or solver call.
    /// Call `s.materialize()` before `dense_data()` when needed.
    /// Checked factors use the source provider instance; a failure returns no
    /// factors.
    ///
    /// The factorization is blockwise, so a rule with complex categorical
    /// coefficients factorizes like any other (TensorKit `foreachblock`):
    ///
    /// ```
    /// use symtn::sector::{
    ///     CategoryRule, EnumeratedCodec, MultiplicityFreeFusion, SectorCodec, SectorId,
    ///     TableCategory,
    /// };
    /// use symtn::{Complex64, GradedSpace, Svd, Tensor};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let category = TableCategory::fibonacci();
    /// let rule = CategoryRule::try_new(
    ///     category,
    ///     EnumeratedCodec::<MultiplicityFreeFusion>::new(),
    /// )
    /// .unwrap();
    /// // Ids enumerate the table's objects: 0 is the unit, 1 is τ.
    /// let [one, tau] = [0, 1].map(|id| rule.decode_sector(SectorId::new(id)).unwrap());
    /// let v = GradedSpace::new(
    ///     rule,
    ///     [(one, 1), (tau, 2)],
    /// )?;
    /// let t: Tensor<_, Complex64> =
    ///     Tensor::rand_with_seed(engine, [&v, &v], [&v], 7)?;
    /// let Svd { u, s, vh } = t.svd_full(engine, &[0, 1], &[2])?;
    /// // `s` is real; the product with `u` needs it in the payload dtype.
    /// let s = s.convert::<Complex64>(engine)?;
    /// let rebuilt = u.compose(engine, &s)?.compose(engine, &vh)?;
    /// assert!(rebuilt.sub(engine, &t)?.norm(engine)? < 1e-12);
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// `rows` and `cols` are the leg roles: the operation acts on the matrix
    /// view `self.permute(rows, cols)`, and the current split costs nothing
    /// extra (see [`Self::svd_compact`]'s *Leg roles*).
    ///
    /// # CUDA storage
    ///
    /// Admission, finite-input check, order, routes, the dense `s` and the
    /// refusal of a lazy adjoint are [`Self::svd_compact`]'s *CUDA storage*.
    /// So is the gauge of the first `min(m_c, n_c)` columns of `u` and rows of
    /// `vh`; the rest are any orthonormal basis of the complement, which the
    /// Host gauges and the device does not. The small-block kernel completes
    /// them in its one launch; every other sector is one full SVD of the
    /// device's solver. The identities of sectors only one side has are
    /// written by one launch for each of `u` and `vh`.
    #[allow(clippy::type_complexity)]
    pub fn svd_full(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Svd<Self, Tensor<R, RealOf<D>, S::Spectrum>>, Error> {
        let engines = &mut cx.engines();
        S::factor(engines, self, rows, cols)
    }
}

impl<R, D, S> Tensor<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + TypedAdjointSpace<R> + TypedTensorTransformDispatch<R, D>,
    D: FactorizationScalar,
    S: RoutedExec<R, D, op::LqCompact>,
{
    /// Returns the compact LQ factorization `self = l * q` as an [`Lq`].
    ///
    /// Sector `c` uses bond dimension `k_c = min(m_c, n_c)`, with
    /// `l : codomain(self) <- W` and `q : W <- domain(self)`. The rows of `q`
    /// are orthonormal and the diagonal of `l` is real and non-negative.
    /// [`Self::lq_full`] instead uses `dim(W_c) = n_c`, so `q` is square and
    /// `l` is lower trapezoidal.
    ///
    /// Its cost and compact storage contract are the same as [`Self::qr_compact`]:
    /// owned Host compact diagonals preserve `W = V` and both factors
    /// are compact, including on a dual `V`.
    /// Checked factors use the source provider instance, and a failure returns
    /// no factors. A lazy adjoint `A^H` is not materialized: the QR
    /// `A = Q R` of its parent, read in place, gives `l = R^H` and `q = Q^H`.
    ///
    /// The factors are unique (to rounding) when each sector's leading
    /// `k_c x k_c` block of `l` is nonsingular; full row rank with
    /// `m_c <= n_c` suffices, full column rank with `m_c > n_c` does not.
    /// Then a lazy adjoint's factors equal those of LQ of the materialized
    /// adjoint, and every provider returns the same factors. Otherwise any
    /// two routes (lazy or materialized, one provider or another) return
    /// valid LQ factors that may differ.
    ///
    /// ```
    /// use symtn::sector::{charge, U1};
    /// use symtn::{GradedSpace, Lq, Tensor};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let v = GradedSpace::new(U1, [(charge(0), 2)])?;
    /// let a: Tensor<_, f64> = Tensor::rand_with_seed(engine, [&v], [&v], 5)?;
    /// let Lq { l, q } = a.lq_compact(engine, &[0], &[1])?;
    /// assert!(l.compose(engine, &q)?.sub(engine, &a)?.norm(engine)? < 1e-12);
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// `rows` and `cols` are the leg roles: the operation acts on the matrix
    /// view `self.permute(rows, cols)`, and the current split costs nothing
    /// extra (see [`Self::svd_compact`]'s *Leg roles*).
    ///
    /// # Tracked storage
    ///
    /// With feature `autodiff`, a `Tracked` tensor is factored by the same
    /// Host kernel after the same admission. It differentiates by
    /// MatrixAlgebraKit's `lq_pushforward!` and `lq_pullback!` on every
    /// coupled sector, under the session's `FactorizationAdTol`
    /// (`AdSession::set_factorization_tol`, required before the call).
    ///
    /// # CUDA storage
    ///
    /// The device QR of each sector's transpose, read in place, whose factors
    /// land transposed on the device. Admission, finite-input check, gauge and
    /// the refusal of a lazy adjoint are [`Self::qr_compact`]'s *CUDA storage*.
    pub fn lq_compact(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Lq<Self>, Error> {
        let engines = &mut cx.engines();
        S::factor(engines, self, rows, cols)
    }
}

impl<R, D> Tensor<R, D>
where
    R: TypedSectorAdmission,
    D: TensorScalar,
{
    /// Applies `f` to every stored value of a compact diagonal tensor and
    /// returns a compact diagonal on the same space.
    ///
    /// This is TensorKit 0.17's `DiagonalTensorMap($f.(d.data), d.domain)`
    /// (`tensors/diagonal.jl:384-390`) with the elementwise function supplied
    /// by the caller: `s.map_diagonal(f64::sqrt)` splits singular values for a
    /// Vidal gauge, `s.map_diagonal(|x| 1.0 / x)` inverts them. A spectral map
    /// never mixes sectors or changes a bond dimension, so the result keeps the
    /// receiver's space. `f` sees the values directly; for a real payload it
    /// decides what a negative entry means (`f64::sqrt` yields `NaN`). A
    /// closure cannot be tracked; the power that every storage shares is
    /// [`Self::diagonal_pow`].
    ///
    /// # Domain
    ///
    /// The receiver must store a compact diagonal: a Host
    /// [`Self::svd_compact`] `s`, an eigendecomposition's `d`, or a tensor
    /// built by [`Self::diagonal`]. A dense tensor is rejected even when its
    /// blocks happen to be diagonal; this method never scans or builds a
    /// dense buffer. A diagonal that is stored densely is made compact explicitly with
    /// `Tensor::diagonal(engine, bond, t.diagview()?)`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when the receiver has dense storage,
    /// including a lazy adjoint.
    ///
    /// # Complexity
    ///
    /// `Σ_c k_c` calls of `f` over the stored values and one owned compact
    /// output of that length.
    ///
    /// ```
    /// use symtn::sector::{charge, U1};
    /// use symtn::{GradedSpace, Tensor};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let v = GradedSpace::new(U1, [(charge(0), 2)])?;
    /// let values = (charge(0), vec![4.0, 9.0]);
    /// let s: Tensor<_, f64> = Tensor::diagonal(engine, &v, [values])?;
    /// assert_eq!(s.map_diagonal(engine, f64::sqrt)?.diagview(engine)?[0].values, [2.0, 3.0]);
    /// let dense: Tensor<_, f64> = Tensor::isomorphism(engine, [&v], [&v])?;
    /// assert!(dense.map_diagonal(engine, f64::sqrt).is_err());
    /// # Ok::<(), symtn::Error>(())
    /// ```
    pub fn map_diagonal(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        f: impl Fn(D) -> D,
    ) -> Result<Self, Error> {
        let engines = &mut cx.engines();
        self.map_diagonal_impl(engines, f)
    }

    fn map_diagonal_impl(
        &self,
        engines: &mut Engines<'_>,
        f: impl Fn(D) -> D,
    ) -> Result<Self, Error> {
        admit_host_engine(engines)?;
        let Some(spectrum) = self.spectrum() else {
            return Err(Error::InvalidArgument(
                "map_diagonal requires a compact diagonal tensor (a compact factor or a \
                 Tensor::diagonal), but this tensor has dense storage"
                    .to_string(),
            ));
        };
        Ok(self.with_spectrum(map_spectrum(spectrum, |value| Ok(f(value)))?))
    }

    /// `x^p` of every stored value of a real compact diagonal tensor: `u ∘ √s`
    /// is `u.compose(cx, &s.diagonal_pow(cx, 0.5)?)` on Host and on
    /// `Tracked` storage (feature `autodiff`) alike.
    ///
    /// This is TensorKit's elementwise `sqrt(d)` and `inv(d)` of a
    /// `DiagonalTensorMap` (TensorKit 0.17.5 `tensors/diagonal.jl:391-397`,
    /// the matrix-function `@eval` loop, and `:362`), generalized to a real
    /// `p`; QSpace has no diagonal-power entry (its `Class/@QSpace/sqrt.m` is
    /// `p = 0.5` alone). The result is a compact diagonal on the receiver's
    /// space. For a real `D`, a negative power of an exact zero is the IEEE
    /// `powf` result (`+∞` for `+0.0`), as TensorKit's `inv(d)`; a complex
    /// `D` is raised as its real part, so a zero gives `+∞ + 0i` where Julia's
    /// `inv(0.0 + 0.0im)` is `NaN + NaN·im`. The `Tracked` method instead cuts a negative power of
    /// `|x| < rank_atol` to zero, because a Host tensor has no session
    /// tolerance. The values are raised in `f64` and rounded to `D` once,
    /// as on `Tracked` storage.
    ///
    /// # Domain
    ///
    /// The receiver must store a compact diagonal, as for
    /// [`Self::map_diagonal`]; a dense tensor is rejected even when its
    /// blocks happen to be diagonal.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] when `p` is not finite, the receiver has
    /// dense storage (a lazy adjoint included), a stored value has a nonzero
    /// imaginary part, or a value is negative and `p` is not an integer.
    ///
    /// # Complexity
    ///
    /// `Σ_c k_c` powers over the stored values and one owned compact output
    /// of that length.
    ///
    /// ```
    /// use symtn::sector::{charge, U1};
    /// use symtn::{GradedSpace, Tensor};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let v = GradedSpace::new(U1, [(charge(0), 2)])?;
    /// let values = (charge(0), vec![4.0, 0.0]);
    /// let s: Tensor<_, f64> = Tensor::diagonal(engine, &v, [values])?;
    /// assert_eq!(s.diagonal_pow(engine, 0.5)?.diagview(engine)?[0].values, [2.0, 0.0]);
    /// assert_eq!(s.diagonal_pow(engine, -1.0)?.diagview(engine)?[0].values, [0.25, f64::INFINITY]);
    /// # Ok::<(), symtn::Error>(())
    /// ```
    pub fn diagonal_pow(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        p: f64,
    ) -> Result<Self, Error> {
        if !p.is_finite() {
            return Err(Error::InvalidArgument(
                "diagonal_pow requires a finite power".into(),
            ));
        }
        let engines = &mut cx.engines();
        admit_host_engine(engines)?;
        let Some(spectrum) = self.spectrum() else {
            return Err(Error::InvalidArgument(
                "diagonal_pow requires a compact diagonal tensor (a compact factor or a \
                 Tensor::diagonal), but this tensor has dense storage"
                    .to_string(),
            ));
        };
        let refused = |reason: &str| Err(Error::InvalidArgument(format!("diagonal_pow {reason}")));
        Ok(self.with_spectrum(map_spectrum(spectrum, |value| {
            let value = value.widen_complex();
            if value.im != 0.0 {
                return refused("requires a real diagonal");
            }
            if value.re < 0.0 && p.fract() != 0.0 {
                return refused("of a negative value requires an integer power");
            }
            let power =
                super::power_derivative(value.re, p, 0, 0.0).expect("a zero rank_atol never cuts");
            Ok(D::from_real(power))
        })?))
    }
}

impl<R, D, S> Tensor<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + TypedTensorTransformDispatch<R, D>,
    D: FactorizationScalar,
    S: RoutedExec<R, D, op::QrFull>,
{
    /// Returns the full QR factorization `self = q * r` as a [`Qr`].
    ///
    /// Sector `c` has a square `m_c x m_c` unitary `q` and an
    /// `m_c x n_c` upper-trapezoidal `r`; the intermediate bond therefore has
    /// the codomain's coupled-sector dimensions. The diagonal of `r` is real
    /// and non-negative. For sector shape `m_c x n_c`, dense work is
    /// `O(m_c² n_c)` when `m_c <= n_c`; when `m_c > n_c`, the native provider
    /// applies the Householder reflectors of `self` to the identity,
    /// `O(m_c n_c² + m_c² n_c)`, while other providers complete the square
    /// `q` with one economy QR of `[A_c | I]`, `O(m_c²(n_c + m_c))`. The
    /// first `k = min(m_c, n_c)` columns of `q` span a superspace of
    /// `range(A_c)`; the columns past them span the orthogonal complement of
    /// those first `k`, in an orthonormal basis that may differ by provider.
    /// Source packing and owned factor publication are additional costs. An owned Host compact diagonal
    /// uses `W = V` and two compact factors under the boundary documented by
    /// [`Self::qr_compact`].
    /// See [`Self::qr_compact`] for the
    /// compact alternative, storage and lazy-input behavior, errors, and example.
    ///
    /// `rows` and `cols` are the leg roles: the operation acts on the matrix
    /// view `self.permute(rows, cols)`, and the current split costs nothing
    /// extra (see [`Self::svd_compact`]'s *Leg roles*).
    ///
    /// # CUDA storage
    ///
    /// Admission, finite-input check, gauge and the refusal of a lazy adjoint
    /// are [`Self::qr_compact`]'s *CUDA storage*. The blocks the small-block
    /// kernel takes are solved in one launch, each in one thread block. Every
    /// other sector is one QR, whose Householder reflectors are applied to the
    /// identity when `m_c > n_c`, `O(m_c n_c² + m_c² n_c)`, and one device copy
    /// per factor. The identities of sectors only the codomain has are written
    /// by one launch.
    pub fn qr_full(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Qr<Self>, Error> {
        let engines = &mut cx.engines();
        S::factor(engines, self, rows, cols)
    }
}

impl<R, D, S> Tensor<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + TypedAdjointSpace<R> + TypedTensorTransformDispatch<R, D>,
    D: FactorizationScalar,
    S: RoutedExec<R, D, op::LqFull>,
{
    /// Returns the full LQ factorization `self = l * q` as an [`Lq`].
    ///
    /// Sector `c` has an `m_c x n_c` lower-trapezoidal `l` and a square
    /// `n_c x n_c` unitary `q`; the intermediate bond therefore has the
    /// domain's coupled-sector dimensions. The diagonal of `l` is real and
    /// non-negative. Each sector is the full QR of its transpose `A_c^T`,
    /// read in place (a lazy adjoint's, of its parent block), with every
    /// sector in one batch: dense work is `O(n_c² m_c)` when `n_c <= m_c`;
    /// when `n_c > m_c`, the native provider applies the Householder
    /// reflectors of `A_c^T` to the identity, `O(n_c m_c² + n_c² m_c)`,
    /// while other providers complete the square `q` with one economy QR of
    /// `[A_c^T | I]`, `O(n_c²(m_c + n_c))`. Rows of `q` past
    /// `min(m_c, n_c)` are an orthonormal basis of the complement that may
    /// differ by provider. Source packing, one transpose of each sector's
    /// factors, and owned factor publication are additional costs. An owned
    /// Host compact diagonal uses `W = V` and two compact factors under
    /// the boundary documented by [`Self::lq_compact`]. See [`Self::lq_compact`] for the compact alternative, storage and
    /// lazy-input behavior, errors, and example.
    ///
    /// `rows` and `cols` are the leg roles: the operation acts on the matrix
    /// view `self.permute(rows, cols)`, and the current split costs nothing
    /// extra (see [`Self::svd_compact`]'s *Leg roles*).
    ///
    /// # CUDA storage
    ///
    /// [`Self::qr_full`]'s *CUDA storage*, on each sector's transpose, read in
    /// place; the factors land transposed on the device.
    pub fn lq_full(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Lq<Self>, Error> {
        let engines = &mut cx.engines();
        S::factor(engines, self, rows, cols)
    }
}

impl<R, D, S> Tensor<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: FactorizationScalar,
    S: SpectraExec<R, D>,
{
    /// Returns only the singular values, in the payload's real dtype, grouped
    /// by provider-labelled coupled sector and descending within each sector.
    ///
    /// No factor tensor or intermediate bond is built. This is the least
    /// allocating member of the SVD family when only the spectrum is needed.
    /// Lazy adjoints are read through their owned parent,
    /// and an owned compact diagonal input is read and sorted directly without
    /// a dense solver for both multiplicity-free and checked-Generic providers;
    /// a nonfinite entry, here or in dense input, returns
    /// [`Error::Operation`] (an `InvalidArgument`: `svd input components must be finite`).
    /// A dense failure returns
    /// [`Error::Operation`]; if a provider cannot decode a sector label, its
    /// original error is available as the source. See [`Self::svd_compact`] for
    /// the decomposition contract and representative example.
    /// For the direct path, validating `B` source blocks, sorting `k_c` values
    /// in each of `G` sectors and sorting public labels costs
    /// `O(B + Σ_c k_c log k_c + G log G)` time and `O(Σ_c k_c + G)` space.
    ///
    /// `rows` and `cols` are the leg roles: the operation acts on the matrix
    /// view `self.permute(rows, cols)`, and the current split costs nothing
    /// extra (see [`Self::svd_compact`]'s *Leg roles*).
    ///
    /// # CUDA storage
    ///
    /// The device [`Self::svd_compact`]'s admission, finite-input check, routes
    /// and refusal of a lazy adjoint, on solvers that form no singular vector;
    /// the values of all sectors are then downloaded once, with the solver
    /// status of the small blocks. They are the bits of `svd_compact`'s `s`
    /// where symtn's kernel solves the block in both, and agree to rounding
    /// elsewhere.
    pub fn svd_vals(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<RealSpectra<R, D>, Error> {
        S::svd_vals(EXEC, &mut cx.engines(), self, rows, cols)
    }
}

impl<R, D> Tensor<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + TypedTensorTransformDispatch<R, D>,
    D: FactorizationScalar,
{
    pub(in crate::typed) fn svd_vals_host(
        &self,
        engines: &mut Engines<'_>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<RealSpectra<R, D>, Error> {
        self.with_leg_roles(engines, rows, cols, |t, engines| {
            t.factor_values(
                engines,
                FactorOp::SvdVals,
                symtn_matrixalgebra::seam::op::SvdVals,
            )
        })
    }
}

impl<R, D, S> Tensor<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: FactorizationScalar,
    S: SpectraExec<R, D>,
{
    /// Returns only the Hermitian eigenvalues, in the payload's real dtype,
    /// grouped by provider-labelled coupled sector and ascending within each
    /// sector.
    ///
    /// No eigenvector factor or bond space is built. The input must be an
    /// endomorphism and every sector must pass the same Hermiticity admission
    /// at `hermitian_tol` as [`Self::eigh_full`]. An owned Host compact diagonal is read directly for
    /// both multiplicity-free and checked-Generic providers: a nonfinite entry
    /// returns [`Error::Operation`] (an `InvalidArgument`: `eigh input components must be
    /// finite`; dense input too, after the endomorphism and stacking checks
    /// and before the Hermiticity check), the dense route's Hermiticity check is applied to the diagonal,
    /// and the eigenvalues are its real parts. Lazy adjoints use an
    /// operation-local dense payload. Dense failures return
    /// [`Error::Operation`],
    /// layout failures return [`Error::Core`], and an original provider or
    /// label-decoding error is available as the source. No spectrum is returned
    /// unless every sector succeeds.
    ///
    /// `rows` and `cols` are the leg roles: the operation acts on the matrix
    /// view `self.permute(rows, cols)`, and the current split costs nothing
    /// extra (see [`Self::svd_compact`]'s *Leg roles*).
    ///
    /// # CUDA storage
    ///
    /// The device [`Self::eigh_full`]'s admission and routes, on solvers that
    /// form no eigenvector. The finite-input check and the Hermitian check are
    /// one download each; the values of all sectors are then downloaded once,
    /// as in [`Self::svd_vals`]. A lazy adjoint is refused with
    /// [`Error::UnsupportedOnDevice`].
    pub fn eigh_vals(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
        hermitian_tol: HermitianTol,
    ) -> Result<RealSpectra<R, D>, Error> {
        S::eigh_vals(EXEC, &mut cx.engines(), self, rows, cols, hermitian_tol)
    }
}

impl<R, D> Tensor<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + TypedTensorTransformDispatch<R, D>,
    D: FactorizationScalar,
{
    pub(in crate::typed) fn eigh_vals_host(
        &self,
        engines: &mut Engines<'_>,
        rows: &[usize],
        cols: &[usize],
        hermitian_tol: HermitianTol,
    ) -> Result<RealSpectra<R, D>, Error> {
        self.with_leg_roles(engines, rows, cols, |t, engines| {
            t.factor_values(
                engines,
                FactorOp::EighVals,
                symtn_matrixalgebra::seam::op::EighVals { hermitian_tol },
            )
        })
    }
}

impl<R, D, S> Tensor<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: AdvancedLinalgScalar,
    // Carried across the whole eig row even though this member builds no
    // factor: the three are one API surface.
    <D as FactorScalar>::Eig: TensorScalar,
    S: EigExec<R, D>,
{
    /// Returns only the general eigenvalues as `Complex64` at every payload
    /// dtype, grouped by
    /// provider-labelled sector and ascending in lexicographic
    /// `(real(λ), imag(λ))` order within each sector.
    ///
    /// No eigenvector factor or bond space is built. The input must be an
    /// endomorphism. An owned Host compact diagonal is read directly for both
    /// multiplicity-free and checked-Generic providers: a nonfinite entry
    /// returns [`Error::Operation`] (an `InvalidArgument`: `eig input components must be
    /// finite`; dense input too, after the endomorphism and stacking checks),
    /// and an eigenvalue of infinite magnitude fails the dense
    /// route's eigenvalue check. Lazy adjoints use an operation-local dense
    /// payload.
    ///
    /// `rows` and `cols` are the leg roles: the operation acts on the matrix
    /// view `self.permute(rows, cols)`, and the current split costs nothing
    /// extra (see [`Self::svd_compact`]'s *Leg roles*).
    ///
    /// # CUDA storage
    ///
    /// [`Self::eig_full`]'s *CUDA storage* without its eigenvectors and their
    /// check.
    pub fn eig_vals(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<
        Vec<SectorSpectrum<<R as TypedSectorAdmission>::Sector, num_complex::Complex64>>,
        Error,
    > {
        S::eig_vals(EXEC, &mut cx.engines(), self, rows, cols)
    }

    /// Returns the general eigendecomposition `self * v = v * d` as an
    /// [`Eig`] of complex factors.
    ///
    /// For a diagonalizable input this gives
    /// `self = v * d * v^-1`. Both factors are complex even when the input is
    /// real, in the payload's own precision: `D::Eig` is `Complex64` for `f64`
    /// and `Complex64`, and `Complex32` for `f32` and `Complex32`. `v : codomain(self) <- W` holds right eigenvectors and compact
    /// `d : W <- W` holds their eigenvalues. Values are ascending in
    /// lexicographic `(real(λ), imag(λ))` order within each sector (dense
    /// sectors are sorted; MatrixAlgebraKit keeps `geev`'s order there).
    /// Each eigenvector column has unit 2-norm, as LAPACK `geev` returns it to
    /// MatrixAlgebraKit, and its largest-magnitude component is then made real
    /// and non-negative. Degenerate eigenbases remain backend-dependent.
    ///
    /// Both fusion modes promise `self * v ≈ v * d` to backward error and
    /// certify no eigenvector rank, as MatrixAlgebraKit `eig_full!`: a finite
    /// defective input returns its computed, possibly nearly parallel,
    /// eigenvectors. Checked Generic retains the exact source provider `Arc`.
    /// An owned Host compact diagonal reads its eigenvalues directly and
    /// builds a dense permutation factor, for both multiplicity-free and
    /// checked-Generic providers, after the same finite-input and eigenvalue
    /// checks as [`Self::eig_vals`]. Lazy adjoints use an operation-local
    /// dense payload.
    ///
    /// A non-endomorphism, non-finite input, invalid/non-finite eigenvalue,
    /// non-finite eigenvector entry, factor-layout failure, or provider
    /// failure returns no factors. The solver's results are checked
    /// eigenvalues first, then eigenvectors; both failures are a
    /// `DenseError::NumericalFailure` (a dense solver whose back-substitution
    /// overflows on a large Jordan block reports it here rather than
    /// returning NaN columns).
    /// The direct compact path sorts in `O(Σ_c n_c log n_c)` time and writes
    /// `O(Σ_c n_c²)` eigenvector elements; the dense route costs
    /// `O(Σ_c n_c³)` time.
    ///
    /// ```
    /// use symtn::sector::{charge, U1};
    /// use symtn::{Eig, GradedSpace, Tensor};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let v = GradedSpace::new(U1, [(charge(0), 2)])?;
    /// let a: Tensor<_, f64> = Tensor::isomorphism(engine, [&v], [&v])?.scale(engine, 2.0)?;
    /// let Eig { d, v: eigenvectors } = a.eig_full(engine, &[0], &[1])?;
    /// let inverse = eigenvectors.inv(engine, &[0], &[1])?;
    /// let rebuilt = eigenvectors.compose(engine, &d)?.compose(engine, &inverse)?;
    /// let a = a.convert::<num_complex::Complex64>(engine)?;
    /// assert!(rebuilt.sub(engine, &a)?.norm(engine)? < 1e-12);
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// `rows` and `cols` are the leg roles: the operation acts on the matrix
    /// view `self.permute(rows, cols)`, and the current split costs nothing
    /// extra (see [`Self::svd_compact`]'s *Leg roles*).
    ///
    /// # CUDA storage
    ///
    /// The solver is cuSOLVER's `Xgeev`, of CUDA 12.6 or newer; without it the
    /// call returns [`Error::Operation`] (a `DenseError::Unsupported`), as for
    /// a block above order 46340. The factors have the Host's order,
    /// normalization and gauge, and `d` is dense. A lazy adjoint is refused
    /// with [`Error::UnsupportedOnDevice`].
    ///
    /// **A block that the Host solves can be refused here.** `Xgeev` reports
    /// success for some blocks with a repeated eigenvalue whose vectors it got
    /// wrong or not finite; `s 1 + low rank` is such a block. So every
    /// eigenpair is checked on the device, and one with
    /// `|A v - v d| > 32 n eps |A|_F` (`n` the block's order, `eps` of the
    /// payload) fails the call with a `DenseError::NumericalFailure`. The
    /// check bounds the residual of each column; as on the Host, it does not
    /// say that the columns are independent. A block so small that its
    /// eigenvalues are subnormal can be refused too. Nothing is solved on the Host in
    /// its place: to do that, [`Self::place`] the tensor on a
    /// [`CpuEngine`], and the factors back.
    ///
    /// cuSOLVER solves one block at a time and part of it on the Host, and the
    /// call waits for each. Many small blocks are therefore slow, and the Host
    /// may well be the faster place for them.
    #[allow(clippy::type_complexity)]
    pub fn eig_full(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Eig<Tensor<R, <D as FactorScalar>::Eig, S::Factor>>, Error> {
        S::eig_full(EXEC, &mut cx.engines(), self, rows, cols)
    }

    /// Returns the truncated general eigendecomposition: the factors of
    /// [`Self::eig_full`] cut to the eigenpairs `truncation` keeps, with that
    /// decision (MatrixAlgebraKit and TensorKit `eig_trunc`).
    ///
    /// The result equals, bit for bit, the composition `eig_full` →
    /// [`Self::diagview`] of `d` → [`GradedSpace::find_truncated`] on the bond
    /// → [`Self::restrict_leg`] of `v`'s bond leg and both legs of `d`.
    /// Eigenvalues are ranked by magnitude `|λ|`. Kept states stay in the
    /// order of `eig_full`, and a sector with nothing kept is absent from the
    /// truncated bond. `self * v ≈ v * d` holds for the kept eigenpairs.
    ///
    /// Magnitudes that agree in exact arithmetic, such as those of a conjugate
    /// pair, may differ in the last place, so a cut between them keeps either
    /// one.
    ///
    /// The returned [`TruncatedSelection`] carries the kept bond subspace and
    /// `error`, MatrixAlgebraKit's `truncation_error`: the norm of the
    /// discarded eigenvalues, `sqrt(sum_c dim(c) sum_discarded |λ|²)`. **It is
    /// not the residual of an approximation of `self`** unless `self` is
    /// normal: the eigenvectors of a non-normal tensor are not orthogonal, and
    /// what the discarded eigenpairs contribute can be much larger or smaller.
    ///
    /// ```
    /// use num_complex::Complex64;
    /// use symtn::sector::{charge, U1};
    /// use symtn::{Eig, GradedSpace, Tensor, Truncation};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let leg = GradedSpace::new(U1, [(charge(0), 3)])?;
    /// // Upper triangular, with the eigenvalues on the diagonal.
    /// let a: Tensor<_, f64> = Tensor::from_subblock_fn(engine, [&leg], [&leg], |_, at| {
    ///     match at[0].cmp(&at[1]) {
    ///         std::cmp::Ordering::Equal => [-3.0, 1.0, 2.0][at[0]],
    ///         std::cmp::Ordering::Less => 1.0,
    ///         std::cmp::Ordering::Greater => 0.0,
    ///     }
    /// })?;
    /// let (Eig { d, v }, found) = a.eig_trunc(engine, &[0], &[1], &Truncation::rank(2))?;
    /// assert!((found.error - 1.0).abs() < 1e-12);
    ///
    /// let a = a.convert::<Complex64>(engine)?;
    /// let (left, right) = (a.compose(engine, &v)?, v.compose(engine, &d)?);
    /// assert!(left.sub(engine, &right)?.norm(engine)? < 1e-12);
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// Leg roles and storages are those of [`Self::eig_full`].
    ///
    /// # Cost
    ///
    /// [`Self::eig_full`]'s, then the spectrum read (`O(sum_c n_c)`),
    /// [`GradedSpace::find_truncated`]'s spectrum-sized decision, and
    /// [`Self::restrict_leg`]'s two copies of the kept payload.
    ///
    /// # CUDA storage
    ///
    /// The eigendecomposition runs as [`Self::eig_full`]'s *CUDA storage*
    /// says. Its transfers grow by one download, the `K = sum_c n_c` complex
    /// diagonal entries of `d`, gathered by one move launch, and by three
    /// small move tables uploaded (the spectrum gather and the two
    /// restrictions). The decision runs on the host; `v` and `d` are
    /// restricted on the device and never downloaded.
    ///
    /// # Errors
    ///
    /// Those of [`Self::eig_full`], [`GradedSpace::find_truncated`] and
    /// [`Self::restrict_leg`], before any factor is returned.
    #[allow(clippy::type_complexity)]
    pub fn eig_trunc(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
        truncation: &Truncation,
    ) -> Result<
        (
            Eig<Tensor<R, <D as FactorScalar>::Eig, S::Factor>>,
            TruncatedSelection<R>,
        ),
        Error,
    >
    where
        R::Mode: TypedTensorRootDispatch<R> + TypedTruncationDispatch<R>,
    {
        S::eig_trunc(EXEC, &mut cx.engines(), self, rows, cols, truncation)
    }
}

impl<R, D> Tensor<R, D>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + TypedTensorTransformDispatch<R, D>,
    D: AdvancedLinalgScalar,
    <D as FactorScalar>::Eig: TensorScalar,
{
    pub(in crate::typed) fn eig_vals_host(
        &self,
        engines: &mut Engines<'_>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<
        Vec<SectorSpectrum<<R as TypedSectorAdmission>::Sector, num_complex::Complex64>>,
        Error,
    > {
        self.with_leg_roles(engines, rows, cols, |t, engines| {
            t.factor_values(
                engines,
                FactorOp::EigVals,
                symtn_matrixalgebra::seam::op::EigVals,
            )
        })
    }

    pub(in crate::typed) fn eig_full_host(
        &self,
        engines: &mut Engines<'_>,
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Eig<Tensor<R, <D as FactorScalar>::Eig>>, Error> {
        self.with_leg_roles(engines, rows, cols, |t, engines| t.factor_eig_full(engines))
    }
}

impl<R, D, S> Tensor<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + TypedAdjointSpace<R> + TypedTensorTransformDispatch<R, D>,
    D: FactorizationScalar,
    S: TypedStorage<R, D>,
{
    /// Returns an orthonormal basis `n : codomain(self) <- W` for the left
    /// null space, satisfying `n^H * self ~= 0`.
    ///
    /// The null space is shape-based, as TensorKit/MatrixAlgebraKit's default
    /// `left_null` (`LeftNullViaQR`, `qr_null!`): in coupled sector `c` the
    /// fresh non-dual one-leg bond `W` has `(m_c - n_c)+` directions, the
    /// trailing columns of the sector's full QR, whatever the input's rank.
    /// A rank-deficient input therefore has a null space smaller than its
    /// numerical kernel. Sectors present only in the codomain contribute their
    /// whole degeneracy; sectors with zero nullity are absent.
    /// [`Self::right_null`] returns the corresponding basis on the domain side.
    ///
    /// Only sectors with `m_c > n_c` run dense work: on the native provider
    /// the Householder reflectors of `A_c` applied to `[0; I]`,
    /// `O(m_c n_c² + m_c² n_c)`, on other providers one economy QR of the
    /// `m_c x (n_c + m_c)` block `[A_c | I]`, `O(m_c^2 (n_c + m_c))`. The
    /// basis is any orthonormal basis of the complement and may differ by
    /// provider. A compact
    /// diagonal is square in every sector, so its null space is empty and is
    /// returned with no dense work. A nonfinite entry, dense or diagonal,
    /// returns [`Error::Operation`] (an `InvalidArgument`: `null input components must be
    /// finite`).
    /// Lazy adjoints use the opposite null space of their
    /// owned parent and return a detached result without filling the receiver
    /// cache. Checked results use the same provider instance as `self`. symtn
    /// creates the output bond only after every sector succeeds; otherwise it
    /// returns an error and no tensor.
    ///
    /// ```
    /// use symtn::sector::{charge, U1};
    /// use symtn::{GradedSpace, Tensor};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let v = GradedSpace::new(U1, [(charge(0), 2)])?;
    /// let zero: Tensor<_, f64> = Tensor::zeros(engine, [&v], [&v])?;
    /// let n = zero.left_null(engine, &[0], &[1])?;
    /// assert!(n.adjoint(engine)?.compose(engine, &zero)?.norm(engine)? < 1e-12);
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// # Rank-revealing null space
    ///
    /// TensorKit's `left_null(t; alg = :svd, trunc = (; atol, rtol, maxnullity))`
    /// is a composition, not a separate operation: [`Self::svd_full`], the
    /// diagonal of its `s` padded with the rectangular zeros to `u`'s bond
    /// ([`GradedSpace::extend_spectrum`](crate::GradedSpace::extend_spectrum)), the keep-below selection
    /// [`Truncation::below`](crate::Truncation::below) (intersected with
    /// [`Truncation::rank_smallest`](crate::Truncation::rank_smallest)
    /// for `maxnullity`), and [`Self::restrict_leg`] on `u`. MatrixAlgebraKit's
    /// default `trunc` is `rtol = eps(real(T))^(2/3)`. Each sector keeps its
    /// `(m_c - n_c)₊` rectangular directions plus one per singular value at
    /// or below `max(atol, rtol * ‖s‖)`, the weighted 2-norm of every sector.
    /// TensorKit's `trunc = notrunc()` keeps only the rectangular zeros of the
    /// sectors `s` has a block in (`MAK.truncate(::typeof(left_null!), (U, S),
    /// ::NoTruncation)` ranges over `blocks(S)`), so it matches this method
    /// only on sectors present in both codomain and domain: a codomain-only
    /// sector is dropped there, while this method keeps its whole degeneracy,
    /// as the QR-based default `qr_null` does.
    ///
    /// ```
    /// use std::sync::Arc;
    /// use symtn::sector::{charge, U1};
    /// use symtn::{GradedSpace, Svd, Tensor, Truncation};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let rule = Arc::new(U1);
    /// let tall = GradedSpace::new(Arc::clone(&rule), [(charge(0), 3)])?;
    /// let short = GradedSpace::new(rule, [(charge(0), 2)])?;
    /// // Rank one: the shape gives one null direction, the rank two.
    /// let a: Tensor<_, f64> = Tensor::from_subblock_fn(
    ///     engine, [&tall], [&short], |_, i| ((i[0] + 1) * (i[1] + 1)) as f64,
    /// )?;
    /// assert_eq!(a.left_null(engine, &[0], &[1])?.domain()[0].degeneracy(charge(0))?, 1);
    ///
    /// let Svd { u, s, .. } = a.svd_full(engine, &[0], &[1])?;
    /// let bond = &u.domain()[0];
    /// let spectrum = bond.extend_spectrum(&s.diagview(engine)?)?;
    /// let rtol = f64::EPSILON.powf(2.0 / 3.0);
    /// let null = bond.find_truncated(&spectrum, &Truncation::below(0.0, rtol))?;
    /// let n = u.restrict_leg(engine, &[(u.codomain_rank(), &null.selection)])?;
    /// assert_eq!(n.domain()[0].degeneracy(charge(0))?, 2);
    /// assert!(n.adjoint(engine)?.compose(engine, &a)?.norm(engine)? < 1e-12);
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// `rows` and `cols` are the leg roles: the operation acts on the matrix
    /// view `self.permute(rows, cols)`, and the current split costs nothing
    /// extra (see [`Self::svd_compact`]'s *Leg roles*).
    ///
    /// # CUDA storage
    ///
    /// [`Self::qr_full`]'s *CUDA storage*, forming only the columns of `q` past
    /// the first `n_c`, of the sectors with `m_c > n_c`. A compact diagonal or a
    /// lazy adjoint returns [`Error::UnsupportedOnDevice`].
    pub fn left_null(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Self, Error>
    where
        S: RoutedExec<R, D, op::LeftNull>,
    {
        let engines = &mut cx.engines();
        S::factor(engines, self, rows, cols)
    }

    /// Returns an orthonormal-row basis `n : W <- domain(self)` for the right
    /// null space, satisfying `self * n^H ~= 0`.
    ///
    /// The fresh bond contains `(n_c - m_c)+` directions per sector, the
    /// trailing rows of the sector's full LQ (TensorKit/MatrixAlgebraKit
    /// `RightNullViaLQ`, `lq_null!`). Only sectors with `n_c > m_c` run
    /// dense work, all in one batch on each sector's transpose `A_c^T`
    /// read in place: on the native provider the Householder reflectors of
    /// `A_c^T` applied to `[0; I]`, `O(n_c m_c² + n_c² m_c)`, on other
    /// providers one economy QR of the `n_c x (m_c + n_c)` block
    /// `[A_c^T | I]`, `O(n_c^2 (m_c + n_c))`; the basis is then transposed
    /// once. The basis is any orthonormal basis of the complement and may
    /// differ by provider. Compact diagonals
    /// return an empty null
    /// space directly; a lazy
    /// adjoint uses the left null space of its owned parent without
    /// materializing the receiver. Checked results use the source provider instance, and a
    /// failure returns no tensor.
    ///
    /// The rank-revealing right null space (TensorKit
    /// `right_null(t; alg = :svd, trunc)`) is the composition shown for
    /// [`Self::left_null`] on `vh`'s bond: pad `s`'s diagonal to
    /// `vh.codomain()[0]` and restrict `vh`'s leg `0`.
    ///
    /// ```
    /// use std::sync::Arc;
    /// use symtn::sector::{charge, U1};
    /// use symtn::{GradedSpace, Svd, Tensor, Truncation};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let rule = Arc::new(U1);
    /// let short = GradedSpace::new(Arc::clone(&rule), [(charge(0), 2)])?;
    /// let wide = GradedSpace::new(rule, [(charge(0), 3)])?;
    /// let a: Tensor<_, f64> = Tensor::from_subblock_fn(
    ///     engine, [&short], [&wide], |_, i| ((i[0] + 1) * (i[1] + 1)) as f64,
    /// )?;
    /// assert_eq!(a.right_null(engine, &[0], &[1])?.codomain()[0].degeneracy(charge(0))?, 1);
    ///
    /// let Svd { s, vh, .. } = a.svd_full(engine, &[0], &[1])?;
    /// let bond = &vh.codomain()[0];
    /// let spectrum = bond.extend_spectrum(&s.diagview(engine)?)?;
    /// let rtol = f64::EPSILON.powf(2.0 / 3.0);
    /// let null = bond.find_truncated(&spectrum, &Truncation::below(0.0, rtol))?;
    /// let n = vh.restrict_leg(engine, &[(0, &null.selection)])?;
    /// assert_eq!(n.codomain()[0].degeneracy(charge(0))?, 2);
    /// let n_adjoint = n.adjoint(engine)?;
    /// assert!(a.compose(engine, &n_adjoint)?.norm(engine)? < 1e-12);
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// `rows` and `cols` are the leg roles: the operation acts on the matrix
    /// view `self.permute(rows, cols)`, and the current split costs nothing
    /// extra (see [`Self::svd_compact`]'s *Leg roles*).
    ///
    /// # CUDA storage
    ///
    /// [`Self::left_null`]'s *CUDA storage*, on each sector's transpose, read in
    /// place; the basis lands transposed on the device.
    pub fn right_null(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Self, Error>
    where
        S: RoutedExec<R, D, op::RightNull>,
    {
        let engines = &mut cx.engines();
        S::factor(engines, self, rows, cols)
    }
}

impl<R, D, S> Tensor<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R> + TypedTensorTransformDispatch<R, D>,
    D: FactorizationScalar,
    S: RoutedExec<R, D, op::LeftPolar> + RoutedExec<R, D, op::RightPolar>,
{
    /// Returns the left polar decomposition `self = w * p` as a [`LeftPolar`].
    ///
    /// `w` lives on the input space `codomain(self) <- domain(self)` and is an
    /// isometry (`w^H * w = id` on the domain). The positive-semidefinite
    /// factor `p : domain(self) <- domain(self)` is `V * S * V^H` from the
    /// compact SVD. Every coupled-sector block must be at least as tall as it
    /// is wide. [`Self::right_polar`] handles wide blocks.
    ///
    /// `p` is unique. `w` is unique only when every coupled-sector block has
    /// full column rank; otherwise it is one valid isometry, which may differ
    /// by provider or engine width.
    ///
    /// Dense-input cost per coupled-sector block of `m_c x n_c` is its compact
    /// SVD plus the products `w = U V^H` (`m_c n_c^2`) and `p`
    /// (`n_c^3`, a full product where MatrixAlgebraKit uses a Hermitian
    /// rank-k update of half the work), `O(sum_c m_c * n_c * min(m_c, n_c))`
    /// in all. On the native provider the blocks run as one batch on the
    /// engine's lanes, each lane holding one block's SVD factors at a time,
    /// and write `w` and `p` straight into the outputs. An owned compact diagonal stores both factors
    /// compactly; use [`Self::materialize`] for dense buffers. A lazy
    /// adjoint runs the opposite decomposition on its owned parent and returns
    /// detached owned factors without materializing the receiver. Checked factors
    /// use the same provider instance as `self`. If that provider rejects an
    /// output space or any sector computation fails, no factors are returned.
    /// After the block-shape check, a nonfinite entry returns
    /// [`Error::Operation`] (an `InvalidArgument`: `polar input components must be finite`).
    ///
    /// ```
    /// use symtn::sector::{charge, U1};
    /// use symtn::{GradedSpace, LeftPolar, Tensor};
    ///
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let v = GradedSpace::new(U1, [(charge(0), 2)])?;
    /// let a: Tensor<_, f64> = Tensor::isomorphism(engine, [&v], [&v])?.scale(engine, 2.0)?;
    /// let LeftPolar { w, p } = a.left_polar(engine, &[0], &[1])?;
    /// assert!(w.compose(engine, &p)?.sub(engine, &a)?.norm(engine)? < 1e-12);
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// `rows` and `cols` are the leg roles: the operation acts on the matrix
    /// view `self.permute(rows, cols)`, and the current split costs nothing
    /// extra (see [`Self::svd_compact`]'s *Leg roles*).
    ///
    /// # Tracked storage
    ///
    /// With feature `autodiff`, a `Tracked` tensor is factored by the same
    /// Host kernel after the same admission, its factors this kernel's bit
    /// for bit, and differentiates in forward and reverse mode to any order
    /// under the session's `FactorizationAdTol`
    /// (`AdSession::set_factorization_tol`, required before the call). The kernel
    /// also keeps `P`'s eigenbasis from its SVD, two `n_c × n_c` payloads
    /// per sector held by the session, in which the rules solve `P`'s
    /// Sylvester equations: per sector a pass costs `O(m_c n_c^2)` products
    /// with `w` and `4 n_c^3` in the solves. A cotangent on `w`'s columns or
    /// `p`'s block past a sector's rank is refused under
    /// `DegeneracyPolicy::Strict`; a tangent there is cautioned.
    ///
    /// # CUDA storage
    ///
    /// The device [`Self::svd_compact`], with its admission, finite-input
    /// check, routes and refusal of a lazy adjoint, then the products on the
    /// device: `w`, `s vh` and `p` are each a contraction's core step over
    /// every sector, one grouped launch for the small ones and one GEMM for
    /// each large one, and `(p + p^H)/2`, which makes `p` exactly Hermitian, is
    /// two launches of the move kernel. A sector wider than tall is refused
    /// before any launch where `rows` and `cols` are the current split; other
    /// leg roles permute first.
    pub fn left_polar(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<LeftPolar<Self>, Error> {
        let engines = &mut cx.engines();
        <S as RoutedExec<R, D, op::LeftPolar>>::factor(engines, self, rows, cols)
    }

    /// Returns the right polar decomposition `self = p * wh` as a
    /// [`RightPolar`].
    ///
    /// `p : codomain(self) <- codomain(self)` is positive semidefinite and
    /// `wh` lives on the input space as a coisometry
    /// (`wh * wh^H = id` on the codomain). Every coupled-sector block must be
    /// at least as wide as it is tall. `p` is unique; `wh` only when every
    /// block has full row rank. Factor spaces are stated above;
    /// [`Self::left_polar`] describes the corresponding storage routes, lazy
    /// input handling, and cost. Checked factors use the source provider
    /// instance, and a failure returns no factors.
    ///
    /// `rows` and `cols` are the leg roles: the operation acts on the matrix
    /// view `self.permute(rows, cols)`, and the current split costs nothing
    /// extra (see [`Self::svd_compact`]'s *Leg roles*).
    ///
    /// # Tracked storage
    ///
    /// As [`Self::left_polar`], the left rule applied to the adjoint
    /// problem `selfᴴ = wh^H p`.
    ///
    /// # CUDA storage
    ///
    /// As [`Self::left_polar`], with the products `wh`, `s u^H` and `p`.
    pub fn right_polar(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<RightPolar<Self>, Error> {
        let engines = &mut cx.engines();
        <S as RoutedExec<R, D, op::RightPolar>>::factor(engines, self, rows, cols)
    }
}

impl<R, D, S> Tensor<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: AdvancedLinalgScalar,
    S: SolveExec<R, D>,
{
    /// TensorKit 0.17 / MatrixAlgebraKit `inv`: the true inverse `t^-1` of a
    /// nonsingular map, defined by `t * t^-1 = id` on the codomain and
    /// `t^-1 * t = id` on the domain. Computed per coupled sector as the exact
    /// dense solve `t_c X_c = 1`, not as a spectral function — there is no
    /// truncation policy to apply and no factor tensor to build.
    ///
    /// # Domain
    ///
    /// TensorKit asks for `codomain ≅ domain` — **isomorphic, not equal** —
    /// and returns a map `domain <- codomain`. This facade's seam agrees: a
    /// rank-one codomain and a rank-two domain with the same coupled-sector
    /// dimensions are accepted, and the result carries the two spaces swapped.
    /// The pin is `inv_accepts_isomorphic_unequal_spaces_and_rejects_nonisomorphic`.
    ///
    /// # Errors
    ///
    /// - [`Error::Operation`] with `SpaceMismatch` when the two sides are not
    ///   isomorphic (TensorKit `SpaceMismatch`).
    /// - [`Error::Operation`] with `Dense(NumericalFailure)` when a
    ///   coupled-sector block is singular, in both storages: the dense solve
    ///   fails, and the compact arm finds a zero entry before any solve runs.
    ///   Never a panic; pinned by
    ///   `inv_of_a_singular_sector_fails_on_both_storages_and_keeps_the_source`.
    ///
    /// # Complexity
    ///
    /// Dense input: `O(Σ_c n_c³)`, one LU solve per coupled sector. Compact
    /// input (a spectrum factor, TensorKit's
    /// `DiagonalTensorMap`): the
    /// **O(rank) elementwise-reciprocal arm**, `1/s_i` over the `Σ_c k_c`
    /// stored values, and the result stays compact — matching TensorKit's
    /// `inv(::DiagonalTensorMap)`, which is `inv.(d.data)`. Nothing dense is
    /// built on either side of that arm. A host lazy adjoint solves its owned
    /// parent and returns a detached owned adjoint of that inverse; it does not
    /// allocate or publish a separate receiver-materialization payload.
    ///
    /// Checked Generic performs the same isomorphism preflight, admits the
    /// swapped output with the source provider `Arc` before output allocation
    /// or dense work, and preserves provider admission failures as typed errors.
    /// Every compact input, in any bond layout and fusion mode, takes the same
    /// elementwise-reciprocal arm, with the same zero-entry error and the same
    /// NaN/infinity pass-through, and stays compact on its own space.
    ///
    /// `rows` and `cols` are the leg roles: the operation acts on the matrix
    /// view `self.permute(rows, cols)`, and the current split costs nothing
    /// extra (see [`Self::svd_compact`]'s *Leg roles*).
    ///
    /// # CUDA storage
    ///
    /// As for [`Self::solve`], with cuBLAS's `getriBatched` in place of the
    /// batched solves, and against the identity for a block solved on its own.
    /// Writing the identity costs two uploads.
    pub fn inv(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Self, Error> {
        S::inv(EXEC, &mut cx.engines(), self, rows, cols)
    }
}

impl<R, D, S> Tensor<R, D, S>
where
    R: TypedSectorAdmission,
    R::Mode: FusionMode<R>,
    D: AdvancedLinalgScalar,
    S: ExpExec<R, D>,
{
    /// The matrix exponential `exp(t) = Σ_k t^k / k!`, evaluated per coupled
    /// sector — TensorKit's `exp`, which copies and calls `exp!`: check
    /// `domain == codomain`, then exponentiate every block.
    ///
    /// # Domain
    ///
    /// Any endomorphism, of any dtype. Multiplicity-free tensors retain the
    /// original two dense routes:
    ///
    /// - **Hermitian blocks** take the spectral function of the Hermitian
    ///   eigendecomposition `A = V D Vᴴ` in MatrixAlgebraKit's
    ///   `MatrixFunctionViaEigh` form `exp(A) = Y Yᴴ` with `Y = V exp(D/2)`,
    ///   made exactly Hermitian. The result is therefore finite wherever it is
    ///   representable, even where `exp` of an eigenvalue alone overflows
    ///   (`[[355, 355], [355, 355]]`, eigenvalues `0` and `710`, has the finite
    ///   entries `(e^710 ± 1) / 2`).
    /// - **Everything else** takes blockwise scaling-and-squaring Padé [13/13]
    ///   (Higham 2005). Non-normal, defective and complex non-Hermitian blocks
    ///   are all in domain; nothing is symmetrized.
    ///
    /// The mathematical and blockwise contract matches the referenced
    /// implementation, but bitwise output does not. symtn's general dense route
    /// always uses Padé [13/13], while the referenced implementation delegates
    /// dense algorithm selection and may choose a lower degree for a small-norm
    /// block. The results agree only up to their numerical approximation; pinned
    /// source coordinates are recorded in `symtn/references.md`.
    ///
    /// The **compact** arm is TensorKit's
    /// `exp(::DiagonalTensorMap)`: unconditionally elementwise, with no
    /// hermiticity gate, for every compact input in any bond layout and
    /// fusion mode. Nonfinite entries map through `exp` without an error.
    ///
    /// # Errors
    ///
    /// - [`Error::Operation`] when the input is not an endomorphism
    ///   (`codomain != domain`), when any block holds a nonfinite entry, which
    ///   is refused before any block is exponentiated, when a general block's
    ///   column 1-norm overflows to infinity although every entry is finite,
    ///   when a Hermitian block's eigendecomposition returns a nonfinite
    ///   eigenvalue, or when the backend fails; of the last three the first
    ///   failing coupled sector's error is returned. Nothing is published
    ///   unless every coupled sector succeeded.
    /// - [`Error::Core`] / [`Error::FusionAlgebra`] only from building the
    ///   output space or materializing a lazy adjoint, before any block is
    ///   exponentiated; neither dense route (Hermitian or Padé) composes
    ///   tensors or raises them. Leg-role errors are those of [`Self::svd_compact`]'s *Leg roles*.
    ///
    /// # Overflow
    ///
    /// An exponential of dense input too large for `D` is returned and not
    /// refused, on every storage. In a coupled-sector block with an entry that
    /// overflows, any entry can then be infinite or NaN, also one whose value
    /// is representable: a later squaring multiplies an infinity by zero.
    /// Every other block, and every other member of a stack, keeps its values.
    ///
    /// # Complexity
    ///
    /// Dense input is `O(Σ_c n_c³)`: Hermitian blocks use one
    /// eigendecomposition plus the product `Y Yᴴ` (`n_c³`, a full product
    /// where MatrixAlgebraKit's real branch uses a symmetric rank-k update of
    /// half the work). On the native provider the blocks run as one batch on
    /// the engine's lanes, each lane holding one block's eigenvectors and
    /// eigenvalues (`n_c² + n_c` elements) at a time, and write straight into
    /// the output. All general blocks, including
    /// checked-Generic, use six products, one solve and the necessary Padé
    /// squarings per sector, on the same lanes, each lane holding
    /// `6 n_c² + n_c` elements of scratch. Coupled sectors are
    /// never mixed. A dense lazy adjoint builds one operation-local logical
    /// payload per call, released with the call. Compact input remains
    /// `O(rank)` elementwise in every fusion mode.
    ///
    /// TensorKit's diagonal implementation is the reference for the compact
    /// branch; this method never panics for a supported tensor contract.
    ///
    /// ```
    /// use symtn::sector::{charge, U1};
    /// use symtn::{GradedSpace, Tensor};
    /// let engine = &mut symtn::CpuEngine::serial();
    /// let v = GradedSpace::new(U1, [(charge(0), 2), (charge(1), 1)])?;
    /// let zero: Tensor<_, f64> = Tensor::zeros(engine, [&v], [&v])?;
    /// let id: Tensor<_, f64> = Tensor::isomorphism(engine, [&v], [&v])?;
    /// assert!(zero.exp(engine, &[0], &[1])?.dense_data()?.iter().zip(id.dense_data()?).all(|(a, b)| (a - b).abs() < 1e-15));
    /// # Ok::<(), symtn::Error>(())
    /// ```
    ///
    /// `rows` and `cols` are the leg roles: the operation acts on the matrix
    /// view `self.permute(rows, cols)`, and the current split costs nothing
    /// extra (see [`Self::svd_compact`]'s *Leg roles*).
    ///
    /// # CUDA storage
    ///
    /// The Host's algorithm for each kind of block, on the device. One launch
    /// and one download decide the kind of the tensor. A Hermitian one takes
    /// the eigendecomposition of [`Self::eigh_full`], one more download and one
    /// upload of the eigenvalues, and two products. For any other, all blocks
    /// are downloaded, balanced and scaled by the Host's own code and uploaded
    /// once, which is `O(Σ_c n_c²)` next to the `O(Σ_c n_c³)` of the solve; the
    /// six products, the solve of [`Self::solve`] and the squarings run on the
    /// device. The result agrees with the Host's to rounding, except in a block
    /// that overflows (see *Overflow*).
    ///
    /// The errors are the Host's. A lazy adjoint is
    /// [`Error::UnsupportedOnDevice`]; a compact diagonal is dense on a device
    /// (see [`Self::place`]).
    pub fn exp(
        &self,
        cx: &mut (impl ExecContext + ?Sized),
        rows: &[usize],
        cols: &[usize],
    ) -> Result<Self, Error> {
        S::exp(EXEC, &mut cx.engines(), self, rows, cols)
    }
}
