//! Nested derivatives: a derivative is tracked, so it differentiates again.
//! Each loss is checked against its closed-form second derivative
//! `d² Re L(x + tδ) / dt²` at `t = 0`, written out with untracked operations
//! and TensorKit's dimension-weighted inner product, through all three
//! compositions: `jvp_scalar` of `jvp_scalar`, `jvp` of `grad` (a
//! Hessian-vector product `Hδ`) and `grad` of `Re inner(δ, grad)` (`Hδ`
//! again). `Re inner(c, Hδ) = Re inner(δ, Hc)` checks that the Hessian is
//! symmetric in that metric.

use super::*;

/// A loss of one tracked tensor.
type TrackedLoss<'a, R, D> = &'a dyn Fn(&mut AdSession<'_>, &TensorMap<R, D, Tracked>) -> AdScalar;

/// `d² Re L(x + tδ) / dt²` at `t = 0`, from untracked operations.
type Oracle<'a, R, D> = &'a dyn Fn(&mut CpuEngine, &Case<R, D>) -> f64;

impl<R, D> Case<R, D>
where
    R: TensorRule<D> + Send + Sync,
    D: TensorScalar + Numeric,
{
    fn norm2(&self, t: &TensorMap<R, D>) -> f64 {
        tk_inner(t, t, &self.dim).re
    }

    /// `Re inner(x, δ)`.
    fn along(&self) -> f64 {
        tk_inner(&self.x, &self.delta, &self.dim).re
    }

    /// The second derivative of `loss` along `δ` three ways against
    /// `oracle`, the two Hessian-vector products against each other, and
    /// the Hessian's symmetry on `δ` and `c`.
    fn check_second(
        &self,
        engine: &mut CpuEngine,
        loss: TrackedLoss<'_, R, D>,
        oracle: Oracle<'_, R, D>,
    ) {
        let ad = AdRuntime::new().unwrap();
        let (forward, forward_reverse, reverse_reverse, along_c) = ad
            .session(engine, |s| {
                let x = s.variable(&self.x)?;
                let l = loss(s, &x);
                let dl = s.jvp_scalar(&l, &x, &self.delta)?;
                let ddl = s.jvp_scalar(&dl, &x, &self.delta)?;
                let g = s.grad(&l, &x)?;
                let hd = s.jvp(&g, &x, &self.delta)?;
                let hc = s.jvp(&g, &x, &self.cotangent)?;
                let delta = s.constant(&self.delta)?;
                let projected = delta.inner(s, &g).unwrap();
                let hd_reverse = s.grad(&projected, &x)?;
                Ok::<_, Error>((
                    s.value(&ddl)?,
                    s.value(&hd)?,
                    s.value(&hd_reverse)?,
                    s.value(&hc)?,
                ))
            })
            .unwrap();
        let want = oracle(engine, self);
        let terms = self.x.dense_data().unwrap().len();
        let scale = self.norm2(&self.delta).max(1.0) * self.norm2(&self.x).max(1.0);
        assert_close_scaled("jvp(jvp)", forward.re, want, terms, scale);
        let got = tk_inner(&self.delta, &forward_reverse, &self.dim).re;
        assert_close_scaled("jvp(grad)", got, want, terms, scale);
        assert_slices_close_scaled(
            "grad(grad)",
            reverse_reverse.dense_data().unwrap(),
            forward_reverse.dense_data().unwrap(),
            terms,
            scale,
        );
        let lhs = tk_inner(&self.cotangent, &forward_reverse, &self.dim).re;
        let rhs = tk_inner(&self.delta, &along_c, &self.dim).re;
        assert_close_scaled("symmetric", lhs, rhs, terms, scale);
    }

    /// Losses on `V ⊗ V ← V` with the cotangent `c` a constant:
    ///
    /// - `‖α·permute(x) + β·c‖²` (scale, axpby, permute, inner):
    ///   `2|α|²‖δ‖²`;
    /// - `tr(x† ∘ x) = ‖x‖²` (adjoint, compose, tr): `2‖δ‖²`;
    /// - `Re inner(C, contract(x, x†))` (contract, adjoint, inner):
    ///   `2 Re inner(C, contract(δ, δ†))`;
    /// - `‖contract(x, x†)‖²`, with `K(a, b) = contract(a, b†)`:
    ///   `2‖K(δ, x) + K(x, δ)‖² + 4 Re inner(K(x, x), K(δ, δ))`; its
    ///   cotangent depends on `x`, so reverse over reverse transposes toward
    ///   that cotangent too, through the twisted, conjugated operand;
    /// - `norm(x)`: `(‖δ‖² − (Re inner(x, δ))²/‖x‖²)/‖x‖`;
    /// - `Re inner(c, normalize(x)) = a/n` with `a = Re inner(c, x)` (norm,
    ///   recip, scale_by): `−2a'n'/n² − a n''/n² + 2a n'²/n³`, `n' = Re
    ///   inner(x, δ)/n`, `n'' = (‖δ‖² − n'²)/n`;
    /// - `ln q + exp(−q/q₀)`, `q = inner(x, x)` and `q₀` its value at `x`:
    ///   `q''/q − q'²/q² + e^{−q/q₀}(q'²/q₀² − q''/q₀)`, `q' = 2 Re inner(x,
    ///   δ)`, `q'' = 2‖δ‖²`.
    fn check_losses(&self, engine: &mut CpuEngine) {
        let (alpha, beta) = (self.alpha, D::from_real(-0.7));
        let c = &self.cotangent;
        let alpha2 = alpha.widen_complex().norm_sqr();
        let permuted = c.permute(engine, &[2, 0], &[1]).unwrap();
        self.check_second(
            engine,
            &|s, x| {
                let c = s.constant(&permuted).unwrap();
                let y = x
                    .permute(s, &[2, 0], &[1])
                    .unwrap()
                    .scale(s, alpha)
                    .unwrap();
                let y = y.axpby(s, D::from_real(1.0), &c, beta).unwrap();
                y.inner(s, &y).unwrap()
            },
            &|_, case| 2.0 * alpha2 * case.norm2(&case.delta),
        );
        self.check_second(
            engine,
            &|s, x| {
                let adjoint = x.adjoint(s).unwrap();
                adjoint.compose(s, x).unwrap().tr(s).unwrap()
            },
            &|_, case| 2.0 * case.norm2(&case.delta),
        );
        let target = contract_with_adjoint(engine, c, &self.x);
        self.check_second(
            engine,
            &|s, x| {
                let target = s.constant(&target).unwrap();
                let adjoint = x.adjoint(s).unwrap();
                let y = x.contract(s, &adjoint, &SPEC_TWO).unwrap();
                target.inner(s, &y).unwrap()
            },
            &|e, case| {
                let y = contract_with_adjoint(e, &case.delta, &case.delta);
                2.0 * tk_inner(&target, &y, &case.dim).re
            },
        );
        self.check_second(
            engine,
            &|s, x| {
                let adjoint = x.adjoint(s).unwrap();
                let y = x.contract(s, &adjoint, &SPEC_TWO).unwrap();
                y.inner(s, &y).unwrap()
            },
            &|e, case| {
                let (x, delta) = (&case.x, &case.delta);
                let one = D::from_real(1.0);
                let other = contract_with_adjoint(e, x, delta);
                let first = contract_with_adjoint(e, delta, x)
                    .axpby(e, one, &other, one)
                    .unwrap();
                let y = contract_with_adjoint(e, x, x);
                let curvature = contract_with_adjoint(e, delta, delta);
                2.0 * case.norm2(&first) + 4.0 * tk_inner(&y, &curvature, &case.dim).re
            },
        );
        self.check_second(engine, &|s, x| x.norm(s, 2.0).unwrap(), &|_, case| {
            let n = case.norm2(&case.x).sqrt();
            (case.norm2(&case.delta) - case.along().powi(2) / (n * n)) / n
        });
        self.check_second(
            engine,
            &|s, x| {
                let c = s.constant(c).unwrap();
                let y = x.normalize(s, 2.0).unwrap();
                c.inner(s, &y).unwrap()
            },
            &|_, case| {
                let n = case.norm2(&case.x).sqrt();
                let a = tk_inner(&case.cotangent, &case.x, &case.dim).re;
                let da = tk_inner(&case.cotangent, &case.delta, &case.dim).re;
                let dn = case.along() / n;
                let ddn = (case.norm2(&case.delta) - dn * dn) / n;
                -2.0 * da * dn / (n * n) - a * ddn / (n * n) + 2.0 * a * dn * dn / (n * n * n)
            },
        );
        let q0 = self.norm2(&self.x);
        self.check_second(
            engine,
            &|s, x| {
                let q = x.inner(s, x).unwrap();
                let decay = q.mul(s, -1.0 / q0).unwrap().exp(s).unwrap();
                q.ln(s).unwrap().add(s, &decay).unwrap()
            },
            &|_, case| {
                let q = case.norm2(&case.x);
                let (dq, ddq) = (2.0 * case.along(), 2.0 * case.norm2(&case.delta));
                let decay = (-q / q0).exp();
                ddq / q - dq * dq / (q * q) + decay * (dq * dq / (q0 * q0) - ddq / q0)
            },
        );
    }

    /// Losses on an endomorphism `V ⊗ V ← V ⊗ V`: `tr(x³)` (compose, tr):
    /// `6 Re tr(x δ²)`; and the full `trace_pairs` of `x ∘ x` read by
    /// `scalar`: `2 Re` of that of `δ ∘ δ`.
    fn check_endomorphism_losses(&self, engine: &mut CpuEngine) {
        self.check_second(
            engine,
            &|s, x| {
                let square = x.compose(s, x).unwrap();
                square.compose(s, x).unwrap().tr(s).unwrap()
            },
            &|e, case| {
                let square = case.delta.compose(e, &case.delta).unwrap();
                6.0 * case
                    .x
                    .compose(e, &square)
                    .unwrap()
                    .tr(e)
                    .unwrap()
                    .widen_complex()
                    .re
            },
        );
        let pairs = [(0, 2), (1, 3)];
        self.check_second(
            engine,
            &|s, x| {
                let square = x.compose(s, x).unwrap();
                square.trace_pairs(s, &pairs).unwrap().scalar(s).unwrap()
            },
            &|e, case| {
                let square = case.delta.compose(e, &case.delta).unwrap();
                let trace = square.trace_pairs(e, &pairs).unwrap().scalar(e).unwrap();
                2.0 * trace.widen_complex().re
            },
        );
    }
}

/// `contract(a, b†)` over [`SPEC_TWO`]: `b†` has `A`'s partner's axis
/// spaces `(V, V*, V*)`.
fn contract_with_adjoint<R, D>(
    engine: &mut CpuEngine,
    a: &TensorMap<R, D>,
    b: &TensorMap<R, D>,
) -> TensorMap<R, D>
where
    R: TensorRule<D>,
    D: TensorScalar,
{
    let adjoint = b.adjoint(engine).unwrap();
    a.contract(engine, &adjoint, &SPEC_TWO).unwrap()
}

/// Every second-order composition through every linear and scalar rule, on
/// U(1), SU(2) (a metric error shows as a wrong `dim(c)` factor) and fZ2 ⊠
/// U(1) (twists in the contraction and transform rules), real and complex.
#[test]
fn second_derivatives() {
    let engine = &mut CpuEngine::serial();
    let (u1, su2, fermion) = (u1_leg_2_3_2(), su2_leg_2_2_1(), fz2_u1_legs().0);
    let endo = (2, 2);
    case(engine, u1.clone(), REAL_ALPHA, vec![1.0], |_| 1.0).check_losses(engine);
    case(engine, u1.clone(), COMPLEX_ALPHA, complex_phases(), |_| 1.0).check_losses(engine);
    case_on(engine, &u1, endo, REAL_ALPHA, vec![1.0], |_| 1.0).check_endomorphism_losses(engine);
    case(engine, su2.clone(), REAL_ALPHA, vec![1.0], su2_dim).check_losses(engine);
    case(
        engine,
        su2.clone(),
        COMPLEX_ALPHA,
        complex_phases(),
        su2_dim,
    )
    .check_losses(engine);
    case_on(engine, &su2, endo, REAL_ALPHA, vec![1.0], su2_dim).check_endomorphism_losses(engine);
    case_on(engine, &su2, endo, COMPLEX_ALPHA, complex_phases(), su2_dim)
        .check_endomorphism_losses(engine);
    case(engine, fermion.clone(), REAL_ALPHA, vec![1.0], |_| 1.0).check_losses(engine);
    case(
        engine,
        fermion.clone(),
        COMPLEX_ALPHA,
        complex_phases(),
        |_| 1.0,
    )
    .check_losses(engine);
    case_on(engine, &fermion, endo, REAL_ALPHA, vec![1.0], |_| 1.0)
        .check_endomorphism_losses(engine);
    case_on(
        engine,
        &fermion,
        endo,
        COMPLEX_ALPHA,
        complex_phases(),
        |_| 1.0,
    )
    .check_endomorphism_losses(engine);
}

/// Derivatives of `g`, the gradient with respect to `a` of `z · norm(f₀)`,
/// `f₀` the first factor of `F(a)` and `z` a scalar variable: `jvp` of `g`
/// along `a`, `grad` of `inner(δ, g)` with respect to `a`, and its
/// `jvp_scalar` along `z`, where only the pullback's cotangent moves.
fn nested_through<F, R>(
    s: &mut AdSession<'_>,
    a: &TensorMap<R, f64>,
    delta: &TensorMap<R, f64>,
) -> [Error; 3]
where
    F: Factorization,
    R: TensorRule<f64> + Send + Sync,
{
    let (a, z) = (s.variable(a).unwrap(), s.scalar_variable(1.5).unwrap());
    let f = F::tracked(s, &a).unwrap();
    let loss = F::parts(&f)[0].norm(s, 2.0).unwrap().mul(s, &z).unwrap();
    let g = s.grad(&loss, &a).unwrap();
    let forward = s.jvp(&g, &a, delta).unwrap_err();
    let delta = s.constant(delta).unwrap();
    let projected = delta.inner(s, &g).unwrap();
    [
        forward,
        s.grad(&projected, &a).unwrap_err(),
        s.jvp_scalar(&projected, &z, &1.0).unwrap_err(),
    ]
}

/// A derivative through a factorization is first order only: its fused
/// pullback has no rule, so `jvp` of a gradient through it is refused as
/// forward mode through the factorization, and `grad` of one, or a `jvp`
/// that reaches only the pullback, as its second order: typed, never
/// computed without the pullback's own dependence.
#[test]
fn factorization_second_order_refused() {
    let engine = &mut CpuEngine::serial();
    let leg = u1_leg_2_3_2();
    let x = factor_fixture::<SvdOp, _, f64>(engine, &leg, (2, 1), |_| 1.0, None);
    let square = factor_fixture::<EighOp, _, f64>(engine, &leg, (1, 1), |_| 1.0, None);
    let refusals = AdRuntime::new()
        .unwrap()
        .session(engine, |s| {
            s.set_factorization_tol(STRICT)?;
            Ok::<_, Error>([
                (
                    nested_through::<EighOp, _>(s, &square.a, &square.delta),
                    ["eigh_full in forward mode", "eigh_full at second order"],
                ),
                (
                    nested_through::<SvdOp, _>(s, &x.a, &x.delta),
                    ["svd_compact in forward mode", "svd_compact at second order"],
                ),
                (
                    nested_through::<QrOp<false>, _>(s, &x.a, &x.delta),
                    ["qr_compact in forward mode", "qr_compact at second order"],
                ),
                (
                    nested_through::<QrOp<true>, _>(s, &x.a, &x.delta),
                    ["lq_compact in forward mode", "lq_compact at second order"],
                ),
            ])
        })
        .unwrap();
    for ([forward, reverse, mixed], [forward_mode, second_order]) in refusals {
        let refused = |operation| Error::UnsupportedAutodiff { operation };
        assert_eq!(forward, refused(forward_mode));
        assert_eq!(reverse, refused(second_order));
        assert_eq!(mixed, refused(second_order));
    }
}

/// Rules run only on the active path: a factorization of another variable
/// `y` does not block second derivatives with respect to `x`. `L =
/// inner(x, x) · norm(d)`, `d` the eigenvalues of `y`, has `Hδ = 2 norm(d)
/// δ`.
#[test]
fn inactive_factorization_nests() {
    let engine = &mut CpuEngine::serial();
    let leg = su2_leg_2_2_1();
    let fixture = case(engine, leg.clone(), REAL_ALPHA, vec![1.0], su2_dim);
    let square = factor_fixture::<EighOp, _, f64>(engine, &leg, (1, 1), su2_dim, None);
    let norm_d = EighOp::untracked(engine, &square.a)
        .unwrap()
        .d
        .norm(engine, 2.0)
        .unwrap();
    let [forward, reverse] = AdRuntime::new()
        .unwrap()
        .session(engine, |s| {
            s.set_factorization_tol(STRICT)?;
            let (x, y) = (s.variable(&fixture.x)?, s.variable(&square.a)?);
            let n = EighOp::tracked(s, &y).unwrap().d.norm(s, 2.0).unwrap();
            let loss = x.inner(s, &x).unwrap().mul(s, &n)?;
            let g = s.grad(&loss, &x)?;
            let forward = s.jvp(&g, &x, &fixture.delta)?;
            let delta = s.constant(&fixture.delta)?;
            let projected = delta.inner(s, &g).unwrap();
            let reverse = s.grad(&projected, &x)?;
            Ok::<_, Error>([s.value(&forward)?, s.value(&reverse)?])
        })
        .unwrap();
    let want = fixture.delta.scale(engine, 2.0 * norm_d).unwrap();
    let want = want.dense_data().unwrap();
    for got in [forward, reverse] {
        assert_slices_close_scaled("Hδ", got.dense_data().unwrap(), want, want.len(), 1.0);
    }
}

/// A scalar parameter differentiated twice: the open 1D Ising chain of four
/// spins (three bonds, coupling `J`) has `Z = Σ_s e^{βJ Σ s_i s_{i+1}} =
/// 2 (2 cosh βJ)³`, so `d ln Z / dβ = 3J tanh βJ` and `d² ln Z / dβ² =
/// 3 J² sech²(βJ)`. Here `Z = tr(T³ E)` on a Z2 leg `even ⊕ odd`, where the
/// transfer matrix is `T = e^{βJ} 1 + e^{−βJ} P` (`P = ±1` on even and odd,
/// so `T` is `2 cosh βJ`, `2 sinh βJ`) and `E = 2` on even, 0 on odd, the
/// uniform boundary vectors: `ln`, `exp`, `scale` by a tracked scalar,
/// `axpby`, `compose` and `tr`. The second derivative is taken as
/// `jvp_scalar` of `jvp_scalar`, `jvp_scalar` of `grad` and `grad` of
/// `grad` with respect to β; `jvp` of the tensor `T` along β is
/// `dT/dβ = 2J sinh βJ, 2J cosh βJ`.
#[test]
fn ising_specific_heat() {
    use crate::sector::{ZNFusionRule, ZNIrrep};
    let (j, beta) = (0.8_f64, 0.6_f64);
    let engine = &mut CpuEngine::serial();
    let runtime = Runtime::new();
    let even = ZNIrrep::new(0, 2).unwrap();
    let leg = GradedSpace::try_new(
        Arc::new(ZNFusionRule::new(2).unwrap()),
        [(even, 1), (ZNIrrep::new(1, 2).unwrap(), 1)],
    )
    .unwrap();
    let mut diagonal = |even_value: f64, odd_value: f64| {
        TensorMap::<_, f64>::from_subblock_fn(engine, &runtime, [&leg], [&leg], |trees, _| {
            if *trees.coupled() == even {
                even_value
            } else {
                odd_value
            }
        })
        .unwrap()
    };
    let (one, parity, boundary) = (diagonal(1.0, 1.0), diagonal(1.0, -1.0), diagonal(2.0, 0.0));
    let (bj, jj) = (beta * j, 2.0 * j);
    let tangent_t = diagonal(jj * bj.sinh(), jj * bj.cosh());
    let (first, seconds, dt) = AdRuntime::new()
        .unwrap()
        .session(engine, |s| {
            let b = s.scalar_variable(beta)?;
            let up = b.mul(s, j)?.exp(s)?;
            let down = b.mul(s, -j)?.exp(s)?;
            let (one, parity, boundary) = (
                s.constant(&one)?,
                s.constant(&parity)?,
                s.constant(&boundary)?,
            );
            let even_part = one.scale(s, &up)?;
            let odd_part = parity.scale(s, &down)?;
            let t = even_part.axpby(s, 1.0, &odd_part, 1.0)?;
            let z = t
                .compose(s, &t)?
                .compose(s, &t)?
                .compose(s, &boundary)?
                .tr(s)?;
            let ln_z = z.ln(s)?;
            let forward = s.jvp_scalar(&ln_z, &b, &1.0)?;
            let reverse = s.grad(&ln_z, &b)?;
            let seconds = [
                s.jvp_scalar(&forward, &b, &1.0)?,
                s.jvp_scalar(&reverse, &b, &1.0)?,
                s.grad(&reverse, &b)?,
            ];
            let dt = s.jvp(&t, &b, &1.0)?;
            Ok::<_, Error>((
                [s.value(&forward)?, s.value(&reverse)?],
                seconds.map(|second| s.value(&second).unwrap()),
                s.value(&dt)?,
            ))
        })
        .unwrap();
    let want = 3.0 * j * bj.tanh();
    for got in first {
        assert_close_scaled("d ln Z / dβ", got.re, want, 8, 1.0);
    }
    let want = 3.0 * (j / bj.cosh()).powi(2);
    for got in seconds {
        assert_close_scaled("d² ln Z / dβ²", got.re, want, 8, 1.0);
    }
    let want = tangent_t.dense_data().unwrap();
    assert_slices_close_scaled("dT / dβ", dt.dense_data().unwrap(), want, 2, 1.0);
}
