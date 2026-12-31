//! Per-call cost of a tracked `scale` against the untracked one on a serial
//! CPU engine: `cargo bench -p symtn --features autodiff --bench
//! autodiff_overhead`. Setup is untimed; each row is warmed, then timed as
//! the mean of repeated single calls. Rows: `untracked` (`scale` on Host
//! storage), `constant` (tracked storage, nothing to record), `variable`
//! (recorded for AD), `grad` (`scale`, `inner` and the reverse pass), and
//! the nested derivatives of the same loss: `jvp(grad)` (a Hessian-vector
//! product), `grad(grad)` (the gradient of `inner(v, grad)`) and
//! `jvp(jvp)` (`jvp` of a scalar loss twice). Each nested row records the loss and
//! both derivative calls; the JVP path has no prepared-program cache, so it
//! compiles its derivative program on every call.
//!
//! The `eigh` rows time `grad` of `Re inner(C, V D V†)` through tracked
//! `eigh_full` of a Hermitian `A` on `leg ← leg` (one `n × n` block per
//! sector), recording and executing the factorization and the reverse pass:
//! U(1) (five charges) and SU(2) (spins 0, 1/2, 1), `n` = 2, 8, 32, `f64`
//! and `Complex64`. The `eightrunc` rows do the same through `eigh_trunc`,
//! keeping half of every sector's `n` eigenvalues, and at `n = 32` also
//! `keep` = 4 and 32 (all) per sector.
//!
//! The `svd` rows time `jvp`, `grad` and, for `svd_compact`, `hvp` (`jvp`
//! of the `grad`) of `Re inner(C, U S Vᴴ)` through
//! tracked `svd_compact` of a random `A`, recording and executing the
//! factorization and the derivative pass, on square blocks (`leg ← leg`),
//! tall ones (`leg ⊗ leg ← leg`) and wide ones (`leg ← leg ⊗ leg`), the
//! same legs, `n` = 2, 8, 32. The `svdtrunc` rows do the same through
//! `svd_trunc`, keeping half of every sector's `n` values, and on tall
//! U(1) blocks at `n = 32` also `keep` = 4 and 16 per sector, so that the
//! cost can be read against the kept count. The `svdvals` rows time the
//! values-only loss `Re tr S` on square blocks, `n` = 2, 32.
//!
//! The `qr` and `lq` rows time `jvp` and `grad` of `Re inner(C, Q R)` (`Re
//! inner(C, L Q)`) through tracked `qr_compact` (`lq_compact`) of a random
//! `A`, likewise, on square, tall and wide (`leg ← leg ⊗ leg`) blocks. On a
//! revision without forward mode through them the `jvp` row prints
//! `unsupported` and the `grad` row still runs.
//!
//! The `polar` rows time `jvp`, `grad` and `hvp` (`jvp` of the `grad`)
//! of `Re inner(C, W P)` (`Re
//! inner(C, P Wᴴ)` for `right`) through tracked `left_polar` on square and
//! tall blocks and `right_polar` on square and wide ones, the legs and `n`
//! of the `svd` rows, against which they are read. The `polarp` rows time
//! `grad` of `Re tr P` through `left_polar` on square blocks, `n` = 2, 32.
//! A row the revision refuses prints `unsupported`.
//!
//! `AUTODIFF_OVERHEAD_ROWS=prefix;prefix…` times only the rows whose label
//! starts with one of the prefixes.
#[path = "../../tests/support/su2.rs"]
mod su2;

use std::hint::black_box;
use std::time::{Duration, Instant};

use su2::{su2_irrep, su2_rule};
use symtn::sector::U1;
use symtn::{
    AdRuntime, Complex64, CpuEngine, DegeneracyPolicy, Error, FactorizationAdTol, GradedSpace,
    HermitianTol, Tensor, Truncation,
};
use symtn_core as sector_types;

/// `grad` of `Re inner(C, V D V†)` through tracked `eigh_full`, or
/// `eigh_trunc` by `$cut` when present, of `A + A†`, `A` random on `leg ←
/// leg`.
macro_rules! eigh_grad_row {
    ($engine:expr, $ad:expr, $label:expr, $leg:expr, $scalar:ty, $cut:expr) => {{
        let engine = &mut *$engine;
        let x: Tensor<_, $scalar> = Tensor::rand_with_seed(engine, [$leg], [$leg], 1)?;
        let one = <$scalar>::from(1.0);
        let x_adjoint = x.adjoint(engine)?;
        let a = x.axpby(engine, one, &x_adjoint, one)?;
        let c: Tensor<_, $scalar> = Tensor::rand_with_seed(engine, [$leg], [$leg], 2)?;
        let len = a.dense_data()?.len();
        let tol = FactorizationAdTol {
            degeneracy_atol: 1e-10,
            rank_atol: 1e-10,
            gauge_atol: 1e-8,
            policy: DegeneracyPolicy::Strict,
        };
        let s = &mut $ad.session(engine)?;
        s.set_factorization_tol(tol)?;
        let (variable, c) = (s.variable(&a)?, s.constant(&c)?);
        let (cut, hermitian): (Option<&Truncation>, _) = ($cut, HermitianTol::DEFAULT);
        time($label, len, || {
            let f = match cut {
                Some(cut) => {
                    variable
                        .eigh_trunc(s, &[0], &[1], hermitian, cut)
                        .unwrap()
                        .0
                }
                None => variable.eigh_full(s, &[0], &[1], hermitian).unwrap(),
            };
            let v_adjoint = f.v.adjoint(s).unwrap();
            let d = f.d.convert::<$scalar>(s).unwrap();
            let y = f.v.compose(s, &d).unwrap().compose(s, &v_adjoint).unwrap();
            let loss = c.inner(s, &y).unwrap();
            black_box(s.grad(&loss, &variable).unwrap());
        });
    }};
}

/// The loss of an `svd` row.
enum SvdLoss {
    /// `Re inner(C, U S Vᴴ)` of `svd_compact`.
    Product,
    /// `Re inner(C, U S Vᴴ)` of `svd_trunc` by this truncation.
    Truncated(Truncation),
    /// `Re tr S` of `svd_compact`.
    Values,
}

/// `jvp` along a random `δ` and `grad` of `$loss` through tracked
/// `svd_compact` or `svd_trunc` of `A` on `codomain ← domain`.
macro_rules! svd_rows {
    ($engine:expr, $ad:expr, $label:expr, $codomain:expr, $domain:expr, $scalar:ty, $loss:expr) => {{
        let engine = &mut *$engine;
        let random = |engine: &mut CpuEngine, seed| {
            Tensor::<_, $scalar>::rand_with_seed(engine, $codomain.clone(), $domain.clone(), seed)
        };
        let (a, c, delta) = (random(engine, 1)?, random(engine, 2)?, random(engine, 3)?);
        let len = a.dense_data()?.len();
        let tol = FactorizationAdTol {
            degeneracy_atol: 1e-10,
            rank_atol: 1e-10,
            gauge_atol: 1e-8,
            policy: DegeneracyPolicy::Strict,
        };
        let rows = (0..$codomain.len()).collect::<Vec<_>>();
        let cols = ($codomain.len()..$codomain.len() + $domain.len()).collect::<Vec<_>>();
        let kind: &SvdLoss = &$loss;
        let s = &mut $ad.session(engine)?;
        s.set_factorization_tol(tol)?;
        let (variable, c) = (s.variable(&a)?, s.constant(&c)?);
        let loss = |s: &mut _| {
            let f = match kind {
                SvdLoss::Truncated(truncation) => {
                    variable.svd_trunc(s, &rows, &cols, truncation).unwrap().0
                }
                SvdLoss::Product | SvdLoss::Values => {
                    variable.svd_compact(s, &rows, &cols).unwrap()
                }
            };
            let sigma = f.s.convert::<$scalar>(s).unwrap();
            if let SvdLoss::Values = kind {
                return sigma.tr(s).unwrap();
            }
            let y = f.u.compose(s, &sigma).unwrap().compose(s, &f.vh).unwrap();
            c.inner(s, &y).unwrap()
        };
        time(&format!("{},jvp", $label), len, || {
            let l = loss(s);
            black_box(s.jvp(&l, &variable, &delta).unwrap());
        });
        time(&format!("{},grad", $label), len, || {
            let l = loss(s);
            black_box(s.grad(&l, &variable).unwrap());
        });
        if let SvdLoss::Product = kind {
            time(&format!("{},hvp", $label), len, || {
                let l = loss(s);
                let g = s.grad(&l, &variable).unwrap();
                black_box(s.jvp(&g, &variable, &delta).unwrap());
            });
        }
    }};
}

/// `jvp` along a random `δ` and `grad` of `Re inner(C, left · right)`
/// through tracked `qr_compact` (`lq_compact` when `$lq`) of `A` on
/// `codomain ← domain`.
macro_rules! qr_rows {
    ($engine:expr, $ad:expr, $label:expr, $codomain:expr, $domain:expr, $scalar:ty, $lq:expr) => {{
        let engine = &mut *$engine;
        let random = |engine: &mut CpuEngine, seed| {
            Tensor::<_, $scalar>::rand_with_seed(engine, $codomain.clone(), $domain.clone(), seed)
        };
        let (a, c, delta) = (random(engine, 1)?, random(engine, 2)?, random(engine, 3)?);
        let len = a.dense_data()?.len();
        let tol = FactorizationAdTol {
            degeneracy_atol: 1e-10,
            rank_atol: 1e-10,
            gauge_atol: 1e-8,
            policy: DegeneracyPolicy::Strict,
        };
        let rows = (0..$codomain.len()).collect::<Vec<_>>();
        let cols = ($codomain.len()..$codomain.len() + $domain.len()).collect::<Vec<_>>();
        let s = &mut $ad.session(engine)?;
        s.set_factorization_tol(tol)?;
        let (variable, c) = (s.variable(&a)?, s.constant(&c)?);
        let loss = |s: &mut _| {
            let y = if $lq {
                let f = variable.lq_compact(s, &rows, &cols).unwrap();
                f.l.compose(s, &f.q).unwrap()
            } else {
                let f = variable.qr_compact(s, &rows, &cols).unwrap();
                f.q.compose(s, &f.r).unwrap()
            };
            c.inner(s, &y).unwrap()
        };
        let l = loss(s);
        match s.jvp(&l, &variable, &delta) {
            Err(Error::UnsupportedAutodiff { .. }) => {
                let label = format!("{},jvp", $label);
                if selected(&label) {
                    println!("{label},len={len},unsupported");
                }
            }
            first => {
                black_box(first?);
                time(&format!("{},jvp", $label), len, || {
                    let l = loss(s);
                    black_box(s.jvp(&l, &variable, &delta).unwrap());
                });
            }
        }
        time(&format!("{},grad", $label), len, || {
            let l = loss(s);
            black_box(s.grad(&l, &variable).unwrap());
        });
    }};
}

/// `jvp` along a random `δ` (unless `$trace`) and `grad` of
/// `Re inner(C, W P)` (`Re inner(C, P Wᴴ)` when `$right`), or of `Re tr P`
/// when `$trace`, through tracked polar of `A` on `codomain ← domain`.
macro_rules! polar_rows {
    ($engine:expr, $ad:expr, $label:expr, $codomain:expr, $domain:expr, $scalar:ty, $right:expr, $trace:expr) => {{
        let engine = &mut *$engine;
        let random = |engine: &mut CpuEngine, seed| {
            Tensor::<_, $scalar>::rand_with_seed(engine, $codomain.clone(), $domain.clone(), seed)
        };
        let (a, c, delta) = (random(engine, 1)?, random(engine, 2)?, random(engine, 3)?);
        let len = a.dense_data()?.len();
        let tol = FactorizationAdTol {
            degeneracy_atol: 1e-10,
            rank_atol: 1e-10,
            gauge_atol: 1e-8,
            policy: DegeneracyPolicy::Strict,
        };
        let rows = (0..$codomain.len()).collect::<Vec<_>>();
        let cols = ($codomain.len()..$codomain.len() + $domain.len()).collect::<Vec<_>>();
        let s = &mut $ad.session(engine)?;
        s.set_factorization_tol(tol)?;
        let (variable, c) = (s.variable(&a)?, s.constant(&c)?);
        let loss = |s: &mut _| {
            let (y, p) = if $right {
                let f = variable.right_polar(s, &rows, &cols)?;
                (f.p.compose(s, &f.wh)?, f.p)
            } else {
                let f = variable.left_polar(s, &rows, &cols)?;
                (f.w.compose(s, &f.p)?, f.p)
            };
            if $trace {
                p.tr(s)
            } else {
                c.inner(s, &y)
            }
        };
        let modes: &[&str] = if $trace { &["grad"] } else { &["jvp", "grad"] };
        if let Err(Error::UnsupportedAutodiff { .. }) = loss(s) {
            for mode in modes {
                let label = format!("{},{mode}", $label);
                if selected(&label) {
                    println!("{label},len={len},unsupported");
                }
            }
        } else {
            if !$trace {
                time(&format!("{},jvp", $label), len, || {
                    let l = loss(s).unwrap();
                    black_box(s.jvp(&l, &variable, &delta).unwrap());
                });
            }
            time(&format!("{},grad", $label), len, || {
                let l = loss(s).unwrap();
                black_box(s.grad(&l, &variable).unwrap());
            });
            if !$trace {
                time(&format!("{},hvp", $label), len, || {
                    let l = loss(s).unwrap();
                    let g = s.grad(&l, &variable).unwrap();
                    black_box(s.jvp(&g, &variable, &delta).unwrap());
                });
            }
        }
    }};
}

/// Whether row `label` runs: always, unless `AUTODIFF_OVERHEAD_ROWS` is set
/// and names none of its prefixes (`;`-separated), so an A/B run can
/// alternate the two builds row by row.
fn selected(label: &str) -> bool {
    std::env::var("AUTODIFF_OVERHEAD_ROWS").map_or(true, |rows| {
        rows.split(';').any(|row| label.starts_with(row))
    })
}

fn time(label: &str, len: usize, mut call: impl FnMut()) {
    if !selected(label) {
        return;
    }
    let warm = Instant::now();
    while warm.elapsed() < Duration::from_millis(50) {
        call();
    }
    let start = Instant::now();
    let mut calls = 0u64;
    while start.elapsed() < Duration::from_millis(500) {
        call();
        calls += 1;
    }
    let ns = start.elapsed().as_nanos() as f64 / calls as f64;
    println!("{label},len={len},{ns:.0} ns");
}

fn main() -> Result<(), Error> {
    let engine = &mut CpuEngine::serial();
    let ad = AdRuntime::new()?;
    for (name, degeneracy) in [("small", 2), ("medium", 24)] {
        let leg = GradedSpace::new(
            U1,
            (-2..=2).map(|charge| (symtn::sector::charge(charge), degeneracy)),
        )?;
        let x: Tensor<_, f64> = Tensor::rand_with_seed(engine, [&leg, &leg], [&leg], 1)?;
        let len = x.dense_data()?.len();
        time(&format!("{name},untracked"), len, || {
            black_box(x.scale(engine, 1.5).unwrap());
        });
        let s = &mut ad.session(engine)?;
        let constant = s.constant(&x)?;
        let variable = s.variable(&x)?;
        time(&format!("{name},constant"), len, || {
            black_box(constant.scale(s, 1.5).unwrap());
        });
        time(&format!("{name},variable"), len, || {
            black_box(variable.scale(s, 1.5).unwrap());
        });
        time(&format!("{name},grad"), len, || {
            let y = variable.scale(s, 1.5).unwrap();
            let loss = y.inner(s, &y).unwrap();
            black_box(s.grad(&loss, &variable).unwrap());
        });
        time(&format!("{name},jvp(grad)"), len, || {
            let y = variable.scale(s, 1.5).unwrap();
            let loss = y.inner(s, &y).unwrap();
            let g = s.grad(&loss, &variable).unwrap();
            black_box(s.jvp(&g, &variable, &x).unwrap());
        });
        time(&format!("{name},grad(grad)"), len, || {
            let y = variable.scale(s, 1.5).unwrap();
            let loss = y.inner(s, &y).unwrap();
            let g = s.grad(&loss, &variable).unwrap();
            let projected = constant.inner(s, &g).unwrap();
            black_box(s.grad(&projected, &variable).unwrap());
        });
        time(&format!("{name},jvp(jvp)"), len, || {
            let y = variable.scale(s, 1.5).unwrap();
            let loss = y.inner(s, &y).unwrap();
            let first = s.jvp(&loss, &variable, &x).unwrap();
            black_box(s.jvp(&first, &variable, &x).unwrap());
        });
    }
    for n in [2, 8, 32] {
        let u1 = GradedSpace::new(
            U1,
            (-2..=2).map(|charge| (symtn::sector::charge(charge), n)),
        )?;
        let su2 = GradedSpace::new(su2_rule(), (0..=2).map(|doubled| (su2_irrep(doubled), n)))?;
        eigh_grad_row!(engine, ad, &format!("eigh,u1,n={n},f64"), &u1, f64, None);
        eigh_grad_row!(
            engine,
            ad,
            &format!("eigh,u1,n={n},c64"),
            &u1,
            Complex64,
            None
        );
        eigh_grad_row!(engine, ad, &format!("eigh,su2,n={n},f64"), &su2, f64, None);
        eigh_grad_row!(
            engine,
            ad,
            &format!("eigh,su2,n={n},c64"),
            &su2,
            Complex64,
            None
        );
        // The bond of every shape below carries `n` values in each sector of
        // `leg`, so a truncation space of `keep` per sector keeps exactly that.
        let keep_u1 = |keep: usize| {
            GradedSpace::new(
                U1,
                (-2..=2).map(|charge| (symtn::sector::charge(charge), keep)),
            )
            .map(|space| Truncation::space(space.truncspace()))
        };
        let keep_su2 = |keep: usize| {
            GradedSpace::new(
                su2_rule(),
                (0..=2).map(|doubled| (su2_irrep(doubled), keep)),
            )
            .map(|space| Truncation::space(space.truncspace()))
        };
        let kept: &[usize] = if n == 32 { &[16, 4, 32] } else { &[n / 2] };
        for &keep in kept {
            let (u1_cut, su2_cut) = (keep_u1(keep)?, keep_su2(keep)?);
            let label = |sym, dtype| format!("eightrunc,{sym},n={n},keep={keep},{dtype}");
            eigh_grad_row!(engine, ad, &label("u1", "f64"), &u1, f64, Some(&u1_cut));
            eigh_grad_row!(
                engine,
                ad,
                &label("u1", "c64"),
                &u1,
                Complex64,
                Some(&u1_cut)
            );
            eigh_grad_row!(engine, ad, &label("su2", "f64"), &su2, f64, Some(&su2_cut));
            eigh_grad_row!(
                engine,
                ad,
                &label("su2", "c64"),
                &su2,
                Complex64,
                Some(&su2_cut)
            );
        }
        // Each `svd_rows!` row in `f64` and in `Complex64`.
        macro_rules! dtypes {
            ($label:expr, $codomain:expr, $domain:expr, $loss:expr) => {
                svd_rows!(
                    engine,
                    ad,
                    &format!("{},f64", $label),
                    $codomain,
                    $domain,
                    f64,
                    $loss
                );
                svd_rows!(
                    engine,
                    ad,
                    &format!("{},c64", $label),
                    $codomain,
                    $domain,
                    Complex64,
                    $loss
                );
            };
        }
        for (shape, codomain, domain) in [("square", 1, 1), ("tall", 2, 1), ("wide", 1, 2)] {
            let (rows, cols) = (vec![&u1; codomain], vec![&u1; domain]);
            dtypes!(
                format!("svd,u1,{shape},n={n}"),
                rows,
                cols,
                SvdLoss::Product
            );
            let half = SvdLoss::Truncated(keep_u1(n / 2)?);
            dtypes!(format!("svdtrunc,u1,{shape},n={n}"), rows, cols, half);
            let (rows, cols) = (vec![&su2; codomain], vec![&su2; domain]);
            dtypes!(
                format!("svd,su2,{shape},n={n}"),
                rows,
                cols,
                SvdLoss::Product
            );
            let half = SvdLoss::Truncated(keep_su2(n / 2)?);
            dtypes!(format!("svdtrunc,su2,{shape},n={n}"), rows, cols, half);
        }
        if n == 32 {
            for keep in [4, 16] {
                let truncation = SvdLoss::Truncated(keep_u1(keep)?);
                let label = format!("svdtrunc,u1,tall,n={n},keep={keep}");
                dtypes!(label, vec![&u1; 2], vec![&u1], truncation);
            }
        }
        if n != 8 {
            dtypes!(
                format!("svdvals,u1,square,n={n}"),
                vec![&u1],
                vec![&u1],
                SvdLoss::Values
            );
            dtypes!(
                format!("svdvals,su2,square,n={n}"),
                vec![&su2],
                vec![&su2],
                SvdLoss::Values
            );
        }
        // The polar rows of one symmetry, every dtype.
        macro_rules! polar_symmetry {
            ($sym:expr, $leg:expr, $side:expr, $shape:expr, $codomain:expr, $domain:expr) => {
                let right = $side == "right";
                let label = format!("polar,{},{},{},n={n}", $side, $sym, $shape);
                let (rows, cols) = (vec![$leg; $codomain], vec![$leg; $domain]);
                polar_rows!(
                    engine,
                    ad,
                    &format!("{label},f64"),
                    rows,
                    cols,
                    f64,
                    right,
                    false
                );
                polar_rows!(
                    engine,
                    ad,
                    &format!("{label},c64"),
                    rows,
                    cols,
                    Complex64,
                    right,
                    false
                );
                if n != 8 && !right && $shape == "square" {
                    let label = format!("polarp,left,{},square,n={n}", $sym);
                    polar_rows!(
                        engine,
                        ad,
                        &format!("{label},f64"),
                        rows,
                        cols,
                        f64,
                        false,
                        true
                    );
                    polar_rows!(
                        engine,
                        ad,
                        &format!("{label},c64"),
                        rows,
                        cols,
                        Complex64,
                        false,
                        true
                    );
                }
            };
        }
        for (side, shape, codomain, domain) in [
            ("left", "square", 1, 1),
            ("left", "tall", 2, 1),
            ("right", "square", 1, 1),
            ("right", "wide", 1, 2),
        ] {
            polar_symmetry!("u1", &u1, side, shape, codomain, domain);
            polar_symmetry!("su2", &su2, side, shape, codomain, domain);
        }
        for (shape, codomain, domain) in [("square", 1, 1), ("tall", 2, 1), ("wide", 1, 2)] {
            for (name, lq) in [("qr", false), ("lq", true)] {
                let label = format!("{name},u1,{shape},n={n}");
                let (rows, cols) = (vec![&u1; codomain], vec![&u1; domain]);
                qr_rows!(engine, ad, &format!("{label},f64"), rows, cols, f64, lq);
                qr_rows!(
                    engine,
                    ad,
                    &format!("{label},c64"),
                    rows,
                    cols,
                    Complex64,
                    lq
                );
                let label = format!("{name},su2,{shape},n={n}");
                let (rows, cols) = (vec![&su2; codomain], vec![&su2; domain]);
                qr_rows!(engine, ad, &format!("{label},f64"), rows, cols, f64, lq);
                qr_rows!(
                    engine,
                    ad,
                    &format!("{label},c64"),
                    rows,
                    cols,
                    Complex64,
                    lq
                );
            }
        }
    }
    Ok(())
}
