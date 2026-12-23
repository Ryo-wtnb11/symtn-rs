//! Factorizations and truncation of complex-symbol rules: SVD, QR/LQ,
//! polar, eigh/eig, null spaces, matrix functions and the
//! `svd_compact` → `find_truncated` → `restrict_leg` chain on Fibonacci and
//! Ising through `TableCategoryRule`, plus a planar contraction, the golden chain and
//! the Ising σ-chain.
//!
//! The oracles are readable in this file: reconstruction and isometry
//! identities, the `dim(c)`-weighted trace identities of a blockwise
//! spectrum (`Σ_c d_c Σ σ² = ‖t‖²`, `Σ_c d_c Σ λ = tr t`), TensorKit's
//! `SectorVector` truncation rule written out over that spectrum, rank–nullity
//! for null spaces, the golden chain diagonalised from a Hamiltonian written
//! directly in the fusion-path basis with the closed-form `F^{τττ}_τ`
//! (Feiguin et al., PRL 98, 160409), and the Ising σ-chain as the critical
//! transverse-field Ising chain, whose open-chain spectrum is the free-fermion
//! closed form. A few values checked against TensorKit 0.17.1 anchor the
//! weighted conventions.
//!
//! Operands are filled with the tree-hash `entry` of `support/table_fixture.rs`,
//! so a value checked against TensorKit is reproducible from the same
//! coordinates (Ising entries there carry AnyonWiki's vertex sign
//! `u^{σσ}_ψ = −1`, so both sides are the same morphism).

use crate::su2::su2_rule;
use std::f64::consts::SQRT_2;
use std::sync::Arc;
use symtn::typed::Engine;

use num_complex::Complex64;
use symtn::typed::{
    ContractSpec, EighFullPlan, GradedSpace, HermitianTol, LeftPolar, Lq, Qr, RightPolar, Runtime,
    SectorSpectrum, StackedTensorMap, Svd, TensorMap, Truncation,
};

use crate::tables::*;

use crate::table_fixture;
use table_fixture::*;

type Table = TensorMap<TableCategoryRule, Complex64>;

/// Spectral values are backward stable to a few dozen ulps of the largest
/// one; `64 · 64 · ε` leaves room for a few dozen accumulated terms.
fn close(got: f64, want: f64, scale: f64) -> bool {
    (got - want).abs() <= 4096.0 * f64::EPSILON * scale.max(1.0)
}

/// `‖x − y‖₂`, the dimension-weighted Frobenius norm.
fn distance(x: &Table, y: &Table) -> f64 {
    let engine = &mut symtn_dense::CpuEngine::serial();
    x.axpby(engine, Complex64::ONE, y, -Complex64::ONE)
        .unwrap()
        .norm(engine)
        .unwrap()
}

fn assert_near(what: &str, x: &Table, y: &Table) {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let scale = y.norm(engine).unwrap().max(1.0);
    let residual = distance(x, y);
    assert!(
        residual <= 1.0e-12 * scale,
        "{what}: residual {residual:e} (scale {scale})"
    );
}

fn identity(runtime: &Runtime, legs: &[GradedSpace<TableCategoryRule>]) -> Table {
    let engine = &mut symtn_dense::CpuEngine::serial();
    TensorMap::isomorphism(engine, runtime, legs, legs).unwrap()
}

/// `w^H w = id` on the domain of `w`.
fn assert_isometry(what: &str, runtime: &Runtime, w: &Table) {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let gram = w
        .adjoint(engine)
        .unwrap()
        .materialize(engine)
        .unwrap()
        .compose(engine, w)
        .unwrap();
    assert_near(what, &gram, &identity(runtime, &w.domain()));
}

/// Nonzero degeneracies of a leg, by AnyonWiki label.
fn degeneracies(leg: &GradedSpace<TableCategoryRule>) -> Vec<(u16, usize)> {
    leg.sectors()
        .unwrap()
        .into_iter()
        .map(|sector| {
            (
                table_label(leg.rule(), &sector),
                leg.degeneracy(sector).unwrap(),
            )
        })
        .filter(|&(_, n)| n > 0)
        .collect()
}

struct Case {
    runtime: Runtime,
    v: GradedSpace<TableCategoryRule>,
    /// `d_c` by AnyonWiki label.
    dim: fn(u16) -> f64,
    /// `dim_c(V ⊗ V)` by coupled sector: the block sizes of `V⊗V ← V⊗V`.
    pair_blocks: &'static [(u16, usize)],
}

impl Case {
    fn new(
        rule: TableCategoryRule,
        sectors: &[(u16, usize)],
        dim: fn(u16) -> f64,
        pair_blocks: &'static [(u16, usize)],
    ) -> Self {
        let v = GradedSpace::new(
            rule.clone(),
            sectors
                .iter()
                .map(|&(label, degeneracy)| (table_object(&rule, label), degeneracy)),
        )
        .unwrap();
        Self {
            runtime: Runtime::new(),
            v,
            dim,
            pair_blocks,
        }
    }

    /// `V = 𝟙 ⊕ τ²`, `d_τ = φ`; `V ⊗ V` has `1 + 2·2 = 5` states in `𝟙` and
    /// `2 + 2 + 2·2 = 8` in `τ`.
    fn fibonacci() -> Self {
        Self::new(
            table_fibonacci(),
            &[(1, 1), (2, 2)],
            |label| match label {
                1 => 1.0,
                _ => (1.0 + 5.0_f64.sqrt()) / 2.0,
            },
            &[(1, 5), (2, 8)],
        )
    }

    /// `V = 𝟙 ⊕ ψ ⊕ σ²`, `d_ψ = 1`, `d_σ = √2`; `V ⊗ V` has `1 + 1 + 2·2 = 6`
    /// states in `𝟙` and in `ψ`, and `4 · 2 = 8` in `σ`.
    fn ising() -> Self {
        Self::new(
            table_ising(),
            &[(1, 1), (2, 1), (3, 2)],
            |label| match label {
                3 => SQRT_2,
                _ => 1.0,
            },
            &[(1, 6), (2, 6), (3, 8)],
        )
    }

    fn filled(&self, tag: &'static str, codomain: usize, domain: usize) -> Table {
        let engine = &mut symtn_dense::CpuEngine::serial();
        let v = &self.v;
        TensorMap::from_subblock_fn(
            engine,
            &self.runtime,
            vec![v; codomain],
            vec![v; domain],
            |trees, index| entry(v.rule(), tag, trees, index),
        )
        .unwrap()
    }

    /// `Σ_c d_c Σ_i f(x_{c,i})` over a blockwise spectrum.
    fn weighted_sum<V: Copy, S: std::iter::Sum<S> + std::ops::Mul<f64, Output = S>>(
        &self,
        spectra: &[SectorSpectrum<TableObject, V>],
        f: impl Fn(V) -> S,
    ) -> S {
        spectra
            .iter()
            .map(|entry| {
                entry.values.iter().map(|&x| f(x)).sum::<S>()
                    * (self.dim)(table_label(self.v.rule(), &entry.sector))
            })
            .sum()
    }

    /// One spectrum per coupled sector of `V ⊗ V`, each the block's size.
    fn assert_pair_blocks<V>(&self, what: &str, spectra: &[SectorSpectrum<TableObject, V>]) {
        let sizes: Vec<(u16, usize)> = spectra
            .iter()
            .map(|entry| {
                (
                    table_label(self.v.rule(), &entry.sector),
                    entry.values.len(),
                )
            })
            .collect();
        assert_eq!(sizes, self.pair_blocks, "{what}: block sizes");
    }
}

/// The weighted trace identities of a blockwise spectrum:
/// `Σ_c d_c Σ σ² = ‖t‖²` (SVD, which also holds for the lazy adjoint),
/// `Σ_c d_c Σ λ = tr h` and `Σ_c d_c Σ λ² = ‖h‖²` (eigh of `h = t + t^H`),
/// and `Σ_c d_c Σ λ = tr t` (eig).
fn spectra_satisfy_weighted_trace_identities(case: &Case) {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let t = case.filled("t", 2, 2);
    let norm2 = t.norm(engine).unwrap().powi(2);
    for (what, svd) in [
        ("svd_vals", t.svd_vals(engine, &[0, 1], &[2, 3]).unwrap()),
        (
            "svd_vals of the adjoint",
            t.adjoint(engine)
                .unwrap()
                .svd_vals(engine, &[0, 1], &[2, 3])
                .unwrap(),
        ),
    ] {
        case.assert_pair_blocks(what, &svd);
        for entry in &svd {
            assert!(
                entry.values.windows(2).all(|w| w[0] >= w[1]) && entry.values[0] >= 0.0,
                "{what}: descending and non-negative"
            );
        }
        let got = case.weighted_sum(&svd, |s| s * s);
        assert!(close(got, norm2, norm2), "{what}: {got} != ‖t‖² {norm2}");
    }

    let t_adjoint = t.adjoint(engine).unwrap();
    let hermitian = t
        .axpby(engine, Complex64::ONE, &t_adjoint, Complex64::ONE)
        .unwrap();
    let eigh = hermitian
        .eigh_vals(engine, &[0, 1], &[2, 3], HermitianTol::DEFAULT)
        .unwrap();
    case.assert_pair_blocks("eigh_vals", &eigh);
    let (trace, h2) = (
        hermitian.tr(engine).unwrap(),
        hermitian.norm(engine).unwrap().powi(2),
    );
    let got = case.weighted_sum(&eigh, |x| x);
    assert!(
        close(got, trace.re, h2),
        "eigh: Σ d λ {got} != tr h {trace}"
    );
    let got = case.weighted_sum(&eigh, |x| x * x);
    assert!(close(got, h2, h2), "eigh: Σ d λ² {got} != ‖h‖² {h2}");

    let eig = t.eig_vals(engine, &[0, 1], &[2, 3]).unwrap();
    case.assert_pair_blocks("eig_vals", &eig);
    let got = case.weighted_sum(&eig, |z: Complex64| z);
    let trace = t.tr(engine).unwrap();
    assert!(
        (got - trace).norm() <= 4096.0 * f64::EPSILON * norm2,
        "eig: Σ d λ {got} != tr t {trace}"
    );
}

#[test]
fn fibonacci_spectra_satisfy_weighted_trace_identities() {
    spectra_satisfy_weighted_trace_identities(&Case::fibonacci());
}

#[test]
fn ising_spectra_satisfy_weighted_trace_identities() {
    spectra_satisfy_weighted_trace_identities(&Case::ising());
}

/// Equal sector labels and, per sector, equal values in order.
fn assert_same_spectra<U: Copy + Into<Complex64>, W: Copy + Into<Complex64>>(
    what: &str,
    got: &[SectorSpectrum<TableObject, U>],
    want: &[SectorSpectrum<TableObject, W>],
) {
    assert_eq!(got.len(), want.len(), "{what}: sectors");
    for (g, w) in got.iter().zip(want) {
        assert_eq!(g.sector, w.sector, "{what}: sector labels");
        assert_eq!(g.values.len(), w.values.len(), "{what}: {:?}", g.sector);
        let scale = w
            .values
            .iter()
            .fold(0.0_f64, |m, &v| m.max(v.into().norm()));
        for (&x, &y) in g.values.iter().zip(&w.values) {
            assert!(
                (x.into() - y.into()).norm() <= 4096.0 * f64::EPSILON * scale.max(1.0),
                "{what}: sector {:?}",
                g.sector
            );
        }
    }
}

/// Rank–nullity per coupled sector: the null space of a map whose `V ⊗ V`
/// side has `dim_c(V⊗V)` states has `dim_c(V⊗V) − rank_c` of them, `rank_c`
/// the number of nonzero singular values of the block.
fn assert_rank_nullity(
    what: &str,
    case: &Case,
    spectra: &[SectorSpectrum<TableObject>],
    null_leg: &GradedSpace<TableCategoryRule>,
) {
    let largest = spectra
        .iter()
        .flat_map(|entry| entry.values.iter().copied())
        .fold(0.0, f64::max);
    let want: Vec<(u16, usize)> = case
        .pair_blocks
        .iter()
        .map(|&(label, states)| {
            let rank = spectra
                .iter()
                .filter(|entry| table_label(case.v.rule(), &entry.sector) == label)
                .flat_map(|entry| entry.values.iter())
                .filter(|&&s| s > 1.0e-12 * largest)
                .count();
            (label, states - rank)
        })
        .filter(|&(_, n)| n > 0)
        .collect();
    assert_eq!(degeneracies(null_leg), want, "{what}: rank–nullity");
}
fn decompositions_reconstruct(case: &Case) {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let runtime = &case.runtime;
    let t = case.filled("t", 2, 2);
    let tall = case.filled("x", 2, 1);
    let wide = case.filled("y", 1, 2);

    let Svd { u, s, vh } = t.svd_compact(engine, &[0, 1], &[2, 3]).unwrap();
    let s_payload = s.convert(engine).unwrap();
    assert_near(
        "u s vh",
        &u.compose(engine, &s_payload)
            .unwrap()
            .compose(engine, &vh)
            .unwrap(),
        &t,
    );
    assert_isometry("svd u", runtime, &u);
    assert_isometry(
        "svd vh^H",
        runtime,
        &vh.adjoint(engine).unwrap().materialize(engine).unwrap(),
    );
    let Svd { u, s, vh } = t.svd_full(engine, &[0, 1], &[2, 3]).unwrap();
    let s_payload = s.convert(engine).unwrap();
    assert_near(
        "full u s vh",
        &u.compose(engine, &s_payload)
            .unwrap()
            .compose(engine, &vh)
            .unwrap(),
        &t,
    );
    assert_isometry("full svd u", runtime, &u);

    for (what, Qr { q, r }) in [
        (
            "qr_compact",
            tall.qr_compact(engine, &[0, 1], &[2]).unwrap(),
        ),
        ("qr_full", tall.qr_full(engine, &[0, 1], &[2]).unwrap()),
    ] {
        assert_near(what, &q.compose(engine, &r).unwrap(), &tall);
        assert_isometry(what, runtime, &q);
    }
    for (what, Lq { l, q }) in [
        (
            "lq_compact",
            wide.lq_compact(engine, &[0], &[1, 2]).unwrap(),
        ),
        ("lq_full", wide.lq_full(engine, &[0], &[1, 2]).unwrap()),
    ] {
        assert_near(what, &l.compose(engine, &q).unwrap(), &wide);
        assert_isometry(
            what,
            runtime,
            &q.adjoint(engine).unwrap().materialize(engine).unwrap(),
        );
    }
    let LeftPolar { w, p } = tall.left_polar(engine, &[0, 1], &[2]).unwrap();
    assert_near("left polar", &w.compose(engine, &p).unwrap(), &tall);
    assert_isometry("left polar w", runtime, &w);
    let RightPolar { p, wh } = wide.right_polar(engine, &[0], &[1, 2]).unwrap();
    assert_near("right polar", &p.compose(engine, &wh).unwrap(), &wide);
    assert_isometry(
        "right polar wh^H",
        runtime,
        &wh.adjoint(engine).unwrap().materialize(engine).unwrap(),
    );

    let t_adjoint = t.adjoint(engine).unwrap();
    let hermitian = t
        .axpby(engine, Complex64::ONE, &t_adjoint, Complex64::ONE)
        .unwrap();
    let eigh = hermitian
        .eigh_full(engine, &[0, 1], &[2, 3], HermitianTol::DEFAULT)
        .unwrap();
    let eigh_v_adjoint = eigh.v.adjoint(engine).unwrap();
    let eigh_d_payload = eigh.d.convert(engine).unwrap();
    assert_near(
        "v d v^H",
        &eigh
            .v
            .compose(engine, &eigh_d_payload)
            .unwrap()
            .compose(engine, &eigh_v_adjoint)
            .unwrap(),
        &hermitian,
    );
    assert_isometry("eigh v", runtime, &eigh.v);
    // The values-only spectra are the factor's diagonal, sector by sector.
    assert_same_spectra(
        "eigh_vals vs diag(eigh d)",
        &hermitian
            .eigh_vals(engine, &[0, 1], &[2, 3], HermitianTol::DEFAULT)
            .unwrap(),
        &eigh.d.diagview(engine).unwrap(),
    );
    let eig = t.eig_full(engine, &[0, 1], &[2, 3]).unwrap();
    assert_near(
        "t v = v d",
        &t.compose(engine, &eig.v).unwrap(),
        &eig.v.compose(engine, &eig.d).unwrap(),
    );
    assert_same_spectra(
        "eig_vals vs diag(eig d)",
        &t.eig_vals(engine, &[0, 1], &[2, 3]).unwrap(),
        &eig.d.diagview(engine).unwrap(),
    );
    // `t v = v d` alone holds for `v = 0`: `v` must be invertible.
    assert_near(
        "inv(eig v) eig v",
        &eig.v
            .inv(engine, &[0, 1], &[2])
            .unwrap()
            .compose(engine, &eig.v)
            .unwrap(),
        &identity(runtime, &eig.v.domain()),
    );

    // exp(h) = v exp(d) v^H; inv(t) t = id; t solve(t, y) = y.
    let small = hermitian.scale(engine, Complex64::new(0.25, 0.0)).unwrap();
    let small_eigh = small
        .eigh_full(engine, &[0, 1], &[2, 3], HermitianTol::DEFAULT)
        .unwrap();
    let exp_d = small_eigh.d.map_diagonal(engine, |x| x.exp()).unwrap();
    let small_eigh_v_adjoint = small_eigh.v.adjoint(engine).unwrap();
    let exp_d_payload = exp_d.convert(engine).unwrap();
    let spectral_exp = small_eigh
        .v
        .compose(engine, &exp_d_payload)
        .unwrap()
        .compose(engine, &small_eigh_v_adjoint)
        .unwrap();
    assert_near(
        "exp",
        &small.exp(engine, &[0, 1], &[2, 3]).unwrap(),
        &spectral_exp,
    );
    let id = identity(runtime, &t.domain());
    assert_near(
        "inv t",
        &t.inv(engine, &[0, 1], &[2, 3])
            .unwrap()
            .compose(engine, &t)
            .unwrap(),
        &id,
    );
    let rhs = case.filled("b", 2, 1);
    let solved = t
        .solve(engine, &[0, 1], &[2, 3], &rhs, &[0, 1], &[2])
        .unwrap();
    assert_near("t solve", &t.compose(engine, &solved).unwrap(), &rhs);

    // Null spaces: orthonormal, annihilated by the input, of the size
    // rank–nullity gives.
    let n = tall.left_null(engine, &[0, 1], &[2]).unwrap();
    assert_isometry("left null", runtime, &n);
    assert!(
        n.adjoint(engine)
            .unwrap()
            .materialize(engine)
            .unwrap()
            .compose(engine, &tall)
            .unwrap()
            .norm(engine)
            .unwrap()
            < 1.0e-12
    );
    assert_rank_nullity(
        "left null",
        case,
        &tall.svd_vals(engine, &[0, 1], &[2]).unwrap(),
        &n.domain()[0],
    );
    let n = wide.right_null(engine, &[0], &[1, 2]).unwrap();
    assert_isometry(
        "right null",
        runtime,
        &n.adjoint(engine).unwrap().materialize(engine).unwrap(),
    );
    let n_adjoint = n.adjoint(engine).unwrap();
    assert!(
        wide.compose(engine, &n_adjoint)
            .unwrap()
            .norm(engine)
            .unwrap()
            < 1.0e-12
    );
    assert_rank_nullity(
        "right null",
        case,
        &wide.svd_vals(engine, &[0], &[1, 2]).unwrap(),
        &n.codomain()[0],
    );
}

/// Moore–Penrose: `t · pinv(t) · t = t`, for a wide map whose `pinv` is
/// not an inverse.
fn pseudo_inverse_reproduces_the_input(case: &Case) {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let wide = case.filled("y", 1, 2);
    let pinv = wide.pinv(engine, &[0], &[1, 2], 1.0e-12).unwrap();
    let roundtrip = wide
        .compose(engine, &pinv)
        .unwrap()
        .compose(engine, &wide)
        .unwrap();
    assert_near("t pinv(t) t", &roundtrip, &wide);
}

#[test]
fn fibonacci_pseudo_inverse_reproduces_the_input() {
    pseudo_inverse_reproduces_the_input(&Case::fibonacci());
}

#[test]
fn ising_pseudo_inverse_reproduces_the_input() {
    pseudo_inverse_reproduces_the_input(&Case::ising());
}

#[test]
fn fibonacci_decompositions_reconstruct() {
    decompositions_reconstruct(&Case::fibonacci());
}

#[test]
fn ising_decompositions_reconstruct() {
    decompositions_reconstruct(&Case::ising());
}

/// TensorKit's `SectorVector` truncation (`findtruncated`), written out over
/// the `d_c`-weighted spectrum: every policy keeps a prefix of the values in
/// descending order. `rank(n)` keeps values while the running `Σ d_c` stays
/// `≤ n`; `absolute_cutoff(a)` keeps `σ ≥ a`
/// (MatrixAlgebraKit `findtruncated_svd`, `searchsortedlast` with `rev = true`); an error budget `ε` discards
/// from the smallest value while the discarded `Σ d_c σ²` stays `≤ ε²`. The
/// reported error is `√(Σ_discarded d_c σ²)`.
enum ByHand {
    Rank(f64),
    Cutoff(f64),
    Error(f64),
}

fn truncate_by_hand(
    case: &Case,
    spectra: &[SectorSpectrum<TableObject>],
    policy: &ByHand,
) -> (Vec<(u16, usize)>, f64) {
    let mut flat: Vec<(f64, u16)> = spectra
        .iter()
        .flat_map(|entry| {
            entry
                .values
                .iter()
                .map(|&s| (s, table_label(case.v.rule(), &entry.sector)))
        })
        .collect();
    flat.sort_by(|x, y| y.0.total_cmp(&x.0));
    let d = |label: u16| (case.dim)(label);
    let kept = match *policy {
        ByHand::Rank(n) => {
            let mut total = 0.0;
            flat.iter()
                .take_while(|&&(_, c)| {
                    total += d(c);
                    total <= n
                })
                .count()
        }
        ByHand::Cutoff(a) => flat.iter().take_while(|&&(s, _)| s >= a).count(),
        ByHand::Error(eps) => {
            let mut discarded = 0.0;
            let dropped = flat
                .iter()
                .rev()
                .take_while(|&&(s, c)| {
                    discarded += d(c) * s * s;
                    discarded <= eps * eps
                })
                .count();
            flat.len() - dropped
        }
    };
    let counts = case
        .pair_blocks
        .iter()
        .map(|&(label, _)| (label, flat[..kept].iter().filter(|e| e.1 == label).count()))
        .filter(|&(_, n)| n > 0)
        .collect();
    let error = flat[kept..]
        .iter()
        .map(|&(s, c)| d(c) * s * s)
        .sum::<f64>()
        .sqrt();
    (counts, error)
}

/// The golden-chain DMRG step: `svd_compact` → `find_truncated` →
/// `restrict_leg`, weighted by `dim(c)`, against the rule written out above.
/// `kept` are TensorKit's `svd_trunc` dimensions for `truncrank(7)`,
/// `trunctol(; atol = 1)` and `truncerror(; atol = 1.5)` on the same operand
/// (checked against TensorKit 0.17.1).
fn truncation_follows_the_weighted_rule(case: &Case, kept: [&[(u16, usize)]; 3]) {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let t = case.filled("t", 2, 2);
    let norm = t.norm(engine).unwrap();
    let Svd { u, s, vh } = t.svd_compact(engine, &[0, 1], &[2, 3]).unwrap();
    // Why the rule by hand reads `s` and not `svd_vals`: the two are separate
    // SVD runs that agree only to rounding, so a threshold placed at one of
    // the values must be judged on the spectrum `find_truncated` selects from.
    let spectrum: Vec<SectorSpectrum<TableObject>> = s
        .diagview(engine)
        .unwrap()
        .into_iter()
        .map(|entry| SectorSpectrum {
            sector: entry.sector,
            values: entry.values,
        })
        .collect();
    for (compact, values) in spectrum
        .iter()
        .zip(t.svd_vals(engine, &[0, 1], &[2, 3]).unwrap())
    {
        assert_eq!(compact.sector, values.sector);
        for (&got, want) in compact.values.iter().zip(values.values) {
            assert!(
                close(got, want, norm),
                "svd_compact {got} vs svd_vals {want}"
            );
        }
    }
    for ((what, truncation, by_hand), tensorkit) in [
        ("rank 7", Truncation::rank(7), ByHand::Rank(7.0)),
        (
            "cutoff 1",
            Truncation::absolute_cutoff(1.0),
            ByHand::Cutoff(1.0),
        ),
        // symtn's budget is `(rtol · norm)²`, `norm` the weighted norm of the
        // spectrum (= ‖t‖), so `rtol = 1.5 / ‖t‖` is the absolute budget 1.5.
        (
            "error 1.5",
            Truncation::relative_error(1.5 / norm),
            ByHand::Error(1.5),
        ),
    ]
    .into_iter()
    .zip(kept)
    {
        let (want_dims, want_error) = truncate_by_hand(case, &spectrum, &by_hand);
        assert_eq!(
            want_dims, tensorkit,
            "{what}: the rule by hand vs TensorKit"
        );
        let found = s.domain()[0]
            .find_truncated(&s.diagview(engine).unwrap(), &truncation)
            .unwrap();
        let u = u
            .restrict_leg(engine, &[(u.codomain_rank(), &found.selection)])
            .unwrap();
        let s = s
            .restrict_leg(engine, &[(0, &found.selection), (1, &found.selection)])
            .unwrap();
        let vh = vh.restrict_leg(engine, &[(0, &found.selection)]).unwrap();
        assert_eq!(degeneracies(&s.domain()[0]), want_dims, "{what}: kept");
        assert!(
            close(found.error, want_error, norm),
            "{what}: error {} != {want_error}",
            found.error
        );
        // The truncated map is orthogonal to what was discarded.
        let s_payload = s.convert(engine).unwrap();
        let truncated = u
            .compose(engine, &s_payload)
            .unwrap()
            .compose(engine, &vh)
            .unwrap();
        let want_norm = (norm * norm - want_error * want_error).sqrt();
        assert!(
            close(truncated.norm(engine).unwrap(), want_norm, norm),
            "{what}: norm"
        );
        assert!(
            close(distance(&t, &truncated), want_error, norm),
            "{what}: distance"
        );
    }

    // A cutoff exactly at a singular value keeps that value.
    let at = spectrum[0].values[1];
    let (want_dims, _) = truncate_by_hand(case, &spectrum, &ByHand::Cutoff(at));
    let found = s.domain()[0]
        .find_truncated(
            &s.diagview(engine).unwrap(),
            &Truncation::absolute_cutoff(at),
        )
        .unwrap();
    let s = s
        .restrict_leg(engine, &[(0, &found.selection), (1, &found.selection)])
        .unwrap();
    assert_eq!(degeneracies(&s.domain()[0]), want_dims, "cutoff at σ");
}

/// An absolute cutoff equal to a singular value keeps it and one ulp above
/// drops it, in every sector at once. The operand is a compact diagonal
/// whose magnitudes are dyadic, so its SVD values are exact and the tie is
/// decided on the stated values, not on rounding. `at` and `above` are the
/// kept degeneracies and the discarded `Σ d_c σ²`, written out by hand.
fn exact_cutoff_is_inclusive(
    case: &Case,
    rule: TableCategoryRule,
    values: &[(u16, &[Complex64])],
    at: (&[(u16, usize)], f64),
    above: (&[(u16, usize)], f64),
) {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let rule = Arc::new(rule);
    let bond = GradedSpace::new(
        Arc::clone(&rule),
        values
            .iter()
            .map(|&(label, values)| (table_object(&rule, label), values.len())),
    )
    .unwrap();
    let t: Table = TensorMap::diagonal(
        engine,
        &case.runtime,
        &bond,
        values
            .iter()
            .map(|&(label, values)| (table_object(&rule, label), values.to_vec())),
    )
    .unwrap();
    let norm = t.norm(engine).unwrap();
    let Svd { u, s, vh } = t.svd_compact(engine, &[0], &[1]).unwrap();
    for (cutoff, (want_dims, discarded)) in [(1.0, at), (1.0_f64.next_up(), above)] {
        let found = s.domain()[0]
            .find_truncated(
                &s.diagview(engine).unwrap(),
                &Truncation::absolute_cutoff(cutoff),
            )
            .unwrap();
        let u = u
            .restrict_leg(engine, &[(u.codomain_rank(), &found.selection)])
            .unwrap();
        let s = s
            .restrict_leg(engine, &[(0, &found.selection), (1, &found.selection)])
            .unwrap();
        let vh = vh.restrict_leg(engine, &[(0, &found.selection)]).unwrap();
        assert_eq!(degeneracies(&s.domain()[0]), want_dims, "cutoff {cutoff}");
        let want_error = discarded.sqrt();
        assert!(
            close(found.error, want_error, norm),
            "cutoff {cutoff}: error {} != {want_error}",
            found.error
        );
        let s_payload = s.convert(engine).unwrap();
        let truncated = u
            .compose(engine, &s_payload)
            .unwrap()
            .compose(engine, &vh)
            .unwrap();
        assert!(
            close(
                truncated.norm(engine).unwrap(),
                (norm * norm - discarded).sqrt(),
                norm
            ),
            "cutoff {cutoff}: norm"
        );
    }
}

#[test]
fn fibonacci_exact_cutoff_is_inclusive() {
    let phi = (1.0 + 5.0_f64.sqrt()) / 2.0;
    let c = Complex64::new;
    exact_cutoff_is_inclusive(
        &Case::fibonacci(),
        table_fibonacci(),
        &[
            (1, &[c(-2.0, 0.0), c(0.0, 1.0), c(0.5, 0.0)]),
            (2, &[c(1.0, 0.0), c(-0.25, 0.0), c(0.0, -4.0)]),
        ],
        (&[(1, 2), (2, 2)], 0.5 * 0.5 + phi * 0.25 * 0.25),
        (
            &[(1, 1), (2, 1)],
            1.0 + 0.5 * 0.5 + phi * (1.0 + 0.25 * 0.25),
        ),
    );
}

#[test]
fn ising_exact_cutoff_is_inclusive() {
    let c = Complex64::new;
    exact_cutoff_is_inclusive(
        &Case::ising(),
        table_ising(),
        &[
            (1, &[c(-1.0, 0.0), c(0.5, 0.0)]),
            (2, &[c(0.0, 1.0)]),
            (3, &[c(2.0, 0.0), c(0.0, -1.0)]),
        ],
        (&[(1, 1), (2, 1), (3, 2)], 0.5 * 0.5),
        (&[(3, 1)], 1.0 + 0.5 * 0.5 + 1.0 + SQRT_2),
    );
}

#[test]
fn fibonacci_truncation_follows_the_weighted_rule() {
    truncation_follows_the_weighted_rule(
        &Case::fibonacci(),
        [&[(1, 2), (2, 3)], &[(1, 2), (2, 4)], &[(1, 2), (2, 5)]],
    );
}

#[test]
fn ising_truncation_follows_the_weighted_rule() {
    truncation_follows_the_weighted_rule(
        &Case::ising(),
        [
            &[(1, 2), (2, 1), (3, 2)],
            &[(1, 3), (2, 2), (3, 3)],
            &[(1, 4), (2, 2), (3, 5)],
        ],
    );
}

/// `@planar C[b d; h f] := A[a b; c d] * B[c f; a h]` against
/// `planarcontract!`'s steps: two crossing-free transposes, then compose.
fn planar_contraction(case: &Case) -> Table {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let a = case.filled("a", 2, 2);
    let b = case.filled("b", 2, 2);
    let spec = ContractSpec::new(&[0, 2], &[2, 0], &[0, 1], &[3, 2]);
    let c = a.planar_contract(engine, &b, spec).unwrap();
    let b_transpose = b.transpose(engine, &[2, 0], &[3, 1]).unwrap();
    let steps = a
        .transpose(engine, &[1, 3], &[0, 2])
        .unwrap()
        .compose(engine, &b_transpose)
        .unwrap();
    for (got, want) in c
        .dense_data()
        .unwrap()
        .iter()
        .zip(steps.dense_data().unwrap().iter())
    {
        assert_close("planar_contract vs transpose ∘ compose", *got, *want);
    }
    c
}

/// The planar result's `‖C‖` and `tr C` (checked against TensorKit 0.17.1
/// `@planar` on the same operands), and its spectra by the weighted trace
/// identities.
fn planar_contraction_then_factorization(case: &Case, norm: f64, trace: Complex64) {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let c = planar_contraction(case);
    assert!(close(c.norm(engine).unwrap(), norm, norm), "planar norm");
    let got = c.tr(engine).unwrap();
    assert!(
        close(got.re, trace.re, 1.0) && close(got.im, trace.im, 1.0),
        "planar tr {got}"
    );
    let svd = c.svd_vals(engine, &[0, 1], &[2, 3]).unwrap();
    let got = case.weighted_sum(&svd, |s| s * s);
    assert!(close(got, norm * norm, norm * norm), "planar svd: Σ d σ²");
    let c_adjoint = c.adjoint(engine).unwrap();
    let hermitian = c
        .axpby(engine, Complex64::ONE, &c_adjoint, Complex64::ONE)
        .unwrap();
    let eigh = hermitian
        .eigh_vals(engine, &[0, 1], &[2, 3], HermitianTol::DEFAULT)
        .unwrap();
    let got = case.weighted_sum(&eigh, |x| x);
    assert!(
        close(got, 2.0 * trace.re, norm * norm),
        "planar eigh: Σ d λ = 2 Re tr C"
    );
}

#[test]
fn fibonacci_planar_contraction_then_factorization() {
    planar_contraction_then_factorization(
        &Case::fibonacci(),
        4.937180638781755,
        Complex64::new(-0.0014360199429993945, -0.5709659851802477),
    );
}

#[test]
fn ising_planar_contraction_then_factorization() {
    planar_contraction_then_factorization(
        &Case::ising(),
        6.108913657070855,
        Complex64::new(0.00024355996664443742, -3.7216496922109203),
    );
}

/// `H = −Σ_i P^{(1)}_{i,i+1}` on `w^{⊗L}`, built as TensorKit builds it: the
/// two-site vacuum-channel projector, `otimes` with identities, and sums.
fn projector_chain(runtime: &Runtime, w: &GradedSpace<TableCategoryRule>, length: usize) -> Table {
    let engine = &mut symtn_dense::CpuEngine::serial();
    // AnyonWiki label 1 is every table's unit.
    let projector: Table =
        TensorMap::from_subblock_fn(engine, runtime, [w, w], [w, w], |trees, _| {
            Complex64::new(
                (table_label(w.rule(), trees.coupled()) == 1) as u8 as f64,
                0.0,
            )
        })
        .unwrap();
    let identity = |engine: &mut dyn Engine, n: usize| -> Table {
        TensorMap::isomorphism(engine, runtime, vec![w; n], vec![w; n]).unwrap()
    };
    let mut hamiltonian: Option<Table> = None;
    for i in 1..length {
        let mut term = projector.clone();
        if i > 1 {
            term = identity(engine, i - 1).otimes(engine, &term).unwrap();
        }
        if i + 1 < length {
            let identity_out = identity(engine, length - i - 1);
            term = term.otimes(engine, &identity_out).unwrap();
        }
        hamiltonian = Some(match hamiltonian {
            None => term.scale(engine, -Complex64::ONE).unwrap(),
            Some(h) => h
                .axpby(engine, Complex64::ONE, &term, -Complex64::ONE)
                .unwrap(),
        });
    }
    hamiltonian.unwrap()
}

fn chain_spectra(h: &Table, length: usize) -> Vec<SectorSpectrum<TableObject>> {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let rows: Vec<usize> = (0..length).collect();
    let cols: Vec<usize> = (length..2 * length).collect();
    h.eigh_vals(engine, &rows, &cols, HermitianTol::DEFAULT)
        .unwrap()
}

/// The open golden chain in the fusion-path basis `x₀ = 𝟙, x₁ = τ, …,
/// x_L = c` (`x_k` the inner line after site `k`): `P_{i,i+1}` acts on `x_i`
/// through `F^{x_{i−1} τ τ}_{x_{i+1}}[x_i, 𝟙]`, which is `1` for
/// `x_{i−1} = x_{i+1} = 𝟙`, the first column `(φ^{−1}, φ^{−1/2})` of
/// `F^{τττ}_τ` for `x_{i−1} = x_{i+1} = τ`, and zero otherwise.
fn golden_chain_by_hand(
    runtime: &Runtime,
    w: &GradedSpace<TableCategoryRule>,
    length: usize,
) -> Table {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let phi = (1.0 + 5.0_f64.sqrt()) / 2.0;
    let (unit, tau) = (fib_object(1), fib_object(2));
    let f_column = |x: TableObject| {
        if x == unit {
            1.0 / phi
        } else {
            1.0 / phi.sqrt()
        }
    };
    let path = |inner: &[TableObject], coupled: TableObject| -> Vec<TableObject> {
        let mut path = vec![unit, tau];
        path.extend_from_slice(inner);
        path.push(coupled);
        path
    };
    TensorMap::from_subblock_fn(
        engine,
        runtime,
        vec![w; length],
        vec![w; length],
        |trees, _| {
            let x = path(trees.codomain_innerlines(), *trees.coupled());
            let y = path(trees.domain_innerlines(), *trees.coupled());
            let mut value = 0.0;
            for i in 1..length {
                let others_agree = (0..=length).all(|k| k == i || x[k] == y[k]);
                if !others_agree || x[i - 1] != x[i + 1] {
                    continue;
                }
                value -= if x[i - 1] == unit {
                    1.0
                } else {
                    f_column(x[i]) * f_column(y[i])
                };
            }
            Complex64::new(value, 0.0)
        },
    )
    .unwrap()
}

/// Eigenvalues by AnyonWiki sector label.
type Spectrum = &'static [(u16, &'static [f64])];

/// The golden chain against the fusion-path Hamiltonian for `L = 4 … 8`, and
/// for `L = 4, 5` against eigenvalues checked against TensorKit 0.17.1
/// (`eigh_vals` of the same `−Σ P^{(𝟙)}`).
#[test]
fn golden_chain_spectra_match_the_fusion_path_hamiltonian() {
    let tensorkit: [(usize, Spectrum); 2] = [
        (
            4,
            &[
                (1, &[-2.506941916150187, -0.49305808384981287]),
                (
                    2,
                    &[
                        -1.874032048897642,
                        -0.9999999999999996,
                        -0.12596795110235737,
                    ],
                ),
            ],
        ),
        (
            5,
            &[
                (
                    1,
                    &[-1.9999999999999996, -1.381966011250105, -0.6180339887498942],
                ),
                (
                    2,
                    &[
                        -3.1761168197374268,
                        -2.294962899291598,
                        -1.642922825273373,
                        -0.705037100708401,
                        -0.18096035498919852,
                    ],
                ),
            ],
        ),
    ];
    let runtime = Runtime::new();
    let tau = GradedSpace::new(table_fibonacci(), [(fib_object(2), 1)]).unwrap();
    for length in 4..=8 {
        let built = chain_spectra(&projector_chain(&runtime, &tau, length), length);
        let by_hand = chain_spectra(&golden_chain_by_hand(&runtime, &tau, length), length);
        assert_eq!(built.len(), by_hand.len());
        for (b, h) in built.iter().zip(&by_hand) {
            assert_eq!(b.sector, h.sector);
            assert_eq!(b.values.len(), h.values.len(), "L = {length}");
            assert!(
                b.values
                    .iter()
                    .zip(&h.values)
                    .all(|(x, y)| close(*x, *y, 8.0)),
                "L = {length}"
            );
        }
        if let Some((_, want)) = tensorkit.iter().find(|(l, _)| *l == length) {
            let got: Vec<(u16, &[f64])> = built
                .iter()
                .map(|entry| (fib_label(&entry.sector), entry.values.as_slice()))
                .collect();
            assert_eq!(got.len(), want.len(), "L = {length}");
            for ((label, values), (want_label, want)) in got.iter().zip(want.iter()) {
                assert_eq!(label, want_label, "L = {length}");
                assert_eq!(values.len(), want.len(), "L = {length}");
                assert!(
                    values.iter().zip(*want).all(|(x, y)| close(*x, *y, 8.0)),
                    "L = {length} sector {label}: {values:?} != {want:?}"
                );
            }
        }
    }
}

/// `−P^{(𝟙)}` on two σ's is `−(1 + iγ_iγ_{i+1})/2`, so the open σ-chain is
/// the free Majorana chain: `E = −(L−1)/2 − Σ_k cos(πk/(L+1)) s_k`,
/// `s_k = ±1` for `k = 1 … ⌊L/2⌋`. Even `L` splits by fermion parity
/// relative to the ground state (`s ≡ +1`): an even number of `s_k = −1` is
/// the vacuum sector, an odd number ψ; odd `L` is all σ.
fn free_fermion_spectrum(length: usize) -> Vec<(u16, Vec<f64>)> {
    let modes = length / 2;
    let even = length.is_multiple_of(2);
    let mut sectors: Vec<(u16, Vec<f64>)> = if even {
        vec![(1, vec![]), (2, vec![])]
    } else {
        vec![(3, vec![])]
    };
    for signs in 0..(1u32 << modes) {
        let mut energy = -((length - 1) as f64) / 2.0;
        for k in 1..=modes {
            let s = if signs >> (k - 1) & 1 == 1 { -1.0 } else { 1.0 };
            energy -= s * (std::f64::consts::PI * k as f64 / (length + 1) as f64).cos();
        }
        let sector = if even {
            (signs.count_ones() % 2) as usize
        } else {
            0
        };
        sectors[sector].1.push(energy);
    }
    for (_, values) in &mut sectors {
        values.sort_by(f64::total_cmp);
    }
    sectors
}

#[test]
fn ising_sigma_chain_matches_free_fermions() {
    let runtime = Runtime::new();
    let sigma = GradedSpace::new(table_ising(), [(ising_object(3), 1)]).unwrap();
    for length in 4..=8 {
        let quantity = format!("chain{length}");
        let built = chain_spectra(&projector_chain(&runtime, &sigma, length), length);
        let closed_form = free_fermion_spectrum(length);
        let got: Vec<(u16, &[f64])> = built
            .iter()
            .map(|entry| {
                (
                    table_label(sigma.rule(), &entry.sector),
                    entry.values.as_slice(),
                )
            })
            .collect();
        assert_eq!(got.len(), closed_form.len(), "{quantity}");
        for ((label, values), (want_label, want)) in got.iter().zip(&closed_form) {
            assert_eq!(label, want_label, "{quantity}");
            assert_eq!(values.len(), want.len(), "{quantity}");
            assert!(
                values.iter().zip(want).all(|(x, y)| close(*x, *y, 8.0)),
                "{quantity} sector {label}"
            );
        }
    }
}

#[test]
fn a_real_complex_embedding_factorizes_exactly_as_the_real_symbol_rule() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    // One path: the complex-symbol rule runs the real-symbol rule's
    // blockwise factorizations and dimension weights bit for bit.
    let runtime = Runtime::new();
    let (_, complex) = operands!(
        engine,
        &runtime,
        Embedded::<_, false>(su2_rule()),
        su2_sectors()
    );
    let (_, real) = operands!(engine, &runtime, su2_rule(), su2_sectors());
    let bits = |spectra: Vec<SectorSpectrum<symtn_core::LieIrrep>>| -> Vec<(symtn_core::LieIrrep, Vec<u64>)> {
        spectra
            .into_iter()
            .map(|entry| {
                (
                    entry.sector,
                    entry.values.iter().map(|v| v.to_bits()).collect(),
                )
            })
            .collect()
    };
    assert_eq!(
        bits(complex.svd_vals(engine, &[0, 1], &[2, 3]).unwrap()),
        bits(real.svd_vals(engine, &[0, 1], &[2, 3]).unwrap())
    );
    let (cs, rs) = (
        complex.svd_compact(engine, &[0, 1], &[2, 3]).unwrap(),
        real.svd_compact(engine, &[0, 1], &[2, 3]).unwrap(),
    );
    assert_eq!(cs.u.dense_data().unwrap(), rs.u.dense_data().unwrap());
    assert_eq!(cs.vh.dense_data().unwrap(), rs.vh.dense_data().unwrap());
    let truncation = Truncation::rank(5);
    let cf = cs.s.domain()[0]
        .find_truncated(&cs.s.diagview(engine).unwrap(), &truncation)
        .unwrap();
    let rf = rs.s.domain()[0]
        .find_truncated(&rs.s.diagview(engine).unwrap(), &truncation)
        .unwrap();
    assert_eq!(cf.error.to_bits(), rf.error.to_bits());
    assert_eq!(
        cs.u.restrict_leg(engine, &[(2, &cf.selection)])
            .unwrap()
            .dense_data()
            .unwrap(),
        rs.u.restrict_leg(engine, &[(2, &rf.selection)])
            .unwrap()
            .dense_data()
            .unwrap()
    );
    let (cq, rq) = (
        complex.qr_compact(engine, &[0, 1], &[2, 3]).unwrap(),
        real.qr_compact(engine, &[0, 1], &[2, 3]).unwrap(),
    );
    assert_eq!(cq.r.dense_data().unwrap(), rq.r.dense_data().unwrap());
    macro_rules! hermitian_spectrum {
        ($engine:ident, $t:expr) => {{
            let t_adjoint = $t.adjoint($engine).unwrap();
            bits(
                $t.axpby($engine, Complex64::ONE, &t_adjoint, Complex64::ONE)
                    .unwrap()
                    .eigh_vals($engine, &[0, 1], &[2, 3], HermitianTol::DEFAULT)
                    .unwrap(),
            )
        }};
    }
    assert_eq!(
        hermitian_spectrum!(engine, complex),
        hermitian_spectrum!(engine, real)
    );
}

#[test]
fn a_non_real_quantum_dimension_is_refused_by_truncation() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    // SU(2) is `Simple`: a rank budget reads `dim(c)`. The SVD itself reads
    // no dimension and succeeds.
    let runtime = Runtime::new();
    let (_, t) = operands!(
        engine,
        &runtime,
        Embedded::<_, true>(su2_rule()),
        su2_sectors()
    );
    let Svd { s, .. } = t.svd_compact(engine, &[0, 1], &[2, 3]).unwrap();
    let error = s.domain()[0]
        .find_truncated(&s.diagview(engine).unwrap(), &Truncation::rank(5))
        .unwrap_err();
    assert!(is_non_real_dimension(&error), "{error:?}");
}

#[test]
fn a_prepared_batched_eigh_equals_eager_on_table_rule_members() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    // TableCategoryRule tensors are `Complex64`; on Host each member of the plan is
    // the eager `eigh_full` of that member (IEEE `==` on every entry).
    let case = Case::ising();
    let members = ["t", "u"].map(|tag| {
        let t = case.filled(tag, 1, 1);
        let t_adjoint = t.adjoint(engine).unwrap();
        t.axpby(engine, Complex64::ONE, &t_adjoint, Complex64::ONE)
            .unwrap()
    });
    let stack = StackedTensorMap::pack(&members).unwrap();
    let plan = EighFullPlan::new(engine, &stack, &[0], &[1], HermitianTol::DEFAULT).unwrap();
    let mut workspace = plan.workspace().unwrap();
    let output = plan.execute(engine, &stack, &mut workspace).unwrap();
    for (member, h) in members.iter().enumerate() {
        let eager = h
            .eigh_full(engine, &[0], &[1], HermitianTol::DEFAULT)
            .unwrap();
        let d = output.d.member(engine, member).unwrap();
        let v = output.v.member(engine, member).unwrap();
        assert!(
            d.dense_data().unwrap() == eager.d.materialize(engine).unwrap().dense_data().unwrap(),
            "member {member}: d"
        );
        assert!(
            v.dense_data().unwrap() == eager.v.dense_data().unwrap(),
            "member {member}: v"
        );
    }
}
