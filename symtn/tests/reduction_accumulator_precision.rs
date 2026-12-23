//! Where the reductions accumulate, and what that is allowed to change.
//!
//! `inner`, `tr`, the compact full trace and `norm` accumulate in the
//! payload's own dtype, as TensorKit's `inner` and `tr` do; `norm` also
//! rescales a sum that leaves that dtype's range. Two things need pinning, and
//! neither is reachable through the widened-input oracle in
//! `single_precision_base.rs`, whose tolerance is far larger than the
//! difference between an `f32` and an `f64` accumulator.
//!
//! 1. **Double precision matches an independent oracle.** Each `f64` and
//!    `Complex64` reduction is compared, under the workspace tolerance rule
//!    (`docs/testing_numerics.md`), with a double-double sum of the fixture
//!    entries recorded while `from_subblock_fn` fills them. The oracle does not
//!    depend on the order symtn accumulates in, so a valid reordering passes
//!    and a wrong weight, conjugation or pairing fails.
//!
//!    The fixtures are deliberately **not** exactly representable: the values
//!    come from `0.1`-based sequences. They cover all three storage forms
//!    (dense, compact diagonal, lazy adjoint), the three reduction kinds
//!    (`norm`, `inner`, `tr`/full trace), an abelian provider with
//!    `dim(c) == 1` and a non-abelian one where `dim(c) == 2`, so the
//!    quantum-dimension weight is a real factor rather than a no-op.
//!    `checked_generic` adds the Checked-Generic admission mode behind
//!    `cgc-gen`.
//!
//!    One micro-difference is *not* observable here and is worth recording:
//!    applying the weight componentwise (`re * w`, `im * w`) rather than as
//!    the full complex product with `w + 0i` differs only when the real part
//!    of a block's contribution is a signed zero or non-finite, and a signed
//!    zero is then flattened by the `+0.0` the accumulator starts from — no
//!    public input reaches it. The `negative zero` fixtures check what *is*
//!    observable: `-0.0` components entering the lazy-adjoint kernel, with
//!    the other component non-dyadic so the result is nonzero and the
//!    conjugation direction shows in its sign.
//!
//! 2. **Single-precision `inner` and `tr` accumulate in `f32`**, without an
//!    error that grows in proportion to a block's length. The first is pinned by
//!    `2^24 + 1 - 2^24`, which is `0` in `f32` and `1` in `f64`; the second by
//!    a long constant sum that a running `f32` sum gets wrong by percents.
//!
//! Single-precision `norm` is pinned against the exact oracle within the `f32`
//! rule, and for range: entries of `1e20f32` square to `1e40`, far past the
//! `f32` maximum of about `3.4e38`, and entries of `1e-25f32` square to `0`
//! in `f32`; the norm is still the hand value in every storage form.

use crate::su2::{su2_irrep, su2_rule};
use std::collections::HashMap;
use std::sync::Arc;
use symtn::sector::charge;

use symtn::sector::{U1FusionRule, U1Irrep};
use symtn::typed::{Complex32, Complex64, GradedSpace, TensorMap};

use crate::numerics;

use crate::fixtures;

use fixtures::host_runtime;

use crate::common::one;
#[cfg(feature = "cgc-gen")]
use crate::common::su_irrep;
use crate::legs::{su2_dim, su2_leg_2_2, u1_leg_2_3_2};

/// One U(1) charge with degeneracy 4: a single 4x4 dense block, a 4-entry
/// compact spectrum, and `dim(c) == 1` so the weight cannot mask a difference.
fn leg() -> GradedSpace<U1FusionRule> {
    GradedSpace::new(U1FusionRule, [(charge(0), 4)]).unwrap()
}

/// Degeneracy 32: 1024 dense entries and a 32-entry compact spectrum.
fn wide_leg() -> GradedSpace<U1FusionRule> {
    GradedSpace::new(U1FusionRule, [(charge(0), 32)]).unwrap()
}

// --- 1. double precision matches an independent oracle ------------------------

/// A non-dyadic real: no finite binary expansion, so sums of these depend on
/// the order they are added in.
fn real_at(step: usize) -> f64 {
    (step as f64) * 0.1 - 0.35 + 0.7 / (step as f64 + 1.3)
}

/// A second, independent non-dyadic sequence for the imaginary part and for
/// the right-hand operand.
fn other_at(step: usize) -> f64 {
    0.9 / (step as f64 + 2.1) - (step as f64) * 0.03
}

/// Counts fill calls so the value depends on position in the payload, which is
/// what makes a reordered accumulation visible.
fn stepper() -> impl FnMut() -> usize {
    let mut step = 0usize;
    move || {
        step += 1;
        step
    }
}

/// Double-double accumulator: `hi + lo` carries about 106 bits, so the oracle
/// sums below are exact to far below one `f64` ulp for these few-dozen-term,
/// well-scaled fixtures, independently of any summation order symtn picks.
#[derive(Clone, Copy, Default)]
struct DoubleDouble {
    hi: f64,
    lo: f64,
}

impl DoubleDouble {
    fn add(&mut self, value: f64) {
        let sum = self.hi + value;
        let virtual_value = sum - self.hi;
        let error = (self.hi - (sum - virtual_value)) + (value - virtual_value);
        self.hi = sum;
        self.lo += error;
    }

    /// Adds `a * b` exactly: `mul_add` recovers the rounding error of the
    /// product.
    fn add_product(&mut self, a: f64, b: f64) {
        let product = a * b;
        self.add(product);
        self.add(a.mul_add(b, -product));
    }

    fn value(self) -> f64 {
        self.hi + self.lo
    }
}

/// `sum_k weight_k * x_k * y_k` over complex operands, accumulated exactly
/// enough to serve as the oracle. `weight` is an integer quantum dimension:
/// `weight * x` is exact for the dyadic weights 1 and 2 and rounds once for
/// others (SU(3)'s 27), well inside the bound.
fn oracle_dot(terms: impl IntoIterator<Item = (f64, Complex64, Complex64)>) -> Complex64 {
    let (mut re, mut im) = (DoubleDouble::default(), DoubleDouble::default());
    for (weight, x, y) in terms {
        let x = x * weight;
        re.add_product(x.re, y.re);
        re.add_product(-x.im, y.im);
        im.add_product(x.re, y.im);
        im.add_product(x.im, y.re);
    }
    Complex64::new(re.value(), im.value())
}

/// Entries of a fixture, recorded while `from_subblock_fn` fills it, keyed by
/// coupled sector and (row, column) inside that sector's block.
type Entries = HashMap<(String, usize, usize), (f64, Complex64)>;

/// One reduction: symtn's value, the double-double oracle, and the number of
/// terms that reach it.
type Measurement = (&'static str, Complex64, Complex64, usize);

/// Oracles for `norm`, `inner(a, b)`, `tr(a)`, `inner(a†, b†)`, `inner(a†, b)`
/// from the recorded entries. `(a†)_c[i][j] = conj(a_c[j][i])` in the block of
/// the same coupled sector, weighted by `dim(c)` like every other reduction.
fn dense_oracles(a: &Entries, b: &Entries) -> [Complex64; 5] {
    let transposed = |(sector, i, j): &(String, usize, usize)| (sector.clone(), *j, *i);
    let norm2 = oracle_dot(a.values().map(|&(w, x)| (w, x.conj(), x)));
    let inner = oracle_dot(a.iter().map(|(key, &(w, x))| (w, x.conj(), b[key].1)));
    let tr = oracle_dot(
        a.iter()
            .filter(|((_, i, j), _)| i == j)
            .map(|(_, &(w, x))| (w, x, one())),
    );
    // conj(conj(a_ji)) * conj(b_ji), summed over every (j, i).
    let adjoint_inner = oracle_dot(a.iter().map(|(key, &(w, x))| (w, x, b[key].1.conj())));
    // conj(conj(a_ji)) * b_ij.
    let mixed_inner = oracle_dot(a.iter().map(|(key, &(w, x))| (w, x, b[&transposed(key)].1)));
    [
        Complex64::new(norm2.re.sqrt(), 0.0),
        inner,
        tr,
        adjoint_inner,
        mixed_inner,
    ]
}

/// Records every entry `from_subblock_fn` produces, keyed by coupled sector and
/// block position, with the sector's quantum dimension as its weight.
macro_rules! recorded_fixture {
    ($engine:ident, $runtime:expr, $leg:expr, $dtype:ty, $wide:expr, $dim:expr, $entry:expr) => {{
        let mut entries = Entries::new();
        let mut step = stepper();
        let tensor: TensorMap<_, $dtype> =
            TensorMap::from_subblock_fn($engine, $runtime, [$leg], [$leg], |trees, index| {
                let value: $dtype = $entry(step());
                let key = (format!("{:?}", trees.coupled()), index[0], index[1]);
                entries.insert(key, ($dim(trees.coupled()), $wide(value)));
                value
            })
            .unwrap();
        (tensor, entries)
    }};
}

macro_rules! dense_reductions {
    ($engine:ident, $out:expr, $prefix:literal, $runtime:expr, $leg:expr, $dtype:ty, $wide:expr, $dim:expr) => {{
        let (a, a_entries) =
            recorded_fixture!($engine, $runtime, $leg, $dtype, $wide, $dim, |step| {
                <$dtype>::from_parts(real_at(step), other_at(step))
            });
        let (b, b_entries) =
            recorded_fixture!($engine, $runtime, $leg, $dtype, $wide, $dim, |step| {
                <$dtype>::from_parts(other_at(step + 5), real_at(step + 2))
            });
        let [norm, inner, tr, adjoint_inner, mixed_inner] = dense_oracles(&a_entries, &b_entries);
        let terms = a_entries.len();

        $out.push((
            concat!($prefix, " dense norm"),
            Complex64::new(a.norm($engine).unwrap(), 0.0),
            norm,
            terms,
        ));
        $out.push((
            concat!($prefix, " dense inner"),
            $wide(a.inner($engine, &b).unwrap()),
            inner,
            terms,
        ));
        $out.push((
            concat!($prefix, " dense tr"),
            $wide(a.tr($engine).unwrap()),
            tr,
            terms,
        ));
        let b_adjoint = b.adjoint($engine).unwrap();
        // Both operands lazy, then one lazy and one owned: the oriented kernel
        // is reached with a different conjugation pattern each way.
        $out.push((
            concat!($prefix, " lazy adjoint inner"),
            $wide(
                a.adjoint($engine)
                    .unwrap()
                    .inner($engine, &b_adjoint)
                    .unwrap(),
            ),
            adjoint_inner,
            terms,
        ));
        $out.push((
            concat!($prefix, " lazy adjoint mixed inner"),
            $wide(a.adjoint($engine).unwrap().inner($engine, &b).unwrap()),
            mixed_inner,
            terms,
        ));
    }};
}

/// Compact diagonal storage has its own reductions. Its full-trace row reads
/// the rank-0 result through the multiplicity-free `scalar`, so this is
/// separate from [`dense_reductions`]; checked Generic compact reductions are
/// covered by `storage_parity_matrix.rs`.
macro_rules! compact_reductions {
    ($engine:ident, $out:expr, $prefix:literal, $runtime:expr, $leg:expr, $dtype:ty, $wide:expr, $dim:expr) => {{
        let mut diagonal = stepper();
        let mut spectrum = || {
            let mut recorded = Vec::new();
            let spectrum = $leg
                .sectors()
                .unwrap()
                .into_iter()
                .zip($leg.degeneracies())
                .map(|(sector, &degeneracy)| {
                    let values: Vec<$dtype> = (0..degeneracy)
                        .map(|_| {
                            let step = diagonal();
                            <$dtype>::from_parts(real_at(step), other_at(step))
                        })
                        .collect();
                    recorded.extend(values.iter().map(|&v| ($dim(&sector), $wide(v))));
                    (sector, values)
                })
                .collect::<Vec<_>>();
            (spectrum, recorded)
        };
        let (values, compact_entries) = spectrum();
        let compact: TensorMap<_, $dtype> =
            TensorMap::diagonal($engine, $runtime, $leg, values).unwrap();
        let (values, other_entries) = spectrum();
        let other: TensorMap<_, $dtype> =
            TensorMap::diagonal($engine, $runtime, $leg, values).unwrap();
        let terms = compact_entries.len();
        let norm2 = oracle_dot(compact_entries.iter().map(|&(w, x)| (w, x.conj(), x)));
        let inner = oracle_dot(
            compact_entries
                .iter()
                .zip(&other_entries)
                .map(|(&(w, x), &(_, y))| (w, x.conj(), y)),
        );
        let tr = oracle_dot(compact_entries.iter().map(|&(w, x)| (w, x, one())));

        $out.push((
            concat!($prefix, " compact norm"),
            Complex64::new(compact.norm($engine).unwrap(), 0.0),
            Complex64::new(norm2.re.sqrt(), 0.0),
            terms,
        ));
        $out.push((
            concat!($prefix, " compact inner"),
            $wide(compact.inner($engine, &other).unwrap()),
            inner,
            terms,
        ));
        $out.push((
            concat!($prefix, " compact tr"),
            $wide(compact.tr($engine).unwrap()),
            tr,
            terms,
        ));
        $out.push((
            concat!($prefix, " compact full trace"),
            $wide(
                compact
                    .trace_pairs($engine, &[(0, 1)])
                    .unwrap()
                    .scalar($engine)
                    .unwrap(),
            ),
            tr,
            terms,
        ));
    }};
}

/// Bridges the two payload dtypes into one `Complex64` for the oracle.
trait FromParts: Copy {
    fn from_parts(re: f64, im: f64) -> Self;
}

impl FromParts for f64 {
    fn from_parts(re: f64, _im: f64) -> Self {
        re
    }
}

impl FromParts for Complex64 {
    fn from_parts(re: f64, im: f64) -> Self {
        Self::new(re, im)
    }
}

fn u1_dim(_: &U1Irrep) -> f64 {
    1.0
}

fn double_precision_measurements() -> Vec<Measurement> {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let runtime = host_runtime();
    let u1 = u1_leg_2_3_2();
    // Spin 0 and 1/2: the reductions weight one block by dim(c) == 1 and the other by 2.
    let su2 = su2_leg_2_2();
    let real = |v: f64| Complex64::new(v, 0.0);
    let complex = |v| v;
    let mut out = Vec::new();
    dense_reductions!(engine, out, "f64 u1", &runtime, &u1, f64, real, u1_dim);
    compact_reductions!(engine, out, "f64 u1", &runtime, &u1, f64, real, u1_dim);
    dense_reductions!(engine, out, "f64 su2", &runtime, &su2, f64, real, su2_dim);
    compact_reductions!(engine, out, "f64 su2", &runtime, &su2, f64, real, su2_dim);
    dense_reductions!(engine, out, "c64 u1", &runtime, &u1, Complex64, complex, u1_dim);
    compact_reductions!(engine, out, "c64 u1", &runtime, &u1, Complex64, complex, u1_dim);
    dense_reductions!(engine, out, "c64 su2", &runtime, &su2, Complex64, complex, su2_dim);
    compact_reductions!(engine, out, "c64 su2", &runtime, &su2, Complex64, complex, su2_dim);

    // Negative zeros in the payload, carried through the lazy-adjoint kernel.
    // Each operand has `-0.0` in one component and a non-dyadic value in the
    // other, so the conjugation the oriented inner applies shows in the sign
    // of a *nonzero* imaginary part.
    let (signed, signed_entries) =
        recorded_fixture!(engine, &runtime, &u1, Complex64, complex, u1_dim, |step| {
            Complex64::new(real_at(step), -0.0)
        });
    let (probe, probe_entries) =
        recorded_fixture!(engine, &runtime, &u1, Complex64, complex, u1_dim, |step| {
            Complex64::new(-0.0, other_at(step))
        });
    let [_, _, tr, adjoint_inner, mixed_inner] = dense_oracles(&signed_entries, &probe_entries);
    let terms = signed_entries.len();
    let probe_adjoint = probe.adjoint(engine).unwrap();
    out.push((
        "c64 negative zero lazy adjoint inner",
        signed
            .adjoint(engine)
            .unwrap()
            .inner(engine, &probe_adjoint)
            .unwrap(),
        adjoint_inner,
        terms,
    ));
    out.push((
        "c64 negative zero lazy adjoint mixed inner",
        signed
            .adjoint(engine)
            .unwrap()
            .inner(engine, &probe)
            .unwrap(),
        mixed_inner,
        terms,
    ));
    out.push((
        "c64 negative zero tr",
        signed.tr(engine).unwrap(),
        tr,
        terms,
    ));
    out
}

fn assert_measurements_match_the_oracle(measurements: &[Measurement]) {
    for &(what, got, want, terms) in measurements {
        numerics::assert_close(what, got, want, terms);
    }
}

#[test]
fn double_precision_reductions_match_a_double_double_oracle() {
    let measurements = double_precision_measurements();
    // 8 reductions per (dtype, provider) pair plus the 3 negative-zero probes.
    assert_eq!(measurements.len(), 4 * 9 + 3);
    assert_measurements_match_the_oracle(&measurements);
}

// --- 2. single precision accumulates in f32 -----------------------------------

/// The one large entry; `8192^2 == 2^26`, where the `f32` spacing is 8.
const PEAK: f32 = 8192.0;

/// `sum |x|^2` over [`PEAK`] and `n - 1` ones, exact.
fn exact_sum(n: usize) -> f64 {
    f64::from(PEAK) * f64::from(PEAK) + (n - 1) as f64
}

/// Spin 0 (`dim` 1) holds the diagonal `2^24, 1` and spin 1/2 (`dim` 2) the
/// entry `-2^23`, so `tr(t)` and `inner(1, t)` are `2^24 + 1 - 2 * 2^23`. The
/// spin-0 block sum rounds to `2^24` in `f32`, in either order, so the value
/// is exactly `0`; an `f64` accumulation gives `1`. Every storage form and
/// both single-precision dtypes have their own path here.
#[test]
fn single_precision_inner_tr_accumulate_in_f32() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let runtime = host_runtime();
    let leg = GradedSpace::new(su2_rule(), [(su2_irrep(0), 2), (su2_irrep(1), 1)]).unwrap();
    assert_eq!(16_777_216.0_f32 + 1.0, 16_777_216.0);
    macro_rules! check {
        ($dtype:ty, $cast:expr) => {{
            let zero = ($cast)(0.0_f32);
            let entries = [
                (su2_irrep(0), [16_777_216.0_f32, 1.0].as_slice()),
                (su2_irrep(1), &[-8_388_608.0]),
            ];
            let spectrum = |one: bool| {
                entries.clone().map(|(sector, values)| {
                    let values = values.iter().map(|&v| ($cast)(if one { 1.0 } else { v }));
                    (sector, values.collect::<Vec<$dtype>>())
                })
            };
            let compact_t = TensorMap::diagonal(engine, &runtime, &leg, spectrum(false)).unwrap();
            let compact_one = TensorMap::diagonal(engine, &runtime, &leg, spectrum(true)).unwrap();
            let dense = |engine: &mut symtn_dense::CpuEngine, one: bool| -> TensorMap<_, $dtype> {
                TensorMap::from_subblock_fn(engine, &runtime, [&leg], [&leg], |trees, index| {
                    let (_, values) = entries.iter().find(|(c, _)| c == trees.coupled()).unwrap();
                    match (index[0] == index[1], one) {
                        (false, _) => zero,
                        (true, true) => ($cast)(1.0),
                        (true, false) => ($cast)(values[index[0]]),
                    }
                })
                .unwrap()
            };
            let (t, one) = (dense(engine, false), dense(engine, true));
            let (lazy_t, lazy_one) = (t.adjoint(engine).unwrap(), one.adjoint(engine).unwrap());
            for (what, lhs, rhs) in [
                ("dense", &one, &t),
                ("lazy", &lazy_one, &lazy_t),
                ("lazy/dense", &lazy_one, &t),
                ("compact", &compact_one, &compact_t),
                ("compact/dense", &compact_one, &t),
                ("dense/compact", &one, &compact_t),
                ("compact/lazy", &compact_one, &lazy_t),
                ("lazy/compact", &lazy_one, &compact_t),
            ] {
                assert_eq!(lhs.inner(engine, rhs).unwrap(), zero, "inner {what}");
            }
            for (what, t) in [("dense", &t), ("lazy", &lazy_t), ("compact", &compact_t)] {
                assert_eq!(t.tr(engine).unwrap(), zero, "tr {what}");
            }
            let full = compact_t.trace_pairs(engine, &[(0, 1)]).unwrap();
            assert_eq!(full.scalar(engine).unwrap(), zero, "compact full trace");
        }};
    }
    check!(f32, |v: f32| v);
    check!(Complex32, |v: f32| Complex32::new(v, 0.0));
}

/// `inner(a u, b u) = conj(a) b * sum_c dim(c) d_c^2` for the all-ones `u` on
/// spins 0 and 1/2 of degeneracy 2 and 1: `(1 - 2i)(3 + 4i) * (4 + 2) =
/// 66 - 12i`, exact in `f32`.
#[test]
fn complex32_inner_conjugates_and_weights() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let runtime = host_runtime();
    let leg = GradedSpace::new(su2_rule(), [(su2_irrep(0), 2), (su2_irrep(1), 1)]).unwrap();
    let mut constant = |value| -> TensorMap<_, Complex32> {
        TensorMap::from_subblock_fn(engine, &runtime, [&leg], [&leg], |_, _| value).unwrap()
    };
    let a = constant(Complex32::new(1.0, 2.0));
    let b = constant(Complex32::new(3.0, 4.0));
    assert_eq!(a.inner(engine, &b).unwrap(), Complex32::new(66.0, -12.0));
}

/// `n = 2^20` terms of the `f32` nearest `0.1`: a running `f32` sum is off by
/// percents, the blocked sums stay within `(1024 + n / 1024) u` of the exact
/// `n * 0.1f32`, for the dense, lazy and compact kernels.
#[test]
fn single_precision_error_does_not_grow_with_length() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let runtime = host_runtime();
    let n = 1_usize << 20;
    let tenth = 0.1_f32;
    let exact = n as f64 * f64::from(tenth);
    // Unit roundoff `u = 2^-24`; two more roundings for the weight and total.
    let bound = (1024.0 + n as f64 / 1024.0 + 2.0) * 2.0_f64.powi(-24) * exact;
    let naive: f32 = std::iter::repeat_n(tenth, n).fold(0.0, |sum, x| sum + x);
    assert!((f64::from(naive) - exact).abs() > 10.0 * bound);

    let long = GradedSpace::new(U1FusionRule, [(charge(0), n)]).unwrap();
    let unit = GradedSpace::new(U1FusionRule, [(charge(0), 1)]).unwrap();
    let mut vector = |value| -> TensorMap<U1FusionRule, f32> {
        TensorMap::from_subblock_fn(engine, &runtime, [&long], [&unit], |_, _| value).unwrap()
    };
    let (ones, x) = (vector(1.0), vector(tenth));
    let mut spectrum = |value| -> TensorMap<U1FusionRule, f32> {
        TensorMap::diagonal(engine, &runtime, &long, [(charge(0), vec![value; n])]).unwrap()
    };
    let (compact_ones, compact) = (spectrum(1.0), spectrum(tenth));
    let (lazy_ones, lazy) = (ones.adjoint(engine).unwrap(), x.adjoint(engine).unwrap());
    for (what, got) in [
        ("dense inner", ones.inner(engine, &x).unwrap()),
        ("lazy inner", lazy_ones.inner(engine, &lazy).unwrap()),
        (
            "compact inner",
            compact_ones.inner(engine, &compact).unwrap(),
        ),
        ("compact tr", compact.tr(engine).unwrap()),
    ] {
        let error = (f64::from(got) - exact).abs();
        assert!(
            error <= bound,
            "{what}: {got} against {exact}, off by {error:e} > {bound:e}"
        );
    }
}

/// Single-precision `norm`, computed in `f32`, equals the exact oracle
/// `sqrt(2^26 + n - 1)` within the `f32` rule, `n` entries as `terms`, on
/// every storage form and on `Complex32`.
#[test]
fn single_precision_norm_matches_oracle() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let runtime = host_runtime();
    let leg = wide_leg();
    let dense_entries = 32 * 32;
    let dense: TensorMap<U1FusionRule, f32> =
        TensorMap::from_subblock_fn(engine, &runtime, [&leg], [&leg], |_, index| {
            if index == [0, 0] {
                PEAK
            } else {
                1.0
            }
        })
        .unwrap();
    let want = exact_sum(dense_entries).sqrt() as f32;
    numerics::assert_close(
        "dense norm",
        dense.norm(engine).unwrap(),
        want,
        dense_entries,
    );
    numerics::assert_close(
        "lazy adjoint norm",
        dense.adjoint(engine).unwrap().norm(engine).unwrap(),
        want,
        dense_entries,
    );
    numerics::assert_close(
        "c32 dense norm",
        dense
            .convert::<Complex32>(engine)
            .unwrap()
            .norm(engine)
            .unwrap(),
        want,
        dense_entries,
    );

    let mut values = vec![1.0f32; 32];
    values[0] = PEAK;
    let compact: TensorMap<U1FusionRule, f32> =
        TensorMap::diagonal(engine, &runtime, &leg, [(charge(0), values)]).unwrap();
    numerics::assert_close(
        "compact norm",
        compact.norm(engine).unwrap(),
        exact_sum(32).sqrt() as f32,
        32,
    );
}

/// Single-precision `norm` rescales a sum of squares that leaves the `f32`
/// range, so it returns the representable hand value: `1e20 · sqrt(n)` over
/// `n` entries of `1e20` (whose squares overflow `f32`) and `1e-25 · sqrt(n)`
/// over entries of `1e-25` (whose squares are `0` in `f32`). Dense and lazy
/// adjoint storage hold `16` entries, compact storage `4`.
#[test]
fn single_precision_norm_rescues_range() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let runtime = host_runtime();
    let leg = leg();
    for value in [1e20f32, 1e-25] {
        assert!(
            (value * value).is_infinite() || value * value == 0.0,
            "the fixture must leave the f32 range when squared"
        );
        let dense: TensorMap<U1FusionRule, f32> =
            TensorMap::from_subblock_fn(engine, &runtime, [&leg], [&leg], |_, _| value).unwrap();
        let compact: TensorMap<U1FusionRule, f32> =
            TensorMap::diagonal(engine, &runtime, &leg, [(charge(0), vec![value; 4])]).unwrap();
        for (what, norm, n) in [
            ("dense", dense.norm(engine).unwrap(), 16),
            ("compact", compact.norm(engine).unwrap(), 4),
            (
                "lazy adjoint",
                dense.adjoint(engine).unwrap().norm(engine).unwrap(),
                16,
            ),
            (
                "c32 dense",
                dense
                    .convert::<Complex32>(engine)
                    .unwrap()
                    .norm(engine)
                    .unwrap(),
                16,
            ),
        ] {
            // Relative: the workspace rule's `max(1, scale)` would make the
            // `1e-25` row pass for a zero norm.
            let hand = f64::from(value) * (n as f64).sqrt();
            let bound = 32.0 * (n as f64).sqrt() * f64::from(f32::EPSILON) * hand;
            assert!(
                (f64::from(norm) - hand).abs() <= bound,
                "{what} {value:e}: {norm:e} against {hand:e}"
            );
        }
    }
}

/// The Checked-Generic admission mode reaches the same reductions through its
/// own dispatch and its own fallible weight lookup, so it needs its own checks.
/// SU(3) with the adjoint irrep also carries outer multiplicity.
#[cfg(feature = "cgc-gen")]
mod checked_generic {
    use super::*;
    use symtn::sector::LieGroupFusionRule;
    use symtn::typed::Engine;

    use crate::su3::su3_dim;

    fn measurements(engine: &mut dyn Engine) -> Vec<Measurement> {
        let runtime = host_runtime();
        let provider = Arc::new(
            LieGroupFusionRule::generic(fusion_symbols::lie::GroupId::su(3).unwrap()).unwrap(),
        );
        let adjoint = su_irrep(&[2i64, 2]);
        let leg = GradedSpace::new(Arc::clone(&provider), [(adjoint.clone(), 2)]).unwrap();
        // Compact rows need the multiplicity-free `scalar` (see
        // `compact_reductions`), so only the dense and lazy-adjoint
        // reductions are checked here.
        let real = |v: f64| Complex64::new(v, 0.0);
        let complex = |v| v;
        let mut out = Vec::new();
        dense_reductions!(engine, out, "f64 su3", &runtime, &leg, f64, real, su3_dim);
        dense_reductions!(engine, out, "c64 su3", &runtime, &leg, Complex64, complex, su3_dim);
        out
    }

    #[test]
    fn checked_generic_reductions_match_a_double_double_oracle() {
        let engine = &mut symtn::typed::CpuEngine::serial();
        let measurements = measurements(engine);
        assert_eq!(measurements.len(), 2 * 5);
        assert_measurements_match_the_oracle(&measurements);
    }
}

#[test]
fn dense_inner_lane_lengths_match_serial_oracle_all_dtypes() {
    let engine = &mut symtn_dense::CpuEngine::serial();
    let runtime = host_runtime();
    macro_rules! check {
        ($engine:ident, $rule:expr, $sector:expr, $weight:expr, $dtype:ty, $cast:expr) => {
            for len in [0, 8, 13] {
                let rule = Arc::new($rule);
                let out = GradedSpace::new(rule.clone(), [($sector, len)]).unwrap();
                let input = GradedSpace::new(rule, [($sector, 1)]).unwrap();
                let a: TensorMap<_, $dtype> =
                    TensorMap::from_subblock_fn($engine, &runtime, [&out], [&input], |_, index| {
                        ($cast)(Complex64::new(
                            real_at(index[0] + 1),
                            other_at(index[0] + 2),
                        ))
                    })
                    .unwrap();
                let b: TensorMap<_, $dtype> =
                    TensorMap::from_subblock_fn($engine, &runtime, [&out], [&input], |_, index| {
                        ($cast)(Complex64::new(
                            other_at(index[0] + 3),
                            real_at(index[0] + 4),
                        ))
                    })
                    .unwrap();
                let aa = a.dense_data().unwrap();
                let bb = b.dense_data().unwrap();
                assert_eq!(aa.len(), len);
                let mut serial = Complex64::new(0.0, 0.0);
                for (&a, &b) in aa.iter().zip(bb) {
                    serial += numerics::Numeric::wide(a).conj() * numerics::Numeric::wide(b);
                }
                // At most `len` bilinear terms, weighted by the known irrep dimension.
                numerics::assert_close(
                    "dense lane inner",
                    a.inner($engine, &b).unwrap(),
                    ($cast)(serial * $weight),
                    len,
                );
            }
        };
    }
    macro_rules! providers {
        ($engine:ident, $dtype:ty, $cast:expr) => {
            check!(
                $engine,
                U1FusionRule,
                U1Irrep::new(0).unwrap(),
                1.0,
                $dtype,
                $cast
            );
            check!($engine, su2_rule(), su2_irrep(1), 2.0, $dtype, $cast);
        };
    }
    providers!(engine, f64, |v: Complex64| v.re);
    providers!(engine, Complex64, |v: Complex64| v);
    providers!(engine, f32, |v: Complex64| v.re as f32);
    providers!(engine, Complex32, |v: Complex64| Complex32::new(
        v.re as f32,
        v.im as f32
    ));
}
